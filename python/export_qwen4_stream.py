#!/usr/bin/env python3
"""Streaming exporter: Qwen/Qwen4-35B-A3B -> Veltra `.vlt` / `.lbt` per docs/qwen4_35b_contract.md.

Sources:
  - Routed experts (layers 0..39): from an unsloth Qwen4 GGUF (`UD-Q2_K_XL`, `UD-Q4_K_XL`, ...):
      Q2_K / Q3_K / Q4_K / IQ2_XS / IQ3_XXS / IQ4_XS are copied BIT-EXACT via gguf_qk2.pack_any;
      any other expert type (IQ3_S in UD-Q2_K_XL, Q5_K/Q6_K in UD-Q4_K_XL, its Q5_K MTP block, Q8_0, BF16, ...)
      is dequantized via gguf.quants.dequantize and quantized to Q4_K via libq4k_quant.so,
      so EVERY routed expert across all 40 layers keeps is_qk()==true for apex_moe_flow & BMASS.
  - MTP block (`mtp.*`): experts Q4_K (verified from GGUF blk.40 or HF shard 31) + dense n4 + norms F32 + hc_mixer.
  - Dense weights (layers 0..39, embed_tokens, untied lm_head, hc_mixer, ple projections, idx.qk): HF BF16 shards 31..33
      + exact HTTP Range-fetched tensors from middle shards 11,17..30 (stored in hf_sparse_range.safetensors), Vision tower dropped.
  - PLE 20B N-gram table (`blk.1.ple.ngram_emb` shard_0..127 across HF shards 00001..00011):
      downloaded 1 HF shard at a time, quantized per-row BF16 -> INT8 + F16 scale (~20.8 GiB), streamed directly via add_chunked,
      and each BF16 shard is immediately deleted to keep peak disk low.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import ctypes
import glob
import json
import os
import re
import struct
import sys
import threading
import time
import urllib.request

import numpy as np

try:
    import ctypes as _ct
    _libc = _ct.CDLL("libc.so.6")
    _libc.mallopt(-8, 2)
    _libc.mallopt(-3, 1 << 17)
    _libc.mallopt(-1, 1 << 20)
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import torch                                   # noqa: E402
import lbt_format as lbt                       # noqa: E402
import gguf_qk as k1                           # noqa: E402
import gguf_qk2 as qk                          # noqa: E402
from lbt_stream import LbtStreamWriter         # noqa: E402
from export_qwen3_moe_stream import HFSource, enc_n4, job_linear, job_rows_i8, BPW, DEFAULT_CLIPS_N4  # noqa: E402

LM = "model.language_model."
PROJ = {"gate": "ffn_gate_exps", "up": "ffn_up_exps", "down": "ffn_down_exps"}
# Where the shards that are not found locally come from. VELTRA_QWEN4_BASE_URL overrides it (for example the ModelScope mirror
# https://modelscope.cn/models/Qwen/Qwen4-35B-A3B/resolve/master).
HF_BASE_URL = os.environ.get("VELTRA_QWEN4_BASE_URL", "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main").rstrip("/")

try:    # POSIX only; used for logging the peak RSS and nothing else
    import resource
except ImportError:   # native Windows
    resource = None


def peak_rss_gib() -> float:
    """Peak resident set size in GiB (Linux: ru_maxrss is in KiB); nan where the resource module does not exist."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20 if resource else float("nan")


LOCAL_SHARDS = ("model-00031-of-00033.safetensors", "model-00032-of-00033.safetensors", "model-00033-of-00033.safetensors")


def find_local(args, shard: str):
    """Path of a shard the user already has (in --tmp-dl or in the checkpoint folder --meta-dir), else None."""
    for d in (args.tmp_dl, args.meta_dir):
        fp = os.path.join(d, shard)
        if os.path.isfile(fp):
            return fp
    return None


def build_q4k_library(engine_dir: str, work_dir: str) -> str:
    """libq4k_quant.so from engine/q4k_quant.cpp (the quantizer the engine itself uses), compiled once."""
    import subprocess
    so = os.path.join(work_dir, "libq4k_quant.so")
    if os.path.isfile(so):
        return so
    src = os.path.join(engine_dir, "q4k_quant.cpp")
    cxx = os.environ.get("CXX", "c++")
    log(f"building {so} with {cxx}")
    subprocess.run([cxx, "-O3", "-std=c++20", "-shared", "-fPIC", "-I" + engine_dir, src, "-o", so], check=True)
    return so


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class Stream2(LbtStreamWriter):
    def add_chunked(self, name, dtype, shape, chunks):
        assert name not in self.names and len(self.entries) < self.max_tensors
        assert self.f.tell() == self.pos
        off, total = self.pos, 0
        for c in chunks:
            raw = np.ascontiguousarray(c, dtype=lbt._NP[dtype]).reshape(-1).view(np.uint8)
            self.f.write(memoryview(raw))
            total += raw.nbytes
        end = lbt._align(off + total)
        if end > off + total:
            self.f.write(b"\0" * (end - off - total))
        self.pos = end
        self.names.add(name)
        self.entries.append((name, dtype, tuple(shape), off, int(total)))


class HFSourceQ4(HFSource):
    """HFSource over local safetensors shards (ignores missing PLE shards) + I64 helper."""

    def __init__(self, extra_files):
        self.dir = ""
        self.info = {}
        self.tl = threading.local()
        for fp in sorted(extra_files):
            with open(fp, "rb") as f:
                n = int.from_bytes(f.read(8), "little")
                hdr = json.loads(f.read(n))
            for k, v in hdr.items():
                if k != "__metadata__":
                    o0, o1 = v["data_offsets"]
                    self.info[k] = (fp, v["dtype"], tuple(v["shape"]), 8 + n + o0, o1 - o0)
        self.map = self.info

    def get_i64(self, name) -> np.ndarray:
        path, dt, shape, off, nbytes = self.info[name]
        assert dt in ("I64", "U64"), (name, dt)
        buf = bytearray(nbytes)
        fd = self._fd(path)
        got = 0
        mv = memoryview(buf)
        while got < nbytes:
            r = os.pread(fd, nbytes - got, off + got)
            assert r
            mv[got:got + len(r)] = r
            got += len(r)
        return np.frombuffer(buf, dtype=np.int64).reshape(shape).copy()


class Q4KQuantizer:
    """Thread-safe wrapper around libq4k_quant.so (veltra_q4k_quantize)."""

    def __init__(self, so_path: str):
        self.lib = ctypes.CDLL(so_path)
        self.fn = self.lib.veltra_q4k_quantize
        self.fn.argtypes = [ctypes.c_void_p, ctypes.c_longlong, ctypes.c_void_p]
        self.fn.restype = None

    def encode_qk(self, w_f32: np.ndarray) -> np.ndarray:
        """w_f32 [rows, cols] -> flat uint8 `.q4k` stream [rows/4, nsb, 4, 148]."""
        w = np.ascontiguousarray(w_f32, dtype=np.float32)
        rows, cols = w.shape
        assert rows % 4 == 0 and cols % 256 == 0, w.shape
        nsb = cols // 256
        total_sb = rows * nsb
        raw = np.empty((rows, nsb * 148), dtype=np.uint8)
        self.fn(w.ctypes.data, ctypes.c_longlong(total_sb), raw.ctypes.data)
        inter = raw.reshape(rows // 4, 4, nsb, 148).transpose(0, 2, 1, 3)
        return np.ascontiguousarray(inter).reshape(-1)


class GgufExperts:
    def __init__(self, path, gguf_py=""):
        if gguf_py:
            sys.path.insert(0, gguf_py)
        import gguf
        self.gguf = gguf
        r = gguf.GGUFReader(path)
        self.T = {t.name: t for t in r.tensors}
        self.path = path
        self.fd = os.open(path, os.O_RDONLY)
        self._r = r

    def info(self, layer, proj):
        t = self.T[f"blk.{layer}.{PROJ[proj]}.weight"]
        qt = t.tensor_type.name
        cols, rows, E = (int(x) for x in t.shape)
        bs, ts = self.gguf.GGML_QUANT_SIZES[t.tensor_type]
        assert cols % bs == 0, (qt, cols, bs)
        bpr = cols // bs * ts
        assert int(t.n_bytes) == E * rows * bpr, (t.name, int(t.n_bytes), E * rows * bpr)
        return t, qt, rows, cols, bpr, E

    def raw(self, layer, proj, e):
        t, qt, rows, cols, bpr, E = self.info(layer, proj)
        n, off = rows * bpr, int(t.data_offset) + e * rows * bpr
        buf = bytearray(n)
        got = 0
        mv = memoryview(buf)
        while got < n:
            c = os.pread(self.fd, n - got, off + got)
            assert c, "short read"
            mv[got:got + len(c)] = c
            got += len(c)
        return np.frombuffer(buf, np.uint8).reshape(rows, bpr), qt, rows, cols

    def dequant(self, layer, proj, e):
        a, qt, rows, cols = self.raw(layer, proj, e)
        return self.gguf.quants.dequantize(a, getattr(self.gguf.GGMLQuantizationType, qt))


def _hf_token() -> str | None:
    tok = os.environ.get("HF_TOKEN")
    if tok:
        return tok.strip()
    p = os.path.expanduser("~/.cache/huggingface/token")
    if os.path.exists(p):
        with open(p, "r", encoding="utf-8") as f:
            t = f.read().strip()
            if t:
                return t
    return None


def range_get(url: str, start: int, end_inclusive: int) -> bytes:
    headers = {"Range": f"bytes={start}-{end_inclusive}"}
    tok = _hf_token()
    if tok and url.startswith("https://huggingface.co/"):
        headers["Authorization"] = f"Bearer {tok}"
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            if len(data) == end_inclusive - start + 1:
                return data
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"range_get failed {url} {start}-{end_inclusive}")


def fetch_sparse_hf_safetensors(index_path: str, local_shards: set, need_extra: list, out_path: str):
    """Fetch only the few tensors located in shards not downloaded locally, writing one clean safetensors file."""
    if os.path.exists(out_path):
        log(f"Reusing existing {out_path}")
        return out_path
    idx = json.load(open(index_path))["weight_map"]
    by_shard = collections.defaultdict(list)
    for name in need_extra:
        s = idx[name]
        if s not in local_shards:
            by_shard[s].append(name)
    # Also fetch layer 0 expert 0 gate_up_proj (row 0 slice for check_order if shard not local)
    hdr_out = {}
    blobs = []
    cur_off = 0
    for shard, names in sorted(by_shard.items()):
        url = f"{HF_BASE_URL}/{shard}"
        hdr_len = int.from_bytes(range_get(url, 0, 7), "little")
        hdr = json.loads(range_get(url, 8, 8 + hdr_len - 1))
        data_base = 8 + hdr_len
        for nm in names:
            meta = hdr[nm]
            o0, o1 = meta["data_offsets"]
            log(f"Range-fetching {nm} ({(o1-o0)/1e6:.2f} MB) from {shard}")
            raw = range_get(url, data_base + o0, data_base + o1 - 1)
            hdr_out[nm] = {"dtype": meta["dtype"], "shape": meta["shape"], "data_offsets": [cur_off, cur_off + len(raw)]}
            blobs.append(raw)
            cur_off += len(raw)
    hdr_bytes = json.dumps(hdr_out, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad
    tmp = out_path + ".part"
    with open(tmp, "wb") as f:
        f.write(len(hdr_bytes).to_bytes(8, "little"))
        f.write(hdr_bytes)
        for b in blobs:
            f.write(b)
    os.replace(tmp, out_path)
    log(f"Wrote sparse HF cache {out_path} ({cur_off/1e6:.2f} MB, {len(hdr_out)} tensors)")
    return out_path


def download_file(url: str, dest: str, n_slices: int = 4):
    if os.path.exists(dest):
        return
    import subprocess
    hdr = subprocess.check_output(
        ["curl", "-fsSL", "-D", "-", "-o", "/dev/null", "-r", "0-0", "--connect-timeout", "20", "--max-time", "30", url],
        text=True,
    )
    cr = [int(l.split("/")[-1].strip()) for l in hdr.splitlines() if l.lower().startswith("content-range:") and "/" in l]
    if cr:
        total = cr[-1]
    else:
        lengths = [int(l.split(":", 1)[1].strip()) for l in hdr.splitlines() if l.lower().startswith("content-length:")]
        total = lengths[-1]
    part = dest + ".part"
    if n_slices <= 1 or total < (64 << 20):
        for attempt in range(8):
            rc = os.system(f"curl -fsSL -C - --retry 5 --connect-timeout 20 --speed-time 30 --speed-limit 65536 '{url}' -o '{part}'")
            if rc == 0 and os.path.getsize(part) == total:
                os.replace(part, dest)
                return
            time.sleep(min(15, 2 * (attempt + 1)))
        raise RuntimeError(f"download failed: {url}")

    slice_sz = (total + n_slices - 1) // n_slices
    slices = []
    for i in range(n_slices):
        s = i * slice_sz
        if s >= total:
            break
        e = min(total - 1, (i + 1) * slice_sz - 1)
        slices.append((i, s, e, e - s + 1, f"{part}.p{i}"))

    def dl_slice(item):
        _, s, e, exp, pfile = item
        for attempt in range(8):
            cur = os.path.getsize(pfile) if os.path.exists(pfile) else 0
            if cur == exp:
                return
            if cur > exp:
                os.remove(pfile)
                cur = 0
            rc = os.system(
                f"curl -fsSL -r {s + cur}-{e} --retry 5 --connect-timeout 20 --speed-time 30 --speed-limit 65536 '{url}' >> '{pfile}'"
            )
            if rc == 0 and os.path.exists(pfile) and os.path.getsize(pfile) == exp:
                return
            time.sleep(min(10, 1.5 * (attempt + 1)))
        raise RuntimeError(f"slice {s}-{e} failed for {url}")

    with cf.ThreadPoolExecutor(max_workers=len(slices)) as ex:
        futs = [ex.submit(dl_slice, it) for it in slices]
        for fut in futs:
            fut.result()

    with open(part, "wb") as out_f:
        for _, _, _, exp, pfile in slices:
            assert os.path.getsize(pfile) == exp
            with open(pfile, "rb") as pf:
                while True:
                    buf = pf.read(8 << 20)
                    if not buf:
                        break
                    out_f.write(buf)
            os.remove(pfile)
    assert os.path.getsize(part) == total
    os.replace(part, dest)


def job_expert_q4(gg: GgufExperts, q4kq: Q4KQuantizer, layer: int, e: int):
    out = []
    for proj in PROJ:
        a, qt, rows, cols = gg.raw(layer, proj, e)
        if qt in qk.SUFFIX:
            # The engine's .qk types are copied bit-exact.
            buf = qk.pack_any(a, qt)
            out.append((f"blk.{layer}.e{e}.{proj}.{qk.SUFFIX[qt]}", buf, lbt.U8, (rows, cols // qk.QK_K * qk.QK_BYTES[qt]), qt))
        else:
            # IQ3_S (UD-Q2_K_XL), Q5_K/Q6_K and the MTP block in UD-Q4_K_XL,
            # BF16/Q8_0: dequantize and re-quantize to Q4_K, the largest .qk
            # expert format.
            w = gg.gguf.quants.dequantize(a, getattr(gg.gguf.GGMLQuantizationType, qt))
            buf = q4kq.encode_qk(w)
            out.append((f"blk.{layer}.e{e}.{proj}.q4k", buf, lbt.U8, (rows, cols // 256 * 148), "Q4_K"))
    return out


def job_mtp_expert_q4(src: HFSourceQ4, q4kq: Q4KQuantizer, pre: str, e: int, base: str, inter: int):
    gu = src.get(pre + "mlp.experts.gate_up_proj", (e, e + 1))[0].numpy()
    dn = src.get(pre + "mlp.experts.down_proj", (e, e + 1))[0].numpy()
    out = []
    for nm, W in (("gate", gu[:inter]), ("up", gu[inter:]), ("down", dn)):
        buf = q4kq.encode_qk(W)
        rows, cols = W.shape
        out.append((f"{base}.e{e}.{nm}.q4k", buf, lbt.U8, (rows, cols // 256 * 148), "Q4_K"))
    return out


def check_order_l0(gg: GgufExperts, index_path: str):
    """Fetch ONLY expert 0 slice of layers.0.mlp.experts.gate_up_proj via HTTP Range to verify gate|up order vs GGUF."""
    nm = f"{LM}layers.0.mlp.experts.gate_up_proj"
    shard = json.load(open(index_path))["weight_map"][nm]
    url = f"{HF_BASE_URL}/{shard}"
    hdr_len = int.from_bytes(range_get(url, 0, 7), "little")
    hdr = json.loads(range_get(url, 8, 8 + hdr_len - 1))
    meta = hdr[nm]
    assert meta["dtype"] == "BF16" and tuple(meta["shape"]) == (256, 1024, 2048), meta
    o0, _ = meta["data_offsets"]
    exp_bytes = 1024 * 2048 * 2
    raw = range_get(url, 8 + hdr_len + o0, 8 + hdr_len + o0 + exp_bytes - 1)
    gu = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(1024, 2048).float().numpy()
    g, u = gg.dequant(0, "gate", 0), gg.dequant(0, "up", 0)
    cc = lambda a, b: float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
    r = dict(g_first=cc(g, gu[:512]), g_second=cc(g, gu[512:]), u_first=cc(u, gu[:512]), u_second=cc(u, gu[512:]))
    ok = r["g_first"] > 0.9 and r["u_second"] > 0.9 and abs(r["g_second"]) < 0.5 and abs(r["u_first"]) < 0.5
    log("gate/up check_order (layer 0 exp 0):", {k: round(v, 4) for k, v in r.items()}, "->", "OK" if ok else "FAIL")
    if not ok:
        raise SystemExit("check_order failed!")


def verify_q4k_quant(gg: GgufExperts, q4kq: Q4KQuantizer):
    # UD-Q2_K_XL has IQ3_S down tensors; UD-Q4_K_XL carries mixed Q4_K/Q5_K/Q6_K
    # experts and a Q5_K MTP block.  Verify the first expert that actually needs
    # requantizing.
    for layer in (0, 40):
        try:
            a, qt, rows, cols = gg.raw(layer, "down", 0)
        except KeyError:
            continue
        if qt in qk.SUFFIX:
            continue
        ref = gg.dequant(layer, "down", 0)
        buf = q4kq.encode_qk(ref)
        got = k1.unpack_qk(buf, "Q4_K", rows, cols)
        cc = float(np.corrcoef(ref.ravel(), got.ravel())[0, 1])
        rrmse = float(np.sqrt(np.mean((ref - got) ** 2)) / (np.sqrt(np.mean(ref ** 2)) + 1e-12))
        log(f"libq4k_quant verify on blk.{layer}.e0.down ({qt} -> Q4_K): corr={cc:.6f}, relative RMSE={rrmse:.6f}")
        assert cc > 0.995, cc
        assert rrmse < 0.1, rrmse
        return
    log("libq4k_quant verify skipped: sampled experts are already .qk types")


def read_chat_meta(meta_dir, tc):
    tj_path = os.path.join(meta_dir, "tokenizer.json")
    tc_path = os.path.join(meta_dir, "tokenizer_config.json")
    jp = os.path.join(meta_dir, "chat_template.jinja")
    tcfg = json.load(open(tc_path, encoding="utf-8"))
    chat = open(jp, encoding="utf-8").read() if os.path.exists(jp) else tcfg.get("chat_template", "")
    tcfg["chat_template"] = chat
    eos = []
    for v in (tc.get("eos_token_id") if isinstance(tc.get("eos_token_id"), list) else [tc.get("eos_token_id")]):
        if v is not None and int(v) not in eos:
            eos.append(int(v))
    tj = json.load(open(tj_path, encoding="utf-8"))
    added = {t["content"]: t["id"] for t in tj.get("added_tokens", [])}
    if "<|im_end|>" in added and added["<|im_end|>"] not in eos:
        eos.insert(0, added["<|im_end|>"])
    return tj_path, json.dumps(tcfg, ensure_ascii=False).encode("utf-8"), chat, eos


def f32(src, name):
    return src.get(name).numpy().astype(np.float32)


def one_plus(src, name):
    return (1.0 + src.get(name).numpy().astype(np.float32)).astype(np.float32)


def export(args):
    t_start = time.time()
    torch.set_num_threads(1)
    cfg = json.load(open(os.path.join(args.meta_dir, "config.json")))
    tc = cfg["text_config"]
    assert tc["model_type"] == "qwen4_moe_text", tc["model_type"]
    L, H, E = tc["num_hidden_layers"], tc["hidden_size"], tc["num_experts"]
    if args.max_layers:   # debug: convert only the first N layers (smoke test of the whole pipeline without the 75 GiB of downloads)
        L = min(L, args.max_layers)
    I = tc["moe_intermediate_size"]
    lt = ["linear_attention" if x == "linear_attention" else "full_attention" for x in tc["layer_types"]][:L]
    heads, kvh, hd = tc["num_attention_heads"], tc["num_key_value_heads"], tc["head_dim"]
    rp = tc["rope_parameters"]
    theta = float(rp.get("rope_theta", 1e7))
    prf = float(rp.get("partial_rotary_factor", 0.25))

    index_path = os.path.join(args.meta_dir, "model.safetensors.index.json")
    idx_map = json.load(open(index_path))["weight_map"]

    local_shards = set(LOCAL_SHARDS)
    def wanted_layer(k):   # --max-layers (debug): tensors of layers past the limit and of the MTP block are not fetched
        if not args.max_layers:
            return True
        if k.startswith("mtp."):
            return False
        m = re.search(r"layers\.(\d+)\.", k)
        return m is None or int(m.group(1)) < L
    need_extra = [k for k, v in idx_map.items()
                  if not k.startswith("model.visual.")
                  and "ngram_embedding.shard_" not in k
                  and (".mlp.experts." not in k or k.startswith("mtp."))
                  and v not in local_shards and wanted_layer(k)]
    sparse_path = os.path.join(args.tmp_dl, "hf_sparse_range.safetensors")
    fetch_sparse_hf_safetensors(index_path, local_shards, need_extra, sparse_path)

    hf_files = []
    for s_name in sorted(local_shards):
        fp = find_local(args, s_name)
        if fp is None:   # the three shards with the dense weights are needed whole: fetch them into --tmp-dl
            fp = os.path.join(args.tmp_dl, s_name)
            log(f"downloading {s_name}")
            download_file(f"{HF_BASE_URL}/{s_name}", fp, n_slices=8)
        hf_files.append(fp)
    hf_files.append(sparse_path)
    src = HFSourceQ4(hf_files)
    gg = GgufExperts(args.gguf, args.gguf_py)
    q4kq = Q4KQuantizer(args.q4k_so)
    check_order_l0(gg, index_path)
    verify_q4k_quant(gg, q4kq)

    # Check if GGUF blk.40 matches HF MTP (can copy Q4_K bit-exact if so)
    use_gguf_mtp = False
    if "blk.40.ffn_gate_exps.weight" in gg.T and not args.max_layers:
        hf_gu0 = src.get("mtp.layers.0.mlp.experts.gate_up_proj", (0, 1))[0].numpy()
        gg_g0 = gg.dequant(40, "gate", 0)
        cc_mtp = float(np.corrcoef(gg_g0.ravel(), hf_gu0[:I].ravel())[0, 1])
        use_gguf_mtp = cc_mtp > 0.99
        log(f"GGUF blk.40 vs HF MTP layer0 exp0 corr={cc_mtp:.4f} -> use_gguf_mtp={use_gguf_mtp}")

    tj_path, tc_blob, chat, eos = read_chat_meta(args.meta_dir, tc)
    clips = {"n4": tuple(float(x) for x in args.clips_n4.split(","))}
    if args.mtp_fc == "f16":
        BPW.setdefault("f16", 16.0)   # bit-rate accounting (drain_small_and_futs) reads BPW[fmt]

    def f16_job(hf_name, base):
        # MTP fusion projections in f16 instead of n4: these two fc tensors are the only ones
        # with rel_mse ~0.22 under n4 (all other n4 buckets ~0.02) - 4 bits is too coarse for
        # these outlier-heavy weights. f16 costs +2 x 8 MiB and measurably improves draft acceptance.
        W = src.get(hf_name).numpy().astype(np.float16)
        sn = float(np.float64(W.astype(np.float32) ** 2).sum())
        return [(base, W, lbt.F16, W.shape)], ("f16", 0.0, sn)

    per_layer = 64 + E * 3
    max_tensors = 128 + L * per_layer + (E * 3 + 128)
    out_tmp = args.out + ".part"
    w = Stream2(out_tmp, max_tensors)
    pool = cf.ThreadPoolExecutor(args.threads)
    stats, fmt_count, counts, types = {}, {}, {}, {}
    bits = {"bits": 0.0, "w": 0.0}

    def n4_job(hf_name, base):
        return pool.submit(job_linear, src, hf_name, base, "n4", clips)

    def hc_plan(hf_pre, out_pre, has_inj):
        small = [(f"{out_pre}norm", one_plus(src, hf_pre + "hc_norm.weight"), lbt.F32)]
        if has_inj:
            small.append((f"{out_pre}inject", src.get(hf_pre + "block_inject_weight.weight").numpy().astype(np.float16), lbt.F16))
        lin = [("hc", f"{out_pre}down", hf_pre + "input_mix_weight_down.weight"),
               ("hc", f"{out_pre}up", hf_pre + "input_mix_weight_up.weight")]
        return small, [(k, b, n4_job(hf, b)) for k, b, hf in lin]

    # Top-level embeddings, untied head, global hc_mixer
    def add_rows(name, hf_name, i8=True):
        vocab, dim = src.shape(hf_name)
        step = max(1, (2 << 20) // dim)
        spans = [(r, min(vocab, r + step)) for r in range(0, vocab, step)]
        scales, futs = [], {}
        win = args.threads + 2
        for k in range(min(win, len(spans))):
            a, b = spans[k]
            futs[k] = pool.submit(job_rows_i8, src, hf_name, name, a, b)

        def gen():
            for k in range(len(spans)):
                res = futs.pop(k).result()
                if k + win < len(spans):
                    a, b = spans[k + win]
                    futs[k + win] = pool.submit(job_rows_i8, src, hf_name, name, a, b)
                scales.append(res[1])
                yield res[0]
        w.add_chunked(name, lbt.I8, (vocab, dim), gen())
        w.add_tensor(name + ".scale", np.concatenate(scales), lbt.F16, (vocab,))

    add_rows("tok_embeddings", LM + "embed_tokens.weight", True)
    add_rows("output", "lm_head.weight", True)
    sm_hm, futs_hm = hc_plan(LM + "hyper_connection_mixer.", "hc_mixer.", False)
    for name, arr, dt in sm_hm:
        w.add_tensor(name, arr, dt)
    for k_, b_, fut in futs_hm:
        ts, (fmt, se, sn) = fut.result()
        for nm, arr, dt, shp in ts:
            w.add_tensor(nm, arr, dt, shp)
        fmt_count[fmt] = fmt_count.get(fmt, 0) + 1
    log(f"tok_embeddings + output + hc_mixer done (file {w.pos/2**30:.2f} GiB)")

    # Build layer plan (all layers except PLE shard_0..127 which stream right after)
    def layer_plan(hf_pre, out_pre, full):
        small, futs = [], []
        for hc_hf, hc_o in (("attn_hyper_connection.", "attn_hc."), ("mlp_hyper_connection.", "mlp_hc.")):
            s0, f0 = hc_plan(hf_pre + hc_hf, out_pre + hc_o, True)
            small += s0; futs += f0
        if src.has(hf_pre + "ple.key_proj.weight"):
            pe = hf_pre + "ple."
            po = out_pre + "ple."
            small += [
                (po + "multipliers", src.get_i64(pe + "ple_embedding.layer_multipliers").view(np.uint64), lbt.U64),
                (po + "head_offsets", src.get_i64(pe + "ple_embedding.ngram_heads_offsets").view(np.uint64), lbt.U64),
                (po + "head_vocab_sizes", src.get_i64(pe + "ple_embedding.ngram_heads_vocab_sizes").view(np.uint64), lbt.U64),
                (po + "norm_key", one_plus(src, pe + "norm_key.weight"), lbt.F32),
                (po + "norm_query", one_plus(src, pe + "norm_query.weight"), lbt.F32),
                (po + "norm_conv", one_plus(src, pe + "norm_conv.weight"), lbt.F32),
                (po + "conv", src.get(pe + "conv1d.weight").numpy().astype(np.float32).reshape(-1, tc["ple_conv_kernel_size"]), lbt.F32),
            ]
            futs.append(("ple", po + "key_proj", n4_job(pe + "key_proj.weight", po + "key_proj")))
            futs.append(("ple", po + "value_proj", n4_job(pe + "value_proj.weight", po + "value_proj")))
        if full:
            small += [(out_pre + "q_norm", one_plus(src, hf_pre + "self_attn.q_norm.weight"), lbt.F32),
                      (out_pre + "k_norm", one_plus(src, hf_pre + "self_attn.k_norm.weight"), lbt.F32),
                      (out_pre + "idx.q_norm", one_plus(src, hf_pre + "self_attn.indexer.q_layernorm.weight"), lbt.F32),
                      (out_pre + "idx.k_norm", one_plus(src, hf_pre + "self_attn.indexer.k_layernorm.weight"), lbt.F32)]
            for s, h in (("q", "q_proj"), ("k", "k_proj"), ("v", "v_proj"), ("o", "o_proj")):
                futs.append(("attn", out_pre + s, n4_job(hf_pre + f"self_attn.{h}.weight", out_pre + s)))
            futs.append(("idx", out_pre + "idx.qk", n4_job(hf_pre + "self_attn.indexer.index_qk_proj.weight", out_pre + "idx.qk")))
        else:
            la = hf_pre + "linear_attn."
            small += [(out_pre + "dn.a", src.get(la + "in_proj_a.weight").numpy().astype(np.float16), lbt.F16),
                      (out_pre + "dn.b", src.get(la + "in_proj_b.weight").numpy().astype(np.float16), lbt.F16),
                      (out_pre + "dn.conv", src.get(la + "conv1d.weight").numpy().astype(np.float32).reshape(-1, tc["linear_conv_kernel_dim"]), lbt.F32),
                      (out_pre + "dn.A_log", f32(src, la + "A_log"), lbt.F32),
                      (out_pre + "dn.dt_bias", f32(src, la + "dt_bias"), lbt.F32),
                      (out_pre + "dn.norm", f32(src, la + "norm.weight"), lbt.F32)]
            for s, h in (("dn.qkv", "in_proj_qkv"), ("dn.z", "in_proj_z"), ("dn.out", "out_proj")):
                futs.append(("dn", out_pre + s, n4_job(la + f"{h}.weight", out_pre + s)))
        small += [(out_pre + "moe_gate", src.get(hf_pre + "mlp.gate.weight").numpy().astype(np.float16), lbt.F16),
                  (out_pre + "sh_gate", src.get(hf_pre + "mlp.shared_expert_gate.weight").numpy().astype(np.float16).reshape(-1), lbt.F16)]
        for s, h in (("sh.gate", "gate_proj"), ("sh.up", "up_proj"), ("sh.down", "down_proj")):
            futs.append(("shared", out_pre + s, n4_job(hf_pre + f"mlp.shared_expert.{h}.weight", out_pre + s)))
        return small, futs

    def drain_small_and_futs(small, futs):
        for name, arr, dt in small:
            w.add_tensor(name, arr, dt)
        for k_, base, fut in futs:
            ts, (fmt, se, sn) = fut.result()
            for name, arr, dt, shp in ts:
                w.add_tensor(name, arr, dt, shp)
            s = stats.setdefault(f"{fmt}/{k_}", [0.0, 0.0, 0])
            s[0] += se; s[1] += sn; s[2] += 1
            m_, n_ = ts[0][3]
            bits["bits"] += BPW[fmt] * m_ * n_; bits["w"] += m_ * n_
            fmt_count[fmt] = fmt_count.get(fmt, 0) + 1

    # Queue GGUF experts in bounded window across all 40 layers
    exq, ex_pos = collections.deque(), [0, 0]
    def ex_fill():
        while len(exq) < args.expert_window and ex_pos[0] < L:
            exq.append(pool.submit(job_expert_q4, gg, q4kq, ex_pos[0], ex_pos[1]))
            ex_pos[1] += 1
            if ex_pos[1] == E:
                ex_pos[0], ex_pos[1] = ex_pos[0] + 1, 0

    ahead = {0: layer_plan(f"{LM}layers.0.", "blk.0.", lt[0] == "full_attention")}
    if L > 1:
        ahead[1] = layer_plan(f"{LM}layers.1.", "blk.1.", lt[1] == "full_attention")
    ex_fill()
    for i in range(L):
        t0 = time.time()
        small, futs = ahead.pop(i)
        drain_small_and_futs(small, futs)
        if i + 2 < L:
            ahead[i + 2] = layer_plan(f"{LM}layers.{i+2}.", f"blk.{i+2}.", lt[i + 2] == "full_attention")
        for _ in range(E):
            fut = exq.popleft()
            ex_fill()
            for name, arr, dt, shp, qt_used in fut.result():
                w.add_tensor(name, arr, dt, shp)
                sfx = name.rsplit(".", 1)[1]
                counts[sfx] = counts.get(sfx, 0) + 1
                bits["bits"] += shp[0] * shp[1] * 8.0
                bits["w"] += shp[0] * (shp[1] // qk.QK_BYTES[qt_used]) * qk.QK_K
        log(f"layer {i+1}/{L} done ({time.time()-t0:.1f}s, file {w.pos/2**30:.2f} GiB, rss {peak_rss_gib():.2f} GiB)")

    if args.max_layers:
        log(f"--max-layers {L}: debug output, the MTP block and the PLE n-gram table are skipped; the file opens but cannot run")
    else:
        # MTP block
        t0 = time.time()
        w.add_tensor("mtp.pre_fc_norm_embedding", one_plus(src, "mtp.pre_fc_norm_embedding.weight"), lbt.F32)
        w.add_tensor("mtp.pre_fc_norm_hidden", one_plus(src, "mtp.pre_fc_norm_hidden.weight"), lbt.F32)
        if args.mtp_fc == "f16":
            f_emb = pool.submit(f16_job, "mtp.fc_embedding.weight", "mtp.fc_emb")
            f_hid = pool.submit(f16_job, "mtp.fc_hidden.weight", "mtp.fc_hid")
        else:
            f_emb = n4_job("mtp.fc_embedding.weight", "mtp.fc_emb")
            f_hid = n4_job("mtp.fc_hidden.weight", "mtp.fc_hid")
        sm_mhm, futs_mhm = hc_plan("mtp.hyper_connection_mixer.", "mtp.hc_mixer.", False)
        sm_m0, futs_m0 = layer_plan("mtp.layers.0.", "mtp.blk.0.", True)
        drain_small_and_futs(sm_m0 + sm_mhm, futs_m0 + futs_mhm + [("mtp", "mtp.fc_emb", f_emb), ("mtp", "mtp.fc_hid", f_hid)])
        mtp_ex = {}
        win = 2 * args.threads
        def submit_mtp_ex(e):
            if use_gguf_mtp:
                return pool.submit(job_expert_q4, gg, q4kq, 40, e)
            return pool.submit(job_mtp_expert_q4, src, q4kq, "mtp.layers.0.", e, "mtp.blk.0", I)
        for e in range(min(win, E)):
            mtp_ex[e] = submit_mtp_ex(e)
        for e in range(E):
            res = mtp_ex.pop(e).result()
            if e + win < E:
                mtp_ex[e + win] = submit_mtp_ex(e + win)
            for name, arr, dt, shp, qt_used in res:
                if name.startswith("blk.40."):
                    name = "mtp.blk.0." + name[len("blk.40."):]
                w.add_tensor(name, arr, dt, shp)
                sfx = name.rsplit(".", 1)[1]
                counts[sfx] = counts.get(sfx, 0) + 1
        log(f"MTP done ({time.time()-t0:.1f}s, file {w.pos/2**30:.2f} GiB)")

        # Stream PLE 20B N-gram shards 0..127 (quantized BF16 -> INT8 + F16 scale, 1 HF shard on disk at a time!)
        log("Streaming 128 PLE N-gram shards (BF16 -> INT8 mmap)...")
        n_ple_shards = tc["split_ngram_parts"]
        shard_tensors = [f"{LM}layers.1.ple.ple_embedding.ngram_embedding.shard_{k}.weight" for k in range(n_ple_shards)]
        by_hf = collections.defaultdict(list)
        for idx_s, tname in enumerate(shard_tensors):
            by_hf[idx_map[tname]].append((idx_s, tname))

        total_ple_rows = 0
        ple_dim = None
        # Verify contiguous shard order matches HF shards sequentially
        for k in range(n_ple_shards):
            tname = shard_tensors[k]
            # Verify shape on first later; compute exact rows across shards after reading or sequentially
        ple_scales = []

        def ple_quant_worker(fp: str, off: int, nbytes: int, shp: tuple):
            buf = bytearray(nbytes)
            with open(fp, "rb") as f:
                f.seek(off)
                got = 0
                mv = memoryview(buf)
                while got < nbytes:
                    r = f.readinto(mv[got:])
                    assert r
                    got += r
            t = torch.frombuffer(buf, dtype=torch.bfloat16).reshape(shp).float()
            amax = torch.clamp(t.abs().amax(dim=1), min=1e-8)
            sc = (amax / 127.0).half()
            q = torch.clamp(torch.round(t / sc.float()[:, None]), -127, 127).to(torch.int8)
            return q.numpy(), sc.numpy()

        # Check total shape from index/headers while downloading 1 shard at a time in exact shard_0..127 order
        ordered_files = []
        seen_f = set()
        for tname in shard_tensors:
            sf = idx_map[tname]
            if sf not in seen_f:
                seen_f.add(sf)
                ordered_files.append(sf)

        # First read shapes (128 headers from HF shards? All shards 0..127 EXCEPT possibly 127 have same shape; inspect headers via Range!)
        shard_shapes = {}
        for sf in ordered_files:
            url = f"{HF_BASE_URL}/{sf}"
            hl = int.from_bytes(range_get(url, 0, 7), "little")
            hdr = json.loads(range_get(url, 8, 8 + hl - 1))
            for k in range(n_ple_shards):
                tn = shard_tensors[k]
                if tn in hdr:
                    shard_shapes[tn] = tuple(hdr[tn]["shape"])
        total_ple_rows = sum(shard_shapes[tn][0] for tn in shard_tensors)
        ple_dim = shard_shapes[shard_tensors[0]][1]
        log(f"PLE N-gram total shape: ({total_ple_rows}, {ple_dim}) -> {total_ple_rows * ple_dim / 2**30:.2f} GiB INT8")

        # Download each HF shard one by one, quantize its ngram_embedding shards in chunked parallel workers, and immediately delete the HF shard!
        # Download next shard in background while current shard is quantizing!
        dl_pool = cf.ThreadPoolExecutor(max_workers=1)
        mine = set()   # shard files this script downloaded itself: only these are deleted afterwards, never a file the user had

        def dl_hf(sf):
            fp = find_local(args, sf)
            if fp is None:
                fp = os.path.join(args.tmp_dl, sf)
                download_file(f"{HF_BASE_URL}/{sf}", fp, n_slices=8)
                mine.add(fp)
            return fp

        next_dl_fut = dl_pool.submit(dl_hf, ordered_files[0])
        cur_k = 0

        def ple_gen():
            nonlocal cur_k, next_dl_fut
            for fi, sf in enumerate(ordered_files):
                t_s = time.time()
                fp = next_dl_fut.result()
                if fi + 1 < len(ordered_files):
                    next_dl_fut = dl_pool.submit(dl_hf, ordered_files[fi + 1])
                with open(fp, "rb") as f:
                    hl = int.from_bytes(f.read(8), "little")
                    hdr = json.loads(f.read(hl))
                db = 8 + hl
                # Collect all shard_k belonging to this file in exact index order
                local_ks = []
                while cur_k < n_ple_shards and idx_map[shard_tensors[cur_k]] == sf:
                    local_ks.append(cur_k)
                    cur_k += 1
                # Chunk each shard_k into 125K-row slices (~16 MB each) for bounded RAM & high parallelism
                jobs = []
                futs_q = {}
                for k in local_ks:
                    meta = hdr[shard_tensors[k]]
                    o0, o1 = meta["data_offsets"]
                    rows_k, dim_k = meta["shape"]
                    step = 131072
                    for r0 in range(0, rows_k, step):
                        r1 = min(rows_k, r0 + step)
                        off = db + o0 + r0 * dim_k * 2
                        nb = (r1 - r0) * dim_k * 2
                        jobs.append((fp, off, nb, (r1 - r0, dim_k)))
                win = args.threads + 2
                for ji in range(min(win, len(jobs))):
                    futs_q[ji] = pool.submit(ple_quant_worker, *jobs[ji])
                for ji in range(len(jobs)):
                    q_arr, sc_arr = futs_q.pop(ji).result()
                    if ji + win < len(jobs):
                        futs_q[ji + win] = pool.submit(ple_quant_worker, *jobs[ji + win])
                    ple_scales.append(sc_arr)
                    yield q_arr
                if fp in mine:
                    os.remove(fp)
                log(f"PLE shard file {fi+1}/{len(ordered_files)} ({sf}) quantized ({time.time()-t_s:.1f}s, file {w.pos/2**30:.2f} GiB)")

        w.add_chunked("blk.1.ple.ngram_emb", lbt.I8, (total_ple_rows, ple_dim), ple_gen())
        w.add_tensor("blk.1.ple.ngram_emb.scale", np.concatenate(ple_scales), lbt.F16, (total_ple_rows,))
        dl_pool.shutdown()

    # Tokenizer & metadata
    w.add_bytes("tokenizer.json", open(tj_path, "rb").read())
    w.add_bytes("tokenizer_config.json", tc_blob)
    eff = bits["bits"] / max(bits["w"], 1.0)
    rel = {k: round(v[0] / max(v[1], 1e-30), 5) for k, v in stats.items() if v[1] > 0}
    w.set_meta(
        format="lbt", version=1, arch="qwen4", model_name="Qwen/Qwen4-35B-A3B",
        hidden_size=H, num_layers=L, num_heads=heads, num_kv_heads=kvh, head_dim=hd, intermediate_size=0,
        vocab_size=tc["vocab_size"], rope_theta=theta, rms_norm_eps=float(tc["rms_norm_eps"]),
        max_position_embeddings=int(tc["max_position_embeddings"]),
        tie_word_embeddings=bool(tc.get("tie_word_embeddings", False)),
        qk_norm=True, attn_bias=bool(tc.get("attention_bias", False)),
        bos_token_id=int(tc.get("bos_token_id", 248044)), eos_token_ids=eos,
        embed_dtype="i8", chat_template=chat, draft_layer_cos=[], bpw_linear_total=eff,
        num_experts=E, num_experts_per_tok=int(tc["num_experts_per_tok"]),
        moe_intermediate_size=I, norm_topk_prob=bool(tc.get("norm_topk_prob", True)),
        layer_types=lt, rotary_dim=int(round(hd * prf)), partial_rotary_factor=prf,
        attn_output_gate=True,
        mrope_section=rp.get("mrope_section"), mrope_interleaved=bool(rp.get("mrope_interleaved", False)),
        linear_num_key_heads=tc["linear_num_key_heads"], linear_num_value_heads=tc["linear_num_value_heads"],
        linear_key_head_dim=tc["linear_key_head_dim"], linear_value_head_dim=tc["linear_value_head_dim"],
        linear_conv_kernel_dim=tc["linear_conv_kernel_dim"],
        shared_expert_intermediate_size=int(tc.get("shared_expert_intermediate_size", 0)), shared_expert_gate=True,
        norm_one_plus_baked=True,
        hc_count=tc["hc_count"], hc_lowrank=tc["hc_lowrank"],
        dn_gate_sigmoid=(tc.get("output_gate_type") == "sigmoid"),
        ple_layer_ids=list(tc["ple_layer_ids"]), ngram_size=tc["ngram_size"],
        heads_per_ngram=tc["heads_per_ngram"], ple_embed_dim=tc["ple_embed_dim"],
        ple_conv_kernel_size=tc["ple_conv_kernel_size"],
        ple_eos_token_id=int(tc.get("eos_token_id", 248044)),
        indexer_n_heads=tc["indexer_n_heads"], indexer_kv_heads=tc["indexer_kv_heads"],
        indexer_head_dim=tc["indexer_head_dim"],
        indexer_compress_ratio=tc["indexer_compress_ratio"],
        indexer_budget=tc["indexer_budget"],
        thinking={"default": "on", "template_variable": "enable_thinking",
                  "generation_suffix_on": "<think>", "generation_suffix_off": "<think></think>"},
        grid={"version": 1, "group": 128, "mode": "int4", "nibble": True, "formats": fmt_count,
              "bpw_linear_total": eff, "rel_mse": rel},
        qk={"version": 2, "source": os.path.basename(args.gguf), "counts": counts,
            "iq3s_reencoded": "Q4_K via libq4k_quant.so"},
        mtp={"layers": 1, "experts": "Q4_K"},
    )
    w.set_draft_layer_mask([])
    info = w.close()
    pool.shutdown()
    os.replace(out_tmp, args.out)
    dt = time.time() - t_start
    rss = peak_rss_gib()
    log(f"DONE {args.out}: {info['bytes']/2**30:.2f} GiB, {info['tensors']} tensors, {dt/60:.1f} min, peak RSS {rss:.2f} GiB, counts {counts}")


def main():
    p = argparse.ArgumentParser(description="Qwen/Qwen4-35B-A3B (Hugging Face checkpoint + unsloth Qwen4 GGUF) -> Veltra .vlt; see docs/qwen4_35b_contract.md")
    p.add_argument("--meta-dir", required=True, help="folder with config.json, model.safetensors.index.json, tokenizer.json, tokenizer_config.json (and chat_template.jinja); "
                   "shards found here are used instead of being downloaded and are never deleted")
    p.add_argument("--tmp-dl", default="", help="scratch folder for shards the script downloads (default: <out folder>/qwen4_tmp); PLE shards it downloaded are deleted after use")
    p.add_argument("--gguf", required=True, help="first part of an unsloth Qwen4 GGUF (UD-Q2_K_XL or UD-Q4_K_XL; both parts in the same folder); unsupported expert types are requantized to Q4_K")
    p.add_argument("--gguf-py", default="", help="llama.cpp/gguf-py folder if the gguf package is not installed")
    p.add_argument("--q4k-so", default="", help="libq4k_quant.so; default: built from engine/q4k_quant.cpp with $CXX (c++)")
    p.add_argument("--out", required=True, help="output model file (.vlt)")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--max-layers", type=int, default=0, help="debug: convert only the first N layers and skip the MTP block and the PLE table (the output opens but does not run)")
    p.add_argument("--expert-window", type=int, default=32)
    p.add_argument("--clips-n4", default=",".join(str(x) for x in DEFAULT_CLIPS_N4))
    p.add_argument("--mtp-fc", choices=("n4", "f16"), default="n4",
                   help="format of the two MTP fusion projections (mtp.fc_emb/fc_hid): n4 = default (4 bit); "
                        "f16 = 16 bit (+29 MB), fixes their rel_mse ~0.22 and lifts MTP draft acceptance")
    args = p.parse_args()
    if not args.tmp_dl:
        args.tmp_dl = os.path.join(os.path.dirname(os.path.abspath(args.out)), "qwen4_tmp")
    os.makedirs(args.tmp_dl, exist_ok=True)
    if os.path.abspath(args.tmp_dl) == os.path.abspath(args.meta_dir):
        p.error("--tmp-dl must not be the checkpoint folder")
    if not args.q4k_so:
        args.q4k_so = build_q4k_library(os.path.join(os.path.dirname(HERE), "engine"), args.tmp_dl)
    export(args)


if __name__ == "__main__":
    main()
