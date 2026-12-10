#!/usr/bin/env python3
"""Synthetic-GGUF coverage for the Qwen4 expert fallback.

The real Qwen4 GGUFs contain expert types that are not directly readable by
Veltra's `.qk` kernels (IQ3_S, Q5_K, Q6_K, BF16, Q8_0).  This test builds a
tiny GGUF with BF16 and Q8_0 expert tensors and checks that

  * GgufExperts.info() accepts block sizes other than 256, and
  * job_expert_q4() turns those experts into `.q4k` tensors via the fallback.

It does not need a model file or the Q4_K shared library; job_expert_q4() is
given a stub encoder because the real encoder is covered by the full
conversion and its verifier.

Run:
    python tests/test_qwen4_converter.py
"""

from __future__ import annotations

import os
import struct
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))

try:
    import gguf  # noqa: E402
    import export_qwen4_stream as q4  # noqa: E402
except ImportError as exc:  # pragma: no cover - dependency gate
    raise unittest.SkipTest(f"Qwen4 converter dependencies missing: {exc}")


class _StubQ4K:
    """Enough of Q4KQuantizer for the fallback path: shape and suffix only."""

    def encode_qk(self, w: np.ndarray) -> np.ndarray:
        rows, cols = w.shape
        assert rows % 4 == 0 and cols % 256 == 0, (rows, cols)
        return np.zeros((rows // 4) * (cols // 256) * 4 * 148, dtype=np.uint8)


def _align(n: int, a: int = 32) -> int:
    return (n + a - 1) // a * a


def _write_synthetic(path: str, raw_type: str) -> None:
    """Write a minimal GGUF v3 with gate/up/down experts of raw_type.

    The gguf-py writer cannot express a 3-D quantized expert tensor directly:
    it assumes the last dimension is the quantized one, while an expert tensor
    is [cols, rows, experts] and is quantized along cols.  Writing the tiny v3
    header/table here exercises the same GGUFReader path the converter uses.
    """
    if raw_type == "BF16":
        type_id, type_size, block = int(gguf.GGMLQuantizationType.BF16), 2, 1
        row_bytes = 256 // block * type_size
    elif raw_type == "Q8_0":
        type_id, type_size, block = int(gguf.GGMLQuantizationType.Q8_0), 34, 32
        row_bytes = 256 // block * type_size
    else:
        raise ValueError(raw_type)

    names = [f"blk.0.ffn_{p}_exps.weight" for p in ("gate", "up", "down")]
    data_len = 4 * row_bytes
    header = b"GGUF" + struct.pack("<IQQ", 3, len(names), 0)

    def tensor_table(offsets: list[int]) -> bytes:
        out = bytearray()
        for name, offset in zip(names, offsets):
            enc = name.encode("utf-8")
            out += struct.pack("<Q", len(enc)) + enc
            out += struct.pack("<I", 3) + struct.pack("<QQQ", 256, 4, 1)
            out += struct.pack("<I", type_id) + struct.pack("<Q", offset)
        return bytes(out)

    # Offsets are relative to the aligned start of the tensor-data section.
    table_len = len(tensor_table([0, 0, 0]))
    data_start = _align(len(header) + table_len)
    offsets = [i * _align(data_len) for i in range(len(names))]
    body = header + tensor_table(offsets)
    body += b"\0" * (data_start - len(body))
    for _ in names:
        body += bytes(data_len)
        body += b"\0" * (_align(data_len) - data_len)
    with open(path, "wb") as f:
        f.write(body)


class Qwen4ExpertFallbackTest(unittest.TestCase):
    def test_non_256_block_sizes_become_q4k(self) -> None:
        for raw_type in ("BF16", "Q8_0"):
            with self.subTest(raw_type=raw_type):
                with tempfile.TemporaryDirectory() as td:
                    path = os.path.join(td, f"synthetic-{raw_type}.gguf")
                    _write_synthetic(path, raw_type)
                    experts = q4.GgufExperts(path)
                    t, qt, rows, cols, bpr, count = experts.info(0, "gate")
                    self.assertEqual(qt, raw_type)
                    self.assertEqual((rows, cols, count), (4, 256, 1))
                    self.assertGreater(bpr, 0)

                    out = q4.job_expert_q4(experts, _StubQ4K(), 0, 0)
                    self.assertEqual(len(out), 3)
                    for name, buf, dtype, shape, fmt in out:
                        self.assertTrue(name.endswith(".q4k"), name)
                        self.assertEqual(dtype, q4.lbt.U8)
                        self.assertEqual(fmt, "Q4_K")
                        self.assertGreater(len(buf), 0)


if __name__ == "__main__":
    unittest.main()
