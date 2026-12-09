#!/usr/bin/env python3
"""run.py --selftest | run.py NAME PORT  (appends results_NAME.jsonl)"""
import json, os, re, resource, subprocess, sys, tempfile, time, urllib.request
from tasks import TASKS, db

HERE = os.path.dirname(os.path.abspath(__file__))

def limits():
    for what, v in ((resource.RLIMIT_CPU, 8), (resource.RLIMIT_AS, 1 << 30), (resource.RLIMIT_FSIZE, 1 << 20), (resource.RLIMIT_NPROC, 64)):
        resource.setrlimit(what, (v, v))

def sandbox(code, tests):
    """Model-written code: no network, user nobody, resource limits, empty cwd."""
    head = ("def __raises(f,*a):\n    try: f(*a)\n    except ValueError: return True\n    return False\n")
    body = head + code + "\n\n" + "".join(f"assert ({t}), {t!r}\n" for t in tests) + "print('__PASS__')\n"
    with tempfile.TemporaryDirectory() as d:
        os.chmod(d, 0o755)
        p = os.path.join(d, "s.py"); open(p, "w").write(body); os.chmod(p, 0o644)
        try:
            r = subprocess.run(["unshare", "-n", "setpriv", "--reuid=65534", "--regid=65534", "--clear-groups",
                                "/usr/bin/python3", "-I", "-S", "-B", p], capture_output=True, text=True, timeout=15,
                               cwd=d, env={}, preexec_fn=limits)
        except subprocess.TimeoutExpired:
            return False, "timeout"
    ok = r.returncode == 0 and "__PASS__" in r.stdout
    return ok, "" if ok else (r.stderr.strip().splitlines() or ["no output"])[-1][:200]

def block(text, lang):
    m = re.findall(r"```(?:%s)?[ \t]*\n(.*?)```" % lang, text, re.S)
    return m[-1] if m else text

def final_answer(text):
    m = re.findall(r"ANSWER\s*:\s*(.+)", text)
    return m[-1].strip().strip("*`$ ").rstrip(".*`$ ") if m else None

def norm(s):
    return re.sub(r"[\s*`'\"$\\{}]", "", s.lower()).rstrip(".")

def rows(sql):
    c = db()
    return [tuple(round(v, 4) if isinstance(v, float) else v for v in r) for r in c.execute(sql).fetchall()]

def check(t, text):
    k = t["kind"]
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    if k == "code":
        return sandbox(block(text, "python"), t["tests"])
    if k == "sql":
        try:
            got = rows(block(text, "sql").strip().rstrip(";"))
        except Exception as e:
            return False, str(e)[:200]
        return got == rows(t["ref"]), f"got {got[:4]}"
    if k == "py":
        ns = {"t": text, "json": json, "re": re}
        try:
            exec(t["check"], ns)
        except Exception as e:
            return False, str(e)[:100]
        return bool(ns["ok"]), text[:150]
    a = final_answer(text)
    if a is None:
        return False, "no ANSWER line"
    if k == "num":
        m = re.findall(r"-?\d[\d,]*(?:\.\d+)?", a.replace(" ", ""))
        if not m:
            return False, a[:80]
        return abs(float(m[0].replace(",", "")) - float(t["ans"])) < 0.011, a[:80]
    g = norm(a)
    for want in t["ans"]:
        w = norm(want)
        # short answers must match exactly; longer ones may be embedded in a phrase
        if g == w or (len(w) >= 4 and w in g) or (w.isdigit() and re.search(r"(?<![\d.,])%s(?![\d.,])" % w, g)):
            return True, a[:80]
    return False, a[:80]

def selftest():
    bad = 0
    for t in TASKS:
        if t["kind"] == "code":
            ok, why = sandbox(t["ref"], t["tests"])
            if not ok:
                bad += 1; print("BAD", t["id"], why)
        if t["kind"] == "sql" and not rows(t["ref"]):
            bad += 1; print("EMPTY", t["id"])
        if t["kind"] == "num" and not check(t, f"ANSWER: {t['ans']}")[0]:
            bad += 1; print("BAD", t["id"])
    ok, _ = sandbox("def f(): return 2", ["f()==1"])
    assert not ok, "sandbox accepts failing test"
    from collections import Counter
    print(len(TASKS), dict(Counter(t["cat"] for t in TASKS)), "bad:", bad)
    return bad

def ask(port, t):
    body = {"messages": [{"role": "user", "content": t["prompt"]}], "temperature": 0, "max_tokens": t["max_tokens"],
            "stream": False, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        d = json.loads(r.read())
    return d, time.time() - t0

def main(name, port):
    out = os.path.join(HERE, f"results_{name}.jsonl")
    done = set()
    if os.path.exists(out):
        done = {json.loads(l)["id"] for l in open(out)}
    with open(out, "a") as f:
        for t in TASKS:
            if t["id"] in done:
                continue
            try:
                d, wall = ask(port, t)
                ch = d["choices"][0]
                text = ch["message"].get("content") or ""
                ok, why = check(t, text)
                u = d.get("usage", {})
                rec = dict(id=t["id"], cat=t["cat"], ok=ok, why=why, wall=round(wall, 3), pt=u.get("prompt_tokens"),
                           ct=u.get("completion_tokens"), finish=ch.get("finish_reason"), timings=d.get("timings"), text=text)
            except Exception as e:
                rec = dict(id=t["id"], cat=t["cat"], ok=False, why="ERR " + str(e)[:200], error=True)
            f.write(json.dumps(rec) + "\n"); f.flush()
            print(name, rec["id"], "PASS" if rec["ok"] else "fail", rec.get("ct"), rec.get("wall"), flush=True)

if __name__ == "__main__":
    if sys.argv[1] == "--selftest":
        sys.exit(1 if selftest() else 0)
    main(sys.argv[1], int(sys.argv[2]))
