"""5 Minimal Universal Agent Tools + Live RTX 5080 Triton Kernel Verifier/Benchmarker."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any


def read_file(path: str | Path, start_line: int = 1, end_line: int = 200) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {"ok": False, "error": f"File not found: {p}"}
    lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
    s = max(1, start_line) - 1
    e = min(len(lines), end_line)
    return {
        "ok": True,
        "path": str(p),
        "total_lines": len(lines),
        "content": "\n".join(f"{i + 1}: {lines[i]}" for i in range(s, e)),
    }


def edit_patch(path: str | Path, target: str, replacement: str) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {"ok": False, "error": f"File not found: {p}"}
    txt = p.read_text(encoding="utf-8")
    cnt = txt.count(target)
    if cnt == 0:
        return {"ok": False, "error": "Target text not found"}
    if cnt > 1:
        return {"ok": False, "error": f"Target matched {cnt} times; provide more context"}
    p.write_text(txt.replace(target, replacement, 1), encoding="utf-8")
    return {"ok": True, "path": str(p)}


def search_files(query: str, root: str | Path = ".", max_hits: int = 30) -> dict[str, Any]:
    base = Path(root)
    hits: list[str] = []
    pat = re.compile(query, re.IGNORECASE)
    for fp in sorted(base.rglob("*.py")):
        if ".git" in fp.parts or ".venv" in fp.parts or "__pycache__" in fp.parts:
            continue
        try:
            for idx, ln in enumerate(fp.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                if pat.search(ln):
                    hits.append(f"{fp}:{idx}: {ln.strip()[:140]}")
                    if len(hits) >= max_hits:
                        return {"ok": True, "hits": hits, "truncated": True}
        except Exception:
            continue
    return {"ok": True, "hits": hits, "truncated": False}


def run_python(code: str, timeout: float = 8.0) -> dict[str, Any]:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(code)
        tmp = Path(tf.name)
    t0 = time.perf_counter()
    try:
        res = subprocess.run(
            [sys.executable, str(tmp)],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return {
            "ok": res.returncode == 0,
            "returncode": res.returncode,
            "stdout": res.stdout[-2000:],
            "stderr": res.stderr[-2000:],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
    except subprocess.TimeoutExpired:
        return {"ok": False, "returncode": -1, "stdout": "", "stderr": "TimeoutExpired", "elapsed_ms": timeout * 1000.0}
    finally:
        tmp.unlink(missing_ok=True)


def bench_triton_gpu(
    triton_code: str,
    pytorch_ref_expr: str,
    launch_code: str,
    input_setup: str,
    atol: float = 1e-4,
    warmup: int = 8,
    iters: int = 40,
    timeout: float = 25.0,
) -> dict[str, Any]:
    """Compile & run a Triton kernel in an isolated GPU subprocess, checking allclose + real speedup vs PyTorch."""
    harness_script = f"""
import json, time, traceback, torch, triton
import triton.language as tl

{triton_code}

def _run():
    {input_setup}
    ref = {pytorch_ref_expr}
    out = torch.empty_like(ref)
    # Compile + correctness run
    {launch_code}
    torch.cuda.synchronize()
    max_err = float((out - ref).abs().max().item())
    allclose_ok = bool(torch.allclose(out, ref, atol={atol}, rtol=1e-3))

    # Benchmark PyTorch vs Triton using CUDA events
    for _ in range({warmup}):
        _ = {pytorch_ref_expr}
        {launch_code}
    torch.cuda.synchronize()

    ev_s, ev_e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    pt_times = []
    for _ in range({iters}):
        ev_s.record()
        _ = {pytorch_ref_expr}
        ev_e.record()
        torch.cuda.synchronize()
        pt_times.append(ev_s.elapsed_time(ev_e))

    tri_times = []
    for _ in range({iters}):
        ev_s.record()
        {launch_code}
        ev_e.record()
        torch.cuda.synchronize()
        tri_times.append(ev_s.elapsed_time(ev_e))

    pt_ms = sorted(pt_times)[len(pt_times) // 2]
    tri_ms = sorted(tri_times)[len(tri_times) // 2]
    print("__BENCH_JSON__" + json.dumps({{
        "compile_ok": True,
        "allclose_ok": allclose_ok,
        "max_err": round(max_err, 6),
        "pytorch_ms": round(pt_ms, 5),
        "triton_ms": round(tri_ms, 5),
        "speedup": round(pt_ms / max(tri_ms, 1e-9), 3),
    }}))

try:
    _run()
except Exception as e:
    print("__BENCH_JSON__" + json.dumps({{
        "compile_ok": False,
        "allclose_ok": False,
        "error": f"{{type(e).__name__}}: {{e}}",
    }}))
"""
    res = run_python(harness_script, timeout=timeout)
    marker = "__BENCH_JSON__"
    for line in res["stdout"].splitlines():
        if line.startswith(marker):
            return json.loads(line[len(marker) :])
    err_lines = (res["stderr"] or res["stdout"]).strip().splitlines()
    return {
        "compile_ok": False,
        "allclose_ok": False,
        "error": err_lines[-1][:220] if err_lines else "Unknown execution failure",
    }
