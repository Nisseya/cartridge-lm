#!/usr/bin/env python3
"""Isolated hardware verification & benchmarking sandbox for GPU (Triton/PyTorch) and Data Science code.

Executes candidate code in a fresh subprocess with a hard timeout so that CUDA illegal memory accesses,
Triton compilation errors, or infinite loops can NEVER crash the parent dataset pipeline.

Measures:
  1. Compilation / execution success
  2. Strict numerical equivalence (`allclose` across multiple shapes + NaN/Inf check)
  3. Real runtime & speedup (`triton.testing.do_bench` / CUDA events on RTX 5080, or perf_counter on CPU)
  4. Effective memory bandwidth (GB/s) when `bytes_transferred` is provided.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import textwrap
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class VerifyResult:
    ok: bool
    compile_ok: bool
    allclose_ok: bool
    baseline_ms: float = 0.0
    opt_ms: float = 0.0
    speedup: float = 0.0
    max_abs_err: float = 0.0
    bw_gb_s: float = 0.0
    gpu_name: str = ""
    error: str = ""

    def to_verify_line(self) -> str:
        if not self.ok:
            return f"compile={'ok' if self.compile_ok else 'fail'} | allclose={'pass' if self.allclose_ok else 'fail'} | error={self.error[:160]}"
        parts = [
            "compile=ok",
            f"allclose=pass (max_err={self.max_abs_err:.2e})",
            f"baseline_ms={self.baseline_ms:.4f}",
            f"opt_ms={self.opt_ms:.4f}",
            f"speedup={self.speedup:.2f}x",
        ]
        if self.bw_gb_s > 0:
            parts.append(f"bw_gb_s={self.bw_gb_s:.1f}")
        if self.gpu_name:
            parts.append(f"hw={self.gpu_name}")
        return " | ".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_GPU_HARNESS = textwrap.dedent(
    """
    import importlib.util, json, math, sys, traceback
    from pathlib import Path
    import torch
    import triton
    import triton.testing

    def _load_mod(name: str, path: str):
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    result = {
        "ok": False, "compile_ok": False, "allclose_ok": False,
        "baseline_ms": 0.0, "opt_ms": 0.0, "speedup": 0.0,
        "max_abs_err": 0.0, "bw_gb_s": 0.0,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "error": "",
    }
    try:
        with open(sys.argv[1], "r", encoding="utf-8") as f:
            payload = json.load(f)
        work_dir = Path(sys.argv[1]).parent
        ref_mod = _load_mod("rsi_ref_mod", str(work_dir / "ref_mod.py"))
        opt_mod = _load_mod("rsi_opt_mod", str(work_dir / "opt_mod.py"))
        ref_fn = ref_mod.reference_fn
        opt_fn = opt_mod.optimized_fn
        make_inputs = ref_mod.make_inputs
        result["compile_ok"] = True

        atol = float(payload.get("atol", 1e-2))
        rtol = float(payload.get("rtol", 1e-2))
        max_err_all = 0.0
        for cfg in payload["test_configs"]:
            args = make_inputs(**cfg)
            if not isinstance(args, tuple):
                args = (args,)
            ref_out = ref_fn(*args)
            opt_out = opt_fn(*args)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            if not isinstance(ref_out, tuple):
                ref_out = (ref_out,)
                opt_out = (opt_out,)
            for r_t, o_t in zip(ref_out, opt_out):
                if r_t.shape != o_t.shape:
                    raise AssertionError(f"Shape mismatch: ref={tuple(r_t.shape)} vs opt={tuple(o_t.shape)}")
                if torch.isnan(o_t).any() or torch.isinf(o_t).any():
                    raise AssertionError("NaN or Inf detected in optimized output")
                diff = (r_t.float() - o_t.float()).abs().max().item()
                max_err_all = max(max_err_all, diff)
                if not torch.allclose(r_t.float(), o_t.float(), atol=atol, rtol=rtol):
                    raise AssertionError(f"allclose failed: max_abs_err={diff:.4e} (atol={atol}, rtol={rtol})")
        result["allclose_ok"] = True
        result["max_abs_err"] = max_err_all

        bench_args = make_inputs(**payload["bench_config"])
        if not isinstance(bench_args, tuple):
            bench_args = (bench_args,)
        # Warmup
        for _ in range(3):
            ref_fn(*bench_args)
            opt_fn(*bench_args)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            base_ms = float(triton.testing.do_bench(lambda: ref_fn(*bench_args), warmup=15, rep=60))
            opt_ms = float(triton.testing.do_bench(lambda: opt_fn(*bench_args), warmup=15, rep=60))
        else:
            import time
            t0 = time.perf_counter()
            for _ in range(20):
                ref_fn(*bench_args)
            base_ms = (time.perf_counter() - t0) * 1000.0 / 20.0
            t0 = time.perf_counter()
            for _ in range(20):
                opt_fn(*bench_args)
            opt_ms = (time.perf_counter() - t0) * 1000.0 / 20.0

        result["baseline_ms"] = base_ms
        result["opt_ms"] = opt_ms
        result["speedup"] = base_ms / max(opt_ms, 1e-9)
        nbytes = float(payload.get("bench_bytes", 0))
        if nbytes > 0 and opt_ms > 0:
            result["bw_gb_s"] = (nbytes / 1e9) / (opt_ms / 1e3)
        result["ok"] = True
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"
    print("__VERIFY_JSON__" + json.dumps(result))
    """
)

_CPU_DS_HARNESS = textwrap.dedent(
    """
    import json, sys, time
    import numpy as np

    result = {
        "ok": False, "compile_ok": False, "allclose_ok": False,
        "baseline_ms": 0.0, "opt_ms": 0.0, "speedup": 0.0,
        "max_abs_err": 0.0, "bw_gb_s": 0.0, "gpu_name": "cpu_numpy_scipy", "error": "",
    }
    try:
        with open(sys.argv[1], "r", encoding="utf-8") as f:
            payload = json.load(f)
        ns_ref = {}
        ns_opt = {}
        exec(payload["ref_code"], ns_ref)
        exec(payload["opt_code"], ns_opt)
        ref_fn = ns_ref["reference_fn"]
        opt_fn = ns_opt["optimized_fn"]
        make_inputs = ns_ref["make_inputs"]
        result["compile_ok"] = True

        atol = float(payload.get("atol", 1e-5))
        rtol = float(payload.get("rtol", 1e-5))
        max_err_all = 0.0
        for cfg in payload["test_configs"]:
            args = make_inputs(**cfg)
            if not isinstance(args, tuple):
                args = (args,)
            ref_out = np.asarray(ref_fn(*args), dtype=np.float64)
            opt_out = np.asarray(opt_fn(*args), dtype=np.float64)
            if ref_out.shape != opt_out.shape:
                raise AssertionError(f"Shape mismatch: {ref_out.shape} vs {opt_out.shape}")
            if np.isnan(opt_out).any() or np.isinf(opt_out).any():
                raise AssertionError("NaN/Inf in optimized output")
            diff = float(np.max(np.abs(ref_out - opt_out))) if ref_out.size else 0.0
            max_err_all = max(max_err_all, diff)
            if not np.allclose(ref_out, opt_out, atol=atol, rtol=rtol):
                raise AssertionError(f"allclose failed: max_abs_err={diff:.4e}")
        result["allclose_ok"] = True
        result["max_abs_err"] = max_err_all

        bench_args = make_inputs(**payload["bench_config"])
        if not isinstance(bench_args, tuple):
            bench_args = (bench_args,)
        ref_fn(*bench_args)
        opt_fn(*bench_args)
        reps = int(payload.get("reps", 15))
        ref_times = []
        opt_times = []
        for _ in range(reps):
            t0 = time.perf_counter()
            ref_fn(*bench_args)
            ref_times.append((time.perf_counter() - t0) * 1000.0)
            t0 = time.perf_counter()
            opt_fn(*bench_args)
            opt_times.append((time.perf_counter() - t0) * 1000.0)
        base_ms = float(np.median(ref_times))
        opt_ms = float(np.median(opt_times))
        result["baseline_ms"] = base_ms
        result["opt_ms"] = opt_ms
        result["speedup"] = base_ms / max(opt_ms, 1e-9)
        result["ok"] = True
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"
    print("__VERIFY_JSON__" + json.dumps(result))
    """
)


def verify_pair(
    *,
    ref_code: str,
    opt_code: str,
    test_configs: list[dict[str, Any]],
    bench_config: dict[str, Any],
    mode: str = "gpu",  # "gpu" | "cpu_ds"
    bench_bytes: int = 0,
    atol: float = 1e-2,
    rtol: float = 1e-2,
    timeout_s: int = 45,
    python_exe: str | None = None,
) -> VerifyResult:
    """Run isolated verification + benchmarking in a subprocess."""
    exe = python_exe or sys.executable
    harness = _GPU_HARNESS if mode == "gpu" else _CPU_DS_HARNESS

    with tempfile.TemporaryDirectory(prefix="rsi_verify_") as tmp:
        tmp_p = Path(tmp)
        harness_py = tmp_p / "harness.py"
        payload_json = tmp_p / "payload.json"
        (tmp_p / "ref_mod.py").write_text(ref_code, encoding="utf-8")
        (tmp_p / "opt_mod.py").write_text(opt_code, encoding="utf-8")
        harness_py.write_text(harness, encoding="utf-8")
        payload_json.write_text(
            json.dumps(
                {
                    "ref_code": ref_code,
                    "opt_code": opt_code,
                    "test_configs": test_configs,
                    "bench_config": bench_config,
                    "bench_bytes": bench_bytes,
                    "atol": atol,
                    "rtol": rtol,
                }
            ),
            encoding="utf-8",
        )
        import os
        sub_env = os.environ.copy()
        sub_env.setdefault("TRITON_CACHE_DIR", "/tmp/rsi_triton_cache")
        sub_env.setdefault("TORCHINDUCTOR_CACHE_DIR", "/tmp/rsi_inductor_cache")
        zig_cc = Path(__file__).resolve().parents[1] / "zig_cc.sh"
        if zig_cc.exists():
            sub_env.setdefault("CC", str(zig_cc))
        try:
            proc = subprocess.run(
                [exe, str(harness_py), str(payload_json)],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                env=sub_env,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return VerifyResult(ok=False, compile_ok=False, allclose_ok=False, error=f"Timeout after {timeout_s}s")

    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("__VERIFY_JSON__"):
            data = json.loads(line[len("__VERIFY_JSON__") :])
            return VerifyResult(**data)

    err = (proc.stderr or proc.stdout or f"exit_code={proc.returncode}").strip()
    return VerifyResult(ok=False, compile_ok=False, allclose_ok=False, error=err[-300:])


if __name__ == "__main__":
    # Quick self-test on CPU NumPy vectorization
    ref = """
import numpy as np
def make_inputs(n):
    rng = np.random.default_rng(0)
    return (rng.standard_normal(n), rng.standard_normal(n))
def reference_fn(a, b):
    out = np.empty_like(a)
    for i in range(len(a)):
        out[i] = a[i] * a[i] + b[i]
    return out
"""
    opt = """
import numpy as np
def optimized_fn(a, b):
    return a * a + b
"""
    res = verify_pair(
        ref_code=ref,
        opt_code=opt,
        test_configs=[{"n": 100}, {"n": 1000}],
        bench_config={"n": 50_000},
        mode="cpu_ds",
    )
    print(res.to_verify_line())
