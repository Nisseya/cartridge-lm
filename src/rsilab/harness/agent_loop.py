"""Closed-loop PyTorch -> Triton kernel generation + RTX 5080 verification/speedup refinement loop."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from rsilab.harness.cartridge_runtime import CartridgeRuntime
from rsilab.harness.tools import bench_triton_gpu


@dataclass
class KernelSpec:
    name: str
    prompt: str
    input_setup: str
    pytorch_ref_expr: str
    launch_code: str
    atol: float = 1e-4


def _extract_body(prompt: str, completion: str) -> str:
    kept: list[str] = []
    for ln in completion.splitlines():
        if ln.strip() == "":
            kept.append(ln)
            continue
        if not ln.startswith((" ", "\t")) and any(k.strip() for k in kept):
            break
        kept.append(ln)
    return prompt + "\n".join(kept) + "\n"


class KernelOptimizationLoop:
    """Iterative closed-loop kernel synthesizer backed by CartridgeRuntime + live GPU verifier."""

    def __init__(self, runtime: CartridgeRuntime) -> None:
        self.runtime = runtime

    def solve(self, spec: KernelSpec, max_attempts: int = 4) -> dict[str, Any]:
        attempts: list[dict[str, Any]] = []
        best_passing: dict[str, Any] | None = None

        for idx in range(max_attempts):
            temp = 0.0 if idx == 0 else min(0.7, 0.25 + 0.15 * idx)
            gen = self.runtime.generate(
                spec.prompt,
                max_new_tokens=200,
                temperature=temp,
                stop_strings=["\ndef ", "\n@triton", "\nclass ", "\nif __name__"],
                seed=42 + idx * 17,
            )
            full_code = _extract_body(spec.prompt, gen["text"])
            bench = bench_triton_gpu(
                triton_code=full_code,
                pytorch_ref_expr=spec.pytorch_ref_expr,
                launch_code=spec.launch_code,
                input_setup=spec.input_setup,
                atol=spec.atol,
            )
            rec = {
                "attempt": idx + 1,
                "temperature": temp,
                "gen_seconds": gen["seconds"],
                "tokens": gen["tokens"],
                "bench": bench,
                "code": full_code,
            }
            attempts.append(rec)
            if bench.get("allclose_ok"):
                if best_passing is None or bench.get("speedup", 0.0) > best_passing["bench"].get("speedup", 0.0):
                    best_passing = rec
                # Early exit if already faster or on greedy pass@1 + 1 extra speedup attempt
                if idx >= 1:
                    break

        return {
            "task": spec.name,
            "solved": best_passing is not None,
            "best": best_passing,
            "attempts": attempts,
        }
