#!/usr/bin/env python3
"""Interactive Playground & Chatbot Server for rsilab (Python Code Executor + Palier S Text Chat).

Serves `web/artifacts/playground.html` (plus `shared.css`) on http://localhost:8767/ with:
  - Tab 1 (Python Code Executor): Safe Mini-Python parser & ground-truth evaluator (mod 16)
    comparing Baseline 8L vs Qwen4 Hybrid 8L vs RAM-CPU Cross-MoD live on user-editable code
    (6L / 24L / 48L / 96L OOD!) + live Cross-MoD per-token thinking depth heatmap!
  - Tab 2 (Text Completion / Mini-Chatbot): Side-by-side live generation across all 4 trained
    Palier S FineWeb-Edu checkpoints (700M tokens) + live MoD depth annotation on prompt tokens!
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import re
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
import tiktoken
import torch

from explore_ram_cpu import MiniPythonV2Dataset
from rsilab.config import ExperimentConfig
from rsilab.models import build_model
from rsilab.utils import configure_torch_backends, console, resolve_device
from train_playground_models import PlaygroundPythonModel

PY_CKPT_DIR = Path("runs/playground_py")
LADDER_DIR = Path("runs/scaling_ladder")
WEB_DIR = Path("web/artifacts")
VARS = MiniPythonV2Dataset.VARS
TOK2ID = MiniPythonV2Dataset.TOK2ID
ID2TOK = MiniPythonV2Dataset.ID2TOK


# ---------------------------------------------------------------------------
# Safe Mini-Python v2 Parser & Ground-Truth Evaluator (NO arbitrary exec!)
# ---------------------------------------------------------------------------
_RE_INIT = re.compile(r"^([a-f])\s*=\s*(\d+)$")
_RE_BIN_CONST = re.compile(r"^([a-f])\s*=\s*([a-f])\s*([+\-*])\s*(\d+)$")
_RE_BIN_VAR = re.compile(r"^([a-f])\s*=\s*([a-f])\s*([+\-])\s*([a-f])$")
_RE_IF = re.compile(
    r"^if\s+([a-f])\s*([><])\s*([a-f])\s*:\s*([a-f])\s*=\s*\4\s*\+\s*(\d+)\s+else\s*:\s*\4\s*=\s*\4\s*\+\s*(\d+)$"
)
_RE_SWAP = re.compile(r"^([a-f])\s*,\s*([a-f])\s*=\s*\2\s*,\s*\1$")
_RE_FOR = re.compile(r"^for\s+_\s+in\s+range\s*\(\s*(\d+)\s*\)\s*:\s*([a-f])\s*=\s*\2\s*\+\s*([a-f])$")
_RE_PRINT = re.compile(r"^print\s*\(\s*([a-f])\s*\)$")


def generate_readable_python(n_lines: int = 12, seed: int | None = None) -> str:
    """Generate a clean, human-editable Mini-Python v2 program."""
    rng = np.random.default_rng(seed if seed is not None else int(time.time() * 1000) % (2**31))
    env = {v: int(rng.integers(0, 16)) for v in VARS}
    lines = [f"{v} = {env[v]}" for v in VARS]

    for _ in range(n_lines):
        kind = int(rng.integers(0, 5))
        dst = VARS[int(rng.integers(0, 6))]
        if kind == 0:
            src = VARS[int(rng.integers(0, 6))]
            op = ["+", "-", "*"][int(rng.integers(0, 3))]
            c = int(rng.integers(1, 8))
            lines.append(f"{dst} = {src} {op} {c}")
        elif kind == 1:
            s1 = VARS[int(rng.integers(0, 6))]
            s2 = VARS[int(rng.integers(0, 6))]
            op = ["+", "-"][int(rng.integers(0, 2))]
            lines.append(f"{dst} = {s1} {op} {s2}")
        elif kind == 2:
            u = VARS[int(rng.integers(0, 6))]
            v = VARS[int(rng.integers(0, 6))]
            cmp_op = ">" if int(rng.integers(0, 2)) == 0 else "<"
            c1 = int(rng.integers(1, 8))
            c2 = int(rng.integers(1, 8))
            lines.append(f"if {u} {cmp_op} {v}: {dst} = {dst} + {c1} else: {dst} = {dst} + {c2}")
        elif kind == 3:
            u_i, v_i = rng.choice(6, size=2, replace=False)
            u, v = VARS[int(u_i)], VARS[int(v_i)]
            lines.append(f"{u}, {v} = {v}, {u}")
        else:
            src = VARS[int(rng.integers(0, 6))]
            k = int(rng.integers(2, 5))
            lines.append(f"for _ in range({k}): {dst} = {dst} + {src}")

    target_var = VARS[int(rng.integers(0, 6))]
    lines.append(f"print({target_var})")
    return "\n".join(lines)


def parse_and_execute_python(code: str) -> dict[str, Any]:
    """Parse user Mini-Python code, compute exact mod-16 trace, and build exact token sequence."""
    raw_lines = [ln.strip() for ln in code.strip().splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if not raw_lines:
        raise ValueError("Programme vide.")

    env: dict[str, int] = {v: 0 for v in VARS}
    toks: list[str] = []
    # Each entry describes one line's prediction position(s) in `toks`
    line_records: list[dict[str, Any]] = []
    initialized = set()

    # Check if user omitted initializations for some vars -> auto-init missing vars to 0 at start
    init_lines: list[tuple[str, int]] = []
    body_start = 0
    for idx, ln in enumerate(raw_lines):
        m = _RE_INIT.match(ln)
        if m and m.group(1) not in initialized and idx < 6:
            v, val = m.group(1), int(m.group(2)) % 16
            env[v] = val
            initialized.add(v)
            init_lines.append((v, val))
            body_start = idx + 1
        else:
            break

    for v in VARS:
        if v not in initialized:
            env[v] = 0
            init_lines.append((v, 0))

    # Emit standard 6-variable initialization block matching training format
    ordered_inits = {v: val for v, val in init_lines}
    for v in VARS:
        toks.extend([v, "=", str(ordered_inits[v]), ";"])

    final_print_idx: int | None = None
    for ln_no, ln in enumerate(raw_lines[body_start:], start=body_start + 1):
        # Strip inline `# ...` comments if user pasted them
        ln_clean = ln.split("#", 1)[0].strip().rstrip(";").strip()
        if not ln_clean:
            continue

        if m := _RE_BIN_CONST.match(ln_clean):
            dst, src, op, c_s = m.group(1), m.group(2), m.group(3), m.group(4)
            c = int(c_s) % 16
            if c > 15:
                raise ValueError(f"Ligne {ln_no}: constante {c_s} hors plage 0..15.")
            toks.extend([dst, "=", src, op, str(c), "#"])
            pred_pos = len(toks) - 1
            if op == "+":
                env[dst] = (env[src] + c) % 16
            elif op == "-":
                env[dst] = (env[src] - c) % 16
            else:
                env[dst] = (env[src] * c) % 16
            toks.extend([str(env[dst]), ";"])
            line_records.append({
                "line": ln_clean, "kind": "arith", "var": dst,
                "pred_positions": [pred_pos], "gt": [env[dst]], "is_final": False,
            })
        elif m := _RE_BIN_VAR.match(ln_clean):
            dst, s1, op, s2 = m.group(1), m.group(2), m.group(3), m.group(4)
            toks.extend([dst, "=", s1, op, s2, "#"])
            pred_pos = len(toks) - 1
            env[dst] = ((env[s1] + env[s2]) if op == "+" else (env[s1] - env[s2])) % 16
            toks.extend([str(env[dst]), ";"])
            line_records.append({
                "line": ln_clean, "kind": "arith", "var": dst,
                "pred_positions": [pred_pos], "gt": [env[dst]], "is_final": False,
            })
        elif m := _RE_IF.match(ln_clean):
            u, cmp_op, v, dst, c1_s, c2_s = m.group(1), m.group(2), m.group(3), m.group(4), m.group(5), m.group(6)
            c1, c2 = int(c1_s) % 16, int(c2_s) % 16
            toks.extend([
                "if", u, cmp_op, v, ":", dst, "=", dst, "+", str(c1),
                "else", ":", dst, "=", dst, "+", str(c2), "#",
            ])
            pred_pos = len(toks) - 1
            cond = (env[u] > env[v]) if cmp_op == ">" else (env[u] < env[v])
            env[dst] = (env[dst] + (c1 if cond else c2)) % 16
            toks.extend([str(env[dst]), ";"])
            line_records.append({
                "line": ln_clean, "kind": "branch", "var": dst,
                "pred_positions": [pred_pos], "gt": [env[dst]], "is_final": False,
            })
        elif m := _RE_SWAP.match(ln_clean):
            u, v = m.group(1), m.group(2)
            toks.extend([u, ",", v, "=", v, ",", u, "#"])
            p1 = len(toks) - 1
            env[u], env[v] = env[v], env[u]
            toks.append(str(env[u]))
            p2 = len(toks) - 1
            toks.extend([str(env[v]), ";"])
            line_records.append({
                "line": ln_clean, "kind": "swap", "var": f"{u},{v}",
                "pred_positions": [p1, p2], "gt": [env[u], env[v]], "is_final": False,
            })
        elif m := _RE_FOR.match(ln_clean):
            k, dst, src = int(m.group(1)), m.group(2), m.group(3)
            if not (1 <= k <= 15):
                raise ValueError(f"Ligne {ln_no}: range({k}) doit être entre 1 et 15 (entraîné sur 2..4).")
            toks.extend(["for", "_", "in", "range", "(", str(k), ")", ":", dst, "=", dst, "+", src, "#"])
            pred_pos = len(toks) - 1
            for _ in range(k):
                env[dst] = (env[dst] + env[src]) % 16
            toks.extend([str(env[dst]), ";"])
            line_records.append({
                "line": ln_clean, "kind": "loop", "var": dst,
                "pred_positions": [pred_pos], "gt": [env[dst]], "is_final": False,
            })
        elif m := _RE_PRINT.match(ln_clean):
            tvar = m.group(1)
            toks.extend(["print", "(", tvar, ")", "->"])
            pred_pos = len(toks) - 1
            toks.append(str(env[tvar]))
            final_print_idx = len(line_records)
            line_records.append({
                "line": ln_clean, "kind": "print", "var": tvar,
                "pred_positions": [pred_pos], "gt": [env[tvar]], "is_final": True,
            })
        elif m := _RE_INIT.match(ln_clean):
            # Constant assignment inside body: encode as `v = v - v`? Better: report clear grammar hint
            raise ValueError(
                f"Ligne {ln_no} (`{ln_clean}`): les initialisations constantes `a = 5` doivent être en haut du programme. "
                "Dans le corps, utilise `a = b + 3`, `a = b * 2`, `if a > b: c = c + 4 else: c = c + 1`, `a, b = b, a` ou `for _ in range(3): a = a + b`."
            )
        else:
            raise ValueError(
                f"Ligne {ln_no} non reconnue : `{ln_clean}`. "
                "Syntaxe supportée (variables a..f, entiers 0..15) : "
                "`a = 5` (en haut), `a = b + 3`, `a = b - c`, `a = b * 2`, "
                "`if a > b: c = c + 4 else: c = c + 1`, `a, b = b, a`, "
                "`for _ in range(3): a = a + b`, `print(a)`."
            )

    if final_print_idx is None:
        # Auto-append print(a) so there's always a final target
        toks.extend(["print", "(", "a", ")", "->"])
        pred_pos = len(toks) - 1
        toks.append(str(env["a"]))
        line_records.append({
            "line": "print(a)", "kind": "print", "var": "a",
            "pred_positions": [pred_pos], "gt": [env["a"]], "is_final": True,
        })

    if len(toks) > 2048:
        raise ValueError(f"Programme trop long ({len(toks)} tokens > max 2048).")

    return {
        "tokens": toks,
        "token_ids": [TOK2ID[t] for t in toks],
        "inits": ordered_inits,
        "final_env": env,
        "lines": line_records,
    }


# ---------------------------------------------------------------------------
# Model Manager (Thread-safe GPU inference for Python + Palier S models)
# ---------------------------------------------------------------------------
class PlaygroundEngine:
    def __init__(self) -> None:
        configure_torch_backends(True)
        self.device = resolve_device("auto").device
        self.lock = threading.Lock()
        self.py_models: dict[str, PlaygroundPythonModel] = {}
        self.py_meta: dict[str, Any] = {}
        self.text_models: dict[str, tuple[torch.nn.Module, ExperimentConfig]] = {}
        self.enc = tiktoken.get_encoding("gpt2")
        self._load_python_models()

    def _load_python_models(self) -> None:
        if not PY_CKPT_DIR.exists():
            return
        for name in ["baseline_8L", "qwen4_hybrid_8L", "ram_cpu_cross_mod"]:
            p = PY_CKPT_DIR / f"{name}.pt"
            if not p.exists():
                continue
            ckpt = torch.load(p, map_location="cpu", weights_only=False)
            m = PlaygroundPythonModel(
                arch=ckpt["arch"],
                vocab_size=len(ckpt["vocab"]),
                d_model=ckpt["d_model"],
                n_head=ckpt["n_head"],
                d_ff=ckpt["d_ff"],
            )
            m.load_state_dict(ckpt["state_dict"])
            m.to(self.device).eval()
            self.py_models[name] = m
            self.py_meta[name] = {"params": ckpt["params"], "scores": ckpt["scores"]}
        console.print(f"[green]Loaded {len(self.py_models)} Python Playground models on {self.device}.[/green]")

    def _ensure_text_models(self) -> None:
        if self.text_models or not LADDER_DIR.exists():
            return
        for d in sorted(LADDER_DIR.iterdir()):
            ckpt_p = d / "best.pt"
            if not d.is_dir() or not ckpt_p.exists():
                continue
            ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            cfg = ExperimentConfig.from_dict(ckpt["config"])
            m = build_model(cfg.model)
            m.load_state_dict(ckpt["model_state_dict"])
            m.to(self.device).eval()
            self.text_models[cfg.train.run_name] = (m, cfg)
        console.print(f"[green]Loaded {len(self.text_models)} Palier S text models on {self.device}.[/green]")

    @torch.no_grad()
    def run_python(self, code: str) -> dict[str, Any]:
        parsed = parse_and_execute_python(code)
        toks = parsed["tokens"]
        ids = parsed["token_ids"]
        x = torch.tensor([ids], dtype=torch.long, device=self.device)

        model_results: dict[str, Any] = {}
        router_tokens: list[dict[str, Any]] = []

        with self.lock:
            for name, model in self.py_models.items():
                t0 = time.perf_counter()
                with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                    if name == "ram_cpu_cross_mod":
                        logits, routed = model(x, return_routing=True)
                    else:
                        logits = model(x)
                        routed = None
                ms = (time.perf_counter() - t0) * 1000.0
                preds_ids = logits[0].argmax(dim=-1).cpu().tolist()

                if routed is not None:
                    in_l2 = set(routed[0])
                    in_l3 = set(routed[1])
                    for pos, tok in enumerate(toks):
                        depth = 1 + (1 if pos in in_l2 else 0) + (1 if pos in in_l3 else 0)
                        router_tokens.append({"tok": tok, "depth": depth})

                line_preds = []
                trace_ok, trace_tot = 0, 0
                final_ok = False
                for rec in parsed["lines"]:
                    p_vals = []
                    all_match = True
                    for pos, gt_val in zip(rec["pred_positions"], rec["gt"], strict=True):
                        pred_str = ID2TOK[preds_ids[pos]]
                        p_vals.append(pred_str)
                        ok = pred_str == str(gt_val)
                        if rec["is_final"]:
                            final_ok = ok
                        else:
                            trace_tot += 1
                            if ok:
                                trace_ok += 1
                        if not ok:
                            all_match = False
                    line_preds.append({"pred": p_vals, "ok": all_match})

                model_results[name] = {
                    "params": self.py_meta[name]["params"],
                    "ms": round(ms, 1),
                    "trace_acc": round(100.0 * trace_ok / max(1, trace_tot), 1),
                    "trace_ok": trace_ok,
                    "trace_tot": trace_tot,
                    "final_ok": final_ok,
                    "line_preds": line_preds,
                }

        return {
            "num_tokens": len(toks),
            "inits": parsed["inits"],
            "final_env": parsed["final_env"],
            "lines": parsed["lines"],
            "models": model_results,
            "router_tokens": router_tokens,
        }

    @torch.no_grad()
    def run_chat(self, prompt: str, max_new_tokens: int = 60, temperature: float = 0.7, top_k: int = 40) -> dict[str, Any]:
        prompt = prompt.strip()
        if not prompt:
            raise ValueError("Prompt vide.")
        max_new_tokens = max(8, min(140, int(max_new_tokens)))
        temperature = max(0.05, min(1.5, float(temperature)))
        top_k = max(1, min(100, int(top_k)))

        with self.lock:
            self._ensure_text_models()
            prompt_ids = self.enc.encode_ordinary(prompt)[:384]
            x = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
            outputs: list[dict[str, Any]] = []
            prompt_routing: list[dict[str, Any]] = []

            for name, (model, cfg) in self.text_models.items():
                torch.manual_seed(42)
                t0 = time.perf_counter()
                with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                    gen = model.generate(x, max_new_tokens=max_new_tokens, temperature=temperature, top_k=top_k)
                    # Extract live MoD depth on prompt tokens for S4
                    if hasattr(model, "mod_routers") and len(prompt_ids) >= 4:
                        t_p = x.shape[1]
                        x_in = model.tok_emb(x)
                        cos_f, sin_f = model.rope(t_p, x_in.dtype)
                        h = model.prelude(x_in, cos_f, sin_f)
                        for b_i, blk in enumerate(model.core):
                            h = blk(h, cos_f, sin_f, adaln=model.loop_mod[0, b_i].to(h.dtype))
                        mem0, _ = model.pkm(h)
                        h = h + mem0
                        r1 = model.mod_routers[0](h).squeeze(-1)
                        k1 = max(1, t_p // 2)
                        _, idx1 = torch.topk(r1, k=k1, dim=1, sorted=False)
                        idx1, _ = torch.sort(idx1, dim=1)
                        in_l2 = set(idx1[0].cpu().tolist())
                        sel_w1 = torch.sigmoid(torch.gather(r1, 1, idx1)).unsqueeze(-1).to(h.dtype)
                        idx_e1 = idx1.unsqueeze(-1).expand(-1, -1, model.cfg.d_model)
                        h_s1 = torch.gather(h, 1, idx_e1)
                        x_s1 = torch.gather(x_in, 1, idx_e1)
                        cos1 = cos_f[0, 0][idx1].unsqueeze(1)
                        sin1 = sin_f[0, 0][idx1].unsqueeze(1)
                        hw1 = h_s1 + model.input_gates[1].to(h.dtype) * x_s1 + model.step_emb.weight[1].to(h.dtype)
                        for b_i, blk in enumerate(model.core):
                            hw1 = blk(hw1, cos1, sin1, adaln=model.loop_mod[1, b_i].to(h.dtype))
                        m1, _ = model.pkm(hw1)
                        hw1 = hw1 + m1
                        h = h.scatter_add(1, idx_e1, sel_w1 * (hw1 - h_s1))
                        r2 = model.mod_routers[1](h).squeeze(-1)
                        k2 = max(1, t_p // 4)
                        _, idx2 = torch.topk(r2, k=k2, dim=1, sorted=False)
                        in_l3 = set(idx2[0].cpu().tolist())
                        for pos, tid in enumerate(prompt_ids):
                            depth = 1 + (1 if pos in in_l2 else 0) + (1 if pos in in_l3 else 0)
                            prompt_routing.append({"tok": self.enc.decode([tid]), "depth": depth})

                ms = (time.perf_counter() - t0) * 1000.0
                new_ids = gen[0, len(prompt_ids) :].tolist()
                outputs.append({
                    "name": name,
                    "arch": cfg.model.arch,
                    "completion": self.enc.decode(new_ids),
                    "ms": round(ms, 1),
                    "tok_per_sec": round(len(new_ids) / max(1e-3, ms / 1000.0), 1),
                })

        return {"prompt": prompt, "outputs": outputs, "prompt_routing": prompt_routing}


def make_handler(engine: PlaygroundEngine):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            if path == "/api/info":
                self._send_json({
                    "python_models": engine.py_meta,
                    "device": str(engine.device),
                    "default_code": generate_readable_python(n_lines=10, seed=42),
                })
                return

            if path in ("/", "/playground", "/playground.html"):
                target = WEB_DIR / "playground.html"
            else:
                rel = path.lstrip("/")
                if rel.startswith("artifacts/"):
                    rel = rel[len("artifacts/") :]
                target = (WEB_DIR / rel).resolve()
                if not str(target).startswith(str(WEB_DIR.resolve())) or not target.is_file():
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return

            raw = target.read_bytes()
            ctype, _ = mimetypes.guess_type(str(target))
            self.send_response(200)
            self.send_header("Content-Type", f"{ctype or 'application/octet-stream'}; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            try:
                body = self._read_json()
                if path == "/api/python/generate":
                    n_lines = max(2, min(96, int(body.get("n_lines", 12))))
                    seed = body.get("seed")
                    code = generate_readable_python(n_lines=n_lines, seed=seed)
                    self._send_json({"code": code, "n_lines": n_lines})
                elif path == "/api/python/run":
                    res = engine.run_python(str(body.get("code", "")))
                    self._send_json(res)
                elif path == "/api/chat/generate":
                    res = engine.run_chat(
                        prompt=str(body.get("prompt", "")),
                        max_new_tokens=int(body.get("max_new_tokens", 60)),
                        temperature=float(body.get("temperature", 0.7)),
                        top_k=int(body.get("top_k", 40)),
                    )
                    self._send_json(res)
                else:
                    self._send_json({"error": "Endpoint inconnu"}, status=404)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=400)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="rsilab Interactive Playground & Chatbot Server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8767)
    args = parser.parse_args()

    engine = PlaygroundEngine()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    console.print(f"[bold green]rsilab Playground live at http://localhost:{args.port}/[/bold green]")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
