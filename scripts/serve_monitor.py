#!/usr/bin/env python3
"""Lightweight live GPU + Scaling Ladder training monitor web server.

Serves `web/` (including the live monitor at `/artifacts/live_monitor.html` and all
research artifacts at `/artifacts/index.html`) and exposes `GET /api/live` with:
  - Real-time RTX 5080 telemetry via `nvidia-smi`
  - Active tmux session list
  - All runs in `runs/scaling_ladder/` (live train/eval curves, ETA, tok/s, VRAM)
  - Live log tail from `runs/logs/`
"""

from __future__ import annotations

import argparse
import json
import math
import mimetypes
import subprocess
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = REPO_ROOT / "web"
BYTES_PER_BPE_TOKEN = 4.577064


def query_gpu() -> dict[str, Any]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,temperature.gpu,utilization.gpu,memory.used,memory.total,power.draw,power.limit",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=2.0,
        ).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return {
            "ok": True,
            "name": parts[0],
            "temp_c": float(parts[1]),
            "util_pct": float(parts[2]),
            "vram_used_mb": float(parts[3]),
            "vram_total_mb": float(parts[4]),
            "power_w": float(parts[5]),
            "power_limit_w": float(parts[6]),
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def query_tmux_sessions() -> list[str]:
    try:
        out = subprocess.check_output(["tmux", "ls", "-F", "#{session_name}"], text=True, timeout=1.5)
        return [line.strip() for line in out.splitlines() if line.strip()]
    except Exception:
        return []


def inspect_run_dir(run_dir: Path) -> dict[str, Any] | None:
    cfg_path = run_dir / "config.yaml"
    metrics_path = run_dir / "metrics.jsonl"
    if not cfg_path.exists():
        return None
    try:
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    except Exception:
        return None

    train_cfg = cfg.get("train", {})
    model_cfg = cfg.get("model", {})
    data_cfg = cfg.get("data", {})
    max_steps = int(train_cfg.get("max_steps", 1))
    tok_per_step = (
        int(train_cfg.get("batch_size", 1))
        * int(train_cfg.get("grad_accum_steps", 1))
        * int(data_cfg.get("seq_len", 1))
    )

    train_pts: list[dict[str, Any]] = []
    eval_pts: list[dict[str, Any]] = []
    if metrics_path.exists():
        for line in metrics_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if rec.get("type") == "train":
                train_pts.append(rec)
            elif rec.get("type") == "eval":
                eval_pts.append(rec)

    summary_path = run_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else None

    last_train = train_pts[-1] if train_pts else {}
    last_eval = eval_pts[-1] if eval_pts else {}
    cur_step = int(last_train.get("step", last_eval.get("step", 0)))
    tok_s = float(last_train.get("tok_per_sec", 0.0))
    elapsed_s = float(last_train.get("elapsed_s", last_eval.get("elapsed_s", 0.0)))

    # Determine status: completed if summary.json exists, running if modified within 180s
    if summary is not None:
        status = "completed"
    elif metrics_path.exists() and (time.time() - metrics_path.stat().st_mtime) < 180:
        status = "running"
    elif (time.time() - cfg_path.stat().st_mtime) < 180:
        status = "starting"
    else:
        status = "stopped"

    best_val_loss = (
        min(p["val_loss"] for p in eval_pts if "val_loss" in p)
        if eval_pts
        else (summary.get("best_val_loss") if summary else None)
    )
    eta_s = (
        max(0.0, (max_steps - cur_step) * tok_per_step / max(1.0, tok_s))
        if status == "running" and tok_s > 0
        else 0.0
    )

    # Downsample train points to <= 200 for snappy browser plotting
    if len(train_pts) > 200:
        stride = max(1, len(train_pts) // 200)
        train_sampled = train_pts[::stride]
        if train_sampled[-1] != train_pts[-1]:
            train_sampled.append(train_pts[-1])
    else:
        train_sampled = train_pts

    return {
        "dir_name": run_dir.name,
        "run_name": train_cfg.get("run_name", run_dir.name),
        "arch": model_cfg.get("arch", "unknown"),
        "status": status,
        "step": cur_step,
        "max_steps": max_steps,
        "progress_pct": min(100.0, 100.0 * cur_step / max(1, max_steps)),
        "tokens_seen": int(last_train.get("tokens_seen", cur_step * tok_per_step)),
        "target_tokens": max_steps * tok_per_step,
        "flops_seen": float(last_train.get("flops_seen", last_eval.get("flops_seen", 0.0))),
        "tok_per_sec": tok_s if status == "running" else float(summary.get("avg_tok_per_sec", tok_s) if summary else tok_s),
        "peak_vram_mb": float(last_train.get("peak_vram_mb", summary.get("peak_vram_mb", 0.0) if summary else 0.0)),
        "elapsed_s": elapsed_s,
        "eta_s": eta_s,
        "last_train_loss": last_train.get("train_loss"),
        "last_grad_norm": last_train.get("grad_norm"),
        "last_lr": last_train.get("lr"),
        "best_val_loss": best_val_loss,
        "best_val_ppl": math.exp(min(best_val_loss, 20.0)) if best_val_loss is not None else None,
        "best_val_bpb": (best_val_loss / (math.log(2.0) * BYTES_PER_BPE_TOKEN)) if best_val_loss is not None else None,
        "params_total": summary.get("params_total") if summary else None,
        "train_curve": [
            {"step": p["step"], "flops_seen": p.get("flops_seen", 0), "train_loss": p["train_loss"]}
            for p in train_sampled
            if "train_loss" in p
        ],
        "eval_curve": [
            {
                "step": p["step"],
                "flops_seen": p.get("flops_seen", 0),
                "elapsed_s": p.get("elapsed_s", 0),
                "val_loss": p["val_loss"],
                "val_ppl": p.get("val_ppl"),
                "val_acc": p.get("val_acc"),
            }
            for p in eval_pts
            if "val_loss" in p
        ],
    }


def collect_live_state(watch_dir: Path, log_file: Path | None) -> dict[str, Any]:
    runs: list[dict[str, Any]] = []
    if watch_dir.exists():
        for child in sorted(watch_dir.iterdir()):
            if child.is_dir():
                info = inspect_run_dir(child)
                if info is not None:
                    runs.append(info)

    log_tail = ""
    if log_file is not None and log_file.exists():
        try:
            lines = log_file.read_text(encoding="utf-8", errors="replace").splitlines()
            log_tail = "\n".join(lines[-45:])
        except Exception:
            log_tail = ""

    return {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "watch_dir": str(watch_dir),
        "gpu": query_gpu(),
        "tmux_sessions": query_tmux_sessions(),
        "runs": runs,
        "log_tail": log_tail,
    }


def build_handler(watch_dir: Path, log_file: Path | None) -> type[BaseHTTPRequestHandler]:
    web_root = WEB_DIR.resolve()

    class MonitorHandler(BaseHTTPRequestHandler):
        def _send(self, body: bytes, content_type: str, status: int = HTTPStatus.OK) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = unquote(parsed.path)

            if path == "/api/live":
                state = collect_live_state(watch_dir, log_file)
                self._send(json.dumps(state, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")
                return

            if path in ("/", ""):
                # Redirect root directly to the live monitor
                self.send_response(HTTPStatus.FOUND)
                self.send_header("Location", "/artifacts/live_monitor.html")
                self.end_headers()
                return

            rel = path.lstrip("/")
            if rel.endswith("/"):
                rel += "index.html"
            target = (web_root / rel).resolve()
            if not target.is_relative_to(web_root) or not target.is_file():
                self._send(b"Not found", "text/plain; charset=utf-8", HTTPStatus.NOT_FOUND)
                return

            ctype, _ = mimetypes.guess_type(str(target))
            ctype = ctype or "application/octet-stream"
            if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
                ctype = f"{ctype}; charset=utf-8"
            self._send(target.read_bytes(), ctype)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

    return MonitorHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Live training & GPU monitor server for rsilab.")
    parser.add_argument("--watch-dir", type=str, default="runs/scaling_ladder")
    parser.add_argument("--log-file", type=str, default="runs/logs/ladder_s.log")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    watch_dir = Path(args.watch_dir)
    log_file = Path(args.log_file) if args.log_file else None
    server = ThreadingHTTPServer((args.host, args.port), build_handler(watch_dir, log_file))
    print(f"rsilab Live Monitor -> http://localhost:{args.port}/artifacts/live_monitor.html")
    print(f"  Artifacts hub     -> http://localhost:{args.port}/artifacts/index.html")
    print(f"  Watching          -> {watch_dir.resolve()}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
