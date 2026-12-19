#!/usr/bin/env python3
"""Zero-dependency live observability web server for rsilab.

Serves the interactive pedagogical cockpit (`web/index.html`) and exposes:
  - GET /api/state   -> live JSON snapshot of all runs + diagnostics + GPU stats
  - GET /api/digest  -> live Markdown pedagogical lab digest

Also supports exporting a 100% standalone offline HTML snapshot:
    uv run python scripts/serve_lab.py --export web/snapshot.html

Usage:
    uv run python scripts/serve_lab.py --port 8765
"""

from __future__ import annotations

import argparse
import json
import mimetypes
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

from rsilab.engine.observability import collect_lab_state, generate_digest_markdown

REPO_ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = REPO_ROOT / "web"


def build_handler(runs_dir: Path, include_gpu: bool) -> type[BaseHTTPRequestHandler]:
    web_root = WEB_DIR.resolve()

    class LabRequestHandler(BaseHTTPRequestHandler):
        def _send_bytes(self, body: bytes, content_type: str, status: int = HTTPStatus.OK) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = unquote(parsed.path)

            if path == "/api/state":
                state = collect_lab_state(runs_dir, include_gpu=include_gpu)
                payload = json.dumps(state, ensure_ascii=False).encode("utf-8")
                self._send_bytes(payload, "application/json; charset=utf-8")
                return

            if path == "/api/digest":
                state = collect_lab_state(runs_dir, include_gpu=include_gpu)
                md = generate_digest_markdown(state).encode("utf-8")
                self._send_bytes(md, "text/markdown; charset=utf-8")
                return

            # Serve any static file under web/ (index.html, artifacts/*, data/*)
            rel = path.lstrip("/") or "index.html"
            if rel.endswith("/"):
                rel += "index.html"
            target = (web_root / rel).resolve()
            if not target.is_relative_to(web_root) or not target.is_file():
                self._send_bytes(b"Not found", "text/plain; charset=utf-8", HTTPStatus.NOT_FOUND)
                return

            ctype, _ = mimetypes.guess_type(str(target))
            if ctype is None:
                ctype = "application/octet-stream"
            if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
                ctype = f"{ctype}; charset=utf-8"
            self._send_bytes(target.read_bytes(), ctype)
            return

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            # Keep terminal output quiet unless debugging
            return

    return LabRequestHandler


def export_standalone_html(runs_dir: Path, out_path: Path, include_gpu: bool = False) -> Path:
    """Embed current lab state directly into a standalone offline HTML file."""
    template = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    state = collect_lab_state(runs_dir, include_gpu=include_gpu)
    # Prevent </script> injection inside embedded JSON
    safe_json = json.dumps(state, ensure_ascii=False).replace("</", "<\\/")
    marker = "/*__RSILAB_BOOTSTRAP__*/"
    if marker not in template:
        raise ValueError("Bootstrap marker missing in web/index.html")
    rendered = template.replace(marker, f"window.RSILAB_BOOTSTRAP = {safe_json};")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(rendered, encoding="utf-8")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Live observability cockpit for rsilab.")
    parser.add_argument("--runs-dir", type=str, default="runs", help="Directory containing runs.")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host.")
    parser.add_argument("--port", type=int, default=8765, help="HTTP port.")
    parser.add_argument("--no-gpu", action="store_true", help="Disable nvidia-smi polling.")
    parser.add_argument(
        "--export",
        type=str,
        default=None,
        help="Export a standalone offline HTML snapshot instead of starting the server.",
    )
    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    if args.export:
        out = export_standalone_html(runs_dir, Path(args.export), include_gpu=not args.no_gpu)
        print(f"Exported standalone cockpit snapshot -> {out}")
        return

    handler_cls = build_handler(runs_dir, include_gpu=not args.no_gpu)
    server = ThreadingHTTPServer((args.host, args.port), handler_cls)
    print(f"rsilab Cockpit LIVE -> http://{args.host}:{args.port}  (runs: {runs_dir.resolve()})")
    print("Appuie sur Ctrl+C pour arrêter.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nArrêt du serveur rsilab.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
