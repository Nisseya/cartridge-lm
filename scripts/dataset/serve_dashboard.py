#!/usr/bin/env python3
"""Rich Live Web Observatory for the 5B-Token Kernel & Data Science Dataset + Cold Memory Bank.

Serves a full interactive dashboard on http://localhost:8777 with:
  - Global KPIs: Net Curated (~4.96B) vs Raw (~5.36B), Cold Memory (117k+ blocks), DeepSeek spend, Disk/RAM/GPU
  - Deduplication & Quality Funnel (exact dup, MinHash near-dup, C++ noise, short, KernelBench holdout)
  - WSD Stage breakdown (Stage 1 / Stage 2 / Stage 3 / Val / KernelBench Holdout)
  - Interactive Domain & Curated Source breakdowns (all 48 net sources from manifest.json, searchable/sortable)
  - DeepSeek-v4.1-Flash-1214 wave-by-wave cost & yield breakdown
  - Advanced Cold Memory Explorer: domain/kind distribution, all 24 pattern bars, FTS5 + domain/verified search
  - Multi-split Sample Browser (Curated Stage 1/2/3, Eval Holdout KernelBench, Cold Memory, Raw) with Prev/Next/Random
  - Live pipeline workers, tmux sessions, and tail logs
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sqlite3
import subprocess
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from schema import DEFAULT_DATA_ROOT, iter_zstd_jsonl, load_dotenv

TARGET_TOTAL_TOKENS = 15_000_000_000
STAGE_TARGETS = {
    "stage1_foundation": 10_500_000_000,
    "stage2_annealing": 4_400_000_000,
    "stage3_verified": 100_000_000,
    "eval_holdout": 5_000_000,
}

SUBDIR_STAGE_HINT = {
    "arxiv": "stage1_foundation",
    "arxiv_stat_math": "stage1_foundation",
    "arxiv_cs_2024_2017": "stage1_foundation",
    "stage1_hf": "stage1_foundation",
    "knowledge": "stage2_annealing",
    "git_perf": "stage2_annealing",
    "stage2_hf": "stage2_annealing",
    "stage3_hf": "stage3_verified",
    "procedural_verified": "stage3_verified",
    "deepseek_enriched": "stage3_verified",
    "eval_holdout": "eval_holdout",
}


def dir_size_mb(p: Path) -> float:
    if not p.exists():
        return 0.0
    total = 0
    for f in p.rglob("*"):
        if f.is_file():
            try:
                total += f.stat().st_size
            except OSError:
                pass
    return round(total / 1e6, 1)


def query_system_telemetry() -> dict[str, Any]:
    info: dict[str, Any] = {"gpu": None, "ram_used_gb": None, "ram_total_gb": None, "tmux": []}
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=2.0,
        ).strip()
        p = [x.strip() for x in out.splitlines()[0].split(",")]
        info["gpu"] = {
            "name": p[0],
            "util_pct": float(p[1]),
            "vram_used_mb": float(p[2]),
            "vram_total_mb": float(p[3]),
            "temp_c": float(p[4]),
        }
    except Exception:
        pass
    try:
        meminfo: dict[str, int] = {}
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 2:
                meminfo[parts[0].rstrip(":")] = int(parts[1])
        tot = meminfo.get("MemTotal", 0)
        avail = meminfo.get("MemAvailable", 0)
        if tot > 0:
            info["ram_total_gb"] = round(tot / (1024 * 1024), 1)
            info["ram_used_gb"] = round((tot - avail) / (1024 * 1024), 1)
    except Exception:
        pass
    try:
        out = subprocess.check_output(["tmux", "ls", "-F", "#{session_name}"], text=True, timeout=1.5)
        info["tmux"] = [line.strip() for line in out.splitlines() if line.strip()]
    except Exception:
        pass
    return info


def scan_raw_sources(data_root: Path) -> list[dict[str, Any]]:
    raw_root = data_root / "raw"
    if not raw_root.exists():
        return []

    leaf_dirs: set[Path] = set()
    for pat in ("*_progress.json", "*_stats.json", "*.jsonl.zst"):
        for p in raw_root.rglob(pat):
            leaf_dirs.add(p.parent)

    sources: list[dict[str, Any]] = []
    now = time.time()
    for d in sorted(leaf_dirs):
        rel = d.relative_to(raw_root).as_posix()
        top_dir = rel.split("/")[0]
        stage = SUBDIR_STAGE_HINT.get(top_dir, "stage1_foundation")

        shards = sorted(d.glob("*.jsonl.zst"))
        comp_bytes = sum(s.stat().st_size for s in shards)

        prog_files = sorted(d.glob("*_progress.json"))
        stats_files = sorted(d.glob("*_stats.json"))
        by_prefix: dict[str, dict[str, Any]] = {}
        for sf in stats_files:
            try:
                obj = json.loads(sf.read_text(encoding="utf-8"))
                obj.setdefault("status", "done")
                by_prefix[obj.get("prefix", sf.stem)] = obj
            except Exception:
                pass
        for pf in prog_files:
            try:
                obj = json.loads(pf.read_text(encoding="utf-8"))
                pref = obj.get("prefix", pf.stem)
                prev = by_prefix.get(pref)
                if prev is None or obj.get("status") == "running" or obj.get("total_est_tokens", 0) >= prev.get("total_est_tokens", 0):
                    by_prefix[pref] = obj
            except Exception:
                pass

        records = sum(int(v.get("total_records", 0)) for v in by_prefix.values())
        est_tokens = sum(int(v.get("total_est_tokens", 0)) for v in by_prefix.values())
        target_tokens = sum(int(v.get("target_tokens", 0)) for v in by_prefix.values())
        uncomp_bytes = sum(int(v.get("total_uncompressed_bytes", 0)) for v in by_prefix.values())

        statuses = [v.get("status", "done") for v in by_prefix.values()]
        latest_upd = max((float(v.get("updated_at", 0)) for v in by_prefix.values()), default=0.0)
        if any(s == "running" for s in statuses) and (now - latest_upd) < 90:
            status = "running"
        elif any(s == "done" for s in statuses):
            status = "done"
        elif shards:
            status = "active"
        else:
            status = "pending"

        sources.append(
            {
                "name": rel,
                "stage": stage,
                "status": status,
                "records": records,
                "est_tokens": est_tokens,
                "target_tokens": target_tokens,
                "shards": len(shards),
                "compressed_mb": round(comp_bytes / 1e6, 2),
                "uncompressed_mb": round(uncomp_bytes / 1e6, 2),
                "updated_ago_s": round(now - latest_upd, 1) if latest_upd > 0 else None,
            }
        )
    return sources


def scan_deepseek_spend(data_root: Path) -> dict[str, Any]:
    ds_dir = data_root / "raw" / "deepseek_enriched"
    total_usd = 0.0
    total_items = 0
    total_kept = 0
    by_mode: dict[str, dict[str, Any]] = {}
    if ds_dir.exists():
        for cf in sorted(ds_dir.glob("cache_*.jsonl")):
            mode = cf.stem.replace("cache_", "")
            m_usd = 0.0
            m_cnt = 0
            m_kept = 0
            try:
                for line in cf.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    m_usd += float(row.get("cost_usd", 0.0))
                    m_cnt += 1
                    if not row.get("skipped"):
                        m_kept += 1
            except Exception:
                pass
            by_mode[mode] = {
                "items": m_cnt,
                "kept": m_kept,
                "skipped": m_cnt - m_kept,
                "spent_usd": round(m_usd, 4),
                "usd_per_1k": round((m_usd / max(1, m_kept)) * 1000.0, 3),
            }
            total_usd += m_usd
            total_items += m_cnt
            total_kept += m_kept
    return {
        "total_items": total_items,
        "total_kept": total_kept,
        "total_spent_usd": round(total_usd, 4),
        "by_mode": by_mode,
    }


def scan_cold_memory(data_root: Path) -> dict[str, Any]:
    db_path = data_root / "cold_memory" / "ngram_pattern_index.sqlite"
    if not db_path.exists():
        return {"ready": False, "blocks": 0, "top_patterns": [], "by_domain": [], "by_kind": [], "db_mb": 0.0}
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=3.0)
        blocks, est_tokens, verified = conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(est_tokens), 0), COALESCE(SUM(verified), 0) FROM blocks"
        ).fetchone()
        top_pats = conn.execute(
            "SELECT pattern, COUNT(*) c FROM pattern_map GROUP BY pattern ORDER BY c DESC LIMIT 30"
        ).fetchall()
        by_domain = conn.execute(
            "SELECT domain, COUNT(*) c, COALESCE(SUM(est_tokens), 0) t FROM blocks GROUP BY domain ORDER BY c DESC"
        ).fetchall()
        by_kind = conn.execute(
            "SELECT kind, COUNT(*) c, COALESCE(SUM(est_tokens), 0) t FROM blocks GROUP BY kind ORDER BY c DESC"
        ).fetchall()
        conn.close()
        return {
            "ready": True,
            "blocks": blocks,
            "est_tokens": est_tokens,
            "verified_blocks": verified,
            "db_mb": round(db_path.stat().st_size / 1e6, 1),
            "top_patterns": [{"pattern": p, "count": c} for p, c in top_pats],
            "by_domain": [{"domain": d, "count": c, "est_tokens": t} for d, c, t in by_domain],
            "by_kind": [{"kind": k, "count": c, "est_tokens": t} for k, c, t in by_kind],
        }
    except Exception as e:
        return {"ready": False, "error": str(e), "blocks": 0, "top_patterns": [], "by_domain": [], "by_kind": []}


def scan_workers() -> list[dict[str, Any]]:
    try:
        out = subprocess.check_output(["ps", "-eo", "pid,pcpu,pmem,etime,args"], text=True, timeout=2.0)
    except Exception:
        return []
    workers: list[dict[str, Any]] = []
    for line in out.splitlines()[1:]:
        if "scripts/dataset/" not in line or "serve_dashboard.py" in line:
            continue
        parts = line.strip().split(None, 4)
        if len(parts) == 5:
            workers.append(
                {
                    "pid": int(parts[0]),
                    "cpu_pct": parts[1],
                    "mem_pct": parts[2],
                    "elapsed": parts[3],
                    "cmd": parts[4][:160],
                }
            )
    return workers


def read_logs(data_root: Path, tail_lines: int = 80) -> dict[str, str]:
    log_dir = data_root / "logs"
    if not log_dir.exists():
        return {}
    logs: dict[str, str] = {}
    for lf in sorted(log_dir.glob("*.log")):
        try:
            lines = lf.read_text(encoding="utf-8", errors="ignore").splitlines()
            logs[lf.name] = "\n".join(lines[-tail_lines:])
        except Exception as e:
            logs[lf.name] = f"<error reading log: {e}>"
    return logs


def build_status(data_root: Path) -> dict[str, Any]:
    sources = scan_raw_sources(data_root)
    stage_totals = {k: {"est_tokens": 0, "records": 0, "target_tokens": v} for k, v in STAGE_TARGETS.items()}
    total_raw_tokens = 0
    total_raw_records = 0
    total_comp_mb = 0.0
    for s in sources:
        st = s["stage"]
        if st in stage_totals:
            stage_totals[st]["est_tokens"] += s["est_tokens"]
            stage_totals[st]["records"] += s["records"]
        if st != "eval_holdout":
            total_raw_tokens += s["est_tokens"]
            total_raw_records += s["records"]
        total_comp_mb += s["compressed_mb"]

    manifest_path = data_root / "manifest.json"
    manifest = None
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    disk = shutil.disk_usage(data_root if data_root.exists() else Path("."))
    footprint = {
        "curated_gb": round(dir_size_mb(data_root / "curated") / 1000.0, 2),
        "cold_memory_gb": round(dir_size_mb(data_root / "cold_memory") / 1000.0, 2),
        "eval_mb": dir_size_mb(data_root / "eval"),
        "raw_gb": round(dir_size_mb(data_root / "raw") / 1000.0, 2),
    }

    return {
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "target_total_tokens": TARGET_TOTAL_TOKENS,
        "total_raw_tokens": total_raw_tokens,
        "total_raw_records": total_raw_records,
        "total_compressed_gb": round(total_comp_mb / 1000.0, 3),
        "disk_free_gb": round(disk.free / 1e9, 1),
        "footprint": footprint,
        "keys": {
            "openrouter_configured": bool(os.environ.get("OPENROUTER_API_KEY")),
            "hf_token_configured": bool(os.environ.get("HF_TOKEN")),
        },
        "system": query_system_telemetry(),
        "stages": stage_totals,
        "sources": sources,
        "deepseek": scan_deepseek_spend(data_root),
        "cold_memory": scan_cold_memory(data_root),
        "workers": scan_workers(),
        "manifest": manifest,
    }


def cold_search(
    data_root: Path,
    query: str,
    domain: str = "",
    pattern: str = "",
    verified_only: bool = False,
    limit: int = 10,
) -> list[dict[str, Any]]:
    db_path = data_root / "cold_memory" / "ngram_pattern_index.sqlite"
    if not db_path.exists():
        return []
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=3.0)
        where: list[str] = []
        params: list[Any] = []
        joins: list[str] = []

        if pattern.strip():
            joins.append("JOIN pattern_map pm ON pm.block_id = b.id")
            where.append("pm.pattern = ?")
            params.append(pattern.strip())

        if query.strip():
            joins.append("JOIN blocks_fts f ON f.id = b.id")
            terms = [t for t in query.replace('"', " ").split() if t]
            fts_q = " AND ".join(f'"{t}"' for t in terms[:6])
            where.append("blocks_fts MATCH ?")
            params.append(fts_q)

        if domain.strip():
            where.append("b.domain = ?")
            params.append(domain.strip())
        if verified_only:
            where.append("b.verified = 1")

        where_sql = ("WHERE " + " AND ".join(where)) if where else ""
        join_sql = " ".join(joins)
        sql = f"""
            SELECT DISTINCT b.id, b.domain, b.kind, b.source, b.verified, b.est_tokens, b.patterns_json, substr(b.text, 1, 5000)
            FROM blocks b
            {join_sql}
            {where_sql}
            ORDER BY b.verified DESC, b.est_tokens DESC
            LIMIT ?
        """
        params.append(limit)
        rows = conn.execute(sql, params).fetchall()
        conn.close()
        return [
            {
                "id": r[0],
                "domain": r[1],
                "kind": r[2],
                "source": r[3],
                "verified": bool(r[4]),
                "est_tokens": r[5],
                "patterns": json.loads(r[6] or "[]"),
                "preview": r[7],
            }
            for r in rows
        ]
    except Exception as e:
        return [{"id": "error", "domain": "error", "source": "", "preview": str(e), "patterns": []}]


def browse_dataset(data_root: Path, bucket: str, index: int = 0, randomize: bool = False) -> dict[str, Any]:
    """Browse documents across curated stages, eval holdout, cold memory, or raw sources."""
    bucket_map = {
        "curated:stage1": data_root / "curated" / "stage1_foundation",
        "curated:stage2": data_root / "curated" / "stage2_annealing",
        "curated:stage3": data_root / "curated" / "stage3_verified",
        "eval:kernelbench": data_root / "eval",
        "cold:blocks": data_root / "cold_memory",
    }
    if bucket in bucket_map:
        target = bucket_map[bucket]
        pattern = "kernelbench_holdout*.jsonl.zst" if bucket == "eval:kernelbench" else "*.jsonl.zst"
    elif bucket.startswith("raw:"):
        rel = bucket[4:]
        target = (data_root / "raw" / rel).resolve()
        raw_root = (data_root / "raw").resolve()
        if not str(target).startswith(str(raw_root)):
            return {"error": "Invalid path"}
        pattern = "*.jsonl.zst"
    else:
        return {"error": f"Unknown bucket: {bucket}"}

    if not target.exists():
        return {"error": f"Directory not found: {target}"}
    shards = sorted(target.glob(pattern))
    if not shards:
        return {"error": "No shards found"}

    shard = random.choice(shards) if randomize else shards[0]
    target_idx = random.randint(0, 60) if randomize else max(0, index)
    last_rec: dict[str, Any] | None = None
    for i, rec in enumerate(iter_zstd_jsonl(shard)):
        last_rec = rec
        if i == target_idx:
            break
    if last_rec is None:
        return {"error": "No readable records in shard"}
    return {
        "shard": shard.name,
        "index": target_idx,
        "id": last_rec.get("id"),
        "source": last_rec.get("source"),
        "stage": last_rec.get("stage"),
        "domain": last_rec.get("domain"),
        "kind": last_rec.get("kind"),
        "license": last_rec.get("license"),
        "verified": last_rec.get("verified"),
        "est_tokens": last_rec.get("est_tokens"),
        "patterns": last_rec.get("patterns", []),
        "meta": last_rec.get("meta", {}),
        "text": str(last_rec.get("text", ""))[:8000],
    }


HTML_PAGE = """<!doctype html>
<html lang="fr">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>rsilab — Dataset 15B Observatory &amp; Cold Memory Bank</title>
<style>
  :root {
    --bg: #080c14; --panel: #101725; --panel2: #0c121e; --border: #1e2a40; --text: #e6edf7;
    --muted: #8b9bb8; --accent: #38bdf8; --green: #22c55e; --amber: #f59e0b; --purple: #a78bfa; --red: #ef4444; --pink: #f472b6;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); }
  header { padding: 16px 24px; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; background: #0b101b; position: sticky; top: 0; z-index: 10; }
  h1 { margin: 0; font-size: 18px; letter-spacing: 0.2px; }
  .sub { color: var(--muted); font-size: 12px; }
  nav { display: flex; gap: 6px; padding: 10px 24px 0; border-bottom: 1px solid var(--border); background: #0b101b; flex-wrap: wrap; }
  .tab { padding: 9px 15px; font-size: 13px; font-weight: 600; color: var(--muted); cursor: pointer; border-bottom: 2px solid transparent; background: transparent; border-top: 0; border-left: 0; border-right: 0; border-radius: 6px 6px 0 0; }
  .tab.active { color: var(--accent); border-bottom-color: var(--accent); background: rgba(56,189,248,0.08); }
  .tab:hover { color: var(--text); }
  main { max-width: 1440px; margin: 0 auto; padding: 18px 24px 60px; }
  .view { display: none; gap: 16px; }
  .view.active { display: grid; }
  .grid-4 { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 14px; }
  .grid-3 { display: grid; grid-template-columns: repeat(auto-fit, minmax(310px, 1fr)); gap: 14px; }
  .grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 16px; }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 16px; }
  .kpi-label { color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: 0.6px; }
  .kpi-val { font-size: 25px; font-weight: 700; margin-top: 5px; font-variant-numeric: tabular-nums; }
  .kpi-sub { color: var(--muted); font-size: 12px; margin-top: 4px; }
  .bar-bg { height: 9px; background: #1a2438; border-radius: 99px; overflow: hidden; margin-top: 7px; }
  .bar-fill { height: 100%; background: linear-gradient(90deg, var(--accent), var(--purple)); transition: width 0.4s; }
  .bar-green { background: linear-gradient(90deg, #10b981, #22c55e); }
  .bar-amber { background: linear-gradient(90deg, #f59e0b, #fbbf24); }
  .bar-pink { background: linear-gradient(90deg, #ec4899, #a78bfa); }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { text-align: left; padding: 7px 10px; border-bottom: 1px solid #192336; }
  th { color: var(--muted); font-weight: 600; font-size: 11px; text-transform: uppercase; position: sticky; top: 0; background: var(--panel); }
  tr:hover td { background: rgba(56,189,248,0.04); }
  .num { text-align: right; font-variant-numeric: tabular-nums; }
  .badge { display: inline-block; padding: 2px 8px; border-radius: 99px; font-size: 11px; font-weight: 600; }
  .b-run { background: rgba(56,189,248,0.18); color: var(--accent); }
  .b-done { background: rgba(34,197,94,0.18); color: var(--green); }
  .b-wait { background: rgba(139,155,184,0.18); color: var(--muted); }
  .b-warn { background: rgba(245,158,11,0.18); color: var(--amber); }
  .b-purp { background: rgba(167,139,250,0.18); color: var(--purple); }
  .pill { display: inline-block; background: #182235; border: 1px solid var(--border); padding: 3px 9px; border-radius: 99px; font-size: 11px; margin: 2px; color: #cbd5e1; cursor: pointer; }
  .pill:hover, .pill.active { border-color: var(--accent); color: var(--accent); background: rgba(56,189,248,0.12); }
  pre { background: #060910; border: 1px solid var(--border); border-radius: 8px; padding: 12px; font-size: 12px; overflow: auto; max-height: 480px; white-space: pre-wrap; color: #d1dcf0; margin: 8px 0 0; line-height: 1.45; }
  input, select, button { background: #0c121f; border: 1px solid var(--border); color: var(--text); border-radius: 8px; padding: 7px 11px; font-size: 13px; }
  button.btn { cursor: pointer; background: #1d4ed8; border-color: #2563eb; font-weight: 600; }
  button.btn:hover { background: #2563eb; }
  button.btn-sec { cursor: pointer; background: #182235; border-color: var(--border); font-weight: 600; }
  button.btn-sec:hover { border-color: var(--accent); color: var(--accent); }
  .row { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
  h2 { margin: 0 0 12px; font-size: 15px; display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; }
  .h-bar-row { display: grid; grid-template-columns: 165px 1fr 90px 70px; gap: 10px; align-items: center; margin-bottom: 7px; font-size: 12px; }
  .funnel-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; }
  .funnel-box { background: var(--panel2); border: 1px solid var(--border); border-radius: 10px; padding: 11px; }
  .scroll-table { max-height: 460px; overflow: auto; border: 1px solid #192336; border-radius: 8px; }
</style>
</head>
<body>
<header>
  <div>
    <h1>rsilab — Dataset 15B Observatory &amp; Cold Memory Bank</h1>
    <div class="sub">100% OSS · Python/Triton-First (0 C++ générique) · Sans tokenisation figée (.jsonl.zst) · Holdout KernelBench strict</div>
  </div>
  <div class="row" id="header-badges"></div>
</header>
<nav>
  <button class="tab active" onclick="switchTab('overview', this)">Vue globale &amp; Qualité</button>
  <button class="tab" onclick="switchTab('sources', this)">48 Sources &amp; DeepSeek</button>
  <button class="tab" onclick="switchTab('cold', this)">Cold Memory Explorer (117k)</button>
  <button class="tab" onclick="switchTab('browser', this)">Inspecteur de Documents</button>
  <button class="tab" onclick="switchTab('system', this)">Système &amp; Logs</button>
</nav>
<main>
  <!-- TAB 1: OVERVIEW -->
  <section id="tab-overview" class="view active">
    <div class="grid-4" id="kpi-cards"></div>

    <div class="card">
      <h2>Entonnoir Qualité &amp; Déduplication (Brut → Curé Net) <span class="sub" id="dedup-meta"></span></h2>
      <div class="funnel-grid" id="funnel-cards"></div>
    </div>

    <div class="card">
      <h2>Répartition par Étage WSD (Curé Net &amp; Eval Holdout)</h2>
      <div class="grid-4" id="stage-cards"></div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h2>Composition par Domaine (Tokens nets curés) <span class="sub" id="dom-summary"></span></h2>
        <div id="domain-bars"></div>
      </div>
      <div class="card">
        <h2>Empreinte Disque &amp; Télémétrie Machine</h2>
        <div id="footprint-box"></div>
      </div>
    </div>
  </section>

  <!-- TAB 2: SOURCES & DEEPSEEK -->
  <section id="tab-sources" class="view">
    <div class="card">
      <h2>DeepSeek-v4.1-Flash-1214 (OpenRouter) — Détail par vague <span class="sub" id="ds-total-sub"></span></h2>
      <table>
        <thead>
          <tr><th>Vague / Mode</th><th class="num">Requêtes</th><th class="num">Blocs retenus</th><th class="num">Filtrés (auto)</th><th class="num">Rendement</th><th class="num">Coût ($)</th><th class="num">$/1k blocs</th></tr>
        </thead>
        <tbody id="ds-waves-body"></tbody>
      </table>
    </div>

    <div class="card">
      <h2>
        Toutes les sources curées nettes (après déduplication)
        <input id="src-filter" placeholder="Filtrer (ex: arxiv, triton, deepseek, polars)..." oninput="renderCuratedSources()" style="width:280px" />
      </h2>
      <div class="scroll-table">
        <table>
          <thead>
            <tr><th>#</th><th>Source</th><th class="num">Docs nets</th><th class="num">Tokens nets</th><th class="num">Part (%)</th><th class="num">Tok / doc</th></tr>
          </thead>
          <tbody id="curated-sources-body"></tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <h2>Sources brutes sur disque (<code>data/kernel-ds-5b/raw/</code>)</h2>
      <div class="scroll-table">
        <table>
          <thead>
            <tr><th>Dossier brut</th><th>Étage</th><th>Statut</th><th class="num">Docs</th><th class="num">Tokens bruts</th><th class="num">Shards</th><th class="num">Zstd (Mo)</th><th>Action</th></tr>
          </thead>
          <tbody id="raw-sources-body"></tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- TAB 3: COLD MEMORY EXPLORER -->
  <section id="tab-cold" class="view">
    <div class="grid-3" id="cold-kpis"></div>

    <div class="grid-2">
      <div class="card">
        <h2>Distribution Cold Memory par Domaine &amp; Type</h2>
        <div id="cold-dom-bars"></div>
        <div style="margin-top:14px" id="cold-kind-pills"></div>
      </div>
      <div class="card">
        <h2>Les 24 Motifs Indexés (cliquer pour filtrer)</h2>
        <div id="cold-pattern-bars" style="max-height:290px;overflow:auto"></div>
      </div>
    </div>

    <div class="card">
      <h2>Recherche Cold Memory Bank (SQLite FTS5 + Filtre Motif/Domaine)</h2>
      <div class="row" style="margin-bottom:10px">
        <input id="cold-q" placeholder="Mots-clés FTS5 (ex: online softmax triton, roofline hbm, deltanet, polars lazy)..." style="flex:1;min-width:240px" value="triton softmax roofline" onkeydown="if(event.key==='Enter')searchCold()" />
        <select id="cold-domain" onchange="searchCold()">
          <option value="">Tous domaines</option>
          <option value="triton_kernel">triton_kernel</option>
          <option value="cold_concept">cold_concept</option>
          <option value="ml_paper">ml_paper</option>
          <option value="ds_opt">ds_opt</option>
          <option value="git_perf_diff">git_perf_diff</option>
          <option value="python_code">python_code</option>
          <option value="tech_blog">tech_blog</option>
          <option value="code_reasoning">code_reasoning</option>
        </select>
        <input id="cold-pattern" placeholder="Motif exact (optionnel)" style="width:170px" />
        <label class="sub" style="display:flex;align-items:center;gap:5px"><input type="checkbox" id="cold-verified" onchange="searchCold()" /> Vérifiés uniquement</label>
        <button class="btn" onclick="searchCold()">Chercher</button>
        <button class="btn-sec" onclick="resetColdSearch()">Reset</button>
      </div>
      <div id="cold-results"></div>
    </div>
  </section>

  <!-- TAB 4: DOCUMENT BROWSER -->
  <section id="tab-browser" class="view">
    <div class="card">
      <h2>Inspecteur d'échantillons (Curé Stage 1/2/3 · Eval KernelBench · Cold Memory · Raw)</h2>
      <div class="row" style="margin-bottom:12px">
        <select id="browse-bucket" onchange="browseIdx=0;loadBrowse(false)" style="min-width:290px">
          <option value="curated:stage3">Curated · Stage 3 (Kernels, DeepSeek &amp; RTX 5080)</option>
          <option value="curated:stage2">Curated · Stage 2 (Annealing, Blogs &amp; Raisonnement)</option>
          <option value="curated:stage1">Curated · Stage 1 (Fondation arXiv/Maths/Python)</option>
          <option value="cold:blocks">Cold Memory Bank (117k blocs)</option>
          <option value="eval:kernelbench">Eval Holdout · KernelBench (isolé)</option>
        </select>
        <button class="btn-sec" onclick="browseIdx=Math.max(0,browseIdx-1);loadBrowse(false)">← Précédent</button>
        <button class="btn-sec" onclick="browseIdx++;loadBrowse(false)">Suivant →</button>
        <button class="btn" onclick="loadBrowse(true)">🎲 Aléatoire</button>
        <span class="sub" id="browse-meta"></span>
      </div>
      <div id="browse-pills" style="margin-bottom:8px"></div>
      <pre id="browse-text" style="max-height:580px">Chargement...</pre>
    </div>
  </section>

  <!-- TAB 5: SYSTEM & LOGS -->
  <section id="tab-system" class="view">
    <div class="grid-2">
      <div class="card">
        <h2>Workers actifs &amp; Sessions tmux</h2>
        <div id="sys-workers"></div>
      </div>
      <div class="card">
        <h2>Logs du pipeline (<code>data/kernel-ds-5b/logs/</code>)</h2>
        <div class="row">
          <select id="log-select" onchange="renderSelectedLog()"></select>
          <button class="btn-sec" onclick="refreshAll()">Rafraîchir</button>
        </div>
        <pre id="log-box">En attente...</pre>
      </div>
    </div>
  </section>
</main>
<script>
const fmtTok = n => n >= 1e9 ? (n/1e9).toFixed(2)+'B' : n >= 1e6 ? (n/1e6).toFixed(2)+'M' : n >= 1e3 ? (n/1e3).toFixed(1)+'k' : String(n||0);
const esc = s => String(s||'').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
let lastStatus = null;
let cachedLogs = {};
let browseIdx = 0;

function switchTab(name, el) {
  document.querySelectorAll('.view').forEach(v => v.classList.remove('active'));
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.getElementById('tab-' + name).classList.add('active');
  if (el) el.classList.add('active');
  if (name === 'browser' && document.getElementById('browse-text').textContent === 'Chargement...') loadBrowse(true);
}

async function refreshAll() {
  try {
    const [stRes, lgRes] = await Promise.all([fetch('/api/status'), fetch('/api/logs')]);
    lastStatus = await stRes.json();
    cachedLogs = await lgRes.json();
    renderAll(lastStatus);
    renderLogs();
  } catch (e) { console.error(e); }
}

function renderAll(st) {
  const m = st.manifest;
  const ds = st.deepseek || {total_spent_usd: 0, total_items: 0, total_kept: 0, by_mode: {}};
  const cm = st.cold_memory || {blocks: 0, est_tokens: 0, verified_blocks: 0, db_mb: 0, top_patterns: [], by_domain: [], by_kind: []};
  const fp = st.footprint || {};
  const sys = st.system || {};

  // Header badges
  const gpuTxt = sys.gpu ? `RTX ${sys.gpu.util_pct}% · ${Math.round(sys.gpu.vram_used_mb)}/${Math.round(sys.gpu.vram_total_mb)} Mo · ${sys.gpu.temp_c}°C` : 'GPU n/a';
  document.getElementById('header-badges').innerHTML = `
    <span class="badge ${st.keys.openrouter_configured ? 'b-done' : 'b-warn'}">OpenRouter</span>
    <span class="badge ${st.keys.hf_token_configured ? 'b-done' : 'b-wait'}">HF Token</span>
    <span class="badge b-purp">${gpuTxt}</span>
    <span class="badge ${st.workers.length ? 'b-run' : 'b-done'}">${st.workers.length ? st.workers.length+' worker(s)' : 'Build terminé'}</span>
    <span class="sub">${st.ts}</span>
  `;

  // Net curated tokens if manifest exists
  let netTrainTok = 0, netValTok = 0, netDocs = 0;
  if (m && m.stages) {
    netTrainTok = (m.stages.stage1_foundation?.est_tokens||0) + (m.stages.stage2_annealing?.est_tokens||0) + (m.stages.stage3_verified?.est_tokens||0);
    netValTok = (m.stages.val_stage1?.est_tokens||0) + (m.stages.val_stage2?.est_tokens||0) + (m.stages.val_stage3?.est_tokens||0);
    netDocs = (m.stages.stage1_foundation?.records||0) + (m.stages.stage2_annealing?.records||0) + (m.stages.stage3_verified?.records||0)
            + (m.stages.val_stage1?.records||0) + (m.stages.val_stage2?.records||0) + (m.stages.val_stage3?.records||0) + (m.stages.kernelbench_holdout?.records||0);
  }
  const netTotal = netTrainTok + netValTok;
  const pct = Math.min(100, ((netTotal || st.total_raw_tokens) / st.target_total_tokens) * 100);

  document.getElementById('kpi-cards').innerHTML = `
    <div class="card">
      <div class="kpi-label">Corpus Net Curé (dédupliqué)</div>
      <div class="kpi-val">${fmtTok(netTotal || st.total_raw_tokens)} <span style="font-size:14px;color:var(--green)">(${pct.toFixed(1)}%)</span></div>
      <div class="bar-bg"><div class="bar-fill bar-green" style="width:${pct}%"></div></div>
      <div class="kpi-sub">${netDocs.toLocaleString()} docs nets · train ${fmtTok(netTrainTok)} + val ${fmtTok(netValTok)}</div>
    </div>
    <div class="card">
      <div class="kpi-label">Cold Memory Bank</div>
      <div class="kpi-val">${(cm.blocks||0).toLocaleString()} <span style="font-size:14px;color:var(--muted)">blocs</span></div>
      <div class="bar-bg"><div class="bar-fill bar-pink" style="width:100%"></div></div>
      <div class="kpi-sub">${fmtTok(cm.est_tokens||0)} tok · ${(cm.verified_blocks||0).toLocaleString()} vérifiés · SQLite ${cm.db_mb||0} Mo</div>
    </div>
    <div class="card">
      <div class="kpi-label">DeepSeek v4.1-Flash-1214</div>
      <div class="kpi-val">$${(ds.total_spent_usd||0).toFixed(2)}</div>
      <div class="bar-bg"><div class="bar-fill bar-amber" style="width:${Math.min(100, (ds.total_spent_usd/25)*100)}%"></div></div>
      <div class="kpi-sub">${(ds.total_kept||0).toLocaleString()} blocs retenus / ${(ds.total_items||0).toLocaleString()} appels</div>
    </div>
    <div class="card">
      <div class="kpi-label">Empreinte Disque (Zstd)</div>
      <div class="kpi-val">${(fp.curated_gb||0).toFixed(2)} Go <span style="font-size:13px;color:var(--muted)">curé</span></div>
      <div class="kpi-sub">Cold ${fp.cold_memory_gb||0} Go · Raw ${fp.raw_gb||0} Go · <b>${st.disk_free_gb} Go libres</b></div>
    </div>
  `;

  // Dedup funnel
  if (m && m.counters) {
    const c = m.counters;
    const rawSeen = c.raw_seen || 1;
    const retPct = ((netDocs / rawSeen) * 100).toFixed(1);
    document.getElementById('dedup-meta').textContent = `Assemblé le ${m.built_at} en ${(m.elapsed_s/60).toFixed(1)} min · Taux de rétention net : ${retPct}%`;
    const boxes = [
      ['Docs bruts scannés', rawSeen.toLocaleString(), fmtTok(st.total_raw_tokens)+' tok bruts', 'var(--accent)'],
      ['Doublons exacts retirés', '-'+(c.drop_exact_dup||0).toLocaleString(), ((c.drop_exact_dup||0)/rawSeen*100).toFixed(2)+'%', 'var(--amber)'],
      ['Quasi-doublons MinHash', '-'+(c.drop_near_dup||0).toLocaleString(), ((c.drop_near_dup||0)/rawSeen*100).toFixed(1)+'%', 'var(--amber)'],
      ['Bruit C/C++ rejeté', '-'+(c.drop_cpp_noise||0).toLocaleString(), 'Python/Triton-first', 'var(--red)'],
      ['Docs trop courts', '-'+(c.drop_short||0).toLocaleString(), '< 120 chars', 'var(--muted)'],
      ['Holdout KernelBench', (c.kept_eval_holdout||0).toLocaleString(), '100% isolé du train', 'var(--purple)'],
      ['Docs nets conservés', netDocs.toLocaleString(), fmtTok(netTotal)+' tok propres', 'var(--green)'],
    ];
    document.getElementById('funnel-cards').innerHTML = boxes.map(([lbl, val, sub, col]) => `
      <div class="funnel-box">
        <div class="kpi-label">${lbl}</div>
        <div style="font-size:20px;font-weight:700;margin-top:4px;color:${col}">${val}</div>
        <div class="kpi-sub">${sub}</div>
      </div>
    `).join('');
  }

  // Stages (Curated net from manifest if available)
  const stageMeta = [
    ['stage1_foundation', 'Stage 1 · Fondation', 'bar-fill', 10.5e9, 'val_stage1'],
    ['stage2_annealing', 'Stage 2 · Annealing & Raisonnement', 'bar-fill bar-amber', 4.4e9, 'val_stage2'],
    ['stage3_verified', 'Stage 3 · Kernels & Blocs d\\'élite', 'bar-fill bar-green', 100e6, 'val_stage3'],
    ['kernelbench_holdout', 'Eval Holdout · KernelBench', 'bar-fill bar-pink', 120e3, null],
  ];
  document.getElementById('stage-cards').innerHTML = stageMeta.map(([k, lbl, cls, ref, vk]) => {
    const sv = (m && m.stages && m.stages[k]) ? m.stages[k] : (st.stages[k] || {est_tokens:0, records:0, shards:[]});
    const vv = (vk && m && m.stages && m.stages[vk]) ? m.stages[vk] : null;
    const p = Math.min(100, (sv.est_tokens / ref) * 100);
    return `<div style="background:var(--panel2);border:1px solid var(--border);border-radius:10px;padding:12px">
      <div class="kpi-label">${lbl}</div>
      <div style="font-size:20px;font-weight:700;margin-top:4px">${fmtTok(sv.est_tokens)}</div>
      <div class="bar-bg"><div class="${cls}" style="width:${p}%"></div></div>
      <div class="kpi-sub">${(sv.records||0).toLocaleString()} docs · ${(sv.shards||[]).length} shard(s) · ${(sv.uncompressed_gb||0).toFixed(2)} Go brut${vv ? ' · val '+fmtTok(vv.est_tokens) : ''}</div>
    </div>`;
  }).join('');

  // Domain bars
  if (m && m.by_domain) {
    const doms = Object.entries(m.by_domain);
    const maxTok = Math.max(...doms.map(([,v]) => v.est_tokens), 1);
    const totTok = doms.reduce((a, [,v]) => a + v.est_tokens, 0) || 1;
    document.getElementById('dom-summary').textContent = `${doms.length} domaines · ${fmtTok(totTok)} tok`;
    document.getElementById('domain-bars').innerHTML = doms.map(([d, v]) => {
      const pctBar = (v.est_tokens / maxTok) * 100;
      const share = (v.est_tokens / totTok) * 100;
      return `<div class="h-bar-row">
        <div><code>${d}</code></div>
        <div class="bar-bg" style="margin:0;height:11px"><div class="bar-fill" style="width:${pctBar}%"></div></div>
        <div class="num"><b>${fmtTok(v.est_tokens)}</b></div>
        <div class="num sub">${share.toFixed(1)}%</div>
      </div>`;
    }).join('');
  }

  // Footprint & Machine telemetry
  document.getElementById('footprint-box').innerHTML = `
    <table>
      <tr><td><code>data/kernel-ds-5b/curated/</code> (Stage 1/2/3 Zstd)</td><td class="num"><b>${fp.curated_gb||0} Go</b></td></tr>
      <tr><td><code>data/kernel-ds-5b/cold_memory/</code> (Zstd + SQLite FTS5)</td><td class="num"><b>${fp.cold_memory_gb||0} Go</b></td></tr>
      <tr><td><code>data/kernel-ds-5b/eval/</code> (Val 1/2/3 + KernelBench)</td><td class="num"><b>${fp.eval_mb||0} Mo</b></td></tr>
      <tr><td><code>data/kernel-ds-5b/raw/</code> (Archive brute optionnelle)</td><td class="num">${fp.raw_gb||0} Go</td></tr>
      <tr><td>Disque libre restant</td><td class="num" style="color:var(--green)"><b>${st.disk_free_gb} Go</b></td></tr>
      <tr><td>RAM système</td><td class="num">${sys.ram_used_gb??'?'} / ${sys.ram_total_gb??'?'} Go</td></tr>
      <tr><td>GPU</td><td class="num">${sys.gpu ? `${sys.gpu.name} (${sys.gpu.util_pct}%, ${Math.round(sys.gpu.vram_used_mb)} Mo VRAM)` : '—'}</td></tr>
      <tr><td>Sessions tmux actives</td><td class="num">${(sys.tmux||[]).map(t=>`<span class="pill">${t}</span>`).join('')}</td></tr>
    </table>
  `;

  // TAB 2: DeepSeek waves
  document.getElementById('ds-total-sub').textContent = `Total: $${(ds.total_spent_usd||0).toFixed(4)} · ${(ds.total_kept||0).toLocaleString()} blocs retenus`;
  document.getElementById('ds-waves-body').innerHTML = Object.entries(ds.by_mode || {}).map(([k, v]) => {
    const yieldPct = v.items ? ((v.kept / v.items) * 100).toFixed(1) : '0.0';
    return `<tr>
      <td><code>${k}</code></td>
      <td class="num">${v.items.toLocaleString()}</td>
      <td class="num" style="color:var(--green)"><b>${v.kept.toLocaleString()}</b></td>
      <td class="num sub">${v.skipped.toLocaleString()}</td>
      <td class="num">${yieldPct}%</td>
      <td class="num"><b>$${v.spent_usd.toFixed(3)}</b></td>
      <td class="num sub">$${v.usd_per_1k.toFixed(2)}</td>
    </tr>`;
  }).join('');

  renderCuratedSources();

  // Raw sources table + populate browser bucket dropdown
  const sel = document.getElementById('browse-bucket');
  const existingVals = new Set(Array.from(sel.options).map(o => o.value));
  st.sources.forEach(s => {
    const v = 'raw:' + s.name;
    if (!existingVals.has(v)) {
      const opt = document.createElement('option');
      opt.value = v;
      opt.textContent = 'Raw · ' + s.name;
      sel.appendChild(opt);
    }
  });
  document.getElementById('raw-sources-body').innerHTML = st.sources.map(s => {
    const bCls = s.status === 'running' ? 'b-run' : (s.status === 'done' ? 'b-done' : 'b-wait');
    return `<tr>
      <td><code>${s.name}</code></td>
      <td class="sub">${s.stage}</td>
      <td><span class="badge ${bCls}">${s.status.toUpperCase()}</span></td>
      <td class="num">${s.records.toLocaleString()}</td>
      <td class="num"><b>${fmtTok(s.est_tokens)}</b></td>
      <td class="num sub">${s.shards}</td>
      <td class="num">${s.compressed_mb.toFixed(1)}</td>
      <td><button class="btn-sec" style="padding:3px 8px;font-size:11px" onclick="jumpBrowse('raw:${s.name}')">Inspecter</button></td>
    </tr>`;
  }).join('');

  // TAB 3: Cold Memory stats
  document.getElementById('cold-kpis').innerHTML = `
    <div class="card"><div class="kpi-label">Blocs froids indexés</div><div class="kpi-val">${(cm.blocks||0).toLocaleString()}</div><div class="kpi-sub">${fmtTok(cm.est_tokens||0)} tokens haute densité</div></div>
    <div class="card"><div class="kpi-label">Blocs vérifiés (compile/allclose/exec)</div><div class="kpi-val" style="color:var(--green)">${(cm.verified_blocks||0).toLocaleString()}</div><div class="kpi-sub">${cm.blocks ? ((cm.verified_blocks/cm.blocks)*100).toFixed(1) : 0}% du total Cold Memory</div></div>
    <div class="card"><div class="kpi-label">Index SQLite FTS5 + N-grams</div><div class="kpi-val">${cm.db_mb||0} Mo</div><div class="kpi-sub"><code>ngram_pattern_index.sqlite</code> (~10 ms/requête)</div></div>
  `;
  const maxCD = Math.max(...(cm.by_domain||[]).map(x => x.count), 1);
  document.getElementById('cold-dom-bars').innerHTML = (cm.by_domain||[]).map(x => `
    <div class="h-bar-row">
      <div><code style="cursor:pointer" onclick="document.getElementById('cold-domain').value='${x.domain}';searchCold()">${x.domain}</code></div>
      <div class="bar-bg" style="margin:0;height:10px"><div class="bar-fill bar-pink" style="width:${(x.count/maxCD)*100}%"></div></div>
      <div class="num"><b>${x.count.toLocaleString()}</b></div>
      <div class="num sub">${fmtTok(x.est_tokens)}</div>
    </div>
  `).join('');
  document.getElementById('cold-kind-pills').innerHTML = '<span class="kpi-label" style="margin-right:6px">Par type:</span>' + (cm.by_kind||[]).map(
    k => `<span class="pill">${k.kind}: <b>${k.count.toLocaleString()}</b> (${fmtTok(k.est_tokens)})</span>`
  ).join('');

  const maxP = Math.max(...(cm.top_patterns||[]).map(x => x.count), 1);
  document.getElementById('cold-pattern-bars').innerHTML = (cm.top_patterns||[]).map(p => `
    <div class="h-bar-row" style="cursor:pointer" onclick="document.getElementById('cold-pattern').value='${p.pattern}';document.getElementById('cold-q').value='';searchCold()">
      <div><code>${p.pattern}</code></div>
      <div class="bar-bg" style="margin:0;height:9px"><div class="bar-fill bar-green" style="width:${(p.count/maxP)*100}%"></div></div>
      <div class="num"><b>${p.count.toLocaleString()}</b></div>
      <div class="num sub">${cm.blocks ? ((p.count/cm.blocks)*100).toFixed(1)+'%' : ''}</div>
    </div>
  `).join('');

  // TAB 5: Workers
  document.getElementById('sys-workers').innerHTML = (st.workers.length ? `
    <table>
      <thead><tr><th>PID</th><th>CPU</th><th>RAM</th><th>Durée</th><th>Commande</th></tr></thead>
      <tbody>${st.workers.map(w => `<tr><td>${w.pid}</td><td>${w.cpu_pct}%</td><td>${w.mem_pct}%</td><td>${w.elapsed}</td><td><code>${esc(w.cmd)}</code></td></tr>`).join('')}</tbody>
    </table>
  ` : '<div class="sub">Aucun worker de collecte en cours — le build complet est terminé ✅</div>')
  + `<div style="margin-top:14px"><div class="kpi-label">Sessions tmux</div><div style="margin-top:6px">${(sys.tmux||[]).map(t=>`<span class="pill">${t}</span>`).join('')}</div></div>`;
}

function renderCuratedSources() {
  if (!lastStatus || !lastStatus.manifest || !lastStatus.manifest.by_source) return;
  const q = (document.getElementById('src-filter').value || '').toLowerCase();
  const entries = Object.entries(lastStatus.manifest.by_source);
  const totTok = entries.reduce((a, [,v]) => a + v.est_tokens, 0) || 1;
  const filtered = entries.filter(([k]) => !q || k.toLowerCase().includes(q));
  document.getElementById('curated-sources-body').innerHTML = filtered.map(([k, v], idx) => `
    <tr>
      <td class="sub">${idx+1}</td>
      <td><code>${esc(k)}</code></td>
      <td class="num">${v.records.toLocaleString()}</td>
      <td class="num"><b>${fmtTok(v.est_tokens)}</b></td>
      <td class="num sub">${((v.est_tokens/totTok)*100).toFixed(2)}%</td>
      <td class="num sub">${Math.round(v.est_tokens/Math.max(1,v.records)).toLocaleString()}</td>
    </tr>
  `).join('');
}

function jumpBrowse(bucket) {
  document.getElementById('browse-bucket').value = bucket;
  browseIdx = 0;
  switchTab('browser', document.querySelectorAll('.tab')[3]);
  loadBrowse(false);
}

async function loadBrowse(randomize) {
  const bucket = document.getElementById('browse-bucket').value;
  const res = await fetch(`/api/browse?bucket=${encodeURIComponent(bucket)}&idx=${browseIdx}&rand=${randomize ? 1 : 0}`);
  const d = await res.json();
  if (d.error) {
    document.getElementById('browse-meta').textContent = 'Erreur: ' + d.error;
    document.getElementById('browse-text').textContent = d.error;
    return;
  }
  browseIdx = d.index || 0;
  document.getElementById('browse-meta').textContent = `${d.shard} #${d.index} · ${d.source} · ~${(d.est_tokens||0).toLocaleString()} tok · licence: ${d.license}`;
  document.getElementById('browse-pills').innerHTML =
    `<span class="badge b-purp">${d.stage}</span> <span class="badge b-run">${d.domain}</span> <span class="badge ${d.verified ? 'b-done' : 'b-wait'}">${d.verified ? 'vérifié' : d.kind}</span> ` +
    (d.patterns||[]).map(p => `<span class="pill">${p}</span>`).join('');
  document.getElementById('browse-text').textContent = d.text || '';
}

function resetColdSearch() {
  document.getElementById('cold-q').value = '';
  document.getElementById('cold-domain').value = '';
  document.getElementById('cold-pattern').value = '';
  document.getElementById('cold-verified').checked = false;
  searchCold();
}

async function searchCold() {
  const q = document.getElementById('cold-q').value;
  const dom = document.getElementById('cold-domain').value;
  const pat = document.getElementById('cold-pattern').value;
  const ver = document.getElementById('cold-verified').checked ? 1 : 0;
  const res = await fetch(`/api/cold_search?q=${encodeURIComponent(q)}&domain=${encodeURIComponent(dom)}&pattern=${encodeURIComponent(pat)}&verified=${ver}&limit=12`);
  const items = await res.json();
  document.getElementById('cold-results').innerHTML = items.map(it => `
    <div style="border:1px solid var(--border);border-radius:10px;padding:12px;margin-bottom:10px;background:var(--panel2)">
      <div class="row" style="justify-content:space-between">
        <div><b><code>${esc(it.id)}</code></b> <span class="badge b-run">${esc(it.domain)}</span> <span class="badge ${it.verified ? 'b-done' : 'b-wait'}">${it.verified ? '✅ vérifié' : esc(it.kind)}</span></div>
        <span class="sub">${esc(it.source)} · ~${(it.est_tokens||0).toLocaleString()} tok</span>
      </div>
      <div style="margin:6px 0">${(it.patterns||[]).map(p=>`<span class="pill" onclick="document.getElementById('cold-pattern').value='${p}';searchCold()">${p}</span>`).join('')}</div>
      <pre style="max-height:220px">${esc(it.preview||'')}</pre>
    </div>
  `).join('') || '<div class="sub">Aucun bloc correspondant.</div>';
}

function renderLogs() {
  const sel = document.getElementById('log-select');
  const prev = sel.value;
  const names = Object.keys(cachedLogs);
  if (!names.length) return;
  if (sel.options.length !== names.length) {
    sel.innerHTML = names.map(n => `<option value="${n}">${n}</option>`).join('');
    if (prev && names.includes(prev)) sel.value = prev;
    else if (names.includes('finalize.log')) sel.value = 'finalize.log';
  }
  renderSelectedLog();
}

function renderSelectedLog() {
  const k = document.getElementById('log-select').value;
  document.getElementById('log-box').textContent = cachedLogs[k] || 'Log vide.';
}

refreshAll();
searchCold();
setInterval(refreshAll, 5000);
</script>
</body>
</html>
"""


def make_handler(data_root: Path) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, obj: Any, status: int = 200) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            if parsed.path in ("/", "/index.html"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if parsed.path == "/api/status":
                self._send_json(build_status(data_root))
                return
            if parsed.path == "/api/logs":
                self._send_json(read_logs(data_root))
                return
            if parsed.path == "/api/cold_search":
                self._send_json(
                    cold_search(
                        data_root,
                        query=qs.get("q", [""])[0],
                        domain=qs.get("domain", [""])[0],
                        pattern=qs.get("pattern", [""])[0],
                        verified_only=(qs.get("verified", ["0"])[0] == "1"),
                        limit=min(30, int(qs.get("limit", ["10"])[0])),
                    )
                )
                return
            if parsed.path == "/api/browse":
                self._send_json(
                    browse_dataset(
                        data_root,
                        bucket=qs.get("bucket", ["curated:stage3"])[0],
                        index=int(qs.get("idx", ["0"])[0]),
                        randomize=(qs.get("rand", ["0"])[0] == "1"),
                    )
                )
                return
            self.send_error(HTTPStatus.NOT_FOUND)

    return Handler


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Live Dataset 5B Observatory & Cold Memory Dashboard.")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8777)
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), make_handler(args.data_root))
    print(f"[dashboard] Live at http://localhost:{args.port} (data_root={args.data_root})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
