#!/usr/bin/env python3
"""Local SQLite Analytics MCP Server (`sql-analytics-mcp`) with 3 deterministic multi-table DBs.

Tests strict relational schema grounding, multi-table JOINs, window functions (`RANK`, `LAG`),
weighted averages, and zero column hallucination. Read-only enforced via `PRAGMA query_only=ON`.
"""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path
from typing import Any

from rsilab.mcps.base_stdio import StdioMCPServer, ToolDef

SQL_SKILL_MD = """# SQL Analytics MCP (`sql-analytics`)
Rules:
- ALWAYS inspect schemas first with `list_databases`, `list_tables`, and `describe_table` before guessing column names.
- Strict read-only SQLite 3.55 dialect (`SELECT` or `WITH ... SELECT` only; no DML/DDL).
- Use `ROUND(expr, 2)` for decimals, `NULLIF(denom, 0)` to guard divisions, and window functions (`RANK() OVER`, `LAG() OVER`) when comparing periods.
- Never invent table or column names; verify every join key via `describe_table`.
"""


def seed_analytics_databases(root_dir: Path) -> None:
    """Deterministically seed 3 rich multi-table SQLite databases inside `root_dir`."""
    root_dir.mkdir(parents=True, exist_ok=True)

    # 1. saas_metrics.db
    db1 = root_dir / "saas_metrics.db"
    if not db1.exists():
        con = sqlite3.connect(db1)
        con.executescript(
            """
            CREATE TABLE customers (
                customer_id INTEGER PRIMARY KEY,
                company TEXT NOT NULL,
                segment TEXT NOT NULL,
                country TEXT NOT NULL
            );
            CREATE TABLE subscriptions (
                sub_id INTEGER PRIMARY KEY,
                customer_id INTEGER NOT NULL REFERENCES customers(customer_id),
                plan TEXT NOT NULL,
                mrr_eur REAL NOT NULL,
                status TEXT NOT NULL
            );
            CREATE TABLE quarterly_revenue (
                quarter TEXT NOT NULL,
                customer_id INTEGER NOT NULL REFERENCES customers(customer_id),
                revenue_eur REAL NOT NULL,
                PRIMARY KEY (quarter, customer_id)
            );
            CREATE TABLE support_tickets (
                ticket_id INTEGER PRIMARY KEY,
                customer_id INTEGER NOT NULL REFERENCES customers(customer_id),
                priority TEXT NOT NULL,
                resolution_hours REAL NOT NULL,
                sla_breached INTEGER NOT NULL
            );

            INSERT INTO customers VALUES
                (1, 'NordicCloud', 'Enterprise', 'FR'),
                (2, 'AtelierK', 'SMB', 'FR'),
                (3, 'VeloData', 'Enterprise', 'DE'),
                (4, 'MedCore', 'MidMarket', 'FR'),
                (5, 'AlpinOps', 'SMB', 'CH'),
                (6, 'HeliosAI', 'Enterprise', 'NL');

            INSERT INTO subscriptions VALUES
                (101, 1, 'Enterprise', 12500.0, 'active'),
                (102, 2, 'Pro', 1800.0, 'active'),
                (103, 3, 'Enterprise', 15000.0, 'active'),
                (104, 4, 'Business', 5400.0, 'churned'),
                (105, 5, 'Pro', 2100.0, 'active'),
                (106, 6, 'Enterprise', 18200.0, 'active');

            INSERT INTO quarterly_revenue VALUES
                ('2026-Q1', 1, 35000.0), ('2026-Q2', 1, 37500.0), ('2026-Q3', 1, 37500.0), ('2026-Q4', 1, 41000.0),
                ('2026-Q1', 2,  4800.0), ('2026-Q2', 2,  5400.0), ('2026-Q3', 2,  5400.0), ('2026-Q4', 2,  6200.0),
                ('2026-Q1', 3, 42000.0), ('2026-Q2', 3, 45000.0), ('2026-Q3', 3, 45000.0), ('2026-Q4', 3, 49500.0),
                ('2026-Q1', 4, 16200.0), ('2026-Q2', 4, 16200.0), ('2026-Q3', 4, 10800.0), ('2026-Q4', 4,  5400.0),
                ('2026-Q1', 5,  6000.0), ('2026-Q2', 5,  6300.0), ('2026-Q3', 5,  6300.0), ('2026-Q4', 5,  6900.0),
                ('2026-Q1', 6, 48000.0), ('2026-Q2', 6, 51000.0), ('2026-Q3', 6, 54600.0), ('2026-Q4', 6, 61000.0);

            INSERT INTO support_tickets VALUES
                (1, 1, 'P1', 2.5, 0), (2, 1, 'P2', 11.0, 0),
                (3, 2, 'P2', 28.0, 1), (4, 3, 'P1', 6.0, 1),
                (5, 4, 'P1', 9.5, 1), (6, 4, 'P1', 12.0, 1),
                (7, 5, 'P3', 14.0, 0), (8, 6, 'P1', 1.8, 0);
            """
        )
        con.commit()
        con.close()

    # 2. clinical_trials.db (non-IT cross-domain!)
    db2 = root_dir / "clinical_trials.db"
    if not db2.exists():
        con = sqlite3.connect(db2)
        con.executescript(
            """
            CREATE TABLE trials (
                trial_id TEXT PRIMARY KEY,
                therapy TEXT NOT NULL,
                phase INTEGER NOT NULL,
                target_disease TEXT NOT NULL
            );
            CREATE TABLE cohorts (
                cohort_id INTEGER PRIMARY KEY,
                trial_id TEXT NOT NULL REFERENCES trials(trial_id),
                arm TEXT NOT NULL,
                enrolled INTEGER NOT NULL,
                responders INTEGER NOT NULL,
                severe_adverse_events INTEGER NOT NULL
            );
            INSERT INTO trials VALUES
                ('T-CRISPR-01', 'CRISPR-Cas9 Ex-Vivo', 2, 'Sickle Cell'),
                ('T-MRNA-02', 'mRNA Personalized Vaccine', 3, 'Melanoma'),
                ('T-BASE-03', 'Base Editing PCSK9', 1, 'Hypercholesterolemia');

            INSERT INTO cohorts VALUES
                (1, 'T-CRISPR-01', 'treatment', 80, 68, 4),
                (2, 'T-CRISPR-01', 'control',   80, 16, 2),
                (3, 'T-MRNA-02',   'treatment', 150, 96, 12),
                (4, 'T-MRNA-02',   'control',   150, 57, 9),
                (5, 'T-BASE-03',   'treatment', 40, 34, 1),
                (6, 'T-BASE-03',   'control',   40,  4, 0);
            """
        )
        con.commit()
        con.close()

    # 3. euro_grid.db (energy/climate cross-domain!)
    db3 = root_dir / "euro_grid.db"
    if not db3.exists():
        con = sqlite3.connect(db3)
        con.executescript(
            """
            CREATE TABLE sources (
                source_id TEXT PRIMARY KEY,
                label TEXT NOT NULL,
                gco2_per_kwh REAL NOT NULL,
                dispatchable INTEGER NOT NULL
            );
            CREATE TABLE generation_2025 (
                country TEXT NOT NULL,
                source_id TEXT NOT NULL REFERENCES sources(source_id),
                twh REAL NOT NULL,
                PRIMARY KEY (country, source_id)
            );
            INSERT INTO sources VALUES
                ('nuc', 'Nucleaire', 4.0, 1),
                ('wind', 'Eolien', 11.0, 0),
                ('solar', 'Solaire PV', 41.0, 0),
                ('hydro', 'Hydraulique', 6.0, 1),
                ('gas', 'Gaz naturel', 490.0, 1),
                ('coal', 'Charbon', 820.0, 1);

            INSERT INTO generation_2025 VALUES
                ('FR', 'nuc', 360.0), ('FR', 'hydro', 65.0), ('FR', 'wind', 50.0), ('FR', 'solar', 25.0), ('FR', 'gas', 20.0),
                ('DE', 'wind', 140.0), ('DE', 'solar', 70.0), ('DE', 'gas', 80.0), ('DE', 'coal', 110.0), ('DE', 'hydro', 20.0),
                ('ES', 'nuc', 55.0), ('ES', 'wind', 65.0), ('ES', 'solar', 55.0), ('ES', 'hydro', 35.0), ('ES', 'gas', 50.0);
            """
        )
        con.commit()
        con.close()


def _resolve_db(root: Path, db_name: str) -> Path:
    name = db_name if db_name.endswith(".db") else f"{db_name}.db"
    p = (root / name).resolve()
    if p.parent != root.resolve() or not p.exists():
        avail = sorted(f.name for f in root.glob("*.db"))
        raise FileNotFoundError(f"Unknown database `{db_name}`. Available: {avail}")
    return p


def build_sql_server(root_dir: Path, seed: bool = True) -> StdioMCPServer:
    root = root_dir.resolve()
    if seed:
        seed_analytics_databases(root)

    def h_list_dbs(_args: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        dbs = sorted(f.name for f in root.glob("*.db"))
        return (False, {"databases": dbs})

    def h_list_tables(args: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        p = _resolve_db(root, str(args["db"]))
        con = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
        try:
            rows = con.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").fetchall()
            return (False, {"db": p.name, "tables": [r[0] for r in rows]})
        finally:
            con.close()

    def h_describe(args: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        p = _resolve_db(root, str(args["db"]))
        tbl = str(args["table"])
        if not tbl.replace("_", "").isalnum():
            return (True, {"error": f"Invalid table name: {tbl}"})
        con = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
        try:
            cols = con.execute(f"PRAGMA table_info({tbl})").fetchall()
            if not cols:
                return (True, {"error": f"Table `{tbl}` not found in {p.name}"})
            schema = [{"name": c[1], "type": c[2], "pk": bool(c[5])} for c in cols]
            sample = con.execute(f"SELECT * FROM {tbl} LIMIT 3").fetchall()
            return (False, {"db": p.name, "table": tbl, "columns": schema, "sample_rows": sample})
        finally:
            con.close()

    def h_query(args: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        p = _resolve_db(root, str(args["db"]))
        sql = str(args["sql"]).strip()
        low = sql.lower().lstrip("(")
        if not (low.startswith("select") or low.startswith("with")):
            return (True, {"error": "Only read-only SELECT / WITH queries are permitted."})
        con = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
        try:
            con.execute("PRAGMA query_only = ON;")
            cur = con.execute(sql)
            cols = [d[0] for d in (cur.description or [])]
            rows = [list(r) for r in cur.fetchmany(100)]
            return (False, {"db": p.name, "columns": cols, "rows": rows, "row_count": len(rows)})
        except sqlite3.Error as exc:
            return (True, {"error": f"SQLite error: {exc}", "sql": sql})
        finally:
            con.close()

    tools = [
        ToolDef(
            name="list_databases",
            description="List available SQLite analytics databases.",
            input_schema={"type": "object", "properties": {}, "required": []},
            handler=h_list_dbs,
        ),
        ToolDef(
            name="list_tables",
            description="List all tables inside a given database.",
            input_schema={
                "type": "object",
                "properties": {"db": {"type": "string", "description": "Database filename (e.g. saas_metrics.db)"}},
                "required": ["db"],
            },
            handler=h_list_tables,
        ),
        ToolDef(
            name="describe_table",
            description="Return exact column names, types, primary keys, and 3 sample rows for a table.",
            input_schema={
                "type": "object",
                "properties": {
                    "db": {"type": "string"},
                    "table": {"type": "string"},
                },
                "required": ["db", "table"],
            },
            handler=h_describe,
        ),
        ToolDef(
            name="run_query",
            description="Execute a read-only SQLite SELECT/WITH query and return columns and rows.",
            input_schema={
                "type": "object",
                "properties": {
                    "db": {"type": "string"},
                    "sql": {"type": "string"},
                },
                "required": ["db", "sql"],
            },
            handler=h_query,
        ),
    ]
    return StdioMCPServer("sql-analytics-mcp", "0.1.0", SQL_SKILL_MD, tools)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dir", type=Path, required=True)
    p.add_argument("--no-seed", action="store_true")
    args = p.parse_args()
    build_sql_server(args.dir, seed=not args.no_seed).serve_forever()


if __name__ == "__main__":
    main()
