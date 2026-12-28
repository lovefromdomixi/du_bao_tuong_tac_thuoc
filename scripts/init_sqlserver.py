"""Initialize and verify SQL Server 2022 DDI_CDSS database (for Codespaces / Docker).

Usage:
    python scripts/init_sqlserver.py               # Wait for SQL Server, run 01..04 SQL scripts
    python scripts/init_sqlserver.py --check-only  # Exit 0 if DDI_CDSS already seeded (561 pairs)
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
from pathlib import Path
from typing import List

PROJECT_DIR = Path(__file__).resolve().parent.parent
SQL_DIR = PROJECT_DIR / "sql"
GO_SPLIT_RE = re.compile(r"(?im)^\s*GO\s*(?:--.*)?$")


def split_tsql_batches(sql_text: str) -> List[str]:
    """Split a T-SQL script into executable batches on standalone GO separators."""
    batches: List[str] = []
    for chunk in GO_SPLIT_RE.split(sql_text):
        cleaned = chunk.strip()
        if cleaned:
            batches.append(cleaned)
    return batches


def _connect(host: str, port: int, user: str, password: str, database: str):
    import pymssql

    return pymssql.connect(
        server=host,
        port=port,
        user=user,
        password=password,
        database=database,
        autocommit=True,
        charset="UTF-8",
        login_timeout=10,
        timeout=60,
    )


def wait_for_sqlserver(host: str, port: int, user: str, password: str, max_wait: int = 90) -> None:
    deadline = time.time() + max_wait
    last_err: Exception | None = None
    while time.time() < deadline:
        try:
            with _connect(host, port, user, password, "master") as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT 1")
                    cur.fetchone()
            print(f"[OK] SQL Server reachable at {host}:{port}")
            return
        except Exception as exc:  # pragma: no cover - runtime retry
            last_err = exc
            print(f"[WAIT] Waiting for SQL Server at {host}:{port}... ({exc})")
            time.sleep(3)
    raise RuntimeError(f"Timed out waiting for SQL Server at {host}:{port}: {last_err}")


def check_seeded(host: str, port: int, user: str, password: str, database: str) -> bool:
    try:
        with _connect(host, port, user, password, database) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM dbo.DDI_LabeledPairs")
                pair_cnt = cur.fetchone()[0]
                cur.execute("SELECT COUNT(*) FROM dbo.vw_DDI_Pair_Features")
                vw_cnt = cur.fetchone()[0]
                return pair_cnt == 561 and vw_cnt == 561
    except Exception:
        return False


def run_sql_file(conn, sql_path: Path) -> None:
    sql_text = sql_path.read_text(encoding="utf-8")
    batches = split_tsql_batches(sql_text)
    print(f"[RUN] {sql_path.name} ({len(batches)} batches)")
    with conn.cursor() as cur:
        for batch in batches:
            cur.execute(batch)


def main() -> int:
    parser = argparse.ArgumentParser(description="Initialize DDI_CDSS on SQL Server 2022.")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--max-wait", type=int, default=90)
    args = parser.parse_args()

    host = os.environ.get("DB_HOST", "mssql")
    port = int(os.environ.get("DB_PORT", "1433"))
    database = os.environ.get("DB_NAME", "DDI_CDSS")
    user = os.environ.get("DB_USER", "sa")
    password = os.environ.get("DB_PASS", "DdiCdss@2026!")

    wait_for_sqlserver(host, port, user, password, max_wait=args.max_wait)

    if args.check_only:
        if check_seeded(host, port, user, password, database):
            print(f"[OK] Database '{database}' is already initialized (561 pairs + view ready).")
            return 0
        print(f"[INFO] Database '{database}' is not initialized yet.")
        return 1

    # 1. Run 01_schema.sql on master (creates DDI_CDSS if missing & builds tables)
    with _connect(host, port, user, password, "master") as conn:
        run_sql_file(conn, SQL_DIR / "01_schema.sql")

    # 2. Run 02..04 on DDI_CDSS
    with _connect(host, port, user, password, database) as conn:
        for name in ("02_seed_data.sql", "03_views_procs.sql", "04_verify_queries.sql"):
            run_sql_file(conn, SQL_DIR / name)

        with conn.cursor() as cur:
            cur.execute("SELECT @@VERSION")
            print("\nSQL Server Version:\n", cur.fetchone()[0].splitlines()[0])
            cur.execute(
                """
                SELECT 'Drugs', COUNT(*) FROM dbo.Drugs
                UNION ALL SELECT 'DrugAliases', COUNT(*) FROM dbo.DrugAliases
                UNION ALL SELECT 'DrugRules_DDI', COUNT(*) FROM dbo.DrugRules_DDI
                UNION ALL SELECT 'DDI_LabeledPairs', COUNT(*) FROM dbo.DDI_LabeledPairs
                UNION ALL SELECT 'vw_DDI_Pair_Features', COUNT(*) FROM dbo.vw_DDI_Pair_Features
                UNION ALL SELECT 'InteractionLogs', COUNT(*) FROM dbo.InteractionLogs
                """
            )
            print("\nRow counts:")
            for tbl, cnt in cur.fetchall():
                print(f"  - {tbl}: {cnt}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
