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


def run_sql_file(conn, sql_path: Path, consume_results: bool = False) -> List[List[tuple]]:
    sql_text = sql_path.read_text(encoding="utf-8")
    batches = split_tsql_batches(sql_text)
    print(f"[RUN] {sql_path.name} ({len(batches)} batches)")
    result_sets: List[List[tuple]] = []
    with conn.cursor() as cur:
        for batch in batches:
            cur.execute(batch)
            if consume_results:
                while True:
                    if cur.description is not None:
                        result_sets.append(cur.fetchall())
                    if not cur.nextset():
                        break
    return result_sets


def main() -> int:
    parser = argparse.ArgumentParser(description="Initialize DDI_CDSS on SQL Server 2022.")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--max-wait", type=int, default=90)
    args = parser.parse_args()

    host = os.environ.get("DB_HOST", "mssql")
    port = int(os.environ.get("DB_PORT", "1433"))
    database = os.environ.get("DB_NAME", "DDI_CDSS")
    user = os.environ.get("DB_USER", "sa")
    # Default password is for local Docker/Codespaces academic demo ONLY — do not reuse on public servers.
    password = os.environ.get("DB_PASS", "DdiCdss@2026!")

    if database != "DDI_CDSS":
        print(
            f"[WARN] DB_NAME={database!r} differs from 'DDI_CDSS', but SQL scripts in sql/01..04 "
            "explicitly create/use database 'DDI_CDSS'. Falling back to 'DDI_CDSS' for initialization."
        )
        database = "DDI_CDSS"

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

    # 2. Run 02..04 on DDI_CDSS (draining & verifying outputs from 04_verify_queries.sql)
    with _connect(host, port, user, password, database) as conn:
        for name in ("02_seed_data.sql", "03_views_procs.sql"):
            run_sql_file(conn, SQL_DIR / name)

        verify_sets = run_sql_file(conn, SQL_DIR / "04_verify_queries.sql", consume_results=True)
        print(f"[OK] 04_verify_queries.sql executed cleanly ({len(verify_sets)} result sets verified).")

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
            counts = dict(cur.fetchall())
            print("\nRow counts:")
            for tbl, cnt in counts.items():
                print(f"  - {tbl}: {cnt}")

            expected = {
                "Drugs": 34,
                "DrugAliases": 43,
                "DrugRules_DDI": 3,
                "DDI_LabeledPairs": 561,
                "vw_DDI_Pair_Features": 561,
            }
            for tbl, exp in expected.items():
                if counts.get(tbl) != exp:
                    raise RuntimeError(f"Verification failed: {tbl} count={counts.get(tbl)}, expected {exp}")

            cur.execute("SELECT COUNT(*) FROM dbo.Drugs WHERE generic_name LIKE '%metformin%'")
            if cur.fetchone()[0] != 0:
                raise RuntimeError("Verification failed: unexpected 'metformin' row in dbo.Drugs")

            cur.execute(
                """
                SELECT pair_id, bleeding_risk_score_sum, pk_cyp2c9_inh_sub
                FROM dbo.fn_GetPairFeatures(N'warfarin', N'ibuprofen')
                UNION ALL
                SELECT pair_id, bleeding_risk_score_sum, pk_cyp2c9_inh_sub
                FROM dbo.fn_GetPairFeatures(N'ibuprofen', N'warfarin')
                """
            )
            sym_rows = cur.fetchall()
            if len(sym_rows) != 2 or sym_rows[0] != sym_rows[1]:
                raise RuntimeError(f"Verification failed: fn_GetPairFeatures symmetry check got {sym_rows}")
            print("[OK] All post-init verification assertions passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
