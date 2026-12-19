"""Run synthetic concurrent confirmations in a fresh, socket-only PostgreSQL cluster."""

import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter


def exercise(database_url: str):
    os.environ.update(PYTHON_DOTENV_DISABLED="1", DATABASE_URL=database_url)
    import ledger
    from sqlalchemy import select

    engine = ledger.configure_database(os.environ["DATABASE_URL"])
    ledger.init_db()
    jobs = []
    for i in range(32):
        owner = f"owner-{i % 4}"
        ledger.current_account.set(owner)
        session = f"session-{i}"
        draft = ledger.propose_action_service(
            session,
            "create_customer_and_transactions",
            {"name": f"Customer {i}", "items": [{"type": "GIVEN", "amount": 500}]},
        )
        jobs.append((owner, session, draft["action_id"]))

    def confirm(job):
        owner, session, identifier = job
        ledger.current_account.set("other")
        assert ledger.confirm_pending_action_service(session, identifier)["status"] == "NOT_FOUND"
        ledger.current_account.set(owner)
        return "new_balance" in ledger.confirm_pending_action_service(session, identifier)

    start = perf_counter()
    with ThreadPoolExecutor(max_workers=8) as pool:
        assert sum(pool.map(confirm, [job for job in jobs for _ in range(4)])) == 32
    for i in range(4):
        ledger.current_account.set(f"owner-{i}")
        with ledger.get_db_session() as db:
            rows = db.scalars(select(ledger.Transaction)).all()
            assert len(rows) == 8 and len({t.customer_id for t in rows}) == 8
            assert all(t.amount == 500 for t in rows)
    print(f"128 approvals, 32 writes, 4 accounts, 0 duplicates in {perf_counter() - start:.2f}s")
    engine.dispose()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="khata_pg_") as folder:
        data = str(Path(folder) / "data")
        subprocess.run(
            [
                "initdb",
                "-D",
                data,
                "-U",
                "tester",
                "--auth-local=trust",
                "--auth-host=reject",
                "--encoding=UTF8",
                "--locale=C",
            ],
            check=True,
        )
        ctl = ["pg_ctl", "-D", data, "-w"]
        subprocess.run(
            ctl + ["-l", folder + "/pg.log", "-o", f"-k {folder} -c listen_addresses=''", "start"],
            check=True,
        )
        try:
            exercise(f"postgresql+psycopg://tester@/postgres?host={folder}")
        finally:
            subprocess.run(ctl + ["stop", "-m", "fast"], check=True)
