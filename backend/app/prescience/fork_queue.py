"""Durable leases and idempotent result commits for independent forks."""

import json
import re
import secrets
import sqlite3
import time
from contextlib import closing, contextmanager
from pathlib import Path
from threading import Event, Thread

from .round_journal import canonical, fingerprint

STATUS_BATCH_LIMIT = 256
JOB_ID = re.compile(r"[0-9a-f]{64}")


def _lease_duration(seconds: float) -> None:
    if type(seconds) not in (int, float) or not 0.1 <= seconds <= 600:
        raise ValueError("A lease must be between 0.1 and 600 seconds")


class ForkQueue:
    def __init__(self, path: Path):
        self.path = path
        with closing(self._connect()) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS fork_job (
                    id TEXT PRIMARY KEY, payload TEXT NOT NULL, state TEXT NOT NULL,
                    attempts INTEGER NOT NULL DEFAULT 0, max_attempts INTEGER NOT NULL,
                    worker TEXT, token TEXT, lease_until REAL, result TEXT, error TEXT
                );
                CREATE INDEX IF NOT EXISTS fork_claim ON fork_job(state, lease_until);
            """)

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        db.row_factory = sqlite3.Row
        return db

    @contextmanager
    def transaction(self, *, write=True):
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db

    def submit(self, payload: dict, *, max_attempts: int = 3, connection=None) -> str:
        if not isinstance(payload, dict):
            raise ValueError("A fork job must be an object")
        if type(max_attempts) is not int or not 1 <= max_attempts <= 10:
            raise ValueError("max_attempts must be between 1 and 10")
        job_id = fingerprint(payload)
        query = "INSERT OR IGNORE INTO fork_job (id,payload,state,max_attempts) VALUES (?,?,'ready',?)"
        values = (job_id, canonical(payload), max_attempts)
        if connection is None:
            with closing(self._connect()) as db:
                db.execute(query, values)
        else:
            connection.execute(query, values)
        return job_id

    def claim(self, worker: str, seconds: float, *, now: float | None = None) -> dict | None:
        _lease_duration(seconds)
        if not isinstance(worker, str) or not worker or len(worker) > 128:
            raise ValueError("Claim requires a worker name of 1 to 128 characters")
        token = secrets.token_hex(16)
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            now = time.time() if now is None else now
            db.execute("""UPDATE fork_job SET state='failed', error='Lease expired at retry limit'
                          WHERE state='leased' AND lease_until <= ? AND attempts >= max_attempts""", (now,))
            row = db.execute("""SELECT id,payload,attempts FROM fork_job WHERE state='ready'
                               OR (state='leased' AND lease_until <= ?) ORDER BY rowid LIMIT 1""", (now,)).fetchone()
            if row is None:
                return None
            db.execute("""UPDATE fork_job SET state='leased', attempts=attempts+1, worker=?, token=?, lease_until=?
                          WHERE id=?""", (worker, token, now + seconds, row["id"]))
        return {"id": row["id"], "payload": json.loads(row["payload"]), "attempt": row["attempts"] + 1, "token": token}

    def renew(self, job_id: str, token: str, seconds: float, *, now: float | None = None) -> bool:
        """Extend a current lease while preserving its owner token."""
        _lease_duration(seconds)
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            now = time.time() if now is None else now
            update = db.execute("""UPDATE fork_job SET lease_until=MAX(lease_until, ?)
                                   WHERE id=? AND token=? AND state='leased' AND lease_until > ?""",
                                (now + seconds, job_id, token, now))
        return update.rowcount == 1

    @contextmanager
    def keep_lease(self, job: dict, seconds: float):
        done = Event()

        def heartbeat():
            while not done.wait(seconds / 3):
                if not self.renew(job["id"], job["token"], seconds):
                    return

        thread = Thread(target=heartbeat, daemon=True)
        thread.start()
        try:
            yield
        finally:
            done.set()
            thread.join()

    def finish(self, job_id: str, token: str, *, result: dict | None = None, error: str | None = None,
               now: float | None = None) -> bool:
        if (result is None) == (error is None):
            raise ValueError("A completion needs a result or an error")
        encoded = canonical(result) if result is not None else None
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            now = time.time() if now is None else now
            row = db.execute("SELECT * FROM fork_job WHERE id=?", (job_id,)).fetchone()
            if row is None or row["token"] != token:
                return False
            if row["state"] == "done":
                return encoded == row["result"]  # A lost HTTP acknowledgement can be retried.
            if row["state"] != "leased" or row["lease_until"] <= now:
                return False
            state = "done" if error is None else "failed" if row["attempts"] == row["max_attempts"] else "ready"
            db.execute("UPDATE fork_job SET state=?,result=?,error=? WHERE id=?", (state, encoded, error, job_id))
            return True

    def status(self, job_id: str) -> dict | None:
        if not isinstance(job_id, str) or JOB_ID.fullmatch(job_id) is None:
            return None
        return self.status_many([job_id], include_results=True)[0]

    def status_many(self, ids: list[str], *, include_results: bool = False) -> list[dict | None]:
        """Read status rows in request order from one SQLite snapshot."""
        if (not isinstance(ids, list) or not 1 <= len(ids) <= STATUS_BATCH_LIMIT
                or any(not isinstance(job_id, str) or JOB_ID.fullmatch(job_id) is None for job_id in ids)
                or type(include_results) is not bool):
            raise ValueError(f"Request 1 to {STATUS_BATCH_LIMIT} job IDs and a boolean include_results")
        placeholders = ",".join("?" for _ in ids)
        result_column = "result" if include_results else "NULL AS result"
        with closing(self._connect()) as db:
            rows = [dict(row) for row in db.execute(
                f"SELECT id,state,attempts,worker,{result_column},error FROM fork_job WHERE id IN ({placeholders})", ids,
            )]
        for row in rows:
            if row["result"] is not None:
                row["result"] = json.loads(row["result"])
        indexed = {row["id"]: row for row in rows}
        return [indexed.get(job_id) for job_id in ids]
