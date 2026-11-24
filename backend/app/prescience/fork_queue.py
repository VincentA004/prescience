"""Durable leases and idempotent result commits for independent policy forks."""

import json
import secrets
import sqlite3
import time
from contextlib import closing
from pathlib import Path

from .round_journal import canonical, fingerprint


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

    def submit(self, payload: dict, *, max_attempts: int = 3) -> str:
        if type(max_attempts) is not int or not 1 <= max_attempts <= 10:
            raise ValueError("max_attempts must be between 1 and 10")
        job_id = fingerprint(payload)
        with closing(self._connect()) as db:
            db.execute("INSERT OR IGNORE INTO fork_job (id,payload,state,max_attempts) VALUES (?,?,'ready',?)",
                       (job_id, canonical(payload), max_attempts))
        return job_id

    def claim(self, worker: str, seconds: float, *, now: float | None = None) -> dict | None:
        if not isinstance(worker, str) or not worker or len(worker) > 128 or not 0.1 <= seconds <= 600:
            raise ValueError("Claim requires a worker name and a lease from 0.1 to 600 seconds")
        now = time.time() if now is None else now
        token = secrets.token_hex(16)
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("""UPDATE fork_job SET state='failed', error='Lease expired at retry limit'
                          WHERE state='leased' AND lease_until <= ? AND attempts >= max_attempts""", (now,))
            row = db.execute("""SELECT id,payload,attempts FROM fork_job WHERE state='ready'
                               OR (state='leased' AND lease_until <= ?) ORDER BY rowid LIMIT 1""", (now,)).fetchone()
            if row is None:
                return None
            db.execute("""UPDATE fork_job SET state='leased', attempts=attempts+1, worker=?, token=?, lease_until=?
                          WHERE id=?""", (worker, token, now + seconds, row["id"]))
        return {"id": row["id"], "payload": json.loads(row["payload"]), "attempt": row["attempts"] + 1, "token": token}

    def finish(self, job_id: str, token: str, *, result: dict | None = None, error: str | None = None,
               now: float | None = None) -> bool:
        if (result is None) == (error is None):
            raise ValueError("A completion needs a result or an error")
        now = time.time() if now is None else now
        encoded = canonical(result) if result is not None else None
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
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
        with closing(self._connect()) as db:
            row = db.execute("SELECT id,state,attempts,worker,result,error FROM fork_job WHERE id=?", (job_id,)).fetchone()
        if row is None:
            return None
        status = dict(row)
        if status["result"] is not None:
            status["result"] = json.loads(status["result"])
        return status
