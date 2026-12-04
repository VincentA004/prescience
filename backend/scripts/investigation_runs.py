"""Durable studio runs made of independently verified future jobs."""

import json
import logging
import os
from threading import Event, Thread
from uuid import uuid4

from app.prescience.fork_queue import ForkQueue

LEASE_SECONDS = 8
log = logging.getLogger(__name__)


class InvestigationRuns:
    def __init__(self, path, execute, *, start_worker=True):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.queue = ForkQueue(path)
        self.execute = execute
        with self.queue.transaction() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS investigation_run (
                id TEXT PRIMARY KEY, contract TEXT NOT NULL, policy TEXT NOT NULL,
                edits TEXT NOT NULL, jobs TEXT NOT NULL
            )""")
            db.execute("CREATE INDEX IF NOT EXISTS investigation_contract ON investigation_run(contract)")
        self.stop = Event()
        self.worker = None
        if start_worker:
            self.worker = Thread(target=self._serve, name="investigation-worker", daemon=True)
            self.worker.start()

    def close(self):
        self.stop.set()
        if self.worker:
            self.worker.join()

    def submit(self, contract, policy, edits, jobs):
        run_id = uuid4().hex
        with self.queue.transaction() as db:
            job_ids = [self.queue.submit({"investigation": run_id, "world": job}, connection=db) for job in jobs]
            db.execute("INSERT INTO investigation_run VALUES (?,?,?,?,?)",
                       (run_id, contract, policy, json.dumps(edits), json.dumps(job_ids)))
        return run_id

    def status(self, contract, run_id=None):
        with self.queue.transaction(write=False) as db:
            if run_id is None:
                run = db.execute("SELECT * FROM investigation_run WHERE contract=? ORDER BY rowid DESC LIMIT 1",
                                 (contract,)).fetchone()
            else:
                run = db.execute("SELECT * FROM investigation_run WHERE contract=? AND id=?",
                                 (contract, run_id)).fetchone()
        if run is None:
            return None
        job_ids = json.loads(run["jobs"])
        rows = self.queue.status_many(job_ids)
        completed = sum(row["state"] == "done" for row in rows)
        if completed == len(rows):
            state = "done"
        elif any(row["state"] == "failed" for row in rows):
            state = "failed"
        elif completed or any(row["state"] == "leased" for row in rows):
            state = "running"
        else:
            state = "queued"
        result = {"run_id": run["id"], "contract": contract, "policy": run["policy"],
                  "edits": json.loads(run["edits"]), "state": state, "completed": completed, "total": len(rows)}
        if state == "done":
            result["futures"] = [row["result"] for row in self.queue.status_many(job_ids, include_results=True)]
        elif state == "failed":
            result["error"] = "A future exhausted its retries. Run the fork again to retry."
        return result

    def _serve(self):
        worker_name = f"studio-{os.getpid()}"
        while not self.stop.is_set():
            try:
                job = self.queue.claim(worker_name, LEASE_SECONDS)
                if job is None:
                    self.stop.wait(.15)
                    continue
                with self.queue.keep_lease(job, LEASE_SECONDS):
                    try:
                        completion = {"result": self.execute(job["payload"]["world"])}
                    except Exception as error:
                        log.exception("Investigation future %s failed", job["id"])
                        completion = {"error": f"{type(error).__name__}: {error}"}
                    self.queue.finish(job["id"], job["token"], **completion)
            except Exception:
                log.exception("Investigation queue unavailable")
                self.stop.wait(1)
