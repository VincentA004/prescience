import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Event
from types import SimpleNamespace

import pytest

from app.prescience import fork_queue
from app.prescience.fork_queue import STATUS_BATCH_LIMIT, ForkQueue


def test_renewal_extends_a_live_lease_and_fences_expired_workers(tmp_path):
    queue = ForkQueue(tmp_path / "jobs.sqlite")
    job_id = queue.submit({"case": "bank", "seed": 84})
    first = queue.claim("first", 2, now=10)

    assert not queue.renew(job_id, "wrong-token", 2, now=11)
    assert queue.renew(job_id, first["token"], 2, now=11)
    assert queue.renew(job_id, first["token"], 0.25, now=11.5)
    assert queue.claim("second", 2, now=12.99) is None
    assert not queue.renew(job_id, first["token"], 2, now=13)

    second = queue.claim("second", 2, now=13)
    assert second["id"] == job_id and second["attempt"] == 2
    assert second["payload"] == first["payload"]
    assert not queue.renew(job_id, first["token"], 2, now=13.5)
    assert not queue.finish(job_id, first["token"], result={"outcome": 0}, now=13.5)
    assert queue.finish(job_id, second["token"], result={"outcome": 1}, now=13.5)
    assert queue.finish(job_id, second["token"], result={"outcome": 1}, now=20)
    assert not queue.finish(job_id, second["token"], result={"outcome": 0}, now=20)


def test_status_many_preserves_request_order_and_can_omit_results(tmp_path):
    queue = ForkQueue(tmp_path / "jobs.sqlite")
    first = queue.submit({"seed": 1})
    second = queue.submit({"seed": 2})
    worker = queue.claim("worker", 1, now=10)
    assert queue.finish(first, worker["token"], result={"replay": [1, 2]}, now=10.5)

    unknown = "0" * 64
    progress = queue.status_many([second, unknown, first, second])
    assert [row["id"] if row else None for row in progress] == [second, None, first, second]
    assert [row["state"] if row else None for row in progress] == ["ready", None, "done", "ready"]
    assert progress[2]["result"] is None
    assert queue.status_many([first], include_results=True) == [queue.status(first)]
    assert queue.status(first)["result"] == {"replay": [1, 2]}

    with pytest.raises(ValueError, match="job IDs"):
        queue.status_many([first] * (STATUS_BATCH_LIMIT + 1))
    with pytest.raises(ValueError, match="job IDs"):
        queue.status_many(["invalid"])


def test_an_exhausted_lease_is_failed_and_cannot_be_renewed(tmp_path):
    database = tmp_path / "jobs.sqlite"
    queue = ForkQueue(database)
    job_id = queue.submit({"seed": 42}, max_attempts=1)
    first = queue.claim("lost", 1, now=10)

    reopened = ForkQueue(database)
    assert reopened.claim("replacement", 1, now=11) is None
    status = reopened.status(job_id)
    assert status["state"] == "failed" and status["attempts"] == 1
    assert status["result"] is None
    assert not reopened.renew(job_id, first["token"], 2, now=11.5)


@pytest.mark.parametrize("operation", ["renew", "finish"])
def test_lease_cannot_be_applied_with_a_time_stale_from_lock_contention(tmp_path, monkeypatch, operation):
    database = tmp_path / "jobs.sqlite"
    queue = ForkQueue(database)
    job_id = queue.submit({"seed": 11})
    lease = queue.claim("first", 1, now=10)
    attempting_write = Event()
    clock = SimpleNamespace(now=10.5)
    monkeypatch.setattr(fork_queue, "time", SimpleNamespace(time=lambda: clock.now))
    connect = queue._connect

    def traced_connection():
        db = connect()
        db.set_trace_callback(lambda statement: attempting_write.set() if statement == "BEGIN IMMEDIATE" else None)
        return db

    monkeypatch.setattr(queue, "_connect", traced_connection)
    keywords = {"seconds": 2} if operation == "renew" else {"result": {"outcome": 1}}
    with ThreadPoolExecutor(max_workers=1) as executor, closing(sqlite3.connect(database)) as blocker:
        blocker.execute("BEGIN IMMEDIATE")
        try:
            update = executor.submit(getattr(queue, operation), job_id, lease["token"], **keywords)
            assert attempting_write.wait(3)
            clock.now = 11.5
        finally:
            blocker.rollback()
        assert not update.result(timeout=3)

    replacement = queue.claim("second", 2, now=11.5)
    assert replacement["id"] == job_id and replacement["attempt"] == 2
