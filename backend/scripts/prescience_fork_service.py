"""Run the trusted-network policy-fork coordinator or a stateless worker."""

import argparse
import hmac
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx

# Fork workers run without loading the MiroFish web application.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from prescience.fork_queue import ForkQueue
from prescience.policy_fork import execute_fork


def serve(queue: ForkQueue, bind: str, port: int):
    token = os.environ.get("PRESCIENCE_FORK_TOKEN", "")
    if bind not in {"127.0.0.1", "localhost"} and not token:
        raise ValueError("Set PRESCIENCE_FORK_TOKEN when binding outside loopback")

    class Handler(BaseHTTPRequestHandler):
        def _reply(self, status, value):
            body = json.dumps(value, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _authorized(self):
            if not token or hmac.compare_digest(self.headers.get("Authorization", "").encode(), f"Bearer {token}".encode()):
                return True
            self._reply(401, {"error": "Unauthorized"})
            return False

        def do_GET(self):
            if not self._authorized():
                return
            row = queue.status(self.path.removeprefix("/jobs/")) if self.path.startswith("/jobs/") else None
            self._reply(200 if row else 404, row)

        def do_POST(self):
            if not self._authorized():
                return
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 1 <= size <= 4_000_000:
                    raise ValueError("Invalid request size")
                body = json.loads(self.rfile.read(size))
                if self.path == "/jobs":
                    self._reply(201, {"id": queue.submit(body["payload"])})
                elif self.path == "/claim":
                    self._reply(200, queue.claim(body["worker"], body["lease_seconds"]))
                elif self.path == "/finish":
                    applied = queue.finish(body["id"], body["token"], result=body.get("result"), error=body.get("error"))
                    self._reply(200 if applied else 409, {"applied": applied})
                else:
                    self._reply(404, None)
            except (TypeError, ValueError, KeyError) as error:
                self._reply(400, {"error": str(error)})

    with ThreadingHTTPServer((bind, port), Handler) as server:
        print(f"Prescience fork coordinator on {bind}:{server.server_port}", flush=True)
        server.serve_forever()


def worker(endpoint: str, name: str, lease: float, once: bool):
    token = os.environ.get("PRESCIENCE_FORK_TOKEN", "")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    with httpx.Client(base_url=endpoint, timeout=20, trust_env=False, headers=headers) as client:
        while True:
            row = client.post("/claim", json={"worker": name, "lease_seconds": lease}).raise_for_status().json()
            if row:
                completion = {"id": row["id"], "token": row["token"]}
                try:
                    completion["result"] = execute_fork(row["payload"])
                except (KeyError, ValueError, TypeError) as error:
                    completion["error"] = f"{type(error).__name__}: {error}"
                try:
                    response = client.post("/finish", json=completion)
                except httpx.TransportError:
                    response = client.post("/finish", json=completion)
                if response.status_code != 409:
                    response.raise_for_status()
            if once:
                return
            if row is None:
                time.sleep(0.5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    server = commands.add_parser("serve")
    server.add_argument("--db", required=True, type=Path)
    server.add_argument("--bind", default="127.0.0.1")
    server.add_argument("--port", type=int, default=8787)
    client = commands.add_parser("worker")
    client.add_argument("--endpoint", default="http://127.0.0.1:8787")
    client.add_argument("--name", required=True)
    client.add_argument("--lease-seconds", type=float, default=30)
    client.add_argument("--once", action="store_true")
    args = parser.parse_args()
    if args.command == "serve":
        serve(ForkQueue(args.db), args.bind, args.port)
    else:
        worker(args.endpoint, args.name, args.lease_seconds, args.once)
