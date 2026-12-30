"""Trial orchestration around Code-Vision's tested atomic reservation store.

Inspect owns the agent loop and transcript. This layer owns campaign admission,
durable request identity and money; no framework retry can bypass it.
"""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import time

from code_vision.sandbox.store import Store
from code_vision.sandbox.contracts import amounts, BudgetExceeded

from .common import Invalid, LimitReached, NeedsReview, canonical, digest, integer, load_json


TERMINAL = {"completed", "failed", "budget_exhausted", "uncertain_provider_result", "deadline_exceeded"}


class Ledger:
    def __init__(self, root, config, campaign):
        self.root = Path(root)
        self.config = config
        self.campaign = campaign
        self.store = Store(self.root / "state.sqlite3")
        limit = config["limits"]
        trials = integer(config["planned_trials"], "planned trials", 1)
        episode = amounts(
            {
                "agent_calls": limit["max_requests_per_episode"],
                "code_calls": min(48, limit["max_requests_per_episode"]) * 4,
                "image_views": limit["max_image_presentations"],
                "input_tokens": min(48, limit["max_requests_per_episode"]) * limit["request_input_token_limit"],
                "output_tokens": min(48, limit["max_requests_per_episode"]) * limit["request_output_token_limit"],
                "usd_micros": limit["episode_usd_micros"],
            }
        )
        batch = {k: v * trials for k, v in episode.items()}
        batch["usd_micros"] = limit["campaign_usd_micros"]
        self.store.batch(
            campaign,
            {
                "arm": "C",
                "batch_budget": batch,
                "episode_budget": episode,
                "wall_seconds": limit["episode_wall_seconds"],
                "provider_concurrency": limit["api_concurrency"],
                "avb": config,
            },
        )
        with self.store.tx() as c:
            c.executescript("""
                CREATE TABLE IF NOT EXISTS avb_operations (
                  job TEXT NOT NULL, key TEXT NOT NULL, identity TEXT NOT NULL,
                  state TEXT NOT NULL, result TEXT,
                  PRIMARY KEY(job,key), FOREIGN KEY(job) REFERENCES jobs(id));
                CREATE TABLE IF NOT EXISTS avb_review (
                  batch TEXT PRIMARY KEY, reason TEXT NOT NULL, at REAL NOT NULL);
                CREATE TABLE IF NOT EXISTS avb_single_request (
                  job TEXT PRIMARY KEY, op_key TEXT NOT NULL,
                  FOREIGN KEY(job) REFERENCES jobs(id));
            """)

    def enqueue(self, definition):
        job = digest({"campaign": self.campaign, "definition": definition})
        self.store.enqueue(job, self.campaign, {**definition, "execution_arm": "C"})
        return job

    def row(self, job):
        with self.store.connect() as c:
            row = c.execute("SELECT * FROM jobs WHERE id=? AND batch=?", (job, self.campaign)).fetchone()
            if row is None:
                raise Invalid("Unknown trial")
            return dict(row)

    def blocked(self):
        with self.store.connect() as c:
            return bool(c.execute("SELECT blocked FROM batches WHERE id=?", (self.campaign,)).fetchone()[0])

    def block(self, reason):
        with self.store.tx() as c:
            c.execute("UPDATE batches SET blocked=1 WHERE id=?", (self.campaign,))
            c.execute("INSERT OR REPLACE INTO avb_review VALUES(?,?,?)", (self.campaign, reason, time.time()))

    def claim(self, job, owner):
        now = time.time()
        with self.store.tx() as c:
            if c.execute("SELECT blocked FROM batches WHERE id=?", (self.campaign,)).fetchone()[0]:
                raise NeedsReview("Campaign is blocked pending accounting review")
            row = c.execute("SELECT * FROM jobs WHERE id=? AND batch=?", (job, self.campaign)).fetchone()
            if row is None:
                raise Invalid("Unknown trial")
            if row["state"] in TERMINAL:
                return False
            if row["state"] == "running" and row["lease_until"] > now:
                return False
            if c.execute("SELECT 1 FROM attempts WHERE job=? AND state IN ('inflight','uncertain')", (job,)).fetchone():
                raise NeedsReview("Recover the persisted request before reclaiming a trial")
            deadline = self.config["deadline_epoch"]
            if now >= deadline or (
                row["started"] is not None and now - row["started"] >= self.config["limits"]["episode_wall_seconds"]
            ):
                c.execute("UPDATE jobs SET state='deadline_exceeded',owner=NULL,lease_until=NULL WHERE id=?", (job,))
                return False
            c.execute(
                "UPDATE jobs SET state='running',owner=?,lease_until=?,started=COALESCE(started,?) WHERE id=?",
                (owner, now + self.config["limits"]["lease_seconds"], now, job),
            )
            self.store._event(c, job, "claimed", {"owner": owner})
            return True

    def heartbeat(self, job, owner):
        return self.store.heartbeat(job, owner, self.config["limits"]["lease_seconds"])

    def check_active(self, job, owner):
        row = self.row(job)
        if row["state"] != "running" or row["owner"] != owner or row["lease_until"] < time.time():
            raise NeedsReview("Trial lease was lost")
        if self.blocked():
            raise NeedsReview("Campaign is blocked")
        if time.time() >= self.config["deadline_epoch"]:
            raise LimitReached("Campaign deadline reached")
        if time.time() - row["started"] >= self.config["limits"]["episode_wall_seconds"]:
            raise LimitReached("Trial wall-clock budget reached")

    def attempt(self, job, key):
        with self.store.connect() as c:
            r = c.execute("SELECT * FROM attempts WHERE job=? AND op_key=?", (job, key)).fetchone()
            return dict(r) if r else None

    def reserve_model(self, job, owner, key, usage):
        old = self.attempt(job, key)
        if old:
            return old
        self.check_active(job, owner)
        definition = json.loads(self.row(job)["definition"])
        if definition["arm"] == "one_pass":
            with self.store.tx() as c:
                first = c.execute("SELECT op_key FROM avb_single_request WHERE job=?", (job,)).fetchone()
                if first and first[0] != key:
                    raise LimitReached("One-pass arm permits one model request")
                c.execute("INSERT OR IGNORE INTO avb_single_request VALUES(?,?)", (job, key))
        try:
            return self.store.reserve(job, owner, key, "model", usage)
        except BudgetExceeded as error:
            raise LimitReached(str(error)) from error

    def recent_tokens_and_requests(self):
        with self.store.connect() as c:
            rows = c.execute(
                """SELECT reserve,actual FROM attempts JOIN jobs ON jobs.id=attempts.job
                WHERE jobs.batch=? AND attempts.kind='model' AND attempts.created>?""",
                (self.campaign, time.time() - 60),
            ).fetchall()
        reserves = [json.loads(r[1] if r[1] is not None else r[0]) for r in rows]
        return sum(x["input_tokens"] + x["output_tokens"] for x in reserves), len(rows)

    def complete_model(self, attempt, result, actual):
        exceeded = self.store.finish_attempt(attempt["id"], result, actual)
        if exceeded:
            self.block("Provider usage exceeded its reservation")
        return exceeded

    def uncertain(self, attempt, reason):
        # Block the whole campaign in the same transaction as the uncertain marker.
        with self.store.tx() as c:
            current = c.execute("SELECT state FROM attempts WHERE id=?", (attempt["id"],)).fetchone()
            if current is None or current["state"] not in {"inflight", "uncertain"}:
                raise Invalid("A terminal request cannot be reopened as uncertain")
            c.execute("UPDATE attempts SET state='uncertain' WHERE id=? AND state='inflight'", (attempt["id"],))
            c.execute(
                "UPDATE jobs SET state='uncertain_provider_result',owner=NULL,lease_until=NULL,detail=? WHERE id=?",
                (reason, attempt["job"]),
            )
            c.execute("UPDATE batches SET blocked=1 WHERE id=?", (self.campaign,))
            c.execute("INSERT OR REPLACE INTO avb_review VALUES(?,?,?)", (self.campaign, reason, time.time()))
            self.store._event(c, attempt["job"], "uncertain", {"attempt": attempt["id"], "reason": reason})

    def recover_receipt(self, attempt, result, actual):
        """Only a validated, already persisted response can settle an unknown request."""
        if attempt["state"] == "uncertain":
            with self.store.tx() as c:
                c.execute("UPDATE attempts SET state='inflight' WHERE id=? AND state='uncertain'", (attempt["id"],))
        return self.complete_model(attempt, result, actual)

    def release_recovered_jobs(self):
        """Recovery clears accounting blocks, never a model identity or tariff block."""
        with self.store.tx() as c:
            unresolved = c.execute(
                "SELECT 1 FROM attempts JOIN jobs ON jobs.id=attempts.job WHERE jobs.batch=? AND attempts.state IN ('inflight','uncertain')",
                (self.campaign,),
            ).fetchone()
            reason = c.execute("SELECT reason FROM avb_review WHERE batch=?", (self.campaign,)).fetchone()
            if unresolved or (reason and not reason[0].startswith("Accounting:")):
                return False
            c.execute("UPDATE batches SET blocked=0 WHERE id=?", (self.campaign,))
            c.execute("DELETE FROM avb_review WHERE batch=?", (self.campaign,))
            c.execute(
                "UPDATE jobs SET state='queued',owner=NULL,lease_until=NULL,detail=NULL WHERE batch=? AND state='uncertain_provider_result'",
                (self.campaign,),
            )
            return True

    def operation(self, job, key, identity):
        with self.store.tx() as c:
            old = c.execute("SELECT * FROM avb_operations WHERE job=? AND key=?", (job, key)).fetchone()
            if old and old["identity"] != identity:
                raise Invalid("Tool replay identity changed")
            if old:
                return dict(old)
            if key.startswith("execute:"):
                count = c.execute(
                    "SELECT COUNT(*) FROM avb_operations WHERE job=? AND key LIKE 'execute:%'", (job,)
                ).fetchone()[0]
                if count >= min(48, self.config["limits"]["max_requests_per_episode"]) * 4:
                    raise LimitReached("Code tool operation limit reached")
            c.execute("INSERT INTO avb_operations VALUES(?,?,?,'prepared',NULL)", (job, key, identity))
            return {"job": job, "key": key, "identity": identity, "state": "prepared", "result": None}

    def complete_operation(self, job, key, result):
        text = canonical(result)
        with self.store.tx() as c:
            old = c.execute("SELECT result,state FROM avb_operations WHERE job=? AND key=?", (job, key)).fetchone()
            if not old:
                raise Invalid("Unregistered operation")
            if old["state"] == "done" and old["result"] != text:
                raise Invalid("Completed operation cannot change")
            c.execute("UPDATE avb_operations SET state='done',result=? WHERE job=? AND key=?", (text, job, key))
            self.store._event(c, job, "tool_finished", {"key": key})

    def finish(self, job, owner, state, result=None, detail=None):
        if state not in TERMINAL:
            raise Invalid("Invalid terminal state")
        return self.store.finish_job(job, owner, state, detail=detail, result=result)

    def summary(self):
        rows = self.store.jobs(self.campaign)
        counts = {}
        for row in rows:
            counts[row["state"]] = counts.get(row["state"], 0) + 1
        with self.store.connect() as c:
            pending = c.execute(
                """SELECT COUNT(*) FROM attempts JOIN jobs ON attempts.job=jobs.id
                WHERE jobs.batch=? AND attempts.state IN ('inflight','uncertain')""",
                (self.campaign,),
            ).fetchone()[0]
            reason = c.execute("SELECT reason FROM avb_review WHERE batch=?", (self.campaign,)).fetchone()
        with self.store.connect() as c:
            codes = c.execute(
                "SELECT COUNT(*) FROM avb_operations JOIN jobs ON avb_operations.job=jobs.id WHERE jobs.batch=? AND avb_operations.key LIKE 'execute:%'",
                (self.campaign,),
            ).fetchone()[0]
        usage = self.store.usage(self.campaign)
        usage["code_calls"] = codes
        return {
            "campaign": self.campaign,
            "mode": self.config["mode"],
            "trials": len(rows),
            "states": counts,
            "usage": usage,
            "unresolved_requests": pending,
            "needs_review": self.blocked(),
            "review_reason": reason[0] if reason else None,
            "code_execution": self.code_execution(),
        }

    def job_usage(self, job):
        usage = self.store.job_usage(job)
        with self.store.connect() as c:
            usage["code_calls"] = c.execute(
                "SELECT COUNT(*) FROM avb_operations WHERE job=? AND key LIKE 'execute:%'", (job,)
            ).fetchone()[0]
        return usage

    def code_execution(self, job=None):
        trials = self.root / "trials"
        pattern = "code-executions/*/request.json" if job else "*/code-executions/*/request.json"
        directory = trials / job if job else trials
        started, completed, wall = 0, 0, 0.0
        for request in directory.glob(pattern):
            started += 1
            result = request.parent / "result.json"
            if result.is_file():
                completed += 1
                wall += load_json(result)["wall_seconds"]
        return {
            "invocation_intents": started,
            "completed_receipts": completed,
            "unresolved_invocations": started - completed,
            "recorded_wall_seconds": round(wall, 6),
        }

    def backup(self, destination):
        destination = Path(destination)
        if destination.exists():
            raise Invalid("Backup destination already exists")
        destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with self.store.connect() as source, sqlite3.connect(destination) as target:
            source.backup(target)
        destination.chmod(0o600)
