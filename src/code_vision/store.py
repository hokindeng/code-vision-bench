"""SQLite leases, event journal and atomic resource reservations."""
from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3
import time
import uuid

from .contracts import (RESOURCES, BudgetExceeded, ContractError, ResourceBusy,
                        amounts, canonical, episode_limits)


class Connection(sqlite3.Connection):
    def __exit__(self, *args):
        try:
            return super().__exit__(*args)
        finally:
            self.close()


class Store:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as c:
            c.execute("PRAGMA journal_mode=WAL")
            c.executescript("""
                CREATE TABLE IF NOT EXISTS batches (
                  id TEXT PRIMARY KEY, config TEXT NOT NULL, limits TEXT NOT NULL,
                  blocked INTEGER NOT NULL DEFAULT 0);
                CREATE TABLE IF NOT EXISTS jobs (
                  id TEXT PRIMARY KEY, batch TEXT NOT NULL, definition TEXT NOT NULL,
                  state TEXT NOT NULL, owner TEXT, lease_until REAL, started REAL,
                  detail TEXT, result TEXT, FOREIGN KEY(batch) REFERENCES batches(id));
                CREATE TABLE IF NOT EXISTS attempts (
                  id TEXT PRIMARY KEY, job TEXT NOT NULL, op_key TEXT NOT NULL,
                  kind TEXT NOT NULL, state TEXT NOT NULL, reserve TEXT NOT NULL,
                  actual TEXT, result TEXT, created REAL NOT NULL,
                  UNIQUE(job,op_key), FOREIGN KEY(job) REFERENCES jobs(id));
                CREATE TABLE IF NOT EXISTS events (
                  seq INTEGER PRIMARY KEY AUTOINCREMENT, job TEXT NOT NULL,
                  kind TEXT NOT NULL, payload TEXT NOT NULL, at REAL NOT NULL);
                CREATE TABLE IF NOT EXISTS continuations (
                  job TEXT PRIMARY KEY, source_signature TEXT NOT NULL, source_job TEXT NOT NULL,
                  prior_active_seconds REAL NOT NULL, FOREIGN KEY(job) REFERENCES jobs(id));
            """)
        self.path.chmod(0o600)

    def connect(self):
        c = sqlite3.connect(self.path, timeout=30, isolation_level=None, factory=Connection)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA foreign_keys=ON")
        c.execute("PRAGMA synchronous=FULL")
        return c

    @contextmanager
    def tx(self):
        c = self.connect()
        try:
            c.execute("BEGIN IMMEDIATE")
            yield c
            c.commit()
        except BaseException:
            c.rollback()
            raise
        finally:
            c.close()

    @staticmethod
    def _event(c, job, kind, payload):
        c.execute("INSERT INTO events(job,kind,payload,at) VALUES(?,?,?,?)",
                  (job, kind, canonical(payload), time.time()))

    def batch(self, id, config):
        with self.tx() as c:
            old = c.execute("SELECT config FROM batches WHERE id=?", (id,)).fetchone()
            if old and old[0] != canonical(config):
                raise ContractError("Batch configuration is immutable")
            c.execute("INSERT OR IGNORE INTO batches(id,config,limits) VALUES(?,?,?)",
                      (id, canonical(config), canonical(config["batch_budget"])))

    def enqueue(self, id, batch, definition):
        with self.tx() as c:
            old = c.execute("SELECT definition,batch FROM jobs WHERE id=?", (id,)).fetchone()
            if old and (old[0] != canonical(definition) or old[1] != batch):
                raise ContractError("Job identity collision")
            c.execute("INSERT OR IGNORE INTO jobs(id,batch,definition,state) VALUES(?,?,?,'queued')",
                      (id, batch, canonical(definition)))
            if not old:
                self._event(c, id, "queued", {"batch": batch})

    def claim(self, owner, lease_seconds, now=None, batch=None):
        now = time.time() if now is None else now
        with self.tx() as c:
            rows = c.execute("""SELECT jobs.* FROM jobs JOIN batches ON jobs.batch=batches.id
                WHERE batches.blocked=0 AND (state='queued' OR
                (state='waiting_for_resource' AND detail='provider_concurrency') OR
                (state='running' AND lease_until<?)) AND (? IS NULL OR batch=?)
                ORDER BY rowid""".replace("ORDER BY rowid", "ORDER BY jobs.rowid"),
                (now, batch, batch)).fetchall()
            for row in rows:
                if row["state"] == "waiting_for_resource":
                    busy = c.execute("SELECT COUNT(*) FROM attempts WHERE kind='model' AND state IN ('inflight','uncertain')").fetchone()[0]
                    cfg = json.loads(c.execute("SELECT config FROM batches WHERE id=?", (row["batch"],)).fetchone()[0])
                    if busy >= cfg.get("provider_concurrency", 1):
                        continue
                pending = c.execute("SELECT id FROM attempts WHERE job=? AND state='inflight'",
                                    (row["id"],)).fetchall()
                if pending:
                    c.execute("UPDATE attempts SET state='uncertain' WHERE job=? AND state='inflight'",
                              (row["id"],))
                    c.execute("""UPDATE jobs SET state='uncertain_provider_result',owner=NULL,
                              lease_until=NULL,detail=? WHERE id=?""",
                              ("Worker lease expired with an unacknowledged operation", row["id"]))
                    self._event(c, row["id"], "uncertain", {"attempts": [x[0] for x in pending]})
                    continue
                continuation = c.execute('SELECT prior_active_seconds FROM continuations WHERE job=?',
                                         (row['id'],)).fetchone()
                prior_seconds = continuation[0] if continuation else 0
                c.execute("""UPDATE jobs SET state='running',owner=?,lease_until=?,
                          started=COALESCE(started,?) WHERE id=?""",
                          (owner, now + lease_seconds, now - prior_seconds, row["id"]))
                self._event(c, row["id"], "claimed", {"owner": owner})
                return dict(c.execute("SELECT * FROM jobs WHERE id=?", (row["id"],)).fetchone())
        return None

    def heartbeat(self, job, owner, lease_seconds):
        with self.tx() as c:
            r = c.execute("UPDATE jobs SET lease_until=? WHERE id=? AND owner=? AND state='running'",
                          (time.time() + lease_seconds, job, owner))
            return r.rowcount == 1

    @staticmethod
    def _used(c, job=None, batch=None):
        if job:
            rows = c.execute("SELECT reserve,actual FROM attempts WHERE job=?", (job,)).fetchall()
        else:
            rows = c.execute("""SELECT reserve,actual FROM attempts JOIN jobs ON attempts.job=jobs.id
                              WHERE jobs.batch=?""", (batch,)).fetchall()
        used = amounts({})
        for r in rows:
            value = json.loads(r["actual"] if r["actual"] is not None else r["reserve"])
            for k in RESOURCES:
                used[k] += value[k]
        return used

    def reserve(self, job, owner, op_key, kind, reserve):
        reserve = amounts(reserve)
        with self.tx() as c:
            j = c.execute("SELECT * FROM jobs WHERE id=?", (job,)).fetchone()
            if not j or j["state"] != "running" or j["owner"] != owner or j["lease_until"] < time.time():
                raise ContractError("No current job lease")
            old = c.execute("SELECT * FROM attempts WHERE job=? AND op_key=?", (job, op_key)).fetchone()
            if old:
                return dict(old)
            b = c.execute("SELECT * FROM batches WHERE id=?", (j["batch"],)).fetchone()
            cfg = json.loads(b["config"])
            if b["blocked"] or time.time() - j["started"] >= cfg["wall_seconds"]:
                raise BudgetExceeded("Batch blocked or episode wall limit reached")
            for label, used, limit in (
                ("episode", self._used(c, job=job), episode_limits(cfg, json.loads(j["definition"]))),
                ("batch", self._used(c, batch=j["batch"]), json.loads(b["limits"]))
            ):
                for k in RESOURCES:
                    if used[k] + reserve[k] > limit[k]:
                        raise BudgetExceeded(label + " resource exhausted: " + k)
            if kind == "model":
                active = c.execute("SELECT COUNT(*) FROM attempts WHERE kind='model' AND state IN ('inflight','uncertain')").fetchone()[0]
                if active >= cfg.get("provider_concurrency", 1):
                    raise ResourceBusy("provider_concurrency")
            id = uuid.uuid4().hex
            c.execute("""INSERT INTO attempts(id,job,op_key,kind,state,reserve,created)
                       VALUES(?,?,?,?,'inflight',?,?)""",
                      (id, job, op_key, kind, canonical(reserve), time.time()))
            self._event(c, job, "reserved", {"attempt": id, "key": op_key, "kind": kind, "reserve": reserve})
            return dict(c.execute("SELECT * FROM attempts WHERE id=?", (id,)).fetchone())

    def finish_attempt(self, id, result, actual, *, state="done"):
        actual = amounts(actual)
        with self.tx() as c:
            a = c.execute("SELECT * FROM attempts WHERE id=?", (id,)).fetchone()
            if not a or a["state"] != "inflight":
                raise ContractError("Attempt is not in flight")
            reserve = json.loads(a["reserve"])
            exceeded = any(actual[k] > reserve[k] for k in RESOURCES)
            if exceeded:
                c.execute("UPDATE batches SET blocked=1 WHERE id=(SELECT batch FROM jobs WHERE id=?)",
                          (a["job"],))
            c.execute("UPDATE attempts SET state=?,actual=?,result=? WHERE id=?",
                      (state, canonical(actual), canonical(result), id))
            self._event(c, a["job"], "operation_finished", {"attempt": id, "key": a["op_key"],
                        "kind": a["kind"], "result": result, "actual": actual, "reservation_exceeded": exceeded})
            return exceeded

    def uncertain(self, id, detail):
        with self.tx() as c:
            a = c.execute("SELECT job FROM attempts WHERE id=?", (id,)).fetchone()
            c.execute("UPDATE attempts SET state='uncertain' WHERE id=? AND state='inflight'", (id,))
            c.execute("""UPDATE jobs SET state='uncertain_provider_result',owner=NULL,lease_until=NULL,
                       detail=? WHERE id=?""", (detail, a[0]))
            self._event(c, a[0], "uncertain", {"attempt": id, "detail": detail})

    def finish_job(self, job, owner, state, detail=None, result=None):
        with self.tx() as c:
            r = c.execute("""UPDATE jobs SET state=?,detail=?,result=?,owner=NULL,lease_until=NULL
                WHERE id=? AND owner=? AND state='running'""",
                (state, detail, canonical(result) if result is not None else None, job, owner))
            if r.rowcount:
                self._event(c, job, state, {"detail": detail, "result": result})

    def attempts(self, job):
        with self.connect() as c:
            return [dict(x) for x in c.execute("SELECT * FROM attempts WHERE job=? ORDER BY rowid", (job,))]

    def events(self, job):
        with self.connect() as c:
            return [dict(x) for x in c.execute("SELECT * FROM events WHERE job=? ORDER BY seq", (job,))]

    def jobs(self, batch=None):
        with self.connect() as c:
            return [dict(x) for x in c.execute("SELECT * FROM jobs WHERE ? IS NULL OR batch=? ORDER BY rowid",
                                              (batch, batch))]

    def usage(self, batch):
        with self.connect() as c:
            return self._used(c, batch=batch)

    def job_usage(self, job):
        with self.connect() as c:
            return self._used(c, job=job)
