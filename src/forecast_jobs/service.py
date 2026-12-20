"""Single-process Forecast job execution and durable, private job state."""

from contextlib import closing, contextmanager
from dataclasses import dataclass
import json
import logging
from pathlib import Path
import re
import sqlite3
from threading import Condition, Thread
from typing import Any, Callable, Generic, TypeVar
from uuid import uuid4


log = logging.getLogger(__name__)
Params = TypeVar('Params')
MAX_BODY_BYTES = 16_384
MAX_LOG_LINES = 50
MAX_LOG_LENGTH = 256


class InvalidJob(ValueError):
    """An unknown operation or parameters rejected by its validator."""


class JobServiceUnavailable(RuntimeError):
    """The job store or worker cannot currently serve the request."""


@dataclass(frozen=True)
class Operation(Generic[Params]):
    """A deterministic input validator and its trusted handler.

    Validate every key and value (including types/ranges and unknown keys),
    returning typed params or raising ValueError. Validation is repeated on
    execution after reading persisted JSON; it must not have side effects.
    Neither validators nor handlers may accept client paths or commands.
    """

    validate: Callable[[dict[str, Any]], Params]
    run: Callable[['JobContext', Params], None]


class JobContext:
    """Per-job directory and callbacks valid during the handler invocation.

    A handler must confine its outputs to root and only log public messages
    (never absolute paths, secrets, raw subprocess output or exception text).
    The worker is not an operating-system sandbox.
    """

    def __init__(self, service, run_id: str, root: Path):
        self._service = service
        self.run_id = run_id
        self.root = root

    def progress(self, percent: int) -> None:
        """Report a monotonic integer percentage; success sets it to 100."""
        if type(percent) is not int or not 0 <= percent <= 100:
            raise ValueError('progress must be an integer from 0 to 100')
        self._service._report(self.run_id, percent=percent)

    def log(self, message: str) -> None:
        """Append a bounded single-line public message."""
        line = ''.join(c if c.isprintable() else ' ' for c in message[:MAX_LOG_LENGTH])
        self._service._report(self.run_id, line=line)


class ForecastJobService:
    """One explicit worker owner per trusted, private root, never shared across processes.

    start() opens storage and begins work. close() stops accepting jobs and
    waits for the current handler; unclaimed jobs stay queued for next start.
    Reads do not initialize storage, claim jobs, or wake the worker.
    """

    def __init__(self, root: Path, operations: dict[str, Operation]):
        self._root = Path(root).resolve()
        self._db_path = self._root / 'jobs.sqlite3'
        if any(not re.fullmatch(r'[a-z][a-z0-9_-]{0,63}', name) for name in operations):
            raise ValueError('invalid registered operation identifier')
        self._operations = dict(operations)
        self._condition = Condition()
        self._thread = None
        self._accepting = False

    @contextmanager
    def _db(self, mode: str):
        try:
            with closing(sqlite3.connect(f'{self._db_path.as_uri()}?mode={mode}', uri=True)) as db, db:
                db.row_factory = sqlite3.Row
                yield db
        except sqlite3.Error as exc:
            raise JobServiceUnavailable('job storage unavailable') from exc

    def start(self) -> None:
        with self._condition:
            if self._thread is not None:
                if self._accepting:
                    return
                raise JobServiceUnavailable('close worker before restarting')
            try:
                self._root.mkdir(parents=True, exist_ok=True)
                (self._root / 'runs').mkdir(exist_ok=True)
            except OSError as exc:
                raise JobServiceUnavailable('job directory unavailable') from exc
            with self._db('rwc') as db:
                db.execute('''CREATE TABLE IF NOT EXISTS jobs (
                    run_id TEXT PRIMARY KEY, operation TEXT NOT NULL, params TEXT NOT NULL,
                    state TEXT NOT NULL DEFAULT 'queued', progress INTEGER NOT NULL DEFAULT 0,
                    logs TEXT NOT NULL DEFAULT '[]', error TEXT)''')
                db.execute("UPDATE jobs SET state='interrupted', error='worker_interrupted' WHERE state='running'")
            worker = Thread(target=self._worker, name='forecast-jobs', daemon=True)
            try:
                worker.start()
            except RuntimeError as exc:
                raise JobServiceUnavailable('worker did not start') from exc
            self._thread = worker
            self._accepting = True

    def close(self) -> None:
        with self._condition:
            self._accepting = False
            self._condition.notify_all()
            worker = self._thread
        if worker is not None:
            worker.join()
            with self._condition:
                if self._thread is worker:
                    self._thread = None

    def submit(self, operation: str, params: dict[str, Any]) -> str:
        """Validate and durably enqueue one job; return its opaque run ID."""
        if not isinstance(operation, str) or operation not in self._operations or not isinstance(params, dict):
            raise InvalidJob('invalid operation or params')
        try:
            payload = json.dumps(params, allow_nan=False, ensure_ascii=False, separators=(',', ':'))
            # Count UTF-8 bytes, not ASCII escapes or code points. Strict encoding
            # also rejects unpaired surrogates before validation or persistence.
            if len(payload.encode('utf-8')) > MAX_BODY_BYTES:
                raise ValueError('params too large')
            decoded = json.loads(payload)
        except (ValueError, TypeError, RecursionError) as exc:
            raise InvalidJob('invalid params') from exc
        try:
            self._operations[operation].validate(decoded)
        except ValueError as exc:
            raise InvalidJob('invalid params') from exc
        except Exception as exc:
            log.exception('Forecast parameter validator failed')
            raise JobServiceUnavailable('parameter validation unavailable') from exc
        with self._condition:
            if not self._accepting:
                raise JobServiceUnavailable('worker unavailable')
            run_id = uuid4().hex
            with self._db('rw') as db:
                db.execute('INSERT INTO jobs (run_id, operation, params) VALUES (?, ?, ?)',
                           (run_id, operation, payload))
            self._condition.notify()
            return run_id

    def _public_rows(self, where: str, args: tuple = ()) -> list[dict]:
        with self._condition:
            try:
                self._db_path.stat()
            except FileNotFoundError:
                if self._thread is None:
                    return []
                raise JobServiceUnavailable('job storage missing') from None
            except OSError as exc:
                raise JobServiceUnavailable('job storage unavailable') from exc
            with self._db('ro') as db:
                rows = db.execute(f'SELECT run_id, operation, state, progress, logs, error FROM jobs {where}', args)
                try:
                    return [dict(row) | {'logs': json.loads(row['logs'])} for row in rows]
                except (ValueError, TypeError) as exc:
                    raise JobServiceUnavailable('invalid stored job logs') from exc

    def list_jobs(self) -> list[dict]:
        """Return the latest 100 public job snapshots, newest first."""
        return self._public_rows('ORDER BY rowid DESC LIMIT 100')

    def get_job(self, run_id: str) -> dict | None:
        """Return a public job snapshot, or None for an unknown ID."""
        jobs = self._public_rows('WHERE run_id=?', (run_id,))
        return jobs[0] if jobs else None

    def _claim(self):
        with self._db('rw') as db:
            row = db.execute("SELECT * FROM jobs WHERE state='queued' ORDER BY rowid LIMIT 1").fetchone()
            if row is not None:
                db.execute("UPDATE jobs SET state='running' WHERE run_id=?", (row['run_id'],))
            return row

    def _worker(self) -> None:
        try:
            while True:
                with self._condition:
                    if not self._accepting:
                        return
                    row = self._claim()
                    if row is None:
                        self._condition.wait()
                        continue
                self._run(row)
        except Exception:
            with self._condition:
                self._accepting = False
            log.exception('Forecast worker stopped unexpectedly')
        finally:
            with self._condition:
                self._accepting = False

    def _run(self, row) -> None:
        run_id = row['run_id']
        root = self._root / 'runs' / run_id
        try:
            root.mkdir()
            operation = self._operations[row['operation']]
            operation.run(JobContext(self, run_id, root), operation.validate(json.loads(row['params'])))
        except Exception:
            log.exception('Forecast operation failed (run %s)', run_id)
            state, error = 'failed', 'operation_failed'
        else:
            state, error = 'succeeded', None
        with self._condition, self._db('rw') as db:
            db.execute("UPDATE jobs SET state=?, error=?, progress=CASE WHEN ?='succeeded' THEN 100 ELSE progress END "
                       'WHERE run_id=?', (state, error, state, run_id))

    def _report(self, run_id: str, *, percent: int | None = None, line: str | None = None) -> None:
        with self._condition, self._db('rw') as db:
            row = db.execute("SELECT logs FROM jobs WHERE run_id=? AND state='running'", (run_id,)).fetchone()
            if row is None:
                return
            if percent is not None:
                db.execute('UPDATE jobs SET progress=max(progress, ?) WHERE run_id=?', (percent, run_id))
            if line is not None:
                lines = (json.loads(row['logs']) + [line])[-MAX_LOG_LINES:]
                db.execute('UPDATE jobs SET logs=? WHERE run_id=?', (json.dumps(lines), run_id))
