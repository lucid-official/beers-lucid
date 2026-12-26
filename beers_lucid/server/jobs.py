"""One queue, one worker thread, one checkpoint in memory."""

import gc
import threading
import time
import traceback
import uuid
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import lucid

from beers_lucid.pipeline import BeersPipeline, Cancelled

KEEP_JOBS = 100


@dataclass
class Job:
    """A request and everything that has happened to it, in order, so a page can reconnect."""

    checkpoint: str
    run: Callable[[BeersPipeline, "Job"], dict]
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    state: str = "queued"  # queued, loading, running, done, failed, cancelled
    events: list[dict] = field(default_factory=list)
    preview: str | None = None  # the newest preview only
    cancel: threading.Event = field(default_factory=threading.Event)

    @property
    def over(self) -> bool:
        return self.state in ("done", "failed", "cancelled")

    def emit(self, kind: str, **data: object) -> None:
        self.events.append({"type": kind, **data})

    def check(self) -> None:
        """Stop here if the user cancelled."""
        if self.cancel.is_set():
            raise Cancelled


class Worker:
    """Runs jobs first come, first served.  Only its thread touches the GPU."""

    def __init__(
        self, weights: Path, load: Callable[[Path], BeersPipeline] = BeersPipeline
    ) -> None:
        self.weights, self._load = weights, load
        self.jobs: OrderedDict[str, Job] = OrderedDict()
        self.waiting: list[Job] = []
        self.current: Job | None = None
        self.loaded: str | None = None
        self._pipe: BeersPipeline | None = None
        self._change = threading.Condition()
        threading.Thread(target=self._work, name="beers-worker", daemon=True).start()

    def submit(self, job: Job) -> Job:
        with self._change:
            self.jobs[job.id] = job
            for old in [k for k, j in self.jobs.items() if j.over][
                : max(0, len(self.jobs) - KEEP_JOBS)
            ]:
                del self.jobs[old]
            self.waiting.append(job)
            self._change.notify()
        return job

    def cancel(self, job: Job) -> None:
        with self._change:
            job.cancel.set()
            if job in self.waiting:
                self.waiting.remove(job)
                job.emit(
                    "cancelled"
                )  # before the state: a stream ends once it sees the job is over
                job.state = "cancelled"

    def ahead(self, job: Job) -> int:
        """How many jobs run before this one."""
        with self._change:
            if job not in self.waiting:
                return 0
            return self.waiting.index(job) + (self.current is not None)

    def _pipeline(self, job: Job) -> BeersPipeline:
        """The job's checkpoint; the previous one is dropped before the next is read."""
        if self.loaded != job.checkpoint or self._pipe is None:
            job.state = "loading"
            job.emit("loading", checkpoint=job.checkpoint)
            self._pipe = self.loaded = None
            gc.collect()
            lucid.metal.empty_cache()
            self._pipe = self._load(self.weights / job.checkpoint)
            self.loaded = job.checkpoint
        return self._pipe

    def _work(self) -> None:
        while True:
            with self._change:
                while not self.waiting:
                    self._change.wait()
                job = self.current = self.waiting.pop(0)
            try:
                pipe = self._pipeline(job)
                job.check()
                job.state = "running"
                job.emit("running")
                start = time.perf_counter()
                result = job.run(pipe, job)
                job.emit(
                    "done", seconds=round(time.perf_counter() - start, 1), **result
                )
                job.state = "done"
            except Cancelled:
                job.emit("cancelled")
                job.state = "cancelled"
            except Exception as error:
                traceback.print_exc()
                job.emit("failed", message=f"{type(error).__name__}: {error}")
                job.state = "failed"
            finally:
                pipe = None
                job.run = None  # it may hold large images
                lucid.metal.empty_cache()
                with self._change:
                    self.current = None
