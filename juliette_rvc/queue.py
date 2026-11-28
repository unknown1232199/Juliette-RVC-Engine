from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any


@dataclass
class Job:
    model: dict
    wav_bytes: bytes
    semitone_shift: int
    retrieval_blend: float
    conversion_options: dict
    future: asyncio.Future


class ConversionQueue:
    def __init__(self, backend, maxsize: int = 4):
        self.backend = backend
        self.queue: asyncio.Queue[Job | None] = asyncio.Queue(maxsize=maxsize)
        self.worker_task = None

    async def start(self):
        if self.worker_task is None:
            self.worker_task = asyncio.create_task(self._worker())

    async def close(self):
        if self.worker_task is not None:
            self.worker_task.cancel()
            try:
                await self.worker_task
            except asyncio.CancelledError:
                pass
            self.worker_task = None

    async def submit(self, model: dict, wav_bytes: bytes, semitone_shift: int = 0, retrieval_blend: float = 0.0, **conversion_options) -> bytes:
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        job = Job(model, wav_bytes, semitone_shift, retrieval_blend, conversion_options, future)
        try:
            self.queue.put_nowait(job)
        except asyncio.QueueFull as exc:
            raise RuntimeError("conversion queue is full") from exc
        return await future

    async def _worker(self):
        while True:
            job = await self.queue.get()
            try:
                if job is None:
                    return
                result = await self.backend.convert(
                    job.model, job.wav_bytes, job.semitone_shift, job.retrieval_blend, **job.conversion_options
                )
                if not job.future.done():
                    job.future.set_result(result)
            except Exception as exc:
                if job is not None and not job.future.done():
                    job.future.set_exception(exc)
            finally:
                self.queue.task_done()
