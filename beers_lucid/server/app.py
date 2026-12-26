"""The web app: a JSON API over the job queue and one static page."""

import asyncio
import base64
import io
import json
import math
import os
import re
import time
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, PngImagePlugin
from pydantic import BaseModel, Field

from beers_lucid.config import PATCH
from beers_lucid.masking import CELLS, DEFAULT_CELL, apply_mask, sample_mask
from beers_lucid.pipeline import BeersPipeline, Sampling
from beers_lucid.processing import Patches, Turn, image_to_patches, patches_to_image
from beers_lucid.server.jobs import Job, Worker

ROOT = Path(__file__).resolve().parents[2]
STATIC = Path(__file__).resolve().parent / "static"
CHECKPOINTS = ("Beers-base", "Beers-CPT", "Beers-SFT")
MAX_UPLOAD = 30 * 2**20
MAX_IMAGE_PIXELS = 60_000_000
PREVIEW_SECONDS = 0.8
IMAGE_ID = re.compile(r"[0-9a-f]{32}")

ImageId = Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
Prompt = Annotated[str, Field(min_length=1, max_length=8000)]


class Common(BaseModel):
    checkpoint: Literal["Beers-base", "Beers-CPT", "Beers-SFT"]
    seed: int = Field(42, ge=0, lt=2**31)


class Ask(Common):
    image: ImageId
    question: Prompt
    max_new_tokens: int = Field(512, ge=1, le=4096)
    temperature: float = Field(0.7, ge=0, le=2)
    think: bool = False


class Draw(Common):
    size: Literal[256, 384, 512, 768, 1024] = 512
    steps: int = Field(75, ge=1, le=150)
    shift: float = Field(3.0, ge=0.5, le=12)
    cfg: float = Field(4.0, ge=1, le=15)
    negative: str = Field("", max_length=4000)

    def sampling(self, h: int, w: int, **more: float) -> Sampling:
        return Sampling(
            height=h, width=w, steps=self.steps, shift=self.shift, cfg=self.cfg, negative=self.negative,
            seed=self.seed, **more,
        )  # fmt: skip


class Generate(Draw):
    prompt: Prompt
    aspect: Literal["1:1", "4:3", "3:4", "3:2", "2:3", "16:9", "9:16"] = "1:1"


class Masking(BaseModel):
    image: ImageId
    size: Literal[256, 384, 512, 768, 1024] = 512
    mode: Literal["random", "box", "outpaint", "center"] = "random"
    ratio: float = Field(0.5, ge=0.05, le=1)
    cell: Literal[16, 32, 64, 128] = DEFAULT_CELL
    mask_seed: int = Field(0, ge=0, lt=2**31)


class Complete(Draw):
    caption: Prompt
    masking: Masking
    # Beers-base burns out at the text-to-image scale of 4 when it is given a reference.
    cfg: float = Field(1.5, ge=1, le=15)


class EditTurn(BaseModel):
    instruction: Prompt
    result: ImageId


class Edit(Draw):
    image: ImageId
    history: list[EditTurn] = Field(default=[], max_length=12)
    instruction: Prompt
    shift: float = Field(6.0, ge=0.5, le=12)
    # The release uses 6, which can wipe out the background of a busy picture.
    cfg: float = Field(3.0, ge=1, le=15)
    image_cfg: float = Field(1.25, ge=1, le=5)


def grid(size: int, ratio: float) -> tuple[int, int]:
    """Even ``(h, w)`` in patches with about ``size`` squared pixels; ``ratio`` is width / height."""
    unit = 2 * PATCH
    h, w = size / math.sqrt(ratio), size * math.sqrt(ratio)
    return max(1, round(h / unit)) * 2, max(1, round(w / unit)) * 2


def data_url(image: Image.Image, kind: str = "JPEG") -> str:
    buffer = io.BytesIO()
    image.save(buffer, kind, **({"quality": 85} if kind == "JPEG" else {}))
    return f"data:image/{kind.lower()};base64,{base64.b64encode(buffer.getvalue()).decode()}"


class Store:
    """Uploaded and generated images as PNG files named by a random id."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)

    def path(self, image: str) -> Path:
        path = self.folder / f"{image}.png"
        if not IMAGE_ID.fullmatch(image) or not path.exists():
            raise HTTPException(404, "이미지를 찾을 수 없습니다. 다시 올려 주세요.")
        return path

    def open(self, image: str) -> Image.Image:
        return Image.open(self.path(image)).convert("RGB")

    def save(self, image: Image.Image, settings: dict | None = None) -> str:
        name = uuid.uuid4().hex
        info = PngImagePlugin.PngInfo()
        if settings:
            info.add_itxt("beers", json.dumps(settings, ensure_ascii=False))
        image.save(self.folder / f"{name}.png", pnginfo=info)
        return name


def masked_reference(store: Store, m: Masking) -> tuple[Patches, Patches]:
    """The reference at the output size, and the same with its masked patches replaced by noise."""
    image = store.open(m.image)
    h, w = grid(m.size, image.width / image.height)
    patches = image_to_patches(
        image.resize((w * PATCH, h * PATCH), Image.Resampling.LANCZOS)
    )
    mask = sample_mask(patches.h, patches.w, m.mode, m.ratio, m.mask_seed, m.cell)
    return patches, apply_mask(patches, mask, m.mask_seed)


def create_app(
    weights: Path = ROOT / "weights",
    outputs: Path = ROOT / "outputs",
    worker: Worker | None = None,
) -> FastAPI:
    app = FastAPI(
        title="Beers on Lucid", docs_url=None, redoc_url=None, openapi_url=None
    )
    store = Store(outputs)
    worker = worker or Worker(weights)

    def available() -> list[str]:
        """Checkpoints whose every shard is on disk."""
        found = []
        for name in CHECKPOINTS:
            index = weights / name / "model.safetensors.index.json"
            if index.exists():
                shards = set(json.loads(index.read_text())["weight_map"].values())
                if all((weights / name / s).exists() for s in shards):
                    found.append(name)
        return found

    def start(request: Common, run) -> dict:
        if request.checkpoint not in available():
            raise HTTPException(
                409,
                f"{request.checkpoint} 가중치가 없습니다. make weights로 내려받아 주세요.",
            )
        return {"job": worker.submit(Job(request.checkpoint, run)).id}

    def progress(job: Job):
        """Report every step; decode a preview at most every ``PREVIEW_SECONDS``."""
        last = 0.0

        def callback(done: int, total: int, image) -> None:
            nonlocal last
            job.check()
            now = time.perf_counter()
            if done < total and now - last >= PREVIEW_SECONDS:
                job.preview, last = data_url(image()), now
            job.emit("step", done=done, total=total)

        return callback

    def finish(image: Image.Image, request: Draw, task: str) -> dict:
        name = store.save(image, {"task": task, **request.model_dump()})
        return {"image": name, "width": image.width, "height": image.height}

    @app.get("/api/state")
    def state() -> dict:
        return {
            "available": available(), "loaded": worker.loaded, "busy": worker.current is not None,
            "waiting": len(worker.waiting),
        }  # fmt: skip

    @app.post("/api/images")
    def upload(file: UploadFile) -> dict:
        data = file.file.read(MAX_UPLOAD + 1)
        if len(data) > MAX_UPLOAD:
            raise HTTPException(413, "30MB보다 작은 이미지를 올려 주세요.")
        try:
            image = Image.open(io.BytesIO(data))
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise HTTPException(
                    413, "이미지가 너무 큽니다. 6천만 픽셀 이하로 줄여 주세요."
                )
            image = ImageOps.exif_transpose(image).convert("RGB")
        except (
            OSError,
            ValueError,
            SyntaxError,
            Image.DecompressionBombError,
        ) as error:
            raise HTTPException(
                415, "읽을 수 없는 이미지입니다. PNG, JPEG, WebP를 올려 주세요."
            ) from error
        if max(image.size) > 50 * min(image.size):
            raise HTTPException(422, "이미지가 너무 길쭉합니다.")
        image.thumbnail((2048, 2048))
        return {
            "image": store.save(image),
            "width": image.width,
            "height": image.height,
        }

    @app.get("/api/images/{image}")
    def picture(image: str, download: bool = False) -> FileResponse:
        name = f"beers-{image[:8]}.png" if download else None
        return FileResponse(store.path(image), media_type="image/png", filename=name)

    @app.post("/api/mask")
    def mask(request: Masking) -> dict:
        _, hidden = masked_reference(store, request)
        return {
            "preview": data_url(
                patches_to_image(hidden.data, hidden.h, hidden.w), "PNG"
            )
        }

    @app.post("/api/ask")
    def ask(request: Ask) -> dict:
        image = image_to_patches(store.open(request.image))

        def run(pipe: BeersPipeline, job: Job) -> dict:
            tokens = 0
            for piece in pipe.answer(
                [pipe.user(image, request.question)], max_new_tokens=request.max_new_tokens,
                temperature=request.temperature, do_sample=request.temperature > 0, seed=request.seed,
                think=request.think,
            ):  # fmt: skip
                job.check()
                job.emit("text", text=piece)
                tokens += 1
            return {}

        return start(request, run)

    @app.post("/api/generate")
    def generate(request: Generate) -> dict:
        a, b = map(int, request.aspect.split(":"))
        h, w = grid(request.size, a / b)

        def run(pipe: BeersPipeline, job: Job) -> dict:
            image = pipe.generate(
                request.prompt, request.sampling(h, w), progress=progress(job)
            )
            return finish(image, request, "generate")

        return start(request, run)

    @app.post("/api/complete")
    def complete(request: Complete) -> dict:
        masking = request.masking.model_copy(update={"size": request.size})
        original, hidden = masked_reference(store, masking)

        def run(pipe: BeersPipeline, job: Job) -> dict:
            settings = request.sampling(hidden.h, hidden.w)
            image = pipe.complete(
                hidden, request.caption, settings, progress=progress(job)
            )
            return finish(image, request, "complete") | {
                "original": store.save(
                    patches_to_image(original.data, original.h, original.w)
                ),
                "masked": store.save(patches_to_image(hidden.data, hidden.h, hidden.w)),
            }

        return start(request, run)

    @app.post("/api/edit")
    def edit(request: Edit) -> dict:
        first = store.open(request.image)
        h, w = grid(request.size, first.width / first.height)
        turns: list[Turn] = []
        context: list[Image.Image] = [first]
        for past in request.history:
            result = store.open(past.result)
            turns += [
                BeersPipeline.user(*context, past.instruction),
                Turn("assistant", [image_to_patches(result)]),
            ]
            context = []
        turns.append(BeersPipeline.user(*context, request.instruction))

        def run(pipe: BeersPipeline, job: Job) -> dict:
            settings = request.sampling(h, w, image_cfg=request.image_cfg)
            return finish(
                pipe.edit(turns, settings, progress=progress(job)), request, "edit"
            )

        return start(request, run)

    def find(job: str) -> Job:
        if job not in worker.jobs:
            raise HTTPException(
                404, "작업을 찾을 수 없습니다. 서버가 다시 시작됐을 수 있습니다."
            )
        return worker.jobs[job]

    @app.post("/api/jobs/{job}/cancel")
    def cancel(job: str) -> dict:
        worker.cancel(find(job))
        return {}

    @app.get("/api/jobs/{job}/events")
    async def events(job: str, request: Request) -> StreamingResponse:
        """Server-sent events; a reconnecting page continues after the last one it saw."""
        entry = find(job)
        seen = request.headers.get("last-event-id", "")

        async def stream() -> AsyncIterator[str]:
            at, ahead, shown, quiet = int(seen) if seen.isdigit() else 0, -1, None, 0.0
            while True:
                over = entry.over  # read before the events, so that none is missed
                sent = False
                if entry.state == "queued" and (now := worker.ahead(entry)) != ahead:
                    ahead, sent = now, True
                    yield f"data: {json.dumps({'type': 'queued', 'ahead': now})}\n\n"
                if (
                    entry.preview is not None
                    and entry.preview is not shown
                    and not over
                ):
                    shown, sent = entry.preview, True
                    yield f"data: {json.dumps({'type': 'preview', 'image': shown})}\n\n"
                while at < len(entry.events):
                    event, at, sent = entry.events[at], at + 1, True
                    yield f"id: {at}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"
                if over:
                    return
                quiet = 0.0 if sent else quiet + 0.1
                if quiet > 15:
                    quiet = 0.0
                    yield ": waiting\n\n"
                await asyncio.sleep(0.1)

        headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        return StreamingResponse(
            stream(), media_type="text/event-stream", headers=headers
        )

    app.mount("/", StaticFiles(directory=STATIC, html=True))
    app.state.worker, app.state.store = worker, store
    return app


def weights_folder() -> Path:
    return Path(os.environ.get("BEERS_WEIGHTS", ROOT / "weights"))
