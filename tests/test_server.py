"""The web app over a stand-in pipeline: requests, queue, events, cancelling (no model)."""

import io
import json
import threading
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from beers_lucid.server import __main__ as launcher
from beers_lucid.server.app import create_app, grid
from beers_lucid.server.jobs import Worker


class FakePipeline:
    """Paints grey and records what it was asked; ``gate`` holds every step."""

    loads: list[str] = []
    gate = threading.Event()

    def __init__(self, folder) -> None:
        self.loads.append(folder.name)
        self.calls: list[tuple] = []

    @staticmethod
    def user(*parts):
        return parts

    def _paint(self, s, progress):
        for i in range(s.steps):
            assert self.gate.wait(5)
            progress(i + 1, s.steps, lambda: Image.new("RGB", (32, 32)))
        return Image.new("RGB", (s.width * 16, s.height * 16), "grey")

    def generate(self, prompt, s, *, progress):
        if prompt == "boom":
            raise RuntimeError("no luck")
        return self._paint(s, progress)

    def complete(self, masked, caption, s, *, progress):
        assert (masked.h, masked.w) == (s.height, s.width)
        return self._paint(s, progress)

    def edit(self, turns, s, *, progress):
        self.calls.append((turns, s))
        return self._paint(s, progress)

    def answer(self, turns, **options):
        yield from ("안녕", "하세요")


@pytest.fixture
def client(tmp_path):
    weights = tmp_path / "weights"
    for name in ("Beers-base", "Beers-CPT"):
        (weights / name).mkdir(parents=True)
        index = {"weight_map": {"a": "one.safetensors"}}
        (weights / name / "model.safetensors.index.json").write_text(json.dumps(index))
        (weights / name / "one.safetensors").touch()
    FakePipeline.loads = []
    FakePipeline.gate.set()
    worker = Worker(weights, FakePipeline)
    with TestClient(create_app(weights, tmp_path / "out", worker)) as c:
        c.worker = worker
        yield c


def upload(client, size=(96, 64)) -> str:
    buffer = io.BytesIO()
    noise = np.random.default_rng(0).integers(0, 255, (size[1], size[0], 3), np.uint8)
    Image.fromarray(noise).save(buffer, "PNG")
    answer = client.post("/api/images", files={"file": ("a.png", buffer.getvalue())})
    assert answer.status_code == 200, answer.text
    return answer.json()["image"]


def follow(client, job: str) -> list[dict]:
    text = client.get(f"/api/jobs/{job}/events").text
    lines = [x[6:] for x in text.splitlines() if x.startswith("data: ")]
    return [json.loads(x) for x in lines]


def start(client, path, **body) -> str:
    answer = client.post(path, json={"checkpoint": "Beers-base", **body})
    assert answer.status_code == 200, answer.text
    return answer.json()["job"]


def test_page_and_state(client):
    assert "Beers" in client.get("/").text
    state = client.get("/api/state").json()
    assert state["available"] == ["Beers-base", "Beers-CPT"] and state["loaded"] is None


def test_generate(client):
    job = start(
        client, "/api/generate", prompt="a fox", steps=3, size=256, aspect="2:3"
    )
    events = follow(client, job)
    assert [e["done"] for e in events if e["type"] == "step"] == [1, 2, 3]
    done = events[-1]
    assert done["type"] == "done" and (done["width"], done["height"]) == (224, 320)
    saved = client.get(f"/api/images/{done['image']}?download=true")
    assert "attachment" in saved.headers["content-disposition"]
    settings = json.loads(Image.open(io.BytesIO(saved.content)).text["beers"])
    assert settings["prompt"] == "a fox" and settings["seed"] == 42


def test_ask(client):
    job = start(client, "/api/ask", image=upload(client), question="?")
    text = "".join(e["text"] for e in follow(client, job) if e["type"] == "text")
    assert text == "안녕하세요"


def test_mask_and_complete(client):
    masking = {"image": upload(client), "size": 256, "ratio": 0.5}
    preview = client.post("/api/mask", json=masking).json()["preview"]
    assert preview.startswith("data:image/png")
    body = {"caption": "a scene", "steps": 1, "size": 256, "masking": masking}
    done = follow(client, start(client, "/api/complete", **body))[-1]
    sizes = [
        Image.open(io.BytesIO(client.get(f"/api/images/{done[k]}").content)).size
        for k in ("original", "masked", "image")
    ]
    assert len(set(sizes)) == 1


def test_edit_history(client):
    """Every earlier image and instruction is in the conversation, in order."""
    first, body = upload(client), {"steps": 1, "size": 256}
    job = start(client, "/api/edit", image=first, instruction="one", **body)
    result = follow(client, job)[-1]["image"]
    history = [{"instruction": "one", "result": result}]
    follow(
        client,
        start(
            client, "/api/edit", image=first, instruction="two", history=history, **body
        ),
    )
    turns, settings = client.worker._pipe.calls[-1]
    assert [t.role for t in turns] == ["user", "assistant", "user"]
    assert [type(p).__name__ for p in turns[0].content] == ["Patches", "str"]
    assert [type(p).__name__ for p in turns[1].content] == ["Patches"]
    assert turns[0].content[1] == "one" and turns[2].content == ["two"]
    assert (settings.shift, settings.cfg, settings.image_cfg) == (6.0, 3.0, 1.25)


def test_queue_and_cancel(client):
    FakePipeline.gate.clear()
    a, b, c = (start(client, "/api/generate", prompt=p, steps=2) for p in "abc")
    while client.worker.current is None:
        time.sleep(0.01)
    assert client.worker.ahead(client.worker.jobs[c]) == 2
    client.post(f"/api/jobs/{b}/cancel")
    client.post(f"/api/jobs/{a}/cancel")
    FakePipeline.gate.set()
    ends = [follow(client, j)[-1]["type"] for j in (a, b, c)]
    assert ends == ["cancelled", "cancelled", "done"]


def test_one_checkpoint_at_a_time(client):
    for name in ("Beers-base", "Beers-base", "Beers-CPT"):
        body = {"prompt": "x", "steps": 1, "checkpoint": name}
        follow(client, start(client, "/api/generate", **body))
    assert FakePipeline.loads == ["Beers-base", "Beers-CPT"]
    assert client.worker.loaded == "Beers-CPT"


def test_failure_leaves_the_worker_running(client):
    failed = follow(client, start(client, "/api/generate", prompt="boom"))[-1]
    assert failed["type"] == "failed" and "no luck" in failed["message"]
    ok = follow(client, start(client, "/api/generate", prompt="fine", steps=1))[-1]
    assert ok["type"] == "done"


def test_refusals(client):
    assert (
        client.post("/api/images", files={"file": ("a.png", b"no")}).status_code == 415
    )
    assert client.get("/api/images/..%2f..%2fsecret").status_code == 404
    assert client.get(f"/api/images/{'0' * 32}").status_code == 404
    assert client.get("/api/jobs/none/events").status_code == 404
    for body, code in (
        ({"checkpoint": "Beers-SFT", "prompt": "x"}, 409),
        ({"checkpoint": "../x", "prompt": "x"}, 422),
        ({"checkpoint": "Beers-base", "prompt": ""}, 422),
        ({"checkpoint": "Beers-base", "prompt": "x", "size": 4096}, 422),
        ({"checkpoint": "Beers-base", "prompt": "x", "steps": 9999}, 422),
    ):
        assert client.post("/api/generate", json=body).status_code == code


@pytest.mark.parametrize("size", [256, 512, 1024])
@pytest.mark.parametrize("ratio", [1.0, 16 / 9, 2 / 3, 5.0])
def test_grid(size, ratio):
    h, w = grid(size, ratio)
    assert h % 2 == w % 2 == 0 and 0.85 < h * w * 256 / size**2 < 1.15


@pytest.mark.parametrize("host", ["0.0.0.0", "192.168.0.2", "8.8.8.8"])
def test_only_the_tailnet(monkeypatch, host):
    monkeypatch.setattr("sys.argv", ["server", "--host", host])
    monkeypatch.setattr(launcher.uvicorn, "run", lambda *a, **k: pytest.fail("served"))
    with pytest.raises(SystemExit):
        launcher.main()
