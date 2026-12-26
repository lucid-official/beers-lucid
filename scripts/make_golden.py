"""Record golden tensors from the original PyTorch code (run with .venv-ref).

The released ``modeling_cheers_v2.py`` is loaded unmodified.  Everything is
captured with forward hooks and thin wrappers around its own methods, so the
arithmetic is the reference's; the only substitutions are the device (CPU) and
the dtype (float32 by default), and flash-attention is simply not installed, which
makes the code take its own SDPA fallback.

    .venv-ref/bin/python scripts/make_golden.py --case t2i
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "tests" / "assets"
INSTRUCTION = "Generate an image based on the following description: "
# Decoder layers whose input is recorded (layer 0's input is the embedding sequence).
LAYERS = (0, 1, 12, 24, 35)


def test_image(which: int = 0) -> Path:
    """Two small drawings, so the inputs carry no licence and never change."""
    ASSETS.mkdir(parents=True, exist_ok=True)
    path = ASSETS / f"scene{which}.png"
    if not path.exists():
        img = Image.new("RGB", (320, 256), (135, 190, 235))
        d = ImageDraw.Draw(img)
        d.rectangle([0, 170, 320, 256], fill=(80, 150, 70))
        if which == 0:
            d.ellipse([240, 20, 290, 70], fill=(250, 220, 60))
            d.rectangle([60, 100, 180, 200], fill=(190, 60, 50))
            d.polygon([(50, 100), (190, 100), (120, 40)], fill=(110, 60, 40))
            d.rectangle([105, 150, 135, 200], fill=(60, 40, 30))
        else:
            d.ellipse([110, 90, 210, 190], fill=(240, 130, 40))
            d.rectangle([20, 60, 60, 200], fill=(100, 70, 50))
        img.save(path)
    return path


class Recorder:
    """Collect tensors by name; module hooks fire only while ``armed``."""

    def __init__(self, model, layers=LAYERS):
        self.layers = layers
        self.t: dict[str, torch.Tensor] = {}
        self.meta: dict = {}
        self.armed = False
        self.calls = 0
        self.m = model
        self._install()

    def put(self, name, x):
        x = x.detach().cpu().contiguous().clone()
        self.t[name] = x.float() if x.is_floating_point() else x

    def _hook(self, module, name, want_input=False):
        def fn(_m, args, out):
            if self.armed and name not in self.t:
                self.put(name, args[0] if want_input else out)

        module.register_forward_hook(fn)

    def _install(self):
        m = self.m
        lm, vis = m.model.language_model, m.model.visual
        for i in self.layers:
            self._hook(lm.layers[i].input_layernorm, f"llm.layer{i}.in", True)
        self._hook(lm.layers[0].self_attn.o_proj, "llm.layer0.attn")
        self._hook(lm.layers[0].mlp, "llm.layer0.mlp")
        self._hook(lm.norm, "llm.final")
        self._hook(vis.patch_embed, "vit.patch")
        self._hook(vis.blocks[0], "vit.block0.in", True)
        self._hook(vis.blocks[0], "vit.block0")
        self._hook(vis.blocks[-1], "vit.block_last")
        self._hook(vis.merger, "vit.merged")
        self._hook(m.time_token, "time_token")
        self._hook(m.diffusion_head_low, "head.low_in", True)
        self._hook(m.diffusion_head_low, "head.low")
        self._hook(m.cheers_hi_gate.gate_fc2, "head.gate")
        self._hook(m.cheers_hi_gate.hi_adapter_fc2, "head.hi_info")
        self._hook(m.cheers_hi_gate, "head.gated")
        self._hook(m.diffusion_head_high, "head.high")
        self._hook(m.diffusion_head_high_post, "head.post")

        loop = m._run_denoising_loop

        def run_loop(scheduler, latents, *a, **k):
            self.put("noise", latents)
            self.put("sigmas", scheduler.sigmas.double())
            step = scheduler.step

            def rec_step(pred, t, sample, **kw):
                out = step(pred, t, sample, **kw)
                n = self.meta["steps"] = self.meta.get("steps", 0) + 1
                self.put(f"step{n - 1}.x0", pred)
                self.put(f"step{n - 1}.latents", out)
                return out

            scheduler.step = rec_step
            return loop(scheduler, latents, *a, **k)

        m._run_denoising_loop = run_loop

        for fname in (
            "_predict_x0",
            "_predict_x0_edit_simple",
            "_predict_x0_gen_cached",
        ):
            orig = getattr(m, fname)

            def wrapped(*a, _o=orig, _n=fname, **k):
                i, self.calls = self.calls, self.calls + 1
                self.armed = i == 0  # module internals: first prediction only
                out = _o(*a, **k)
                self.armed = False
                self.put(f"call{i}.x0", out)
                self.meta.setdefault("calls", []).append(_n)
                if _n != "_predict_x0_gen_cached" and i < 3:
                    self.put(f"call{i}.input_ids", a[0])
                    self.put(
                        f"call{i}.position_ids", a[3] if _n == "_predict_x0" else a[4]
                    )
                return out

            setattr(m, fname, wrapped)

        ssg = m._apply_ssg_pixel_transform

        def rec_ssg(latents, H, W, ratio=0.1):
            state = torch.random.get_rng_state()
            self.put(f"ssg_perm{self.calls}", torch.randperm(H * W * 256))
            torch.random.set_rng_state(state)
            return ssg(latents, H, W, ratio=ratio)

        m._apply_ssg_pixel_transform = rec_ssg

        chat_seq = m._build_chat_sequence

        def rec_chat(*a, **k):
            ids, meta = chat_seq(*a, **k)
            self.put("chat.input_ids", ids)
            return ids, meta

        m._build_chat_sequence = rec_chat


def load(ckpt: str, dtype):
    from transformers import AutoConfig, AutoModel

    path = str(ROOT / "weights" / ckpt)
    cfg = AutoConfig.from_pretrained(path, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        path, config=cfg, trust_remote_code=True, dtype=dtype, low_cpu_mem_usage=True
    )
    model.config.name_or_path = path
    return model.eval()


def rec_understanding(rec, model, image, question, n):
    """Greedy answer plus the prefill's tensors and logits."""
    logits = []
    head = model._lm_head_forward

    def rec_head(h):
        out = head(h)
        logits.append(out[0, 0].detach().float().cpu().clone())
        return out

    dec = model._decode_with_image_context

    def rec_dec(input_ids, vis, grid, *a, **k):
        rec.put("input_ids", input_ids)
        rec.put("grid", grid)
        rec.put("position_ids", model._build_mrope_position_ids(input_ids, grid))
        ids, why = dec(input_ids, vis, grid, *a, **k)
        rec.put("greedy", torch.tensor(ids))
        rec.meta["stop"] = why
        return ids, why

    model._lm_head_forward, model._decode_with_image_context = rec_head, rec_dec
    px = model._build_image_processor()(
        images=[Image.open(image).convert("RGB")], return_tensors="pt"
    )
    rec.put("pixel_values", px["pixel_values"])
    rec.armed = True
    rec.meta["answer"] = model.understand(
        str(image), question, max_new_tokens=n, do_sample=False
    )
    rec.armed = False
    model._lm_head_forward, model._decode_with_image_context = head, dec
    rec.put("logits", torch.stack([logits[0], logits[min(5, len(logits) - 1)]]))


def run_case(case, model, steps=None):
    rec = Recorder(model, range(36) if case == "layers" else LAYERS)
    m = model
    if case == "t2i":
        kw = dict(
            height=16,
            width=16,
            num_steps=steps or 4,
            shift=3.0,
            cfg_scale=4.0,
            seed=0,
            instruction_prompt=INSTRUCTION,
        )
        prompt = "A red apple on a wooden table."
        img = m.generate_image(prompt, **kw)
        rec.put("image", img)
        rec.meta |= {"prompt": prompt, "kw": kw}
    elif case == "layers":  # a small canvas, with the input of every decoder layer
        kw = dict(
            height=8,
            width=8,
            num_steps=1,
            shift=3.0,
            cfg_scale=1.0,
            seed=4,
            instruction_prompt="Draw an image based on: ",
        )
        m.generate_image("A yellow star.", **kw)
        rec.meta |= {"kw": kw}
        rec.t = {
            k: v
            for k, v in rec.t.items()
            if k.startswith(("llm.", "call0.input", "call0.pos"))
        }
    elif case == "t2i_wide":
        kw = dict(
            height=12,
            width=20,
            num_steps=1,
            shift=3.0,
            cfg_scale=3.0,
            ssg_scale=1.5,
            seed=1,
            instruction_prompt=INSTRUCTION,
            negative_prompt="blurry, low quality",
        )
        prompt = "A small boat on a calm lake at sunset."
        rec.put("image", m.generate_image(prompt, **kw))
        rec.meta |= {"prompt": prompt, "kw": kw}
    elif case == "understand":
        q = "What color is the roof of the house, and what is in the sky?"
        rec_understanding(rec, m, test_image(0), q, 32)
        rec.meta |= {"question": q}
    elif case == "text":
        out = m.generate_text(
            "The capital of France is", max_new_tokens=12, do_sample=False
        )
        rec.meta |= {"prompt": "The capital of France is", "answer": out}
    elif case == "edit":
        text = "Change the red house to a blue house."
        kw = dict(
            height=12,
            width=16,
            num_steps=2,
            shift=6.0,
            cfg_scale=6.0,
            image_cfg_scale=1.25,
            seed=2,
        )
        segs = [
            {"type": "image", "image_path": str(test_image(0))},
            {"type": "text", "text": text},
        ]
        rec.put("image", m.edit_image(segs, **kw))
        rec.meta |= {"text": text, "kw": kw}
    elif case == "chat":
        kw = dict(
            height=12,
            width=12,
            num_steps=2,
            shift=3.0,
            cfg_scale=4.0,
            image_cfg_scale=1.0,
            seed=3,
        )
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": Image.open(test_image(0))},
                    {"type": "text", "text": "Add an orange ball."},
                ],
            },
            {
                "role": "assistant",
                "content": [{"type": "image", "image": Image.open(test_image(1))}],
            },
            {"role": "user", "content": "Make the ball purple."},
        ]
        out = m.chat(msgs, force_image=True, **kw)
        rec.put("image", out["image"])
        rec.meta |= {
            "texts": ["Add an orange ball.", "Make the ball purple."],
            "kw": kw,
        }
    else:
        raise SystemExit(f"unknown case {case}")
    return rec


def keep(case: str, name: str, last: int) -> bool:
    """Whether a test reads this tensor; the rest would only make the repository heavy."""
    if case in ("layers", "text", "understand"):
        return not name.startswith(("llm.layer0.a", "llm.layer0.m")) and (
            case != "understand"
            or not name.startswith(("llm.layer", "vit.block", "vit.patch"))
        )
    if name.startswith("vit.block"):
        return case == "t2i"
    if name.startswith("step"):
        return case == "t2i" or name == f"step{last}.latents"
    if name.startswith("call"):
        return name.endswith("ids")
    return name not in (
        "llm.layer12.in",
        "llm.layer24.in",
        "llm.layer35.in",
        "llm.layer0.mlp",
        "image",
    )


def compare(golden: Path, other: Path, cases: list[str]) -> None:
    """Write how far the original's own bfloat16 run is from its float32 run."""
    from safetensors import safe_open

    table = {}
    for case in cases:
        a, b = (
            safe_open(p, "numpy")
            for p in (
                golden / f"{case}.safetensors",
                other / f"{case}.bf16.safetensors",
            )
        )
        for k in sorted(set(a.keys()) & set(b.keys())):
            x, y = a.get_tensor(k).astype(np.float64), b.get_tensor(k).astype(
                np.float64
            )
            if (
                k.startswith(("vit.merged", "llm.final", "head.post", "step", "logits"))
                and x.shape == y.shape
            ):
                cut = (
                    slice(None, -2)
                    if k == "llm.final" and case != "understand"
                    else slice(None)
                )
                x, y = (x[:, cut], y[:, cut]) if k == "llm.final" else (x, y)
                table[f"{case}/{k}"] = float(
                    f"{np.linalg.norm(x - y) / np.linalg.norm(x):.3e}"
                )
    (golden / "original_bf16_error.json").write_text(json.dumps(table, indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", nargs="+", required=True)
    ap.add_argument("--ckpt", default="Beers-base")
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"])
    ap.add_argument("--out", default=str(ROOT / "tests" / "golden"))
    ap.add_argument("--steps", type=int)
    ap.add_argument(
        "--compare",
        help="folder of bf16 recordings; only write original_bf16_error.json",
    )
    a = ap.parse_args()
    if a.compare:
        return compare(Path(a.out), Path(a.compare), a.case)
    dtype = torch.float32 if a.dtype == "fp32" else torch.bfloat16
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    model = load(a.ckpt, dtype)
    print(f"loaded {a.ckpt} {a.dtype} in {time.time() - t0:.0f}s", flush=True)
    pristine = dict(vars(model))
    for case in a.case:
        t0 = time.time()
        with torch.no_grad():
            rec = run_case(case, model, a.steps)
        tag = (
            case
            + ("" if a.ckpt == "Beers-base" else "." + a.ckpt)
            + ("" if a.dtype == "fp32" else ".bf16")
        )
        meta = {"json": json.dumps(rec.meta, ensure_ascii=False)}
        if a.dtype == "fp32":
            rec.t = {
                k: v
                for k, v in rec.t.items()
                if keep(case, k, rec.meta.get("steps", 0) - 1)
            }
        save_file(rec.t, out / f"{tag}.safetensors", metadata=meta)
        size = (out / f"{tag}.safetensors").stat().st_size / 1e6
        print(f"{tag}: {time.time() - t0:.0f}s {size:.1f}MB {rec.meta}", flush=True)
        # Drop this case's wrappers and hooks before the next one.
        for k in list(vars(model)):
            if k not in pristine:
                delattr(model, k)
        for mod in model.modules():
            mod._forward_hooks.clear()


if __name__ == "__main__":
    sys.exit(main())
