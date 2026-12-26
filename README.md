<h1 align="center">Beers on Lucid</h1>

<p align="center">
  <b>One model that sees, draws, fills in and edits, directly in pixels, natively on Apple Silicon.</b><br>
  A torch-free re-implementation of
  <a href="https://arxiv.org/abs/2612.03216">Beers: Unlocking Pixel-Space Generation in Pretrained Vision-Language Model</a>
  on <a href="https://github.com/lucid-official/lucid">Lucid</a>. The three released checkpoints run unchanged on
  Metal, with a web app for every device on your tailnet.
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.03216"><img alt="Paper" src="https://img.shields.io/badge/arXiv-2612.03216-b31b1b.svg"></a>
  <a href="https://github.com/ernie-research/Beers"><img alt="Upstream" src="https://img.shields.io/badge/upstream-ernie--research%2FBeers-black.svg"></a>
  <a href="https://huggingface.co/ernie-research/Beers-SFT"><img alt="Weights" src="https://img.shields.io/badge/%F0%9F%A4%97%20weights-Beers--base%20%7C%20CPT%20%7C%20SFT-orange.svg"></a>
  <a href="https://pypi.org/project/lucid-dl/3.16.4/"><img alt="Lucid" src="https://img.shields.io/badge/Lucid-3.16.4-4c8bf5.svg"></a>
  <img alt="Python" src="https://img.shields.io/badge/python-3.14-blue.svg">
  <img alt="Platform" src="https://img.shields.io/badge/platform-Apple%20Silicon-lightgrey.svg">
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-Apache%202.0-green.svg"></a>
</p>

<p align="center">
  <img src="assets/teaser.jpg" width="100%">
</p>

<p align="center">
  <sub>Text to image with Beers-SFT on a Mac Studio M4 Max: 75 steps and the release's default guidance.
  About 48 s per image. There is no VAE: the network predicts the pixels.</sub>
</p>

---

## Highlights

- **The authors' weights, unchanged.** All three 5B checkpoints load with a strict name mapping. A missing, extra or
  misshapen tensor is an error.
- **Checked against the original code.** Every module, every decoder layer and whole generations are compared with
  recordings of the released PyTorch code. In fp32 the final images agree to 7e-5 or better.
- **Four tasks in one app.** Ask about a picture, draw from text, fill in a masked picture, and edit over several
  turns, with live previews, a queue and cancelling.
- **Fits a 36 GB Mac.** The bf16 model takes 10.5 GB. A 512² image peaks at 18 GB for the whole process.
- **Written as a Lucid user would write it.** The model uses only Lucid's public API, and
  [`tests/test_public_api.py`](tests/test_public_api.py) enforces it.

## What this is

Beers (Zhang et al., 2026) turns a pretrained vision-language model, Qwen3-VL-4B, into a model that also generates
images, without a VAE. The noisy image goes through the same vision encoder as any other picture, the language model
reads it as tokens, and a 0.5B pixel prediction head turns the result into a clean image by flow matching.

This repository contains:

- **The model:** the Qwen3-VL decoder and vision tower, the two-stage pixel head with its HiGate, and the sampler with
  text, image and self-swap guidance.
- **The tasks:** image understanding with streaming answers, text to image, editing over one or several turns, and
  masked image completion.
- **The web app,** served on your Tailscale address only.
- **Parity tests and benchmarks** for the numbers below.

## Results

### Editing, turn by turn

<p align="center"><img src="assets/edit.jpg" width="100%"></p>

<p align="center">
  <sub>Beers-SFT. The first picture was generated from text. Then: <i>"Turn the scene into a snowy winter day."</i> and
  <i>"Paint the lighthouse with red and white stripes."</i> The second turn sees both earlier pictures and the first
  instruction, as in the release's <code>chat(force_image=True)</code>.</sub>
</p>

These use the release's guidance of 6. Contrast hardened with each turn, most visibly in the second edit. The app
defaults to 3, which kept softer tones in the same first edit.

### Filling in a masked picture

<p align="center"><img src="assets/mask.jpg" width="100%"></p>

<p align="center">
  <sub>Beers-base. Original, half of it replaced by noise in 64-pixel cells, and the completion from the caption.</sub>
</p>

The release trains this task but ships no inference code for it. The mask follows the official data code
(`transfusion_task_encoder.py`): 64-pixel cells, filled with unit Gaussian noise in normalised pixel space. The whole
picture is generated again, so visible areas change too: above, the lighthouse is taller and has moved. Quality varies
with the picture, and some masked cells can stay flat and grey. Treat it as an experiment. Beers-base is the default
because the task belongs to the first training stages and Base is the closest released checkpoint to them.

### Understanding

> **Describe this image in two sentences. What time of day does it look like?** ([`examples/t2i_fox.png`](examples/t2i_fox.png))
>
> The image captures a red fox sitting upright in the snow, its fur a vibrant orange with white chest and muzzle, and
> its eyes focused on the viewer. The scene is set in a forest during the golden hour, with sunlight casting a warm
> glow over the snow-covered ground and trees.

## Speed and memory on an M4 Max

M4 Max, 36 GB, bf16, two guidance branches in one batch (`make bench`).

| Resolution | Per step | 75 steps | Peak Metal memory | Peak process memory |
|---|---:|---:|---:|---:|
| 256² | 0.204 s | 15 s | 10.6 GB | 15.3 GB |
| 512² | 0.629 s | 47 s | 10.7 GB | 18.3 GB |
| 1024² | 2.667 s | 200 s | 11.2 GB | 20.6 GB |

At 512², an edit with the default three branches takes 67–69 s and a two-sentence answer 2.5 s. Loading a checkpoint
takes about 3 s. The app keeps one checkpoint in memory at a time.

**`lucid.compile` is not used.** It saves 5 to 9% of each part at 512² and costs memory
(`python -m benchmarks.compiled --size 512`):

| Part, per step | 256² eager | 256² compiled | Extra memory | 512² eager | 512² compiled | Extra memory |
|---|---:|---:|---:|---:|---:|---:|
| Vision tower | 26 ms | 22 ms | 0.9 GB | 93 ms | 85 ms | 3.6 GB |
| Pixel head | 35 ms | 30 ms | 0.8 GB | 114 ms | 104 ms | 3.2 GB |
| Decoder, 36 layers | 144 ms | 136 ms | 0.9 GB | 422 ms | 399 ms | 2.3 GB |

The decoder is compiled layer by layer here. As one program it takes 388 ms at 512², for 7.5 GB more. At 1024² Lucid
itself runs the pixel head eagerly, because the compiled attention would write a 1 GB score matrix.

What does make it fast:

- the text and the reference pictures are the same at every step, so their keys and values are computed once;
- the vision encoder runs once per step for all guidance branches;
- query, key and value share one matrix, which halves the time of those projections.

## Numerical parity

`make test` runs the suite in both precisions. The reference tensors in [`tests/golden/`](tests/golden) were recorded
from the released PyTorch code in fp32 on the CPU ([`scripts/make_golden.py`](scripts/make_golden.py)).

The error is `‖port − original‖ / ‖original‖` over a whole tensor, and each entry is the worst case of its row.

| Compared with the original in fp32 | Port, fp32 | Port, bf16 | Original, bf16 |
|---|---:|---:|---:|
| Vision tower | 2.1e-5 | 2.1e-5 | |
| Each decoder layer on its own | 2.2e-6 | 4.1e-3 | |
| Each part of the pixel head | 2.9e-6 | 1.1e-2 | |
| Whole pixel head | 4.7e-6 | 1.2e-2 | |
| First answer logits | 7.8e-7 | 1.1e-2 | |
| **Limit for the rows above** | **1e-3** | **2e-2** | |
| All 36 decoder layers in a row | 1.4e-5 | 3.0e-2 | 1.1e-1 |
| Image from text, 4 steps | 9.0e-6 | 2.4e-2 | 3.9e-2 |
| Image from a two-turn chat, 2 steps | 6.2e-5 | 5.2e-2 | 2.0e-1 |
| Edited image, 2 steps | 6.4e-5 | 2.9e-1 | 4.1e-1 |

The last four rows pile up the rounding of 36 layers, over several steps for the images. In fp32 they keep the 1e-3
limit. In bf16 even the original leaves its own fp32 result by more than 2e-2, so there the limit is the original's
own bf16 error.

## Lucid findings

Each with a small repro in [`scripts/lucid_issues/`](scripts/lucid_issues):

- **`load_state_dict(assign=True)` copies the tensors it is given.** Handing over a whole checkpoint doubles the
  memory. The loader here goes module by module.
- **`skip_init` on the CPU makes the uninitialised model resident; on Metal it does not.** Building on Metal and
  loading module by module brought the peak of a bf16 load from about 31 GB to 14 GB.

## Getting started

### Install

An Apple Silicon Mac with 36 GB or more, macOS 26 or later, [uv](https://docs.astral.sh/uv/) and Python 3.14.

```bash
git clone https://github.com/lucid-official/beers-lucid && cd beers-lucid
make setup
```

`make setup LUCID=../lucid` installs a local Lucid checkout instead of the release.

### Download the weights

```bash
make weights                       # all three, 10 GB each
make weights MODELS=Beers-SFT      # just one
```

### Web app

```bash
make serve
```

It prints its address, `http://<your Tailscale IP>:7870`. Any device on your tailnet can open it. The server refuses
to bind to anything but a Tailscale or loopback address, and there is no login, so do not put it behind a public
tunnel. Pictures are kept in `outputs/`.

### Python

```python
from PIL import Image
from beers_lucid import BeersPipeline, Sampling

pipe = BeersPipeline("weights/Beers-SFT")

fox = pipe.generate("A red fox in fresh snow, golden hour.", Sampling(height=32, width=32, seed=1))  # 16-pixel units
for piece in pipe.answer([pipe.user(fox, "What animal is this?")]):
    print(piece, end="", flush=True)

autumn = pipe.edit([pipe.user(Image.open("photo.jpg"), "Make it autumn.")])
```

## Repository layout

```
beers_lucid/
  config.py              the three configurations, read from the release's config.json
  text.py, vision.py     Qwen3-VL decoder and vision tower
  head.py                pixel prediction head: low head, HiGate, high head, refinement
  layers.py              the transformer block they share
  positions.py           rotary tables, multimodal position ids, attention masks
  model.py               the whole model and one denoising step over cached prefixes
  scheduler.py           flow-matching sampler
  sampling.py            token sampling
  processing.py          images to patches, conversations to token ids
  masking.py             masks for image completion
  pipeline.py            the tasks
  weights.py             name mapping and the strict loader
  server/                the web app: job queue, API, static page
tests/                   parity and behaviour tests, golden tensors
benchmarks/              the numbers above
scripts/                 golden recorder, Lucid repros
examples/                full-size pictures shown above
```

## Limitations

- **A seed does not reproduce an upstream picture.** Upstream draws its noise from torch's generator, this port from
  Lucid's.
- **The release's editing guidance of 6 can wipe out a busy picture.** Recolouring one coat in a crowded 1024² night
  scene left the coat on a white background at 512². At 4 or below the scene stayed, so the app defaults to 3. The
  Python API keeps the release's 6. Small lettering survived only with 1024² output.
- **Some reference pictures burn out.** Editing `examples/t2i_fox.png` at 512² gives harsh, clipped colours even
  without guidance. The original PyTorch code does the same from the same noise. Lowering the guidance scale helps
  with other pictures.
- **Not ported:** the thinking mode for image generation and editing that the CPT and SFT code adds, and the automatic
  switch from text to image inside a chat.
- **Deepstack features are ignored,** as in the released code. The paper describes them as disabled for generation
  only.
- **No benchmark scores.** None of the paper's metrics were computed here.

## Citation

```bibtex
@article{beers2026,
  title   = {Beers: Unlocking Pixel-Space Generation in Pretrained Vision-Language Model},
  author  = {Zhang, Yiqian and Hao, Xiangzhao and Song, Yi and Zhang, Yichen and Zhang, Zhenyu and Wang, Shijie and Miao, Jiaxu and Wang, Shuohuan and Yu, Jun and Yan, Junchi},
  journal = {arXiv preprint arXiv:2612.03216},
  year    = {2026}
}
```

## Acknowledgements

- [Beers](https://github.com/ernie-research/Beers), for the method, the released code and the
  [checkpoints](https://huggingface.co/ernie-research).
- [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL), for the language model and the vision encoder.
- [Lucid](https://github.com/lucid-official/lucid), for the Apple Silicon runtime.

No model weights are redistributed here; they are downloaded by the user. The pictures in [`assets/`](assets/) and
[`examples/`](examples/) were generated by the released checkpoints with this code.

## License

[Apache License 2.0](LICENSE), like the code and weights it ports. See [NOTICE](NOTICE).
