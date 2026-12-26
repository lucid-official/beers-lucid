"""Images to patches and conversations to token ids, exactly as the release builds them."""

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image
from tokenizers import Tokenizer

from beers_lucid.config import (
    BOI,
    EOI,
    IM_END,
    IM_START,
    IMG_PAD,
    MERGE,
    PATCH,
    PIXEL_DIM,
    TIME,
)

# What the reference's Qwen2VLImageProcessor (transformers 4.57.1) uses for this checkpoint: it
# reads ``patch_size`` and ``merge_size`` from preprocessor_config.json but ignores its ``size``.
MIN_PIXELS, MAX_PIXELS = 56 * 56, 28 * 28 * 1280

GEN_INSTRUCTIONS = (
    "请根据以下描述生成一张图片：",
    "根据下面的描述生成图片：",
    "生成图片：",
    "请画一张图：",
    "帮我生成一张图片：",
    "根据描述创建图像：",
    "请根据文字描述绘制图片：",
    "按照以下内容生成图片：",
    "生成一张符合描述的图片：",
    "请为以下内容创作一张图片：",
    "根据提示生成图像：",
    "图片生成：",
    "Generate an image based on the following description: ",
    "Create an image: ",
    "Please generate an image: ",
    "Draw an image based on: ",
    "Create a picture: ",
    "Generate: ",
    "Please draw: ",
    "Create an image from the description: ",
    "Generate a picture: ",
    "Please create an image based on: ",
)
# data/transfusion/transfusion_task_encoder.py, MASKED_I2I_INSTRUCTION_PROMPTS.
MASK_INSTRUCTIONS = (
    "补全图片中被遮挡的区域，使整张图符合描述：",
    "根据描述补全这张图片：",
    "请根据以下描述完成这张图片：",
    "Complete the masked regions of the image to match the description: ",
    "Fill in the missing parts of the image based on: ",
    "Complete this image according to the description: ",
)


@dataclass
class Patches:
    """One image as raster RGB patches in ``[-1, 1]`` (noise-filled ones may exceed it)."""

    data: np.ndarray  # (h * w, 768) float32
    h: int
    w: int

    @property
    def grid(self) -> tuple[int, int]:
        return self.h, self.w

    @property
    def tokens(self) -> int:
        return self.h * self.w // MERGE**2


@dataclass
class Turn:
    """One message: text and images in the order they appear."""

    role: str
    content: list[str | Patches] = field(default_factory=list)


def smart_size(height: int, width: int) -> tuple[int, int]:
    """The size the reference resizes to: multiples of 32 inside its pixel budget."""
    unit = PATCH * MERGE
    if max(height, width) / min(height, width) > 200:
        raise ValueError("the image is too elongated (aspect ratio above 200)")
    h, w = round(height / unit) * unit, round(width / unit) * unit
    if h * w > MAX_PIXELS:
        beta = math.sqrt(height * width / MAX_PIXELS)
        h = max(unit, math.floor(height / beta / unit) * unit)
        w = max(unit, math.floor(width / beta / unit) * unit)
    elif h * w < MIN_PIXELS:
        beta = math.sqrt(MIN_PIXELS / (height * width))
        h, w = (
            math.ceil(height * beta / unit) * unit,
            math.ceil(width * beta / unit) * unit,
        )
    return h, w


def image_to_patches(image: Image.Image) -> Patches:
    """Resize and normalise one image."""
    image = image.convert("RGB")
    h, w = smart_size(image.height, image.width)
    pixels = np.asarray(image.resize((w, h), Image.Resampling.BICUBIC))
    x = (pixels.astype(np.float64) * (1 / 255)).astype(np.float32)
    x = (x - np.float32(0.5)) / np.float32(0.5)
    gh, gw = h // PATCH, w // PATCH
    x = x.reshape(gh, PATCH, gw, PATCH, 3).transpose(0, 2, 4, 1, 3)
    return Patches(np.ascontiguousarray(x.reshape(gh * gw, PIXEL_DIM)), gh, gw)


def patches_to_image(data: np.ndarray, h: int, w: int) -> Image.Image:
    """Raster patches in ``[-1, 1]`` to an 8-bit image."""
    x = data.reshape(h, w, 3, PATCH, PATCH).transpose(0, 3, 1, 4, 2)
    x = np.clip(x.reshape(h * PATCH, w * PATCH, 3), -1, 1) * 0.5 + 0.5
    return Image.fromarray(np.round(x * 255).astype(np.uint8))


class Processor:
    """The checkpoint's tokenizer and the release's sequence layouts."""

    def __init__(self, folder: str | Path) -> None:
        self.tokenizer = Tokenizer.from_file(str(Path(folder) / "tokenizer.json"))
        self.newline = self.encode("\n")
        self.roles = {r: self.encode(r) for r in ("system", "user", "assistant")}

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def decode(self, ids: list[int], *, special: bool = False) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=not special)

    @staticmethod
    def image_block(image: Patches) -> list[int]:
        return [BOI, TIME, *[IMG_PAD] * image.tokens, EOI]

    def conversation(self, turns: list[Turn]) -> list[int]:
        """Every turn, then the header the assistant answers under."""
        ids: list[int] = []
        for turn in turns:
            ids += [IM_START, *self.roles[turn.role], *self.newline]
            for part in turn.content:
                ids += (
                    self.encode(part)
                    if isinstance(part, str)
                    else self.image_block(part)
                )
            ids += [IM_END, *self.newline]
        return ids + [IM_START, *self.roles["assistant"], *self.newline]

    def images_only(self, turns: list[Turn]) -> list[int]:
        """The guidance branch without text: image blocks alone, no roles."""
        return [i for image in images_of(turns) for i in self.image_block(image)]


def images_of(turns: list[Turn]) -> list[Patches]:
    """Every image of a conversation in order."""
    return [p for turn in turns for p in turn.content if isinstance(p, Patches)]


def with_instruction(turns: list[Turn], instruction: str) -> list[Turn]:
    """Put ``instruction`` in front of the first text of the last user turn."""
    out = [Turn(t.role, list(t.content)) for t in turns]
    for turn in reversed(out):
        if turn.role == "user":
            for i, part in enumerate(turn.content):
                if isinstance(part, str):
                    turn.content[i] = instruction + part
                    return out
            turn.content.append(instruction)
            return out
    return out
