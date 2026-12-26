"""Rotary tables and position ids, computed once on the host in float32."""

from functools import lru_cache

import numpy as np

import lucid

from beers_lucid.config import IMG_PAD, MERGE
from beers_lucid.layers import Rope


def _tables(angles: np.ndarray, device: str) -> Rope:
    emb = np.concatenate([angles, angles], axis=-1).astype(np.float32)
    return Rope(
        lucid.tensor(np.cos(emb), device=device),
        lucid.tensor(np.sin(emb), device=device),
    )


def merge_order(h: int, w: int) -> np.ndarray:
    """Raster index of every patch, listed merge block by merge block."""
    grid = np.arange(h * w).reshape(h // MERGE, MERGE, w // MERGE, MERGE)
    return grid.transpose(0, 2, 1, 3).reshape(-1)


@lru_cache(maxsize=32)
def vision_rope(h: int, w: int, head_dim: int, device: str) -> Rope:
    """Row/column angles of the vision tower, in merge order, float32."""
    dim = head_dim // 2
    inv = 1.0 / (10000.0 ** (np.arange(0, dim, 2, dtype=np.float32) / dim))
    raster = merge_order(h, w)
    rows, cols = np.divmod(raster, w)
    angles = np.stack([rows, cols], axis=-1)[..., None].astype(np.float32) * inv
    return _tables(angles.reshape(h * w, -1), device)


@lru_cache(maxsize=32)
def head_rope(h: int, w: int, head_dim: int, context: int, device: str) -> Rope:
    """The pixel head's 2-D table over half of each head; ``context`` rows are not rotated."""
    quarter = head_dim // 4
    inv = 1.0 / (10000.0 ** (np.arange(0, quarter, 2, dtype=np.float32) / quarter))
    rows, cols = np.divmod(np.arange(h * w), w)
    angles = np.concatenate([rows[:, None] * inv, cols[:, None] * inv], axis=-1)
    angles = np.concatenate([np.zeros((context, angles.shape[1])), angles])
    return _tables(angles.astype(np.float32), device)


def text_angles(
    position_ids: np.ndarray, head_dim: int, theta: float, section: tuple[int, ...]
) -> np.ndarray:
    """Interleaved multimodal RoPE: ``(3, L)`` ids to ``(L, head_dim / 2)`` angles."""
    inv = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
    freqs = position_ids.astype(np.float32)[..., None] * inv.astype(np.float32)
    out = freqs[0].copy()
    for axis in (1, 2):
        idx = slice(axis, section[axis] * 3, 3)
        out[:, idx] = freqs[axis][:, idx]
    return out


def text_rope(
    position_ids: list[np.ndarray],
    head_dim: int,
    theta: float,
    section: tuple[int, ...],
    device: str,
) -> Rope:
    """Decoder tables for one ``(3, L)`` id array per batch row."""
    rope = _tables(
        np.concatenate(
            [text_angles(p, head_dim, theta, section) for p in position_ids]
        ),
        device,
    )
    if len(position_ids) == 1:
        return rope
    n = position_ids[0].shape[1]
    ids = np.arange(len(position_ids) * n).reshape(len(position_ids), 1, n)
    return Rope(rope.cos, rope.sin, lucid.tensor(ids, device=device).long())


def image_runs(ids: list[int]) -> list[tuple[int, int]]:
    """``[start, end)`` of every contiguous run of image tokens."""
    pad = np.concatenate([[0], np.asarray(ids) == IMG_PAD, [0]]).astype(np.int8)
    edges = np.flatnonzero(np.diff(pad))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2], strict=True)]


def mrope_ids(ids: list[int], grids: list[tuple[int, int]]) -> np.ndarray:
    """``(3, L)`` temporal/row/column ids; ``grids`` are the images' patch grids in order."""
    runs = image_runs(ids)
    if len(runs) != len(grids):
        raise ValueError(f"{len(runs)} image blocks but {len(grids)} grids")
    out = np.zeros((3, len(ids)), dtype=np.int64)
    pos = prev = 0
    for (start, end), (gh, gw) in zip(runs, grids, strict=True):
        h, w = gh // MERGE, gw // MERGE
        if end - start != h * w:
            raise ValueError(
                f"image block of {end - start} tokens for a {h}x{w} merged grid"
            )
        out[:, prev:start] = pos + np.arange(start - prev)
        pos += start - prev
        rows, cols = np.divmod(np.arange(h * w), w)
        out[0, start:end], out[1, start:end], out[2, start:end] = (
            pos,
            pos + rows,
            pos + cols,
        )
        pos += max(1, h, w)
        prev = end
    out[:, prev:] = pos + np.arange(len(ids) - prev)
    return out


def causal_image_mask(ids: list[int]) -> np.ndarray:
    """``(L, L)`` keep-mask: causal, and bidirectional inside each image."""
    keep = np.tril(np.ones((len(ids), len(ids)), dtype=bool))
    for a, b in image_runs(ids):
        keep[a:b, a:b] = True
    return keep
