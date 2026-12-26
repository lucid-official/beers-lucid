"""Checkpoint names to this package's, and the strict loader."""

import json
import re
from collections.abc import Iterator
from pathlib import Path

import lucid
from lucid import Tensor
from lucid.nn.utils import skip_init
from lucid.serialization import safe_open

from beers_lucid.config import BeersConfig
from beers_lucid.model import BeersForConditionalGeneration

# (checkpoint pattern, our name, slot).  Entries with a slot are parts of one fused
# matrix, concatenated along the output axis in slot order.
_BLOCK = (
    (r"attn\.qkv_proj", "attn.qkv", None),
    (r"attn\.o_proj", "attn.proj", None),
    (r"attn\.([qk]_norm)", r"attn.\1", None),
    (r"mlp\.gate_up_proj", "mlp.w12", None),
    (r"mlp\.down_proj", "mlp.w3", None),
    (r"input_layernorm", "norm1", None),
    (r"post_attention_layernorm", "norm2", None),
)
_DECODER = (
    (r"self_attn\.q_proj", "attn.qkv", 0),
    (r"self_attn\.k_proj", "attn.qkv", 1),
    (r"self_attn\.v_proj", "attn.qkv", 2),
    (r"self_attn\.o_proj", "attn.proj", None),
    (r"self_attn\.([qk]_norm)", r"attn.\1", None),
    (r"mlp\.gate_proj", "mlp.w12", 0),
    (r"mlp\.up_proj", "mlp.w12", 1),
    (r"mlp\.down_proj", "mlp.w3", None),
    (r"input_layernorm", "norm1", None),
    (r"post_attention_layernorm", "norm2", None),
)
_VISION = (
    (r"(norm[12]|attn\.qkv|attn\.proj)", r"\1", None),
    (r"mlp\.linear_(fc[12])", r"mlp.\1", None),
)
NAME_MAP: tuple[tuple[str, str, int | None], ...] = (
    (r"model\.language_model\.(embed_tokens|norm)", r"text.\1", None),
    *(
        (rf"model\.language_model\.layers\.(\d+)\.{a}", ("text.layers.{n}.", b), s)
        for a, b, s in _DECODER
    ),
    (r"model\.visual\.patch_embed\.proj", "vision.patch_embed", None),
    (r"model\.visual\.pos_embed", "vision.pos_embed", None),
    *(
        (rf"model\.visual\.blocks\.(\d+)\.{a}", ("vision.blocks.{n}.", b), s)
        for a, b, s in _VISION
    ),
    (r"model\.visual\.merger\.norm", "vision.merger.norm", None),
    (r"model\.visual\.merger\.linear_(fc[12])", r"vision.merger.\1", None),
    (r"time_token\.fc([12])", r"time_token.linear_\1", None),
    (r"cheers_time_embeddings\.(low|high)_fc([12])", r"head.\1_time.linear_\2", None),
    (r"diffusion_head_(low|high)\.time_proj", r"head.\1.time_proj", None),
    (r"diffusion_head_(low|high)\.diffusion_head_b\.norm_final", r"head.\1.norm", None),
    (r"diffusion_head_(low|high)\.diffusion_head_b\.linear", r"head.\1.linear", None),
    *(
        (
            rf"diffusion_head_{part}\.diffusion_head_a\.(\d+)\.{a}",
            (f"head.{part}.blocks.{{n}}.", b),
            s,
        )
        for part in ("low", "high")
        for a, b, s in _BLOCK
    ),
    *(
        (
            rf"diffusion_head_high_post\.layers\.(\d+)\.{a}",
            ("head.post.blocks.{n}.", b),
            s,
        )
        for a, b, s in _BLOCK
    ),
    (r"cheers_hi_gate\.(gate_fc[12])", r"head.gate.\1", None),
    (r"cheers_hi_gate\.patch_info_norm", "head.gate.patch_norm", None),
    (r"cheers_hi_gate\.hi_adapter_(fc[12])", r"head.gate.adapter_\1", None),
    (r"cheers_hi_gate\.hi_info_norm", "head.gate.info_norm", None),
    (r"cheers_hi_gate\.layer_norm", "head.gate.out_norm", None),
)
# In the checkpoint but read by no code path of the release: it takes the merger's output
# and drops the deep-stack features, so these are skipped by name rather than by accident.
UNUSED = re.compile(r"model\.visual\.deepstack_merger_list\.\d+\..+")
# Kept in float32 whatever the model's dtype: the vision tower (run once per step whatever
# the guidance, 5-13% slower than bfloat16) and small projections and norms whose rounding the
# layers after them amplify.  The decoder and the heads' blocks, 93% of the weights, follow it.
FP32 = re.compile(
    r"vision\..+|time_token\..+|head\.(low|high)_time\..+|head\.gate\..+"
    r"|head\.(low|high)\.(time_proj|linear)\..+|.*norm[12]?\.(weight|bias)"
)


def translate(name: str) -> tuple[str, int | None] | None:
    """``(our name, slot)`` of a checkpoint tensor; ``None`` for one the release never reads."""
    if UNUSED.fullmatch(name):
        return None
    stem, _, kind = name.rpartition(".")
    for pattern, target, slot in NAME_MAP:
        found = re.fullmatch(pattern, stem)
        if found is None:
            continue
        if isinstance(target, tuple):  # numbered layer: group 1 is the index
            head, tail = target
            tail = tail.replace(r"\1", found.group(2)) if r"\1" in tail else tail
            return f"{head.format(n=found.group(1))}{tail}.{kind}", slot
        return f"{found.expand(target)}.{kind}", slot
    raise KeyError(f"checkpoint tensor {name!r} has no place in this model")


def checkpoint_tensors(folder: Path) -> Iterator[tuple[str, Path]]:
    """Every tensor name with the shard that holds it."""
    index = json.loads(
        (folder / "model.safetensors.index.json").read_text(encoding="utf-8")
    )
    for name, shard in index["weight_map"].items():
        yield name, folder / shard


def load_model(
    folder: str | Path, *, dtype: lucid.dtype = lucid.bfloat16, device: str = "metal"
) -> BeersForConditionalGeneration:
    """Build the model of a release folder; a missing, extra or misshapen tensor is an error."""
    folder = Path(folder)
    config = BeersConfig.from_checkpoint(folder)
    # Built on the target device: untouched Metal buffers take no physical memory, whereas a
    # CPU skeleton is resident in full (10 GB) until the last weight has replaced it.
    default = lucid.get_default_dtype(), lucid.get_default_device()
    lucid.set_default_dtype(dtype)
    lucid.set_default_device(device)
    try:
        model = skip_init(BeersForConditionalGeneration, config)
    finally:
        lucid.set_default_dtype(default[0])
        lucid.set_default_device(default[1])

    plan: dict[str, list[tuple[int, str, Path]]] = {}
    for name, shard in checkpoint_tensors(folder):
        place = translate(name)
        if place is not None:
            plan.setdefault(place[0], []).append((place[1] or 0, name, shard))

    own = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    if own.keys() != plan.keys():
        missing, extra = sorted(own.keys() - plan.keys()), sorted(
            plan.keys() - own.keys()
        )
        raise RuntimeError(
            f"checkpoint does not fit: missing {missing[:5]}, unexpected {extra[:5]}"
        )

    # One leaf module at a time: ``load_state_dict`` copies what it is given and the freshly
    # built module holds memory too, so loading everything at once would peak at three models.
    shards = {
        s: safe_open(str(s), device="cpu")
        for s in {p[2] for ps in plan.values() for p in ps}
    }
    leaves: dict[str, list[str]] = {}
    for ours in plan:
        leaves.setdefault(ours.rpartition(".")[0], []).append(ours)
    for path, names in leaves.items():
        state: dict[str, Tensor] = {}
        for ours in names:
            want = lucid.float32 if FP32.fullmatch(ours) else dtype
            tensors = [
                shards[s].get_tensor(n).to(device).to(want)
                for _, n, s in sorted(plan[ours])
            ]
            t = lucid.cat(tensors, dim=0) if len(tensors) > 1 else tensors[0]
            if ours == "vision.patch_embed.weight":
                t = t.reshape(int(t.shape[0]), -1)
            if tuple(t.shape) != own[ours]:
                raise RuntimeError(
                    f"{ours}: checkpoint has {tuple(t.shape)}, model wants {own[ours]}"
                )
            state[ours.rpartition(".")[2]] = t
        leaf = model.get_submodule(path)
        leaf.load_state_dict(state, strict=True, assign=True)
        lucid.eval(*leaf.parameters())
    lucid.metal.empty_cache()
    return model.eval()
