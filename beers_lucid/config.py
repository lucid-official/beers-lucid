"""Configuration of the three parts, on lucid's own config bases."""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar, Self

from lucid.models import ModelConfig
from lucid.models.generative._common._config import DiffusionModelConfig, PredictionType
from lucid.models.text._common._config import LanguageModelConfig, TextActivation

# Token ids fixed by the checkpoint's tokenizer (modeling_cheers_v2.py, "Token IDs").
IMG_PAD, BOI, EOI, TIME = 151655, 151652, 151653, 151661
IM_START, IM_END = 151644, 151645
EOS_IDS = (151645, 151643)

PATCH = 16  # pixels per grid unit
MERGE = 2  # grid units per language-model token, each way
PIXEL_DIM = 3 * PATCH * PATCH


@dataclass(frozen=True)
class BeersVisionConfig(ModelConfig):
    """The Qwen3-VL vision tower."""

    model_type: ClassVar[str] = "beers_vision"
    hidden_size: int = 1024
    depth: int = 24
    num_heads: int = 16
    intermediate_size: int = 4096
    num_position_embeddings: int = 2304
    out_hidden_size: int = 2560
    temporal_patch_size: int = 2
    layer_norm_eps: float = 1e-6


@dataclass(frozen=True)
class BeersTextConfig(LanguageModelConfig):
    """The Qwen3-VL decoder; ``head_dim`` is not ``hidden_size / heads`` here."""

    model_type: ClassVar[str] = "beers_text"
    vocab_size: int = 151936
    hidden_size: int = 2560
    num_hidden_layers: int = 36
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    intermediate_size: int = 9728
    hidden_act: TextActivation = "silu"
    max_position_embeddings: int = 262144
    pad_token_id: int | None = 151643
    bos_token_id: int | None = 151643
    eos_token_id: int | tuple[int, ...] | None = EOS_IDS
    hidden_dropout: float = 0.0
    attention_dropout: float = 0.0
    layer_norm_eps: float = 1e-6
    rope_theta: float = 5_000_000.0
    mrope_section: tuple[int, ...] = (24, 20, 20)


@dataclass(frozen=True)
class BeersConfig(DiffusionModelConfig):
    """The whole model: decoder, vision tower and pixel head."""

    model_type: ClassVar[str] = "beers"
    prediction_type: PredictionType = "sample"
    text: BeersTextConfig = field(default_factory=BeersTextConfig)
    vision: BeersVisionConfig = field(default_factory=BeersVisionConfig)
    time_dim: int = 1024
    time_token_freq_dim: int = 256
    low_num_layers: int = 4
    high_num_layers: int = 6
    high_dim: int = 1024
    high_num_heads: int = 16
    post_num_layers: int = 3
    gate_bottleneck: int = 64

    @classmethod
    def from_checkpoint(cls, folder: str | Path) -> Self:
        """Read the release's ``config.json``, refusing options this port does not implement."""
        raw = json.loads((Path(folder) / "config.json").read_text(encoding="utf-8"))
        t, v, h = raw["text_config"], raw["vision_config"], raw["transfusion_config"]
        for key in ("latent_noise", "latent_output"):
            if h.get(key):
                raise NotImplementedError(f"{key}=true needs the FLUX.2 VAE, which is not ported")
        fixed = {
            "diffusion_head_qk_norm": (h["diffusion_head_qk_norm"], True),
            "low_patch_size": (h["low_patch_size"], MERGE),
            "high_patch_size": (h["high_patch_size"], 1),
            "high_output_dim": (h["high_output_dim"], PIXEL_DIM),
            "patch_size": (v["patch_size"], PATCH),
            "spatial_merge_size": (v["spatial_merge_size"], MERGE),
            "high_num_kv_heads": (h["high_num_kv_heads"], h["high_num_heads"]),
        }
        for key, (got, want) in fixed.items():
            if got != want:
                raise NotImplementedError(f"{key}={got}; this port implements {want}")
        text = BeersTextConfig(
            vocab_size=t["vocab_size"],
            hidden_size=t["hidden_size"],
            num_hidden_layers=t["num_hidden_layers"],
            num_attention_heads=t["num_attention_heads"],
            num_key_value_heads=t["num_key_value_heads"],
            head_dim=t["head_dim"],
            intermediate_size=t["intermediate_size"],
            max_position_embeddings=t["max_position_embeddings"],
            layer_norm_eps=t["rms_norm_eps"],
            rope_theta=float(t["rope_theta"]),
            mrope_section=tuple(t["rope_scaling"]["mrope_section"]),
        )
        vision = BeersVisionConfig(
            hidden_size=v["hidden_size"],
            depth=v["depth"],
            num_heads=v["num_heads"],
            intermediate_size=v["intermediate_size"],
            num_position_embeddings=v["num_position_embeddings"],
            out_hidden_size=v["out_hidden_size"],
            temporal_patch_size=v["temporal_patch_size"],
        )
        return cls(
            text=text,
            vision=vision,
            time_dim=h["adaln_dim"],
            time_token_freq_dim=h["time_token_freq_dim"],
            low_num_layers=h["low_num_layers"],
            high_num_layers=h["high_num_layers"],
            high_dim=h["high_embed_dim"],
            high_num_heads=h["high_num_heads"],
            post_num_layers=h["high_post_num_layers"],
            gate_bottleneck=h["hi_bottleneck_dim"],
        )
