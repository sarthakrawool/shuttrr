"""Configuration models for MAGI-2 MLX with SSD expert streaming."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional


@dataclass
class MHCConfig:
    num_stream: int = 4


@dataclass
class MoEConfig:
    num_experts: int = 256
    top_k: int = 8
    route_scale: float = 5.16
    num_heads: int = 16
    moe_layers: list[int] = field(default_factory=lambda: list(range(2, 38)))
    expert_intermediate_size: int = 2048
    shared_expert_intermediate_size: int = 2048
    modality_specific_expert_intermediate_size: int = 2048
    split_merge_intermediate_size: Optional[int] = 8192


@dataclass
class ModelConfig:
    num_layers: int = 40
    hidden_size: int = 6144
    head_dim: int = 128
    num_heads_q: int = 64
    num_heads_kv: int = 8
    video_in_channels: int = 48
    audio_in_channels: int = 64
    text_in_channels: int = 5120
    intermediate_size: int = 16384
    mm_layers: list[int] = field(default_factory=lambda: [0, 1, 38, 39])
    use_multimodal_rope: bool = True
    mhc_config: MHCConfig = field(default_factory=MHCConfig)
    moe_config: MoEConfig = field(default_factory=MoEConfig)

    @classmethod
    def from_dict(cls, data: dict) -> "ModelConfig":
        mhc = MHCConfig(**data.get("mhc_config", {}))
        moe = MoEConfig(**data.get("moe_config", {}))
        kwargs = {k: v for k, v in data.items() if k not in ("mhc_config", "moe_config")}
        return cls(mhc_config=mhc, moe_config=moe, **kwargs)

    @classmethod
    def from_json(cls, path: str | Path) -> "ModelConfig":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    def to_dict(self) -> dict:
        return {
            "num_layers": self.num_layers,
            "hidden_size": self.hidden_size,
            "head_dim": self.head_dim,
            "num_heads_q": self.num_heads_q,
            "num_heads_kv": self.num_heads_kv,
            "video_in_channels": self.video_in_channels,
            "audio_in_channels": self.audio_in_channels,
            "text_in_channels": self.text_in_channels,
            "intermediate_size": self.intermediate_size,
            "mm_layers": list(self.mm_layers),
            "use_multimodal_rope": self.use_multimodal_rope,
            "mhc_config": {"num_stream": self.mhc_config.num_stream},
            "moe_config": {
                "num_experts": self.moe_config.num_experts,
                "top_k": self.moe_config.top_k,
                "route_scale": self.moe_config.route_scale,
                "num_heads": self.moe_config.num_heads,
                "moe_layers": list(self.moe_config.moe_layers),
                "expert_intermediate_size": self.moe_config.expert_intermediate_size,
                "shared_expert_intermediate_size": self.moe_config.shared_expert_intermediate_size,
                "modality_specific_expert_intermediate_size": self.moe_config.modality_specific_expert_intermediate_size,
                "split_merge_intermediate_size": self.moe_config.split_merge_intermediate_size,
            },
        }


@dataclass
class QuantConfig:
    mode: Literal["mxfp4", "affine", "nvfp4", "none"] = "mxfp4"
    bits: int = 4
    group_size: int = 32
    quantize_dense_linear: bool = False

    @classmethod
    def from_dict(cls, data: dict) -> "QuantConfig":
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})

    def to_dict(self) -> dict:
        return {
            "mode": self.mode,
            "bits": self.bits,
            "group_size": self.group_size,
            "quantize_dense_linear": self.quantize_dense_linear,
        }


@dataclass
class DataProxyConfig:
    time_channel_dim: int = 64
    audio_latent_fps: float = 44100.0 / 1024.0
    time_pos_fps: float = 5.0


@dataclass
class Magi2MLXConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    quant: QuantConfig = field(default_factory=QuantConfig)
    data_proxy: DataProxyConfig = field(default_factory=DataProxyConfig)
    vae_stride: tuple[int, int, int] = (4, 16, 16)
    z_dim: int = 48
    num_inference_steps: int = 16
    shift: float = 7.0
    audio_shift: float = 3.0
    video_decoder: Literal["turbo", "wan"] = "turbo"
    ckpt_root: str = "./ckpt"
    base_dir: Optional[str] = None
    text_encoder_dir: Optional[str] = None
    turbo_vae_dir: Optional[str] = None
    wan_vae_path: Optional[str] = None
    ear_vae_dir: Optional[str] = None
    audio_latent_stats_path: Optional[str] = None
    resident_moe_layers: int = 8
    use_nocache_io: bool = True
    moe_token_chunk: int = 16384
    mhc_token_chunk: int = 8192
    lora_path: Optional[str] = None
    lora_strength: float = 1.0
    dense_bits: int = 8

    def resolve_paths(self) -> "Magi2MLXConfig":
        root = Path(self.ckpt_root)
        if self.base_dir is None:
            self.base_dir = str(root / "base_mxfp4")
        if self.text_encoder_dir is None:
            self.text_encoder_dir = str(root / "text_encoder")
        if self.turbo_vae_dir is None:
            self.turbo_vae_dir = str(root / "turbo_vae")
        if self.wan_vae_path is None:
            self.wan_vae_path = str(root / "vae" / "Wan2.2_VAE.pth")
        if self.ear_vae_dir is None:
            self.ear_vae_dir = str(root / "ear_vae")
        if self.audio_latent_stats_path is None:
            self.audio_latent_stats_path = str(Path(self.base_dir) / "audio_latent_stats.safetensors")
        return self
