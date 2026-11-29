"""Reading Kandinsky ImageSR 2.0 weights into the MLX modules of shutter.families.kandinsky_isr.model.

Two folder layouts load:

* the official Diffusers bundle (kandinskylab/Kandinsky-ImageSR-2.0, as `snapshot_download` writes it):
  `model_index.json`, `transformer/{config.json, diffusion_pytorch_model.safetensors}`,
  `vae/{config.json, diffusion_pytorch_model.safetensors}`. The DiT's tensor names are already the MLX names
  (bf16); the VAE's convolution weights are transposed to MLX's channels-last layout and the decoder names mapped to
  the mflux layout of shutter.families.zimage.model.Decoder, as they are read.
* a Shuttrr build written by shutter.families.kandinsky_isr.convert (`kandinsky_isr.json` at the top): the same DiT
  names with the block linears stored 8-bit (weight / scales / biases), and the VAE already in MLX layout.

Nothing is read up front: tensors are read per part (the tables, one block, the VAE) when that part is built.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

GB = 1024**3
BUILD_FILE = "kandinsky_isr.json"
_BLOCK = re.compile(r"^visual_transformer_blocks\.(\d+)\.")
#: the block linears an 8-bit build quantizes (everything else stays in its stored float dtype)
QUANT_TARGETS = ("self_attention.to_query", "self_attention.to_key", "self_attention.to_value",
                 "self_attention.out_layer", "feed_forward.in_layer", "feed_forward.out_layer")


def block_of(name: str) -> Optional[int]:
    m = _BLOCK.match(name)
    return int(m.group(1)) if m else None


class Folder:
    """One model folder (official or Shuttrr build): configs and lazily opened tensors."""

    def __init__(self, root: Path):
        self.root = Path(root).expanduser()
        self.build = None
        bf = self.root / BUILD_FILE
        if bf.exists():
            self.build = json.loads(bf.read_text())
        self.official = self.build is None
        self.index = json.loads((self.root / "model_index.json").read_text()) if self.official else self.build["index"]
        self.dit_config = (json.loads((self.root / "transformer" / "config.json").read_text())
                           if self.official else self.build["transformer"])
        self.vae_config = (json.loads((self.root / "vae" / "config.json").read_text())
                           if self.official else self.build["vae"])
        self._dit_files = self._files("transformer")
        self._vae_files = self._files("vae")
        from shutter.core.stream import SafetensorsIndex
        self.dit_index = SafetensorsIndex([str(p) for p in self._dit_files])
        self.vae_index = SafetensorsIndex([str(p) for p in self._vae_files])

    def _files(self, sub: str) -> list[Path]:
        files = sorted((self.root / sub).glob("*.safetensors"))
        if not files:
            raise FileNotFoundError(f"no {sub} weights in {self.root}")
        return files

    def close(self) -> None:
        for ix in (self.dit_index, self.vae_index):
            try:
                ix.close()
            except Exception:
                pass

    # ---- facts
    @property
    def bits(self) -> int:
        return int((self.build or {}).get("bits", 16))

    @property
    def baked_timesteps(self) -> list[float]:
        return [float(v) for v in self.dit_config.get("baked_timesteps") or []]

    def model_kwargs(self) -> dict[str, Any]:
        c = self.dit_config
        if not c.get("baked_visual_modulation", False):
            raise ValueError("this Kandinsky ImageSR folder is not the baked-modulation release (transformer config "
                             "has no baked_visual_modulation): download kandinskylab/Kandinsky-ImageSR-2.0 again")
        return dict(in_visual_dim=int(c["in_visual_dim"]), out_visual_dim=int(c["out_visual_dim"]),
                    time_dim=int(c["time_dim"]), patch_size=tuple(c["patch_size"]), model_dim=int(c["model_dim"]),
                    ff_dim=int(c["ff_dim"]), num_visual_blocks=int(c["num_visual_blocks"]),
                    axes_dims=tuple(c["axes_dims"]), baked_latent_size=int(c["baked_latent_size"]),
                    n_timesteps=len(self.baked_timesteps))

    def dit_names(self, keep: Callable[[str], bool] = lambda n: True) -> list[str]:
        return [n for n in self.dit_index.names() if keep(n)]

    def dit_bytes(self, keep: Callable[[str], bool] = lambda n: True) -> int:
        return sum(self.dit_index.entries[n].nbytes for n in self.dit_index.names() if keep(n))

    def n_blocks(self) -> int:
        return len({block_of(n) for n in self.dit_index.names() if block_of(n) is not None})

    def block_bytes(self) -> int:
        return self.dit_bytes(lambda n: block_of(n) == 0)

    def vae_bytes(self) -> int:
        return sum(self.vae_index.entries[n].nbytes for n in self.vae_index.names())

    # ---- reading
    def read_dit(self, names: Iterable[str], nocache: bool = True) -> dict[str, Any]:
        from shutter.core.stream import to_mlx_array
        ix = self.dit_index
        if nocache:
            ix.set_nocache(True)
        return {n: to_mlx_array(ix.read(n), ix.entries[n].dtype) for n in names}

    def read_vae(self, encoder: bool = True, decoder: bool = True) -> dict[str, Any]:
        """{MLX module name: array} for the VAE parts asked for (official names mapped, convs transposed)."""
        from shutter.core.stream import to_mlx_array
        import mlx.core as mx
        ix = self.vae_index
        out: dict[str, Any] = {}
        for n in ix.names():
            if n.startswith("encoder.") and not encoder or n.startswith("decoder.") and not decoder:
                continue
            if not (n.startswith("encoder.") or n.startswith("decoder.")):
                continue
            a = to_mlx_array(ix.read(n), ix.entries[n].dtype)
            if self.official:
                n, a = official_vae_tensor(n, a)
            out[n] = a
        mx.eval(list(out.values()))
        return out


#: diffusers decoder names whose module is wrapped (.conv / .norm) in the mflux decoder layout
_WRAPPED = {"decoder.conv_in": "decoder.conv_in.conv", "decoder.conv_out": "decoder.conv_out.conv",
            "decoder.conv_norm_out": "decoder.conv_norm_out.norm"}


def official_vae_tensor(name: str, a):
    """A diffusers AutoencoderKL tensor -> (MLX name, MLX array): 4-D conv weights OIHW -> OHWI; the decoder's
    conv_in / conv_out / conv_norm_out gain the mflux wrapper names; the mid-block attention's 1x1-conv style
    weights (older checkpoints store them [C, C, 1, 1]) become linear weights."""
    import mlx.core as mx
    base, _, leaf = name.rpartition(".")
    if base in _WRAPPED:
        name = f"{_WRAPPED[base]}.{leaf}"
    if ".attentions." in name and a.ndim == 4:
        a = a.reshape(a.shape[0], a.shape[1])
    elif a.ndim == 4:
        a = mx.transpose(a, (0, 2, 3, 1))
    return name, a


def load_module(module, weights: dict[str, Any], *, strict_missing: bool = True) -> None:
    """Set `weights` into `module`, quantizing first the linears that were stored quantized (the Z-Image loader)."""
    from shutter.families.zimage.weights import load_into
    load_into(module, weights, strict_missing=strict_missing)


def strip(weights: dict[str, Any], prefix: str) -> dict[str, Any]:
    return {k[len(prefix):]: v for k, v in weights.items() if k.startswith(prefix)}
