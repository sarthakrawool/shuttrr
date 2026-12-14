"""The Ideogram 4.6 dev flow-matching transformer in MLX.

``Transformer`` mirrors ``Ideogram4_6Transformer`` in the vendored torch code, with one
split made explicit: the reference applies ``llm_cond_norm`` + ``llm_cond_proj`` to the
53248-wide Qwen taps inside every forward call, on a sequence that is mostly zeros.  Those
ops are per token and the text rows never change, so :func:`conditioning.project_llm`
runs them once per still and passes the projected 4608-wide rows in.  The parameters stay
on this module (``llm_cond_norm`` / ``llm_cond_proj``) for that call and for streaming
accounting; the forward itself starts at ``input_proj`` exactly like the reference's
post-projection lines.

The forward also accepts precomputed RoPE tables and the segment mask.  Both depend only
on the packed conditioning, so the sampler builds them once and reuses them across steps;
the values are the ones the reference would recompute each step.
"""

from __future__ import annotations

from typing import Any, Iterable, Optional

import mlx.core as mx
from mlx import nn
from mlx.utils import tree_flatten

from .blocks import (
  IMAGE_TOKENS,
  LLM_NORM_EPS,
  LLM_TOKENS,
  PADDING,
  PRECISION,
  REFERENCE_TOKENS,
  Block,
  EmbedScalar,
  FinalLayer,
  MRoPE,
  RMSNorm,
  f32,
  layer_norm,
  linear_layer,
  segment_mask,
  silu,
  normalize_transformer_name,
)

#: ``config.json`` of the released transformer
DEFAULT_CONFIG: dict[str, Any] = {
  "emb_dim": 4608,
  "num_layers": 34,
  "num_heads": 18,
  "intermediate_size": 12288,
  "adaln_dim": 512,
  "in_channels": 128,
  "ref_in_channels": 512,
  "llm_features_dim": 53248,
  "rope_theta": 5_000_000,
  "mrope_section": (24, 20, 20),
  "norm_eps": 1e-5,
}


def config_from_json(data: dict[str, Any]) -> dict[str, Any]:
  """Translate a diffusers ``config.json`` into :data:`DEFAULT_CONFIG` keys."""
  cfg = dict(DEFAULT_CONFIG)
  for key in ("in_channels", "ref_in_channels", "llm_features_dim", "rope_theta", "num_layers",
              "intermediate_size", "num_attention_heads", "attention_head_dim", "norm_eps"):
    if key in data:
      cfg[{"num_attention_heads": "num_heads", "attention_head_dim": "_head_dim"}.get(key, key)] = data[key]
  if "adaln_dim" in data:
    cfg["adaln_dim"] = data["adaln_dim"]
  if "mrope_section" in data:
    cfg["mrope_section"] = tuple(int(v) for v in data["mrope_section"])
  if "_head_dim" in cfg:
    head_dim = cfg.pop("_head_dim")
    cfg["emb_dim"] = cfg["num_heads"] * head_dim
  return cfg


class Transformer(nn.Module):
  """The 34-block Ideogram 4.6 DiT plus its input embeddings and final layer."""

  def __init__(
    self,
    *,
    emb_dim: int = 4608,
    num_layers: int = 34,
    num_heads: int = 18,
    intermediate_size: int = 12288,
    adaln_dim: int = 512,
    in_channels: int = 128,
    ref_in_channels: int = 512,
    llm_features_dim: int = 53248,
    rope_theta: int = 5_000_000,
    mrope_section: tuple[int, ...] = (24, 20, 20),
    norm_eps: float = 1e-5,
    build_layers: bool = True,
  ) -> None:
    super().__init__()
    self.emb_dim = emb_dim
    self.num_layers = num_layers
    self.num_heads = num_heads
    self.head_dim = emb_dim // num_heads
    self.adaln_dim = adaln_dim
    self.in_channels = in_channels
    self.ref_in_channels = ref_in_channels
    self.llm_features_dim = llm_features_dim

    self.input_proj = nn.Linear(in_channels, emb_dim, bias=True)
    self.ref_latent_proj = nn.Linear(ref_in_channels, emb_dim, bias=True)
    self.llm_cond_norm = RMSNorm(llm_features_dim, eps=LLM_NORM_EPS)
    self.llm_cond_proj = nn.Linear(llm_features_dim, emb_dim, bias=True)
    self.t_embedding = EmbedScalar(emb_dim, range_min=0.0, range_max=1.0)
    self.adaln_proj = nn.Linear(emb_dim, adaln_dim, bias=True)
    self.embed_image_indicator = nn.Embedding(2, emb_dim)
    self.reference_latent_indicator = nn.Embedding(2, emb_dim)
    self.rotary_emb = MRoPE(head_dim=self.head_dim, base=rope_theta, mrope_section=mrope_section)
    self.layers = [
      Block(emb_dim, intermediate_size, num_heads, adaln_dim) for _ in range(num_layers)
    ] if build_layers else []
    self.final_layer = FinalLayer(emb_dim, in_channels, adaln_dim)

  # -- conditioning helpers -----------------------------------------------------------------

  def prepare(self, position_ids: mx.array, segment_ids: mx.array):
    """``(cos, sin, mask)`` in the dtypes the blocks use; constant across sampler steps."""
    cos, sin = self.rotary_emb(position_ids)
    return cos.astype(PRECISION), sin.astype(PRECISION), segment_mask(segment_ids)

  def adaln_input(self, t: Any) -> mx.array:
    """Reference ``F.silu(adaln_proj(t_embedding(t)))`` -> ``(B, 1, adaln_dim)`` bf16."""
    if not isinstance(t, mx.array):
      t = mx.array([t], dtype=mx.float32)
    t = t.astype(PRECISION)                       # the reference casts t to the param dtype
    cond = self.t_embedding(t)
    if t.ndim == 1:
      cond = cond[:, None, :]
    return silu(linear_layer(cond, self.adaln_proj))

  # -- forward ------------------------------------------------------------------------------

  def __call__(
    self,
    *,
    llm_features: mx.array,
    x: mx.array,
    ref_latents: mx.array,
    t: Any,
    position_ids: mx.array,
    segment_ids: mx.array,
    indicator: mx.array,
    cos: Optional[mx.array] = None,
    sin: Optional[mx.array] = None,
    mask: Optional[mx.array] = None,
    blocks: Optional[Any] = None,
    eval_blocks: bool = True,
  ) -> mx.array:
    """Velocity prediction ``(B, L, in_channels)`` in float32.

    ``llm_features`` is the already-projected text conditioning (``project_llm``): non-text
    rows are zero.  ``blocks`` is an optional callable
    ``(h, cos, sin, mask, adaln_input) -> h`` used by the streaming loader; when omitted the
    resident ``self.layers`` run.
    """
    if not isinstance(indicator, mx.array):
      indicator = mx.array(indicator, dtype=mx.int32)
    if cos is None or sin is None:
      cos, sin = self.rotary_emb(position_ids)
      cos, sin = cos.astype(PRECISION), sin.astype(PRECISION)
    if mask is None:
      mask = segment_mask(segment_ids)

    x = x.astype(PRECISION)
    ref_latents = ref_latents.astype(PRECISION)
    llm_features = llm_features.astype(PRECISION)

    image_mask = (indicator == IMAGE_TOKENS).astype(PRECISION)[..., None]
    llm_mask = (indicator == LLM_TOKENS).astype(PRECISION)[..., None]
    ref_mask = (indicator == REFERENCE_TOKENS).astype(PRECISION)[..., None]

    x = linear_layer(x * image_mask, self.input_proj) * image_mask
    ref_latents = linear_layer(ref_latents * ref_mask, self.ref_latent_proj) * ref_mask

    adaln_input = self.adaln_input(t)

    h = x + (llm_features * llm_mask) + ref_latents
    h = h + self.embed_image_indicator((indicator == IMAGE_TOKENS).astype(mx.int32))
    h = h + self.reference_latent_indicator((indicator == REFERENCE_TOKENS).astype(mx.int32))

    if blocks is not None:
      h = blocks(h, cos, sin, mask, adaln_input)
    else:
      if not self.layers:
        raise ValueError("this Transformer was built without layers; pass a block runner")
      for layer in self.layers:
        h = layer(h, mask, cos, sin, adaln_input)
        if eval_blocks:
          mx.eval(h)

    out = self.final_layer(h, adaln_input)
    return out.astype(mx.float32)

  # -- loading ----------------------------------------------------------------------------

  @classmethod
  def from_component(cls, component, *, config: Optional[dict[str, Any]] = None,
                     build_layers: bool = True, eval_weights: bool = True,
                     on_block: Optional[Any] = None,
                     quantize: Optional[Any] = None) -> "Transformer":
    """Build from a ``weights.Component``-like object (``names()`` / ``load()``).

    Only the tensors this module needs are read, so the raw two-shard checkpoint loads
    through ``Component.load(..., nocache=True)`` with bounded memory.

    ``quantize(module, local_names)`` is called once for the non-layer tensors and once
    per block *before* that scope is loaded, so an 8-bit build can replace the Linears with
    MLX ``QuantizedLinear`` modules and then set the stored ``.weight`` / ``.scales`` /
    ``.biases`` triples.  The hook receives module-local parameter names (``layers.0.``
    stripped inside a block), which is what it needs to decide which modules the build
    quantised.
    """
    cfg = dict(DEFAULT_CONFIG)
    if config:
      cfg.update(config)
    model = cls(build_layers=build_layers, **cfg)
    all_names = list(component.names())

    def scoped(predicate):
      out = []
      for name in all_names:
        local = normalize_transformer_name(name)
        if predicate(name, local):
          out.append((name, local))
      return out

    per_block = build_layers and on_block is not None
    if per_block:
      shell = scoped(lambda name, local: not name.startswith("layers."))
    elif build_layers:
      shell = scoped(lambda name, local: True)
    else:
      shell = scoped(lambda name, local: not name.startswith("layers."))
    if not shell:
      raise ValueError("component has none of the transformer tensors")

    if quantize is not None:
      # module-local names: the hook's paths are relative to the module it quantizes
      quantize(model, [l for _, l in shell])
    wanted = {name for name, _ in tree_flatten(model.parameters())}
    keep = [(n, l) for n, l in shell if l in wanted]
    if per_block:
      shell_params = component.load([n for n, _ in keep], nocache=True)
      # strict=False: the RoPE frequencies are derived in __init__, not stored.
      model.load_weights([(l, shell_params[n]) for n, l in keep], strict=False)
      del shell_params
      for i in range(cfg["num_layers"]):
        prefix = f"layers.{i}."
        block = scoped(lambda name, local, p=prefix: name.startswith(p))
        block = [(n, l[len(prefix):]) for n, l in block]
        if quantize is not None:
          quantize(model.layers[i], [l for _, l in block])
        wanted_i = {name for name, _ in tree_flatten(model.layers[i].parameters())}
        params = component.load([n for n, _ in block], nocache=True)
        pairs = [(l, params[n]) for n, l in block if l in wanted_i]
        if not pairs:
          raise ValueError(f"component has no tensors for block {i}")
        missing = wanted_i - {l for l, _ in pairs}
        if missing:
          raise ValueError(f"block {i}: missing tensors {sorted(missing)[:5]}")
        model.layers[i].load_weights(pairs)
        del pairs
        mx.eval(model.layers[i].parameters())
        on_block(i)
    else:
      params = component.load([n for n, _ in keep], nocache=True)
      model.load_weights([(l, params[n]) for n, l in keep], strict=False)
      del params
    if eval_weights:
      mx.eval(model.parameters())
    return model


def parameter_names(model: nn.Module) -> list[str]:
  return [name for name, _ in tree_flatten(model.parameters())]


def transformer_tensor_names(component) -> Iterable[str]:
  """Checkpoint names that belong to the transformer (as opposed to a shard's extras)."""
  for name in component.names():
    yield name
