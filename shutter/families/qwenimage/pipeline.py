"""Qwen-Image-Edit-2511 on a Mac with little free memory (diffusers QwenImageEditPlusPipeline, Shuttrr memory steps).

Stages and what is in memory during each:

    read     each reference picture through the Qwen2.5-VL vision tower (1.3 GB bf16, whole), then the prompt through
             the language model one layer at a time: the token embedding (1.1 GB) for the lookup, then one 0.47 GB
             layer at a time, never the 15 GB encoder. Output: [L, 3584] bf16. Cached on disk by (build, prompt,
             pictures): asking again with another seed or setting skips this stage.
    encode   each reference picture through the VAE encoder (float32, one picture at a time): [1, n, 64] packed
             latents per picture (cached with the prompt).
    denoise  the MMDiT. resident / split: the whole transformer stays loaded (8-bit 21.6 GB, 4-bit 12.6 GB) and warm
             between requests; staged: loaded for the request, freed before the decode; stream_wide / stream_tight:
             the 60 blocks are read from the SSD as they run (SlotStreamer: preadv straight into reusable MLX slabs,
             8 / 2 block slots); only embedders + output (~0.3 GB) stay. adaptive: stream_tight that pins blocks while
             the Mac has room (shutter.core.adaptive). With guidance the positive and negative passes share each
             block's read (both run through block i before block i+1 is read).
    decode   the VAE decoder (mflux's, evaluated block by block).

Every memory step gives the same picture, bit for bit (same bytes, same ops).

Defaults follow the model card: `fast` = the Lightning 8-step LoRA (lightx2v Qwen-Image-Edit-2511-Lightning, Apache
2.0), guidance 1 (one pass per step) and Lightning's fixed shift-3 schedule; `full` = 40 steps, true CFG 4.0 with
negative prompt " " and the official schedule (two passes per step).
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from shutter.families.qwenimage import processor as PR
from shutter.families.zimage import weights as W
from shutter.families.zimage.pipeline import Meter

GB = 1024**3

RUNGS: dict[str, dict[str, Any]] = {
    "resident": {"window": 0, "keep": True},
    "split": {"window": 0, "keep": True},
    "staged": {"window": 0, "keep": False},
    "stream_wide": {"window": 8, "keep": False},
    "stream_tight": {"window": 2, "keep": False},
    "adaptive": {"window": 2, "keep": False, "adaptive": True},
}
MAX_REFS = 3


@dataclass
class Settings:
    prompt: str
    images: list = field(default_factory=list)      # reference picture paths (1..3)
    negative_prompt: str = " "
    width: Optional[int] = None
    height: Optional[int] = None
    steps: int = 8
    guidance: float = 1.0                           # true CFG scale; > 1 runs the negative pass
    seed: int = 42
    count: int = 1
    schedule: str = "lightning"                     # "lightning" | "official"
    loras: list = field(default_factory=list)       # [{"path", "strength"}]
    notes: list[str] = field(default_factory=list)

    @property
    def seeds(self) -> list[int]:
        return [int(self.seed) + i for i in range(max(1, int(self.count)))]

    @property
    def cfg(self) -> bool:
        return float(self.guidance) > 1.0


def file_digest(path) -> str:
    h = hashlib.sha256()
    with open(Path(path).expanduser(), "rb") as f:
        while b := f.read(1 << 22):
            h.update(b)
    return h.hexdigest()


class QwenEditPipeline:
    """One Shuttrr Qwen-Image build folder (shutter/families/qwenimage/convert.py)."""

    def __init__(self, model_dir: Path, model_id: str = "qwen-image-edit", *, pool=None,
                 report: Optional[Callable[[float, str], None]] = None,
                 check_cancelled: Optional[Callable[[], None]] = None, meter: Optional[Meter] = None):
        self.dir = Path(model_dir)
        self.model_id = model_id
        self.pool = pool
        self.report = report or (lambda p, s: None)
        self.check = check_cancelled or (lambda: None)
        self.meter = meter or Meter()
        self.info = json.loads((self.dir / "qwenimage.json").read_text()) if (self.dir / "qwenimage.json").exists() else {}
        self.dit_c = W.Component(self.dir / "transformer")
        self.te_variant = "bf16"
        self._te_c = self._vis_c = self._vae_c = None
        from shutter.families.qwenimage.model import DIT_CONFIG, TE_CONFIG, VISION_CONFIG
        over = self.info.get("config_overrides") or {}
        self.dit_cfg = {**DIT_CONFIG, **(over.get("dit") or {})}
        self.te_cfg = {**TE_CONFIG, **(over.get("te") or {})}
        self.vis_cfg = {**VISION_CONFIG, **(over.get("vision") or {})}
        self.text_cache_dir: Optional[Path] = None
        self.stream_stats: dict[str, Any] = {}
        self.adaptive_summary: dict[str, Any] = {}
        self.lora_info: list[dict[str, Any]] = []
        self.cache_hit = False
        import mlx.core as _mx
        # activation dtypes. "mflux" (default, the reference for these weights): float32 latents, transformer, VAE
        # and picture reader activations (weights stay 6/8/4-bit / bf16), float16 prompt embeddings; "bf16": diffusers'
        # dtypes (bf16 everywhere), faster and lighter, rounds differently
        self.set_precision("mflux")
        self.sigmas_override = None            # np.ndarray of steps + 1 sigmas (parity tests: mflux's schedule)
        self.rope_mode = "official"            # "official": Qwen2.5-VL mrope for picture tokens; "sequential": mflux
        self.always_cfg = False                # mflux runs the negative pass even at guidance 1
        self.vae_mode = "lowmem"               # "exact": mflux's VAE arithmetic (2x the memory); see vae.MODE
        self.preproc = "diffusers"             # "mflux": bicubic picture-reader resize, no "Picture 1:" prefix,
                                               # references VAE-encoded at the output size, default size = picture's
        # adaptive memory (set by the adapter)
        self.adaptive_config = None
        self.adaptive_log: Optional[str] = None
        self.adaptive_fixed: Optional[int] = None
        self.adaptive_protected = None
        self.adaptive_pending = 0
        self.adaptive_grant = None
        self.adaptive_base = 0

    # components open on first use (a test build may have only the transformer)
    @property
    def te_c(self):
        if self._te_c is None:
            self._te_c = W.Component(self.dir / "text_encoder")
        return self._te_c

    @te_c.setter
    def te_c(self, v):
        self._te_c = v

    @property
    def vis_c(self):
        if self._vis_c is None:
            self._vis_c = W.Component(self.dir / "vision")
        return self._vis_c

    @property
    def vae_c(self):
        if self._vae_c is None:
            self._vae_c = W.Component(self.dir / "vae")
        return self._vae_c

    def set_precision(self, mode: str) -> None:
        import mlx.core as mx
        if mode == "mflux":
            self.precision, self.dtype, self.embed_dtype, self.vae_dtype = mode, mx.float32, mx.float16, mx.float32
            self.te_dtype = mx.float32
            self.timestep_mode = "mflux"
        elif mode == "bf16":
            self.precision, self.dtype, self.embed_dtype, self.vae_dtype = mode, mx.bfloat16, mx.bfloat16, mx.bfloat16
            self.te_dtype = mx.bfloat16
            self.timestep_mode = "diffusers"
        else:
            raise ValueError(f"precision must be mflux or bf16, not {mode!r}")

    def use_te(self, variant: str) -> None:
        """Pick the prompt reader: "bf16" (as released), "q8" or "q4" (text_encoder_q8 / _q4 in the build)."""
        folder = {"bf16": "text_encoder", "q8": "text_encoder_q8", "q4": "text_encoder_q4"}[variant]
        if not (self.dir / folder).is_dir():
            raise FileNotFoundError(f"this build has no {folder}/")
        self.te_variant = variant
        self.te_c = W.Component(self.dir / folder)

    # ---- sizes
    def part_sizes(self) -> dict[str, int]:
        blk = W.part_bytes(self.dit_c, lambda n: n.startswith("transformer_blocks.0."))
        rest = W.part_bytes(self.dit_c, lambda n: not n.startswith("transformer_blocks."))
        return {"dit": self.dit_c.total_bytes(), "dit_block": blk, "dit_blocks": int(self.dit_cfg["num_layers"]),
                "dit_rest": rest, "te_embed": W.part_bytes(self.te_c, lambda n: n.startswith("embed_tokens.")),
                "te_layer": W.part_bytes(self.te_c, lambda n: n.startswith("layers.0.")),
                "te_layers": int(self.te_cfg["num_hidden_layers"]), "vision": self.vis_c.total_bytes(),
                "vae": self.vae_c.total_bytes()}

    # ---- read: picture reader + prompt
    def _cache_key(self, kind: str, *parts: str) -> Optional[Path]:
        if self.text_cache_dir is None:
            return None
        h = hashlib.sha256("\x00".join([kind, str(self.info.get("source_files") or self.dir), *parts]).encode())
        return Path(self.text_cache_dir) / f"{kind}-{h.hexdigest()[:32]}.safetensors"

    def encode_prompt(self, prompt: str, refs: list, ref_digests: list[str]):
        import mlx.core as mx
        key = self._cache_key("prompt", self.te_variant, self.rope_mode, self.precision, self.preproc, prompt, *ref_digests)
        if key is not None and key.exists():
            self.cache_hit = True
            return mx.load(str(key))["embeds"]
        from shutter.families.qwenimage import model as M
        vl = [PR.vl_input(im, "bicubic" if self.preproc == "mflux" else "lanczos") for im in refs]
        grids = [g for _, g in vl]
        tok = PR.Tokenizer(self.dir / "tokenizer")
        ids = tok.prompt_ids(prompt, grids, picture_prefix=self.preproc != "mflux")
        # vision tower, whole (1.3 GB), then freed
        vis = M.VisionTower(**self.vis_cfg)
        W.load_into(vis, self.vis_c.load(list(self.vis_c.weight_map), nocache=True))
        feats = vis(mx.array(np.concatenate([p for p, _ in vl], axis=0)), grids, dtype=self.te_dtype)
        mx.eval(feats)
        del vis
        gc.collect()
        mx.clear_cache()
        self.check()
        # token embedding (only the rows it needs are kept), image features in place of the image pads
        emb = M.TextEncoderEmbed(**self.te_cfg)
        W.load_into(emb, self.te_c.load(self.te_c.names("embed_tokens."), nocache=True))
        ids_a = mx.array(np.array(ids, dtype=np.int32))[None]
        h = emb.embed_tokens(ids_a).astype(self.te_dtype)
        is_img = np.array(ids) == M.IMAGE_TOKEN_ID
        if int(is_img.sum()) != feats.shape[0]:
            raise RuntimeError(f"picture tokens {int(is_img.sum())} != picture features {feats.shape[0]}")
        gather = np.clip(np.cumsum(is_img) - 1, 0, None).astype(np.int32)
        h = mx.where(mx.array(is_img)[None, :, None], feats[mx.array(gather)][None].astype(h.dtype), h)
        mx.eval(h)
        del emb, feats
        gc.collect()
        mx.clear_cache()
        pos = M.rope_index(ids, grids) if self.rope_mode == "official" else np.broadcast_to(np.arange(len(ids)), (3, len(ids)))
        hd = self.te_cfg["hidden_size"] // self.te_cfg["num_attention_heads"]
        cos, sin = M.mrope_cos_sin(pos, hd, self.te_cfg["rope_theta"], self.te_cfg["mrope_section"], h.dtype)
        mask = M.causal_mask(len(ids), h.dtype)
        for i in range(int(self.te_cfg["num_hidden_layers"])):
            self.check()
            layer = M.TextLayer(**self.te_cfg)
            W.load_into(layer, W.strip(self.te_c.load(self.te_c.names(f"layers.{i}."), nocache=True), f"layers.{i}."))
            h = layer(h, cos, sin, mask)
            mx.eval(h)
            del layer
        norm = M.RMSNormHF(self.te_cfg["hidden_size"], self.te_cfg["rms_norm_eps"])
        W.load_into(norm, W.strip(self.te_c.load(["norm.weight"], nocache=True), "norm."))
        out = norm(h)[:, PR.DROP_IDX:, :].astype(self.embed_dtype)
        mx.eval(out)
        del h
        gc.collect()
        mx.clear_cache()
        if key is not None:
            try:
                key.parent.mkdir(parents=True, exist_ok=True)
                tmp = key.with_name(f".{key.name}.{os.getpid()}.tmp.safetensors")
                mx.save_safetensors(str(tmp), {"embeds": out})
                os.replace(tmp, key)
            except OSError:
                pass
        return out

    # ---- encode: reference pictures through the VAE
    def _load_vae(self, encoder: bool):
        import mlx.core as mx
        from shutter.families.qwenimage import vae as V
        from shutter.families.qwenimage.vae import build
        V.MODE = self.vae_mode
        names = [n for n in self.vae_c.weight_map if encoder or not (n.startswith("encoder.") or n.startswith("quant_conv."))]
        return build(self.vae_c.load(names, nocache=True), encoder=encoder)

    def encode_refs(self, refs: list, ref_digests: list[str], out_wh: Optional[tuple[int, int]] = None):
        """(packed latents [1, sum n_i, 64] bf16, [(1, h_i/16, w_i/16)])."""
        import mlx.core as mx
        lats, shapes, todo = [], [], []
        for im, dg in zip(refs, ref_digests):
            key = self._cache_key("vae", self.precision, self.preproc, self.vae_mode, str(out_wh), dg)
            if key is not None and key.exists():
                lats.append(mx.load(str(key))["latents"])
            else:
                lats.append(None)
                todo.append(len(lats) - 1)
        vae = self._load_vae(encoder=True) if todo else None
        for i, (im, dg) in enumerate(zip(refs, ref_digests)):
            a, (w, h) = PR.vae_input(im, out_wh if self.preproc == "mflux" else None)
            shapes.append((1, h // 16, w // 16))
            if lats[i] is not None:
                continue
            self.check()
            z = vae.encode(mx.array(a).astype(self.vae_dtype))   # [1, 16, 1, h/8, w/8] normalized
            z = PR.pack(z.astype(self.dtype), h // 8, w // 8)
            mx.eval(z)
            lats[i] = z
            key = self._cache_key("vae", self.precision, self.preproc, self.vae_mode, str(out_wh), dg)
            if key is not None:
                try:
                    key.parent.mkdir(parents=True, exist_ok=True)
                    tmp = key.with_name(f".{key.name}.{os.getpid()}.tmp.safetensors")
                    mx.save_safetensors(str(tmp), {"latents": z})
                    os.replace(tmp, key)
                except OSError:
                    pass
        del vae
        gc.collect()
        mx.clear_cache()
        return mx.concatenate(lats, axis=1), shapes

    # ---- the transformer
    def _dit_key(self) -> str:
        return f"qwenimage/{self.model_id}/dit"

    def _shell_key(self) -> str:
        return f"qwenimage/{self.model_id}/shell"

    def shell_bytes(self) -> int:
        return W.part_bytes(self.dit_c, lambda n: not n.startswith("transformer_blocks."))

    def _load_dit(self, build_blocks: bool):
        import mlx.core as mx
        from shutter.families.qwenimage.model import QwenImageTransformer
        dit = QwenImageTransformer(build_blocks=build_blocks, **self.dit_cfg)
        names = [n for n in self.dit_c.weight_map if build_blocks or not n.startswith("transformer_blocks.")]
        if build_blocks:
            # block by block, so the 21 GB are never read as one lazy map plus a copy
            rest = [n for n in names if not n.startswith("transformer_blocks.")]
            W.load_into(dit, self.dit_c.load(rest, nocache=True), strict_missing=False)
            for i, blk in enumerate(dit.transformer_blocks):
                self.check()
                p = f"transformer_blocks.{i}."
                W.load_into(blk, W.strip(self.dit_c.load(self.dit_c.names(p), nocache=True), p))
                mx.eval(blk.parameters())
        else:
            W.load_into(dit, self.dit_c.load(names, nocache=True))
        mx.eval(dit.parameters())
        return dit

    def load_shell(self):
        return self.pool.get(self._shell_key(), lambda: self._load_dit(False), self.shell_bytes(), residency="streamed")

    def dit(self, rung: str):
        """(transformer, blocks runner or None, release())."""
        r = RUNGS[rung]
        if self.pool is not None and self._dit_key() in self.pool:
            return self.pool.get(self._dit_key(), lambda: self._load_dit(True), self.dit_c.total_bytes()), None, \
                (lambda: None)
        if r["window"]:
            shell_pooled = self.pool is not None and self._shell_key() in self.pool
            dit = self.load_shell() if shell_pooled else self._load_dit(False)
            runner = self._adaptive_blocks() if r.get("adaptive") else self._streamed_blocks(r["window"])
            return dit, runner, (lambda: runner.close())
        if self.pool is not None and r["keep"]:
            return self.pool.get(self._dit_key(), lambda: self._load_dit(True), self.dit_c.total_bytes()), None, \
                (lambda: None)
        return self._load_dit(True), None, (lambda: None)

    def _shell(self, sample: dict):
        from shutter.families.qwenimage import lora as L
        from shutter.families.qwenimage.model import TransformerBlock
        c = self.dit_cfg
        sh = TransformerBlock(c["num_attention_heads"] * c["attention_head_dim"], c["num_attention_heads"],
                              c["attention_head_dim"])
        W.load_into(sh, W.strip(sample, "transformer_blocks.0."))
        L.wrap(sh)                   # LoRA slots always there (empty: the base output)
        return sh

    def _streamed_blocks(self, window: int):
        import re
        from shutter.core.stream import SlotStreamer, StreamedStack, group_names_by_block
        from shutter.families.qwenimage import lora as L
        index = self.dit_c.tensor_index()
        groups, _ = group_names_by_block(index.names(), pattern=r"^(transformer_blocks)\.(\d+)\.")
        streamer = SlotStreamer(index, groups, window=window, readahead=max(1, window - 1), cyclic=True, nocache=True)
        index.set_nocache(True)
        sample = self.dit_c.load(groups[0], nocache=True)
        shells = [self._shell(sample) for _ in range(2 if window > 1 else 1)]
        del sample
        rx = re.compile(r"^transformer_blocks\.\d+\.")
        stack = StreamedStack(shells, streamer, strip_prefix_fn=lambda n: L.shell_name(rx.sub("", n, count=1)))
        pipe = self
        ctx: dict[str, Any] = {}

        def apply(shell, state, i):
            L.set_adapters(shell, ctx["loras"].get(i, {}))
            return [shell(img, txt, *ctx["args"][k]) for k, (img, txt) in enumerate(state)]

        class Runner:
            def __call__(self, state, args, loras):
                ctx.update(args=args, loras=loras)
                return stack.run(state, apply=apply)

            def close(self):
                pipe.stream_stats = streamer.stats()
                streamer.close()
                index.close()

        return Runner()

    def _adaptive_blocks(self):
        import mlx.core as mx
        from mlx.utils import tree_flatten, tree_unflatten
        from shutter.core import adaptive as A
        from shutter.core.stream import group_names_by_block
        from shutter.families.qwenimage import lora as L
        index = self.dit_c.tensor_index()
        groups, _ = group_names_by_block(index.names(), pattern=r"^(transformer_blocks)\.(\d+)\.")
        index.set_nocache(True)
        unit = max(index.nbytes(g) for g in groups)
        probe = A.default_fast_probe()
        cfg = self.adaptive_config or A.AdaptiveConfig()
        if not cfg.wired_limit_bytes:
            cfg.wired_limit_bytes = A.wired_limit_bytes(probe if isinstance(probe, A.FastMacProbe) else None)
        ctl = A.AdaptiveController(unit, unit, len(groups), config=cfg, probe=probe,
                                   pending_bytes=self.adaptive_pending, protected=self.adaptive_protected,
                                   log_path=self.adaptive_log, grant=self.adaptive_grant, base_bytes=self.adaptive_base)
        sample = self.dit_c.load(groups[0], nocache=True)
        shell = self._shell(sample)
        del sample
        empty = mx.zeros((0,), dtype=mx.float32)
        import re
        rx = re.compile(r"^transformer_blocks\.\d+\.")
        ctx: dict[str, Any] = {}
        pipe = self

        def run_block(i, tensors, state):
            local = {L.shell_name(rx.sub("", n, count=1)): a for n, a in tensors.items()}
            shell.update(tree_unflatten(list(local.items())), strict=False)
            L.set_adapters(shell, ctx["loras"].get(i, {}))
            out = [shell(img, txt, *ctx["args"][k]) for k, (img, txt) in enumerate(state)]
            mx.eval(out)
            shell.update(tree_unflatten([(k, empty) for k in local]), strict=False)
            return out

        stack = A.AdaptiveStack(index, groups, run_block, ctl, check=self.check, fixed_units=self.adaptive_fixed)

        class Runner:
            controller = ctl

            def __call__(self, state, args, loras):
                ctx.update(args=args, loras=loras)
                return stack(state)

            def close(self):
                if stack.closed:
                    return
                info = stack.close()
                pipe.stream_stats = info.pop("stream", {})
                pipe.adaptive_summary = info
                ctx.clear()
                index.close()

        return Runner()

    def _run_model(self, dit, runner, streams: list[dict], n_target: int, timestep, loras: dict):
        """Noise predictions [1, n_target, 64] for each stream (positive, then negative), sharing each block."""
        import mlx.core as mx
        from shutter.families.qwenimage import lora as L
        state, args, temb0 = [], [], []
        for s in streams:
            img, txt, temb, cond_tok = dit.prepare(s["hidden"], s["txt"], timestep, n_target)
            state.append((img, txt))
            args.append((temb, s["rope"], cond_tok, None))
            temb0.append(temb)
        if runner is not None:
            state = runner(state, args, loras)
        else:
            for i, blk in enumerate(dit.transformer_blocks):
                if loras or isinstance(blk.attn.to_q, L._cls()):
                    L.wrap(blk)
                    L.set_adapters(blk, loras.get(i, {}))
                state = [blk(img, txt, *args[k]) for k, (img, txt) in enumerate(state)]
                mx.eval(state)
        return [dit.finish(img, temb)[:, :n_target] for (img, _), temb in zip(state, temb0)]

    # ---- the whole request
    def generate(self, s: Settings, rung: str = "staged",
                 on_image: Optional[Callable[[int, int, np.ndarray], None]] = None) -> list[np.ndarray]:
        import mlx.core as mx
        from shutter.families.qwenimage import lora as Lmod
        from shutter.families.qwenimage.model import dit_rope
        if not s.images:
            raise ValueError("Qwen-Image-Edit needs at least one reference picture")
        if len(s.images) > MAX_REFS:
            raise ValueError(f"at most {MAX_REFS} reference pictures")
        refs = [PR.load_rgb(p) for p in s.images]
        digests = [file_digest(p) for p in s.images]
        if self.preproc == "mflux":            # mflux: the first picture's size, floored to multiples of 16
            width = int(s.width or refs[0].size[0]) // 16 * 16
            height = int(s.height or refs[0].size[1]) // 16 * 16
        else:
            width, height = PR.output_size(refs[-1].size, s.width, s.height)
        s.width, s.height = width, height
        self.meter.mark("read")
        self.report(0.0, "reading the pictures and the prompt")
        pos = self.encode_prompt(s.prompt, refs, digests)
        use_neg = s.cfg or self.always_cfg
        neg = self.encode_prompt(s.negative_prompt, refs, digests) if use_neg else None
        if not s.cfg and s.negative_prompt.strip():
            s.notes.append("negative prompt not used: guidance is 1 (raise guidance above 1 to use it)")
        self.check()
        self.meter.mark("encode")
        self.report(0.05, "encoding the pictures")
        cond, cond_shapes = self.encode_refs(refs, digests, (width, height))
        h_tok, w_tok = height // 16, width // 16
        n_target = h_tok * w_tok
        shapes = [(1, h_tok, w_tok)] + cond_shapes
        rope_pos = dit_rope(shapes, pos.shape[1], self.dit_cfg["axes_dims_rope"])
        rope_neg = dit_rope(shapes, neg.shape[1], self.dit_cfg["axes_dims_rope"]) if neg is not None else None
        sched = PR.Schedule.lightning() if s.schedule == "lightning" else PR.Schedule.official()
        sig = sched.sigmas(int(s.steps), n_target) if self.sigmas_override is None else np.asarray(self.sigmas_override, np.float32)
        self.check()
        self.meter.mark("load")
        self.report(0.08, "loading the edit model")
        loras, self.lora_info = Lmod.load_loras(s.loras)
        dit, runner, release = self.dit(rung)
        seeds = s.seeds
        total = len(seeds) * int(s.steps)
        done = 0
        outs = []
        try:
            for seed in seeds:
                # the noise is drawn in the packed layout, as mflux does (same seed -> same starting noise)
                lat = mx.random.normal(shape=[1, n_target, 64], key=mx.random.key(seed)).astype(self.dtype)
                for t in range(int(s.steps)):
                    self.check()
                    self.meter.mark(f"denoise:{seed}:{t}")
                    # diffusers: timestep = sigma * 1000 (float32) cast to the latents' bf16, then / 1000 in bf16
                    if self.timestep_mode == "mflux":
                        ts = mx.array(np.float32(sig[t])).reshape(1)
                    else:
                        ts = (mx.array(np.float32(sig[t] * 1000.0)).astype(mx.bfloat16) / 1000).reshape(1)
                    hidden = mx.concatenate([lat, cond], axis=1)
                    streams = [{"hidden": hidden, "txt": pos, "rope": rope_pos}]
                    if neg is not None:
                        streams.append({"hidden": hidden, "txt": neg, "rope": rope_neg})
                    preds = self._run_model(dit, runner, streams, n_target, ts, loras)
                    v = preds[0]
                    if neg is not None:
                        g = float(s.guidance)
                        comb = preds[1] + g * (preds[0] - preds[1])
                        eps = 1e-12 if self.precision == "mflux" else 0.0
                        p0, cb = preds[0].astype(mx.float32), comb.astype(mx.float32)
                        cn = mx.sqrt(mx.sum(p0 * p0, axis=-1, keepdims=True) + eps)
                        nn_ = mx.sqrt(mx.sum(cb * cb, axis=-1, keepdims=True) + eps)
                        v = (comb * (cn / nn_)).astype(preds[0].dtype)
                    if self.precision == "mflux":      # mflux LinearScheduler.step: dt in the latents' dtype
                        dt = mx.array(np.float32(sig[t + 1]) - np.float32(sig[t])).astype(lat.dtype)
                        lat = lat + v.astype(lat.dtype) * dt
                    else:                              # diffusers: in float32, back to the latents' dtype
                        lat = (lat.astype(mx.float32) + float(sig[t + 1] - sig[t]) * v.astype(mx.float32)).astype(lat.dtype)
                    mx.eval(lat)
                    done += 1
                    self.report(0.1 + 0.82 * done / total, f"step {done} of {total}" if len(seeds) == 1 else
                                f"picture {seeds.index(seed) + 1} of {len(seeds)}, step {t + 1} of {s.steps}")
                outs.append(lat)
        finally:
            release()
        del dit
        runner = None
        gc.collect()
        mx.clear_cache()
        self.meter.mark("decode")
        self.report(0.93, "decoding")
        vae = self._load_vae(encoder=False)
        images = []
        for i, (seed, lat) in enumerate(zip(seeds, outs)):
            self.check()
            z = PR.unpack(lat, height, width).astype(self.vae_dtype)
            img = vae.decode(z)
            img = mx.clip(img[:, :, 0] / 2 + 0.5, 0, 1)
            arr = (np.array(mx.transpose(img, (0, 2, 3, 1)).astype(mx.float32))[0] * 255).round().astype(np.uint8)
            images.append(arr)
            if on_image:
                on_image(i, seed, arr)
        del vae, outs
        gc.collect()
        mx.clear_cache()
        self.meter.close()
        return images
