"""MLX Qwen3.5-27B 4-bit JointTextEncoder matching SandAI MAGI-2 conditioning.

Extracts hidden states from decoder layer 61 (``hidden_states[-3]`` of the 64-layer
Qwen3.5-27B model) using ``mlx_vlm`` and releases all text-encoder memory immediately
so unified RAM stays free for the 482B DiT.
"""

from __future__ import annotations

import gc
import math
import subprocess
from typing import Any

import mlx.core as mx
import numpy as np
from PIL import Image

from .compat import install_ffmpeg_shim

RULES = (
    "以下是本次请求的参考素材。ref_N 是全局槽位编号；figure_N、video_N、\n"
    "audio_N 是各模态内的槽位编号。同一行两个编号指同一个参考槽位。\n"
    "请结合参考素材理解后面的 User Prompt。\n\n"
)
USER_PROMPT_LABEL = "User Prompt:"
USER_PROMPT_MARKER = "User Prompt:\n"
AUDIO_PLACEHOLDER = "[音频素材]"
QWEN_VIDEO_FPS = 2.0
QWEN_MAX_VIDEO_FRAMES = 768
MAX_PROMPT_TOKENS = 16384
FEATURE_LAYER = 61  # 0-indexed layer 61 == hidden_states[-3] in 64-layer Qwen3.5-27B
FEATURE_DIM = 5120


def _size_value(size, name: str) -> int:
    value = getattr(size, name, None)
    return int(value if value is not None else size[name])


def _qwen_video_frames(path: str, processor) -> tuple[list[Image.Image], float]:
    install_ffmpeg_shim()
    from inference.pipeline.references import FFMPEG, MAX_REFERENCE_SECONDS, media_seconds, video_size
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import smart_resize

    width, height = video_size(path)
    seconds = media_seconds(path)
    if not seconds or not math.isfinite(seconds):
        raise ValueError(f"cannot find the duration of {path}")
    seconds = min(seconds, MAX_REFERENCE_SECONDS)
    visual = processor.video_processor
    max_frames = min(QWEN_MAX_VIDEO_FRAMES, visual.max_frames)
    fps = min(QWEN_VIDEO_FPS, (max_frames - 1) / seconds)
    size = getattr(visual, "size", None)
    min_pixels = _size_value(size, "shortest_edge") if size is not None else visual.min_pixels
    max_pixels = _size_value(size, "longest_edge") if size is not None else visual.max_pixels
    height, width = smart_resize(
        num_frames=max(2, min(max_frames, math.ceil(seconds * fps))),
        height=height,
        width=width,
        temporal_factor=visual.temporal_patch_size,
        factor=visual.patch_size * visual.merge_size,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
    )
    command = [
        FFMPEG, "-hide_banner", "-loglevel", "error", "-threads", "1", "-filter_threads", "1",
        "-t", f"{MAX_REFERENCE_SECONDS:g}", "-i", str(path), "-map", "0:V:0", "-an", "-sn",
        "-vf", f"fps={fps:.10f},scale={width}:{height}:flags=lanczos", "-frames:v", str(max_frames),
        "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
    ]
    stdout = subprocess.run(command, capture_output=True, check=True).stdout
    frame_bytes = width * height * 3
    if not stdout or len(stdout) % frame_bytes:
        raise ValueError(f"could not decode Qwen frames of {path}")
    frames = [Image.frombytes("RGB", (width, height), stdout[i : i + frame_bytes]) for i in range(0, len(stdout), frame_bytes)]
    if len(frames) == 1:
        frames.append(frames[0].copy())
    return frames, fps


def _find(ids: list[int], needle: list[int], after: int = 0) -> int:
    for index in range(after, len(ids) - len(needle) + 1):
        if ids[index : index + len(needle)] == needle:
            return index
    raise ValueError(f"missing Qwen marker {needle}")


class JointTextEncoderMLX:
    """Loads Qwen3.5-27B (4-bit MLX) on demand, encodes prompt + refs, and unloads."""

    def __init__(self, model_path: str) -> None:
        self.model_path = model_path

    def _build_inputs(self, processor, prompt: str, groups: list[dict]) -> tuple[dict, int]:
        install_ffmpeg_shim()
        from inference.pipeline.references import load_image
        from transformers.video_utils import VideoMetadata

        images, videos = [], []
        mlx_video = any(group.get("video_path") for group in groups) and not hasattr(processor.video_processor, "size")

        content: list[dict[str, Any]] = [{"type": "text", "text": RULES}]
        counts = {"image": 0, "video": 0, "audio": 0}
        metadata = []
        for ordinal, group in enumerate(groups, 1):
            kind = next(k for k in ("image", "video", "audio") if k + "_path" in group)
            counts[kind] += 1
            name = {"image": "figure", "video": "video", "audio": "audio"}[kind]
            content.append({"type": "text", "text": f"ref_{ordinal} / {name}_{counts[kind]}: "})
            path = group[kind + "_path"]
            if kind == "image":
                image = load_image(path)
                images.append(image)
                content.append({"type": "image", "image": image})
            elif kind == "video":
                frames, fps = _qwen_video_frames(path, processor)
                if mlx_video:
                    videos.append(np.stack([np.asarray(frame) for frame in frames]))
                content.append({"type": "video", "video": frames})
                w, h = frames[0].size
                metadata.append(
                    VideoMetadata(
                        total_num_frames=len(frames),
                        fps=fps,
                        width=w,
                        height=h,
                        duration=len(frames) / fps,
                        frames_indices=list(range(len(frames))),
                    )
                )
            else:
                content.append({"type": "text", "text": AUDIO_PLACEHOLDER})
            content.append({"type": "text", "text": "\n"})
        content.append({"type": "text", "text": USER_PROMPT_MARKER + prompt})

        options: dict[str, Any] = {"cap_pixels_per_frame": False}
        if metadata:
            options.update(video_metadata=metadata, fps=QWEN_VIDEO_FPS)
        messages = [{"role": "user", "content": content}]
        if mlx_video:
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            inputs = processor(text=text, images=images or None, videos=videos,
                               video_metadata=metadata, fps=QWEN_VIDEO_FPS, return_tensors="np")
        else:
            inputs = processor.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=False, return_dict=True,
                return_tensors="np", processor_kwargs=options,
            )

        # Match upstream verbatim: tokenize "\n" and prompt separately after "User Prompt:".
        tokenizer = processor.tokenizer
        ids = np.asarray(inputs["input_ids"])[0].tolist()
        label = tokenizer.encode(USER_PROMPT_LABEL, add_special_tokens=False)
        separator = _find(ids, label) + len(label)
        end_marker = tokenizer.convert_tokens_to_ids("<|im_end|>")
        prompt_end = max((i for i in range(separator, len(ids)) if ids[i] == end_marker), default=len(ids))
        delimiter = tokenizer.encode("\n", add_special_tokens=False)
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        if len(prompt_ids) > MAX_PROMPT_TOKENS:
            raise ValueError(f"at most {MAX_PROMPT_TOKENS} prompt tokens are supported, got {len(prompt_ids)}")
        tail = delimiter + prompt_ids
        for key in ("input_ids", "attention_mask", "mm_token_type_ids"):
            if key in inputs:
                arr_np = np.asarray(inputs[key])
                old = arr_np[0].tolist()
                fill = tail if key == "input_ids" else [int(key == "attention_mask")] * len(tail)
                inputs[key] = np.array([old[:separator] + fill + old[prompt_end:]], dtype=arr_np.dtype)
        return inputs, separator + len(delimiter)

    def _embed_multimodal(self, model, inputs: dict) -> tuple[mx.array, mx.array]:
        from mlx_vlm.models.qwen3_vl.qwen3_vl import masked_scatter

        input_ids = mx.array(inputs["input_ids"])
        mask = mx.array(inputs["attention_mask"]) if "attention_mask" in inputs else None
        inputs_embeds = model.language_model.model.embed_tokens(input_ids)
        vis_dtype = model.vision_tower.patch_embed.proj.weight.dtype

        image_grid = mx.array(inputs["image_grid_thw"]) if "image_grid_thw" in inputs else None
        video_grid = mx.array(inputs["video_grid_thw"]) if "video_grid_thw" in inputs else None

        if "pixel_values" in inputs and image_grid is not None:
            pv = mx.array(inputs["pixel_values"]).astype(vis_dtype)
            img_feats, _ = model.vision_tower(pv, image_grid)
            img_mask = mx.broadcast_to((input_ids == model.config.image_token_index)[..., None], inputs_embeds.shape)
            inputs_embeds = masked_scatter(inputs_embeds, img_mask, img_feats.astype(inputs_embeds.dtype))

        if "pixel_values_videos" in inputs and video_grid is not None:
            pvv = mx.array(inputs["pixel_values_videos"]).astype(vis_dtype)
            vid_feats, _ = model.vision_tower(pvv, video_grid)
            vid_mask = mx.broadcast_to((input_ids == model.config.video_token_index)[..., None], inputs_embeds.shape)
            inputs_embeds = masked_scatter(inputs_embeds, vid_mask, vid_feats.astype(inputs_embeds.dtype))

        position_ids, _ = model.language_model.get_rope_index(
            input_ids, image_grid, video_grid, mask
        )
        return inputs_embeds, position_ids

    def encode(self, prompt: str, groups: list[dict]) -> mx.array:
        """Encode prompt + references -> [L, 5120] bf16 features, then unload Qwen3.5-27B."""
        import mlx_vlm

        print(f"[magi2-mlx] loading Qwen3.5-27B text encoder from {self.model_path}", flush=True)
        model, processor = mlx_vlm.load(self.model_path)
        try:
            text_cfg = model.config.text_config
            if text_cfg.num_hidden_layers != 64 or text_cfg.hidden_size != FEATURE_DIM:
                raise ValueError(
                    f"Expected Qwen3.5-27B (64 layers, 5120 width), got {text_cfg.num_hidden_layers}x{text_cfg.hidden_size}"
                )
            inputs, prompt_start = self._build_inputs(processor, prompt, groups)
            input_ids = mx.array(inputs["input_ids"])
            inputs_embeds, position_ids = self._embed_multimodal(model, inputs)

            hidden_sink: list[mx.array] = []
            model.language_model.model(
                input_ids,
                inputs_embeds=inputs_embeds,
                position_ids=position_ids,
                capture_layer_ids=[FEATURE_LAYER],
                hidden_sink=hidden_sink,
            )
            if not hidden_sink:
                raise RuntimeError(f"Failed to capture layer {FEATURE_LAYER} hidden states from Qwen3.5-27B")
            feature = hidden_sink[0][0, prompt_start:].astype(mx.bfloat16)
            mx.eval(feature)
            # Detach into a plain host-backed copy before tearing down Qwen3.5.
            feat_np = np.asarray(feature.astype(mx.float32)).copy()
            if not np.isfinite(feat_np).all():
                raise ValueError("Text encoder returned non-finite features")
            return mx.array(feat_np).astype(mx.bfloat16)
        finally:
            del model, processor
            gc.collect()
            mx.clear_cache()
            print("[magi2-mlx] unloaded text encoder and freed Metal cache", flush=True)
