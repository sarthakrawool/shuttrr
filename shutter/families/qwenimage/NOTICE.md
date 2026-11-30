# Third-party code and models in this folder

## Code

`vae.py` is adapted from **mflux** 0.24.0 (https://github.com/filipstrand/mflux,
`src/mflux/models/qwen/model/qwen_vae/`). `model.py` was first written from mflux 0.24.0's Qwen-Image code
(`src/mflux/models/qwen/model/`) and follows its arithmetic in "mflux" numerics (and diffusers 0.43 /
transformers 5.x in "hf" numerics), with diffusers / transformers module names.

mflux is licensed under the MIT License:

    MIT License

    Copyright (c) 2026 Filip Strand

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

Changes made for Shuttrr: one module per part; diffusers / transformers parameter names; the transformer's 60 blocks
can run as a streamed stack (shutter.core.stream / shutter.core.adaptive); the prompt reader runs one layer at a time;
the VAE evaluates block by block; picture-only VAE (no temporal convolutions); switches between mflux's and
diffusers' conventions (`pipeline.QwenEditPipeline.preproc / rope_mode / precision`). With mflux's conventions the
output is bit-identical to mflux 0.24 for the same weights and seed (shutter-ref/sync/qwen-edit/REPORT.md).

The prompt template, picture sizes and schedule follow diffusers 0.43 `QwenImageEditPlusPipeline` (Apache 2.0,
https://github.com/huggingface/diffusers).

## Models

- **Qwen-Image-Edit-2511** by Alibaba Qwen, Apache License 2.0 (https://huggingface.co/Qwen/Qwen-Image-Edit-2511).
  Shuttrr's build is made from the mflux-community q6 conversion
  (https://huggingface.co/mflux-community/qwen-image-edit-2511-mflux-q6, "the original model's license applies
  unchanged"): the transformer's stored 6-bit weights are copied as they are (renamed); the 4-bit build and the
  8 / 4-bit prompt readers are requantized from them.
- **Qwen-Image-Edit-2511-Lightning** (8-step LoRA) by lightx2v / ModelTC, Apache License 2.0
  (https://huggingface.co/lightx2v/Qwen-Image-Edit-2511-Lightning), applied at run time, unchanged.
- The tokenizer (`tokenizer/tokenizer.json`) is the official repo's `processor/tokenizer.json` (Apache 2.0).
