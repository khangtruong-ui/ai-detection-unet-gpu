"""Multi-scale deformable attention (Deformable DETR, SenseTime, Apache 2.0), vendored from
https://github.com/czczup/ViT-Adapter at commit fd64a5190f9f4530e8e5961cc87b2a3ad591190b (LICENSE.md in this directory).

  ms_deform_attn.py      detection/ops/modules/ms_deform_attn.py
  ms_deform_attn_func.py detection/ops/functions/ms_deform_attn_func.py
  kernel.py              not upstream: finds the compiled CUDA kernel

Changes (marked "# modified" in the files): import paths; the compiled extension comes from kernel.py, and
MSDeformAttnFunction falls back to the upstream PyTorch version on CPU / without the kernel.
"""
