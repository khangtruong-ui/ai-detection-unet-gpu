"""Optional compiled CUDA kernel of Deformable DETR's deformable attention.

``MSDA`` is the ``MultiScaleDeformableAttention`` extension when it was built from the Deformable DETR /
ViT-Adapter sources, else ``None`` and the upstream PyTorch implementation (``grid_sample``) is used.
"""

try:
    import MultiScaleDeformableAttention as MSDA
except ImportError:
    MSDA = None
