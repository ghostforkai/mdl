"""IR ops, grouped by family. Each op is a dataclass with its shape rule (`infer`)."""
from .base import Op, infer_subgraph
from .core import (
    Embedding, Linear, LayerNorm, RMSNorm, Dropout, Add, Mul, GELU, SiLU, Softmax, Sigmoid,
    L2Norm, GLULinear,
)
from .tensor import Reshape, Transpose, Chunk, Unbind, Split, Gather, CLSPool, MaskedMean
from .attention import (
    RoPEEmbedding, MRoPEEmbedding, VisionRoPEEmbedding, ApplyRoPE, QKVProject, SeparateQKVProject,
    FullAttention, SlidingWindowAttention, GQAAttention, CausalMask,
)
from .padding import PaddingMask, MaskPadding
from .linear_attention import CausalConv1d, DeltaGates, GatedDeltaRule, GatedRMSNorm
from .moe import SparseMoE, LoadBalancingLoss
from .vision import PatchEmbed, WeightedEmbedding, SegmentMask, ScatterEmbeddings
from .control_flow import If, ForLoop, WhileLoop
from .loss import CrossEntropyLoss, MSELoss, BCEWithLogitsLoss

__all__ = [
    "Op",
    "infer_subgraph",
    "all_op_types",
    "Add",
    "ApplyRoPE",
    "BCEWithLogitsLoss",
    "CLSPool",
    "CausalConv1d",
    "CausalMask",
    "Chunk",
    "CrossEntropyLoss",
    "DeltaGates",
    "Dropout",
    "Embedding",
    "ForLoop",
    "FullAttention",
    "GELU",
    "GLULinear",
    "GQAAttention",
    "GatedDeltaRule",
    "GatedRMSNorm",
    "Gather",
    "If",
    "L2Norm",
    "LayerNorm",
    "Linear",
    "LoadBalancingLoss",
    "MRoPEEmbedding",
    "MSELoss",
    "MaskPadding",
    "MaskedMean",
    "Mul",
    "PaddingMask",
    "PatchEmbed",
    "QKVProject",
    "RMSNorm",
    "Reshape",
    "RoPEEmbedding",
    "ScatterEmbeddings",
    "SegmentMask",
    "SeparateQKVProject",
    "SiLU",
    "Sigmoid",
    "SlidingWindowAttention",
    "Softmax",
    "SparseMoE",
    "Split",
    "Transpose",
    "Unbind",
    "VisionRoPEEmbedding",
    "WeightedEmbedding",
    "WhileLoop",
]


def all_op_types() -> list[type[Op]]:
    """Every concrete op class."""
    found, todo = [], list(Op.__subclasses__())
    while todo:
        cls = todo.pop()
        found.append(cls)
        todo.extend(cls.__subclasses__())
    return sorted(found, key=lambda c: c.__name__)
