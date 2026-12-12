from __future__ import annotations
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional
from .types import TensorType, DType, Dim

if TYPE_CHECKING:
    from .graph import Graph


@dataclass
class Op:
    """Base class for all IR ops. Every op has named inputs (value refs) and produces named outputs."""
    name: str                          # unique name within the graph, e.g. "attn_0"
    inputs: list[str] = field(default_factory=list)   # names of input values
    outputs: list[str] = field(default_factory=list)  # names of output values

    def op_type(self) -> str:
        return self.__class__.__name__


# ---------------------------------------------------------------------------
# Tensor ops
# ---------------------------------------------------------------------------

@dataclass
class Embedding(Op):
    vocab_size: int = 0
    embedding_dim: int = 0
    padding_idx: Optional[int] = None


@dataclass
class Linear(Op):
    in_features: int = 0
    out_features: int = 0
    bias: bool = True


@dataclass
class LayerNorm(Op):
    normalized_dim: int = 0
    eps: float = 1e-5
    bias: bool = True


@dataclass
class RMSNorm(Op):
    normalized_dim: int = 0
    eps: float = 1e-5
    # Qwen3-Next/3.5 style: scale by (1 + weight), weight initialised to zero,
    # normalisation computed in float32.
    unit_offset: bool = False


@dataclass
class Dropout(Op):
    p: float = 0.0


# ---------------------------------------------------------------------------
# Shape / indexing ops
# ---------------------------------------------------------------------------

@dataclass
class Reshape(Op):
    # target shape: an int, -1 (inferred from the other dims), or a symbolic name,
    # which keeps the input's size at the same position
    shape: tuple[Dim, ...] = field(default_factory=tuple)


@dataclass
class Transpose(Op):
    dim0: int = 0
    dim1: int = 1


@dataclass
class Chunk(Op):
    chunks: int = 2
    dim: int = -1


@dataclass
class Unbind(Op):
    dim: int = 0


@dataclass
class Gather(Op):
    """Index select along dim 0 — used for sparse MLM prediction."""
    dim: int = 0


@dataclass
class CLSPool(Op):
    """Extract the [CLS] token: output[:, 0]."""
    pass


@dataclass
class MaskedMean(Op):
    """Mean pooling over sequence dim with attention mask."""
    seq_dim: int = 1


# ---------------------------------------------------------------------------
# Elementwise / reduction ops
# ---------------------------------------------------------------------------

@dataclass
class Add(Op):
    pass


@dataclass
class Mul(Op):
    pass


@dataclass
class GELU(Op):
    approximate: bool = False


@dataclass
class SiLU(Op):
    pass


@dataclass
class Softmax(Op):
    dim: int = -1


@dataclass
class Sigmoid(Op):
    pass


@dataclass
class L2Norm(Op):
    """x * rsqrt(sum(x^2, dim=-1) + eps)."""
    eps: float = 1e-6


@dataclass
class Split(Op):
    """Split into consecutive pieces of the given sizes along dim."""
    sizes: tuple[int, ...] = field(default_factory=tuple)
    dim: int = -1


# ---------------------------------------------------------------------------
# Linear attention (Gated DeltaNet, as in Qwen3-Next / Qwen3.5)
# ---------------------------------------------------------------------------

@dataclass
class CausalConv1d(Op):
    """Depthwise causal 1D convolution over the sequence, no bias.

    input/output: [B, S, channels]; weight: [channels, 1, kernel_size]
    """
    channels: int = 0
    kernel_size: int = 4


@dataclass
class DeltaGates(Op):
    """Per-head decay and write strength for the gated delta rule.

    inputs:  a, b  [B, S, num_heads]
    outputs: g    = -exp(A_log) * softplus(a + dt_bias)   (log-space decay, float32)
             beta = sigmoid(b)
    parameters: A_log [num_heads], dt_bias [num_heads]
    """
    num_heads: int = 0


@dataclass
class GatedDeltaRule(Op):
    """The gated delta rule recurrence over the sequence (no state in or out).

    inputs: q, k [B, S, num_k_heads, k_head_dim]  (L2-normalised by the caller)
            v    [B, S, num_v_heads, v_head_dim]
            g, beta [B, S, num_v_heads]
    output: [B, S, num_v_heads, v_head_dim]

    Q/K head i serves value heads i*r .. i*r + r - 1, with r = num_v_heads / num_k_heads.
    Queries are scaled by 1/sqrt(k_head_dim).
    """
    num_k_heads: int = 0
    num_v_heads: int = 0
    k_head_dim: int = 0
    v_head_dim: int = 0


@dataclass
class GatedRMSNorm(Op):
    """RMSNorm(x) * weight * silu(z), normalising over the last dim.

    inputs: x, z with the same shape; parameter: weight [normalized_dim]
    """
    normalized_dim: int = 0
    eps: float = 1e-6


# ---------------------------------------------------------------------------
# Mixture of experts
# ---------------------------------------------------------------------------

@dataclass
class SparseMoE(Op):
    """Top-k routed SwiGLU experts (Qwen3-MoE style).

    inputs:  x [B, S, hidden]
    outputs: y [B, S, hidden], router_logits [B, S, num_experts]

    router: softmax(x @ router_weight.T) → top_k → renormalised to sum to 1
    expert e: down_proj[e] @ (silu(gate) * up), where [gate | up] = gate_up_proj[e] @ x
    parameters: router_weight [E, hidden], gate_up_proj [E, 2 * inter, hidden],
                down_proj [E, hidden, inter]; initialised N(0, init_std)
    """
    hidden_size: int = 0
    intermediate_size: int = 0
    num_experts: int = 0
    top_k: int = 1
    init_std: float = 0.02


@dataclass
class LoadBalancingLoss(Op):
    """Switch-Transformer auxiliary loss over the router logits of every MoE layer.

    inputs: router_logits of each layer [B, S, E] ..., then optionally attention_mask [B, S]
            (1 = token, 0 = padding; padding is left out of the averages)
    output: scalar  E * sum_e( fraction of top-k slots routed to e * mean router prob of e )
    """
    num_experts: int = 0
    top_k: int = 1
    masked: bool = False


# ---------------------------------------------------------------------------
# Padding
# ---------------------------------------------------------------------------

@dataclass
class PaddingMask(Op):
    """Attention mask that hides padding keys.

    inputs: attention_mask [B, S] (1 = token, 0 = padding)
    output: [B, 1, 1, S], broadcast over heads and queries; backends choose the
            representation (boolean or additive), causal attention adds its triangle
    """
    pass


@dataclass
class MaskPadding(Op):
    """Zero the hidden states of padding tokens: x * attention_mask[..., None].

    inputs: x [B, S, ...], attention_mask [B, S]
    """
    pass


# ---------------------------------------------------------------------------
# Vision / multimodal ops
# ---------------------------------------------------------------------------

@dataclass
class PatchEmbed(Op):
    """Linear embedding of flattened image patches (a Conv3d whose stride equals its kernel).

    inputs: pixel_values [N, in_channels * temporal_patch_size * patch_size**2]
    output: [N, embed_dim]
    parameters: weight [embed_dim, in_channels, temporal_patch_size, patch_size, patch_size]
                (the Conv3d layout), bias [embed_dim]
    """
    in_channels: int = 3
    temporal_patch_size: int = 1
    patch_size: int = 16
    embed_dim: int = 0
    init_std: float = 0.02

    @property
    def patch_dim(self) -> int:
        return self.in_channels * self.temporal_patch_size * self.patch_size ** 2


@dataclass
class WeightedEmbedding(Op):
    """Weighted sum of several embedding lookups per position, e.g. a learned position
    table bilinearly interpolated to an image's grid.

    inputs: indices [K, N] int, weights [K, N] float
    output: [N, embedding_dim] = sum_k weight[k] * table[indices[k]]
    """
    num_embeddings: int = 0
    embedding_dim: int = 0
    init_std: float = 0.02


@dataclass
class SegmentMask(Op):
    """Block-diagonal attention mask: tokens attend only within their own segment
    (e.g. one image, or one video frame).

    inputs: segment_ids [N] int
    output: bool [1, 1, N, N], True where query and key share a segment
    """
    pass


@dataclass
class ScatterEmbeddings(Op):
    """Replace the embeddings of placeholder tokens with external features, in order
    (torch.masked_scatter), e.g. image and video features into the text sequence.

    inputs: x [B, S, H], input_ids [B, S], features [M, H]
            (M = number of positions whose input_id is one of token_ids; the features
            are taken in row-major order of those positions)
    output: [B, S, H]
    """
    token_ids: tuple[int, ...] = ()


# ---------------------------------------------------------------------------
# Attention ops
# ---------------------------------------------------------------------------

@dataclass
class RoPEEmbedding(Op):
    """Compute (cos, sin) position tables for a given layer type."""
    head_dim: int = 0
    max_seq_len: int = 8192
    rope_theta: float = 10000.0
    rope_type: str = "default"           # "default" | "llama3" | etc.
    layer_type: str = "full_attention"   # "full_attention" | "sliding_attention"


@dataclass
class MRoPEEmbedding(Op):
    """Multimodal RoPE tables from 3D (temporal, height, width) positions, with the
    frequencies interleaved across the axes as in Qwen3-VL / Qwen3.5: frequency j uses
    the height position when j % 3 == 1 and j < 3 * mrope_section[1], the width
    position when j % 3 == 2 and j < 3 * mrope_section[2], otherwise the temporal one.

    inputs: position_ids [3, B, S]
    outputs: cos, sin [B, S, head_dim] (head_dim = rotated width; halves repeated)
    """
    head_dim: int = 0
    rope_theta: float = 10000.0
    mrope_section: tuple[int, ...] = (11, 11, 10)


@dataclass
class VisionRoPEEmbedding(Op):
    """2D RoPE tables for image patches: the first half of the rotated frequencies
    follow the row, the second half the column (Qwen2-VL family vision encoders).

    inputs: position_ids [N, 2] (row, col)
    outputs: cos, sin [1, N, head_dim] (halves repeated)
    """
    head_dim: int = 0
    rope_theta: float = 10000.0


@dataclass
class ApplyRoPE(Op):
    """Rotate Q and K tensors by precomputed (cos, sin)."""
    unsqueeze_dim: int = 1


@dataclass
class QKVProject(Op):
    """Fused Linear that projects hidden → Q, K, V and splits them."""
    hidden_size: int = 0
    num_heads: int = 0
    head_dim: int = 0
    bias: bool = False


@dataclass
class FullAttention(Op):
    num_heads: int = 0
    head_dim: int = 0
    dropout: float = 0.0
    is_causal: bool = False
    scale: Optional[float] = None


@dataclass
class SlidingWindowAttention(Op):
    num_heads: int = 0
    head_dim: int = 0
    window_size: int = 64
    dropout: float = 0.0
    scale: Optional[float] = None


@dataclass
class SeparateQKVProject(Op):
    """Three separate Linear projections for Q, K, V — used by GQA models.

    Q is projected to num_heads * head_dim.
    K and V are projected to num_kv_heads * head_dim (smaller for GQA).

    outputs: [q, k, v]
    """
    hidden_size: int = 0
    num_heads: int = 0
    num_kv_heads: int = 0
    head_dim: int = 0
    bias: bool = False


@dataclass
class GQAAttention(Op):
    """Grouped Query Attention — K/V heads are repeated to match Q heads.

    inputs: [q, k, v, mask]
    q shape: [B, num_heads, S, head_dim]
    k shape: [B, num_kv_heads, S, head_dim]
    v shape: [B, num_kv_heads, S, head_dim]
    output:  [B, S, num_heads * head_dim]
    """
    num_heads: int = 0
    num_kv_heads: int = 0
    head_dim: int = 0
    dropout: float = 0.0
    is_causal: bool = True
    scale: Optional[float] = None


@dataclass
class CausalMask(Op):
    """Generate a causal attention mask for decoder self-attention.

    inputs: [hidden_states]  — used only to read [B, S] shape and device
    output: additive mask [B, 1, S, S] with -inf above diagonal, 0 on/below
    """
    pass


# ---------------------------------------------------------------------------
# MLP ops
# ---------------------------------------------------------------------------

@dataclass
class GLULinear(Op):
    """Linear → chunk(2, dim=-1) → act(left) * right  (GeGLU / SwiGLU)."""
    in_features: int = 0
    out_features: int = 0   # size of each half after chunk
    bias: bool = False
    activation: str = "gelu"  # "gelu" | "silu"


# ---------------------------------------------------------------------------
# Control flow ops
# ---------------------------------------------------------------------------

@dataclass
class If(Op):
    """
    Conditional branch.

    inputs[0]  : condition (scalar bool tensor)
    inputs[1:] : any values from the parent scope that either branch captures

    true_branch / false_branch : sub-Graphs that may reference parent-scope
        values by name (outer scope capture).  Both branches must define
        exactly the same output names, which become this op's outputs.

    Shape inference / emitters recurse into the subgraphs.
    """
    true_branch: "Graph" = field(default=None)
    false_branch: "Graph" = field(default=None)


@dataclass
class ForLoop(Op):
    """
    Counted for-loop:  for i in range(start, stop, step)

    inputs[0]       : start  (scalar i64)
    inputs[1]       : stop   (scalar i64)
    inputs[2]       : step   (scalar i64)
    inputs[3:]      : initial values of loop-carried variables

    body            : sub-Graph with inputs
                        [iter_index, *loop_carried_vars]
                      and outputs
                        [*loop_carried_vars_updated, *scan_outputs]

    loop_carried    : names of the loop-carried variables (len == len(inputs)-3)
    scan_outputs    : names of per-iteration outputs that get stacked (may be [])

    This op's outputs = [*loop_carried_vars_final, *scan_outputs_stacked]
    """
    body: "Graph" = field(default=None)
    loop_carried: list[str] = field(default_factory=list)
    scan_outputs: list[str] = field(default_factory=list)


@dataclass
class WhileLoop(Op):
    """
    Condition-driven while-loop:  while cond_fn(state): state = body_fn(state)

    inputs[0]  : initial condition (scalar bool tensor)
    inputs[1:] : initial values of loop-carried variables

    cond_graph  : sub-Graph that receives [*loop_carried_vars] and outputs
                  a single bool scalar — re-evaluated each iteration BEFORE body
    body        : sub-Graph with inputs  [*loop_carried_vars]
                             and outputs [*loop_carried_vars_updated]

    loop_carried : names of the loop-carried variables

    This op's outputs = [*loop_carried_vars_final]
    """
    cond_graph: "Graph" = field(default=None)
    body: "Graph" = field(default=None)
    loop_carried: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Loss ops (training)
# ---------------------------------------------------------------------------

@dataclass
class CrossEntropyLoss(Op):
    ignore_index: int = -100
    label_smoothing: float = 0.0


@dataclass
class MSELoss(Op):
    reduction: str = "mean"


@dataclass
class BCEWithLogitsLoss(Op):
    reduction: str = "mean"
