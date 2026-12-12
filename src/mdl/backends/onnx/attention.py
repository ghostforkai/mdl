"""ONNX lowering of attention. RoPE + attention fuse into onnxruntime's contrib
GroupQueryAttention / MultiHeadAttention where they apply (emit's pre-scan decides),
otherwise the standard RotaryEmbedding and Attention ops (opset 23)."""
from __future__ import annotations

import numpy as np
from onnx import TensorProto

from .context import Ctx
from .registry import lowering


@lowering("MRoPEEmbedding", "VisionRoPEEmbedding")
def _rope_tables(op, ctx: Ctx) -> None:
    t = op.op_type()
    # angle tables [B, S, R/2], from static per-frequency (axis, inv_freq) choices
    R = op.head_dim
    half = R // 2
    pos_f, ang = ctx.fresh(f"{op.name}_pos"), ctx.fresh(f"{op.name}_ang")
    ctx.node("Cast", [op.inputs[0]], [pos_f], name=f"{op.name}_cast", to=TensorProto.FLOAT)
    if t == "MRoPEEmbedding":
        freq = 1.0 / (op.rope_theta ** (np.arange(half, dtype=np.float32) / half))
        axis = np.zeros(half, dtype=np.int64)
        for a in (1, 2):
            axis[a:3 * op.mrope_section[a]:3] = a
        sel, sel_t = ctx.fresh(f"{op.name}_sel"), ctx.fresh(f"{op.name}_sel_t")
        ctx.node("Gather", [pos_f, ctx.const_1d(f"{op.name}_axis", axis, np.int64)], [sel],
                 name=f"{op.name}_sel", axis=0)                                         # [half, B, S]
        ctx.node("Transpose", [sel], [sel_t], name=f"{op.name}_sel_t", perm=[1, 2, 0])  # [B, S, half]
        ctx.node("Mul", [sel_t, ctx.const_1d(f"{op.name}_freq", freq, np.float32)], [ang], name=f"{op.name}_ang")
    else:
        quarter = R // 4
        freq = 1.0 / (op.rope_theta ** (np.arange(0, half, 2, dtype=np.float32) / half))   # [quarter]
        p3, a3, a2 = (ctx.fresh(f"{op.name}_{s}") for s in ("p3", "a3", "a2"))
        ctx.node("Unsqueeze", [pos_f, ctx.const_1d(f"{op.name}_ax", [-1], np.int64)], [p3], name=f"{op.name}_p3")
        ctx.node("Mul", [p3, ctx.const_1d(f"{op.name}_freq", freq, np.float32)], [a3], name=f"{op.name}_a3")  # [N, 2, q]
        ctx.node("Reshape", [a3, ctx.const_1d(f"{op.name}_flat", [0, 2 * quarter], np.int64)], [a2],
                 name=f"{op.name}_a2")
        ctx.node("Unsqueeze", [a2, ctx.const_1d(f"{op.name}_ax0", [0], np.int64)], [ang], name=f"{op.name}_ang")
    cos_h, sin_h = ctx.fresh(f"{op.name}_cos_half"), ctx.fresh(f"{op.name}_sin_half")
    ctx.node("Cos", [ang], [cos_h], name=f"{op.name}_cos_half")
    ctx.node("Sin", [ang], [sin_h], name=f"{op.name}_sin_half")
    cos_out, sin_out = op.outputs
    ctx.node("Concat", [cos_h, cos_h], [cos_out], name=f"{op.name}_cos", axis=-1)
    ctx.node("Concat", [sin_h, sin_h], [sin_out], name=f"{op.name}_sin", axis=-1)
    ctx.rope_tables[cos_out] = (cos_h, sin_h, R)
    return


@lowering("SeparateQKVProject")
def _separate_qkv_project(op, ctx: Ctx) -> None:
    q_out, k_out, v_out = op.outputs
    for proj_out, n_heads, proj_suffix in [
        (q_out, op.num_heads,    "q"),
        (k_out, op.num_kv_heads, "k"),
        (v_out, op.num_kv_heads, "v"),
    ]:
        raw = ctx.fresh(f"{op.name}_{proj_suffix}_raw")
        ctx.linear(op.inputs[0], raw, f"{op.name}_{proj_suffix}",
                   op.hidden_size, n_heads * op.head_dim, op.bias)
        # unflatten last dim: [B, S, n_heads*head_dim] → [B, S, n_heads, head_dim]
        new_shape = ctx.const_1d(
            f"{op.name}_{proj_suffix}_shape",
            [0, 0, n_heads, op.head_dim],
            np.int64,
        )
        ctx.node("Reshape", [raw, new_shape], [proj_out],
                 name=f"{op.name}_{proj_suffix}_reshape")
    return


@lowering("CausalMask")
def _causal_mask(op, ctx: Ctx) -> None:
    # Build [1, 1, S, S] upper-triangular mask with -inf above diagonal.
    # S is symbolic so we compute it at runtime using Shape + Slice.
    x      = op.inputs[0]
    s_full = ctx.fresh(f"{op.name}_shape_full")
    s_val  = ctx.fresh(f"{op.name}_S")
    ctx.node("Shape", [x], [s_full], name=f"{op.name}_shape")
    idx1   = ctx.const_1d(f"{op.name}_idx1", [1], np.int64)
    idx2   = ctx.const_1d(f"{op.name}_idx2", [2], np.int64)
    s_sliced = ctx.fresh(f"{op.name}_S_sliced")
    ctx.node("Slice", [s_full, idx1, idx2], [s_sliced], name=f"{op.name}_slice_s")
    ax0_sq = ctx.const_1d(f"{op.name}_sq_ax", [0], np.int64)
    ctx.node("Squeeze", [s_sliced, ax0_sq], [s_val], name=f"{op.name}_squeeze_s")
    # [S, S] range grid
    range_s = ctx.fresh(f"{op.name}_range")
    zero_   = ctx.const_scalar(f"{op.name}_zero", 0, np.int64)
    one_    = ctx.const_scalar(f"{op.name}_one",  1, np.int64)
    ctx.node("Range", [zero_, s_val, one_], [range_s], name=f"{op.name}_range")
    # outer compare: col > row  → True above diagonal
    row_ = ctx.fresh(f"{op.name}_row")
    col_ = ctx.fresh(f"{op.name}_col")
    ax0  = ctx.const_1d(f"{op.name}_ax0", [0], np.int64)
    ax1  = ctx.const_1d(f"{op.name}_ax1", [1], np.int64)
    ctx.node("Unsqueeze", [range_s, ax1], [row_], name=f"{op.name}_row_unsq")   # [S, 1]
    ctx.node("Unsqueeze", [range_s, ax0], [col_], name=f"{op.name}_col_unsq")   # [1, S]
    mask_bool = ctx.fresh(f"{op.name}_bool")
    ctx.node("Greater", [col_, row_], [mask_bool], name=f"{op.name}_gt")         # [S, S]
    # cast bool to float, then -inf where True
    neginf_  = ctx.const_scalar(f"{op.name}_neginf", float("-inf"), np.float32)
    zero_f   = ctx.const_scalar(f"{op.name}_zerof",  0.0,           np.float32)
    mask_f   = ctx.fresh(f"{op.name}_f")
    ctx.node("Where", [mask_bool, neginf_, zero_f], [mask_f], name=f"{op.name}_where")
    # unsqueeze to [1, 1, S, S]
    uq_axes  = ctx.const_1d(f"{op.name}_uq_axes", [0, 1], np.int64)
    ctx.node("Unsqueeze", [mask_f, uq_axes], op.outputs, name=op.name)
    return


@lowering("RoPEEmbedding")
def _rope_embedding(op, ctx: Ctx) -> None:
    # Precompute cos/sin cache as static initializers: [max_seq, head_dim/2].
    # All layers with the same (theta, head_dim, max_seq) share a single cache
    # to avoid duplicating gigabytes of rope data.
    half    = op.head_dim // 2
    max_seq = op.max_seq_len

    cache_key = (op.rope_theta, op.head_dim, max_seq)
    if cache_key not in ctx._rope_cache_registry:
        pos_arr  = np.arange(max_seq, dtype=np.float32)
        freq_arr = 1.0 / (op.rope_theta ** (np.arange(0, half, dtype=np.float32) / half))
        t_arr    = np.outer(pos_arr, freq_arr).astype(np.float32)
        theta_tag = str(int(op.rope_theta)) if op.rope_theta == int(op.rope_theta) else str(op.rope_theta).replace('.','_')
        cos_name = f"rope_cos_cache_{theta_tag}_{half}_{max_seq}"
        sin_name = f"rope_sin_cache_{theta_tag}_{half}_{max_seq}"
        ctx.const_tensor(cos_name, np.cos(t_arr))
        ctx.const_tensor(sin_name, np.sin(t_arr))
        ctx._rope_cache_registry[cache_key] = (cos_name, sin_name)

    cos_name, sin_name = ctx._rope_cache_registry[cache_key]

    # Index by IR output names so ApplyRoPE can look up the cache by input name
    cos_out, sin_out = op.outputs
    ctx.rope_caches[cos_out] = (cos_name, sin_name)
    ctx.rope_caches[sin_out] = (cos_name, sin_name)

    # Identity nodes keep the graph structurally valid
    ctx.node("Identity", [cos_name], [cos_out], name=f"{op.name}_cos_id")
    ctx.node("Identity", [sin_name], [sin_out], name=f"{op.name}_sin_id")
    return


@lowering("ApplyRoPE")
def _apply_rope(op, ctx: Ctx) -> None:
    q, k, cos, sin = op.inputs
    q_out, k_out   = op.outputs

    if cos in ctx.rope_tables:
        # per-token tables (MRoPE, vision RoPE): standard RotaryEmbedding with 3D
        # cos/sin [B, S, R/2] and no position_ids, on [B, H, S, D]
        cos_h, sin_h, rotary_dim = ctx.rope_tables[cos]
        for x, out in ((q, q_out), (k, k_out)):
            ctx.node("RotaryEmbedding", [x, cos_h, sin_h], [out],
                     name=f"{op.name}_{out}", interleaved=0, rotary_embedding_dim=rotary_dim)
    elif q_out in ctx.std_rope_outputs:
        # Standard RotaryEmbedding (opset 23) on [B, H, S, D]; rotates the first
        # 2 * cache_width dims of each head and passes the rest through
        cos_cache, sin_cache = ctx.rope_caches[cos]
        rotary_dim = 2 * int(next(i.dims[1] for i in ctx.inits if i.name == cos_cache))
        for x, out in ((q, q_out), (k, k_out)):
            ctx.node("RotaryEmbedding", [x, cos_cache, sin_cache, "position_ids"], [out],
                     name=f"{op.name}_{out}", interleaved=0, rotary_embedding_dim=rotary_dim)
    elif q_out in ctx.gqa_rope_outputs:
        # GQA path: fused into GroupQueryAttention — be a no-op.
        # Record aliases so GQA can walk back to the flat pre-transpose tensor.
        ctx.node("Identity", [q], [q_out], name=f"{op.name}_q_id")
        ctx.node("Identity", [k], [k_out], name=f"{op.name}_k_id")
        ctx.pre_rope[q_out] = q
        ctx.pre_rope[k_out] = k
        if cos in ctx.rope_caches:
            ctx.rope_caches[q_out] = ctx.rope_caches[cos]
            ctx.rope_caches[k_out] = ctx.rope_caches[cos]
    else:
        # Non-GQA path (FullAttention / SlidingWindowAttention):
        # Use com.microsoft.RotaryEmbedding on flat [B, S, n*D] tensors.
        # Q/K are currently [B, H, S, D] (post-transpose). Undo the transpose
        # to get back to [B, S, n*D], apply RotaryEmbedding, store the result
        # so FullAttention/SlidingWindowAttention can use it directly.
        cos_cache_name, sin_cache_name = ctx.rope_caches.get(cos, (cos, sin))

        # Get the pre-transpose flat tensors via pre_transpose map
        q_pre = ctx.pre_transpose.get(q, q)  # [B, S, n_heads, head_dim]
        k_pre = ctx.pre_transpose.get(k, k)

        # Flatten [B, S, H, D] → [B, S, H*D]
        def _flatten_to_bsd(name, prefix):
            shp = ctx.shapes.get(name)
            if shp and len(shp.shape) == 4:
                flat = ctx.fresh(f"{prefix}_flat")
                rshp = ctx.const_1d(f"{prefix}_rshp", [0, 0, -1], np.int64)
                ctx.node("Reshape", [name, rshp], [flat], name=f"{prefix}_flat")
                return flat
            return name

        q_flat_in = _flatten_to_bsd(q_pre, f"{op.name}_qpre")
        k_flat_in = _flatten_to_bsd(k_pre, f"{op.name}_kpre")

        # Infer num_heads and head_dim from shapes
        q_shp  = ctx.shapes.get(q_pre) or ctx.shapes.get(q)
        n_heads  = q_shp.shape[-2] if q_shp and len(q_shp.shape) == 4 else 0
        head_dim = q_shp.shape[-1] if q_shp and len(q_shp.shape) == 4 else 0

        # Cast position_ids to int32 (RotaryEmbedding requires int32/int64 — ORT prefers int64)
        pos_i64 = "position_ids"

        ctx.node("RotaryEmbedding",
                 [q_flat_in, pos_i64, cos_cache_name, sin_cache_name],
                 [q_out], name=f"{op.name}_q_rope",
                 domain="com.microsoft",
                 interleaved=0,
                 num_heads=int(n_heads) if isinstance(n_heads, int) else 0)
        ctx.node("RotaryEmbedding",
                 [k_flat_in, pos_i64, cos_cache_name, sin_cache_name],
                 [k_out], name=f"{op.name}_k_rope",
                 domain="com.microsoft",
                 interleaved=0,
                 num_heads=int(n_heads) if isinstance(n_heads, int) else 0)

        # Store info so FullAttention/SlidingWindowAttention can find the flat rotated tensors
        ctx.mha_rope_info[q_out] = (cos_cache_name, sin_cache_name, n_heads, head_dim)
        ctx.mha_rope_info[k_out] = (cos_cache_name, sin_cache_name, n_heads, head_dim)
        # Also record pre_rope so MHA can find the V flat tensor (V has no rope)
        ctx.pre_rope[q_out] = q_pre
        ctx.pre_rope[k_out] = k_pre
    return


@lowering("GQAAttention")
def _gqa_attention(op, ctx: Ctx) -> None:
    if op.name in ctx.std_attention:
        # Standard Attention (opset 23): 4D [B, H, S, D] inputs, GQA by head count
        q, k, v, mask = op.inputs
        scale = op.scale if op.scale is not None else op.head_dim ** -0.5
        attn, attn_t = ctx.fresh(f"{op.name}_bhsd"), ctx.fresh(f"{op.name}_bshd")
        # the graph's own CausalMask is redundant with is_causal; any other mask
        # (e.g. padding) is added to the scores, with the causal triangle on top
        attn_inputs = [q, k, v] if mask in ctx.causal_masks else [q, k, v, mask]
        ctx.node("Attention", attn_inputs, [attn], name=op.name,
                 is_causal=int(op.is_causal), scale=float(scale))
        ctx.node("Transpose", [attn], [attn_t], name=f"{op.name}_t", perm=[0, 2, 1, 3])
        ctx.node("Reshape", [attn_t, ctx.const_1d(f"{op.name}_flat", [0, 0, -1], np.int64)], op.outputs,
                 name=f"{op.name}_flat")
        return

    # Use com.microsoft.GroupQueryAttention — a single fused kernel that
    # handles GQA repeat, causal masking, scaling, and (optionally) RoPE.
    #
    # Expected input shapes (flat, not transposed):
    #   Q: [B, S, num_heads * head_dim]
    #   K: [B, S, kv_num_heads * head_dim]
    #   V: [B, S, kv_num_heads * head_dim]
    #
    # The IR graph transposes Q/K/V to [B,H,S,D] before this op and applies
    # RoPE. We recover the original flat tensors via pre_transpose + pre_rope.
    q_ir, k_ir, v_ir, _mask = op.inputs
    scale = op.scale if op.scale is not None else op.head_dim ** -0.5

    def _flat(name: str, prefix: str) -> str:
        """Walk back through ApplyRoPE and Transpose to reach [B,S,n*D].
        SeparateQKVProject emits [B,S,n_heads,head_dim] — we flatten last 2 dims."""
        # Step 1: undo ApplyRoPE alias
        src = ctx.pre_rope.get(name, name)
        # Step 2: undo Transpose alias
        src = ctx.pre_transpose.get(src, src)
        # Step 3: if still 4D [B,S,H,D], flatten to [B,S,H*D]
        shape = ctx.shapes.get(src)
        if shape is not None and len(shape.shape) == 4:
            flat = ctx.fresh(f"{prefix}_flat")
            rshp = ctx.const_1d(f"{prefix}_flat_shp", [0, 0, -1], np.int64)
            ctx.node("Reshape", [src, rshp], [flat], name=f"{prefix}_flat")
            return flat
        return src

    q_flat = _flat(q_ir, f"{op.name}_q")
    k_flat = _flat(k_ir, f"{op.name}_k")
    v_flat = _flat(v_ir, f"{op.name}_v")

    # Look up the precomputed cos/sin cache for this layer's RoPE.
    # ApplyRoPE forwarded the cache entry keyed by its output names (q_ir, k_ir).
    do_rotary = 0
    cos_cache = ""
    sin_cache = ""
    if q_ir in ctx.rope_caches:
        cos_cache, sin_cache = ctx.rope_caches[q_ir]
        do_rotary = 1

    # seqlens_k: [B] int32 — number of tokens per sequence (= S for full prefill).
    # total_seq_len: scalar int32 — same as S (no past KV).
    # Both are required when passing cos/sin caches at inputs 7/8.
    # We derive them at runtime from q_flat shape [B, S, n*D].
    q_shape_full = ctx.fresh(f"{op.name}_qshape")
    ctx.node("Shape", [q_flat], [q_shape_full], name=f"{op.name}_qshape")
    # S = q_shape[1]
    s_sliced = ctx.fresh(f"{op.name}_s_slice")
    idx1 = ctx.const_1d(f"{op.name}_si1", [1], np.int64)
    idx2 = ctx.const_1d(f"{op.name}_si2", [2], np.int64)
    ctx.node("Slice", [q_shape_full, idx1, idx2], [s_sliced], name=f"{op.name}_s_slice")
    # squeeze to scalar int64, cast to int32
    ax0   = ctx.const_1d(f"{op.name}_sq_ax", [0], np.int64)
    s_i64 = ctx.fresh(f"{op.name}_s_i64")
    ctx.node("Squeeze", [s_sliced, ax0], [s_i64], name=f"{op.name}_s_sq")
    # total_seq_len = S (total sequence length including current tokens)
    total_seq = ctx.fresh(f"{op.name}_total_seq")
    ctx.node("Cast", [s_i64], [total_seq], name=f"{op.name}_total_cast",
             to=TensorProto.INT32)
    # seqlens_k = S - 1 (0-based index of last token, per GQA convention)
    one_i32 = ctx.const_scalar(f"{op.name}_one32", np.int32(1), np.int32)
    total_seq_m1 = ctx.fresh(f"{op.name}_total_m1")
    ctx.node("Sub", [total_seq, one_i32], [total_seq_m1], name=f"{op.name}_total_m1")
    # B = q_shape[0] → use Expand to broadcast S → [B] seqlens_k
    b_sliced = ctx.fresh(f"{op.name}_b_slice")
    idx0 = ctx.const_1d(f"{op.name}_bi0", [0], np.int64)
    idx1b = ctx.const_1d(f"{op.name}_bi1", [1], np.int64)
    ctx.node("Slice", [q_shape_full, idx0, idx1b], [b_sliced], name=f"{op.name}_b_slice")
    b_i64 = ctx.fresh(f"{op.name}_b_i64")
    ctx.node("Squeeze", [b_sliced, ax0], [b_i64], name=f"{op.name}_b_sq")
    b_shape = ctx.fresh(f"{op.name}_b_shape")
    ctx.node("Unsqueeze", [b_i64, ax0], [b_shape], name=f"{op.name}_b_unsq")
    seqlens_k = ctx.fresh(f"{op.name}_seqlens_k")
    ctx.node("Expand", [total_seq_m1, b_shape], [seqlens_k], name=f"{op.name}_seqlens_expand")

    # GQA requires at minimum 3 outputs: attn_out, present_key, present_value.
    present_k = ctx.fresh(f"{op.name}_pk")
    present_v = ctx.fresh(f"{op.name}_pv")
    ctx.node(
        "GroupQueryAttention",
        inputs=[
            q_flat,    # 0: query  [B, S, num_heads * head_dim]
            k_flat,    # 1: key    [B, S, kv_num_heads * head_dim]
            v_flat,    # 2: value  [B, S, kv_num_heads * head_dim]
            "",        # 3: past_key   (stateless — no KV cache)
            "",        # 4: past_value
            seqlens_k, # 5: seqlens_k  [B] int32
            total_seq, # 6: total_seq_len  scalar int32
            cos_cache, # 7: cos_cache  (empty string if no RoPE)
            sin_cache, # 8: sin_cache
        ],
        outputs=[op.outputs[0], present_k, present_v],
        name=op.name,
        domain="com.microsoft",
        num_heads=op.num_heads,
        kv_num_heads=op.num_kv_heads,
        scale=float(scale),
        do_rotary=do_rotary,
        rotary_interleaved=0,
        local_window_size=-1,
    )
    return


@lowering("FullAttention", "SlidingWindowAttention")
def _full_or_sliding_attention(op, ctx: Ctx) -> None:
    # Use com.microsoft.MultiHeadAttention.
    # Q/K are outputs of com.microsoft.RotaryEmbedding — already flat [B, S, n*D].
    # V skips RoPE; recover its pre-transpose flat form via pre_transpose map.
    # The attention mask is wired to slot 5 (add_qk) — MHA adds it to raw
    # scores before softmax, so -inf positions are masked out. This is how
    # sliding window constraint is enforced for local layers.
    q, k, v, mask_name = op.inputs
    scale = op.scale if op.scale is not None else op.head_dim ** -0.5

    # Q/K already flat [B, S, n*D] from RotaryEmbedding output
    q_flat = q
    k_flat = k

    # V: [B, S, H, D] pre-transpose → flatten to [B, S, n*D]
    v_pre  = ctx.pre_transpose.get(v, v)
    v_flat = ctx.fresh(f"{op.name}_v_flat")
    v_rshp = ctx.const_1d(f"{op.name}_v_rshp", [0, 0, -1], np.int64)
    ctx.node("Reshape", [v_pre, v_rshp], [v_flat], name=f"{op.name}_v_flat")

    present_k = ctx.fresh(f"{op.name}_pk")
    present_v = ctx.fresh(f"{op.name}_pv")
    ctx.node(
        "MultiHeadAttention",
        inputs=[
            q_flat,    # 0: query    [B, S, n*D]
            k_flat,    # 1: key      [B, S, n*D]
            v_flat,    # 2: value    [B, S, n*D]
            "",        # 3: bias
            "",        # 4: key_padding_mask
            mask_name, # 5: add_qk  added to scores — enforces sliding window
            "",        # 6: past_key
            "",        # 7: past_value
        ],
        outputs=[op.outputs[0], present_k, present_v],
        name=op.name,
        domain="com.microsoft",
        num_heads=op.num_heads,
        scale=float(scale),
    )
    return


@lowering("QKVProject")
def _qkv_project(op, ctx: Ctx) -> None:
    raw = ctx.fresh(f"{op.name}_raw")
    ctx.linear(op.inputs[0], raw, op.name,
               op.hidden_size, 3 * op.num_heads * op.head_dim, op.bias)
    # reshape to [B, S, 3, H, D] then split
    q_out, k_out, v_out = op.outputs
    shape_t = ctx.const_1d(f"{op.name}_shape", [0, 0, 3, op.num_heads, op.head_dim], np.int64)
    viewed  = ctx.fresh(f"{op.name}_v")
    ctx.node("Reshape", [raw, shape_t], [viewed], name=f"{op.name}_view")
    one_    = ctx.const_1d(f"{op.name}_ones", [1, 1, 1], np.int64)
    q_r     = ctx.fresh(f"{op.name}_qr")
    k_r     = ctx.fresh(f"{op.name}_kr")
    v_r     = ctx.fresh(f"{op.name}_vr")
    ctx.node("Split", [viewed, one_], [q_r, k_r, v_r], name=f"{op.name}_split", axis=2)
    ax_t    = ctx.const_1d(f"{op.name}_sq_ax", [2], np.int64)
    ctx.node("Squeeze", [q_r, ax_t], [q_out], name=f"{op.name}_sq_q")
    ctx.node("Squeeze", [k_r, ax_t], [k_out], name=f"{op.name}_sq_k")
    ctx.node("Squeeze", [v_r, ax_t], [v_out], name=f"{op.name}_sq_v")
    return
