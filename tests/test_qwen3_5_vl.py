"""
Qwen3.5 and Qwen3.5-MoE with images against Hugging Face transformers'
Qwen3_5ForConditionalGeneration / Qwen3_5MoeForConditionalGeneration, with shared
random weights.
"""
import numpy as np
import pytest
import torch

from mdl.ir.shape import infer_shapes
from mdl.ir.types import TensorType, DType
from mdl.models.qwen3_5 import (
    VISION_INPUTS, build_qwen3_5_for_conditional_generation, build_qwen3_5_vision, causal_lm_loss,
    mrope_position_ids, prepare_inputs, vision_inputs, vision_weight_mapping, vl_cfg_from_hf,
    vl_weight_mapping,
)
from mdl.runtime import compile as mdl_compile, load_weights

transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "Qwen3_5ForConditionalGeneration"):
    pytest.skip("transformers has no Qwen3.5", allow_module_level=True)

VOCAB, IMAGE, VIDEO = 200, 199, 198
PATCH = 3 * 2 * 4 * 4          # channels * temporal_patch_size * patch_size**2

VISION_TYPES = {
    "pixel_values": TensorType(("N", PATCH), DType.F32),
    "vision_position_ids": TensorType(("N", 2), DType.I64),
    "vision_pos_embed_indices": TensorType((4, "N"), DType.I64),
    "vision_pos_embed_weights": TensorType((4, "N"), DType.F32),
    "vision_segment_ids": TensorType(("N",), DType.I64),
}
TYPES = {"input_ids": TensorType(("B", "S"), DType.I64),
         "position_ids": TensorType((3, "B", "S"), DType.I64), **VISION_TYPES}
MASKED_TYPES = {**TYPES, "attention_mask": TensorType(("B", "S"), DType.I64)}


def hf_config(moe=False):
    # head_dim 64 → 16 rotary dims, 8 frequencies split (t, h, w) = (3, 3, 2), interleaved;
    # the position table is 4x4, smaller than the 4x6 / 6x4 grids, so it is interpolated
    text = dict(vocab_size=VOCAB, hidden_size=64, num_hidden_layers=4, num_attention_heads=4,
                num_key_value_heads=2, head_dim=64, linear_num_key_heads=2, linear_num_value_heads=4,
                linear_key_head_dim=16, linear_value_head_dim=8, linear_conv_kernel_dim=4,
                rope_parameters=dict(rope_type="default", rope_theta=10000.0, partial_rotary_factor=0.25,
                                     mrope_section=[3, 3, 2], mrope_interleaved=True))
    if moe:
        text.update(num_experts=8, num_experts_per_tok=3, moe_intermediate_size=24,
                    shared_expert_intermediate_size=40, output_router_logits=True, router_aux_loss_coef=0.05)
    else:
        text.update(intermediate_size=96)
    vision = dict(depth=2, hidden_size=32, intermediate_size=48, num_heads=2, patch_size=4,
                  temporal_patch_size=2, spatial_merge_size=2, num_position_embeddings=16, out_hidden_size=64)
    cls = transformers.Qwen3_5MoeConfig if moe else transformers.Qwen3_5Config
    return cls(text_config=text, vision_config=vision, image_token_id=IMAGE, video_token_id=VIDEO,
               attn_implementation="eager")


def pair(seed=0, moe=False, attention_mask=False):
    """A tiny HF Qwen3.5 with images, non-trivial weights, and our compiled model with the same weights."""
    torch.manual_seed(seed)
    hf_cfg = hf_config(moe)
    cls = transformers.Qwen3_5MoeForConditionalGeneration if moe else transformers.Qwen3_5ForConditionalGeneration
    hf = cls(hf_cfg).float().eval()
    with torch.no_grad():
        for p in hf.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    cfg = vl_cfg_from_hf(hf_cfg)
    graph = build_qwen3_5_for_conditional_generation(cfg, attention_mask=attention_mask)
    ours = mdl_compile(graph, "Qwen35VL")().eval()
    load_weights(ours, hf.state_dict(), vl_weight_mapping(cfg), strict=True)
    return hf, ours, cfg


GRIDS = torch.tensor([[1, 4, 6], [1, 6, 4], [1, 2, 2]])   # 6, 6 and 1 image tokens


def image_batch(pad=None, S=24):
    """Row 0: two images, row 1: one image, row 2: text only. With pad="left"/"right",
    rows 1 and 2 are padded on that side."""
    g = torch.Generator().manual_seed(1)
    ids = torch.randint(0, 150, (3, S), generator=g)
    mask = torch.ones(3, S, dtype=torch.long)
    if pad == "right":
        mask[1, 18:] = 0
        mask[2, 15:] = 0
    elif pad == "left":
        mask[1, :5] = 0
        mask[2, :9] = 0
    ids[0, 2:8] = IMAGE
    ids[0, 12:18] = IMAGE
    first = 8 if pad == "left" else 4
    ids[1, first] = IMAGE
    pixels = torch.randn(int(GRIDS.prod(-1).sum()), PATCH, generator=g)
    return ids, pixels, mask


def hf_forward(hf, ids, pixels, mask=None, **kw):
    return hf(input_ids=ids, pixel_values=pixels, image_grid_thw=GRIDS, attention_mask=mask,
              mm_token_type_ids=(ids == IMAGE).int(), **kw)


def assert_grads_match(hf, ours, mapping):
    hf_params, ours_params = dict(hf.named_parameters()), dict(ours.named_parameters())
    for ours_name, hf_name in mapping.items():
        a, b = hf_params[hf_name].grad, ours_params[ours_name].grad
        assert b is not None, ours_name
        rel = ((a - b).norm() / a.norm().clamp_min(1e-12)).item()
        assert rel < 1e-3, f"{ours_name}: relative grad error {rel:.2e}"


# ---------------------------------------------------------------------------
# Config, mapping, inputs
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("moe", [False, True])
def test_config_and_mapping_cover_every_parameter(moe):
    hf, ours, cfg = pair(moe=moe)
    assert cfg.text.mrope_section == (3, 3, 2) and cfg.image_token_id == IMAGE
    assert cfg.vision.head_dim == 16 and cfg.vision.patch_dim == PATCH
    mapping = vl_weight_mapping(cfg)
    assert set(mapping) == set(dict(ours.named_parameters()))
    assert set(mapping.values()) == set(dict(hf.named_parameters()))


def test_shapes():
    cfg = vl_cfg_from_hf(hf_config())
    shapes = infer_shapes(build_qwen3_5_for_conditional_generation(cfg), TYPES)
    assert shapes["lm_head"].shape == ("B", "S", VOCAB)
    assert shapes["visual_merger_fc2"].shape == ("N/4", 64)
    assert shapes["mrope_cos"].shape == ("B", "S", 16)


@pytest.mark.parametrize("grids", [[[1, 4, 6], [1, 6, 4], [1, 2, 2]], [[2, 4, 4], [1, 8, 2]]])
def test_vision_inputs_match_hf(grids):
    """Patch positions, bilinear position-table corners and per-frame attention segments,
    against transformers' own vision_utils (frames: t = 2)."""
    from transformers import vision_utils as vu
    grid = torch.tensor(grids)
    cfg = vl_cfg_from_hf(hf_config())
    ours = vision_inputs(grid, cfg.vision)
    torch.testing.assert_close(ours["vision_position_ids"], vu.get_vision_position_ids(grid, 2))
    idx, w = vu.get_vision_bilinear_indices_and_weights(grid, num_grid_per_side=4, spatial_merge_size=2)
    torch.testing.assert_close(ours["vision_pos_embed_indices"], idx.long())
    torch.testing.assert_close(ours["vision_pos_embed_weights"], w)
    cu = vu.get_vision_cu_seqlens(grid).long()
    expected = torch.repeat_interleave(torch.arange(len(cu) - 1), cu[1:] - cu[:-1])
    torch.testing.assert_close(ours["vision_segment_ids"], expected)


@pytest.mark.parametrize("pad", [None, "right", "left"])
def test_mrope_position_ids_match_hf(pad):
    hf, _, cfg = pair()
    ids, _, mask = image_batch(pad)
    m = mask if pad else None
    expected, _ = hf.model.get_rope_index(ids, (ids == IMAGE).int(), image_grid_thw=GRIDS, attention_mask=m)
    torch.testing.assert_close(mrope_position_ids(ids, GRIDS, cfg, m), expected)


def test_mrope_position_ids_reject_a_wrong_token_count():
    cfg = vl_cfg_from_hf(hf_config())
    ids = torch.zeros(1, 10, dtype=torch.long)
    ids[0, 2:6] = IMAGE                                      # 4 tokens, the 4x6 grid needs 6
    with pytest.raises(ValueError, match="needs 6 tokens"):
        mrope_position_ids(ids, GRIDS[:1], cfg)


# ---------------------------------------------------------------------------
# Forward
# ---------------------------------------------------------------------------

def test_vision_encoder_matches_hf():
    hf, ours_vl, cfg = pair()
    ours = mdl_compile(build_qwen3_5_vision(cfg.vision), "Vision")().eval()
    load_weights(ours, hf.state_dict(), vision_weight_mapping(cfg.vision), strict=True)
    _, pixels, _ = image_batch()
    with torch.no_grad():
        expected = hf.model.visual(pixels, grid_thw=GRIDS).pooler_output
        got = ours(pixels, **vision_inputs(GRIDS, cfg.vision))
    assert got.shape == (13, 64)
    torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("moe", [False, True])
def test_logits_match_hf(moe):
    hf, ours, cfg = pair(moe=moe)
    ids, pixels, _ = image_batch()
    with torch.no_grad():
        expected = hf_forward(hf, ids, pixels, output_router_logits=moe)
        got = ours(**prepare_inputs(cfg, ids, pixels, GRIDS))
    logits = got[0] if moe else got
    torch.testing.assert_close(logits, expected.logits, atol=2e-4, rtol=1e-4)
    if moe:
        torch.testing.assert_close(got[1], expected.aux_loss, atol=1e-5, rtol=1e-5)


def test_images_change_the_output():
    """The image features must reach the text: other pixels → other logits after the image."""
    _, ours, cfg = pair()
    ids, pixels, _ = image_batch()
    with torch.no_grad():
        a = ours(**prepare_inputs(cfg, ids, pixels, GRIDS))
        b = ours(**prepare_inputs(cfg, ids, pixels + 1.0, GRIDS))
    assert (a[2] - b[2]).abs().max() == 0                       # text-only row: unchanged
    assert (a[0, 8:] - b[0, 8:]).abs().max() > 1e-3


@pytest.mark.parametrize("moe", [False, True])
@pytest.mark.parametrize("pad", ["right", "left"])
def test_padding_matches_hf(pad, moe):
    hf, ours, cfg = pair(moe=moe, attention_mask=True)
    ids, pixels, mask = image_batch(pad)
    with torch.no_grad():
        expected = hf_forward(hf, ids, pixels, mask, output_router_logits=moe)
        got = ours(**prepare_inputs(cfg, ids, pixels, GRIDS, mask))
    logits = got[0] if moe else got
    real = mask.bool()
    torch.testing.assert_close(logits[real], expected.logits[real], atol=2e-4, rtol=1e-4)
    if moe:
        torch.testing.assert_close(got[1], expected.aux_loss, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("moe", [False, True])
def test_training_loss_and_gradients_match_hf(moe):
    """Loss (plus the MoE load-balancing loss) on a right-padded batch with images: the same
    loss and the same gradient for every parameter, vision encoder included."""
    hf, ours, cfg = pair(moe=moe, attention_mask=True)
    hf.train(); ours.train()
    ids, pixels, mask = image_batch("right")
    labels = ids.masked_fill((mask == 0) | (ids == IMAGE), -100)

    hf_loss = hf_forward(hf, ids, pixels, mask, labels=labels, output_router_logits=moe).loss
    out = ours(**prepare_inputs(cfg, ids, pixels, GRIDS, mask))
    logits, aux = out if moe else (out, None)
    loss = causal_lm_loss(logits, labels, aux, attention_mask=mask,
                          router_aux_loss_coef=cfg.text.router_aux_loss_coef)
    torch.testing.assert_close(loss, hf_loss, atol=1e-5, rtol=1e-5)

    hf_loss.backward(); loss.backward()
    assert_grads_match(hf, ours, vl_weight_mapping(cfg))


def test_trains_from_scratch():
    """Our own initialisation: a few AdamW steps on a fixed batch with images; the vision
    encoder is trained too."""
    torch.manual_seed(0)
    cfg = vl_cfg_from_hf(hf_config())
    model = mdl_compile(build_qwen3_5_for_conditional_generation(cfg, attention_mask=True), "Qwen35VL")().train()
    std = cfg.vision.initializer_range
    for name in ("visual_patch_embed.weight", "visual_pos_embed.weight"):
        assert abs(model.state_dict()[name].std().item() - std) < 0.005
    ids, pixels, mask = image_batch("right")
    labels = ids.masked_fill((mask == 0) | (ids == IMAGE), -100)
    inputs = prepare_inputs(cfg, ids, pixels, GRIDS, mask)
    before = model.state_dict()["visual_block0_qkv.weight"].clone()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    losses = []
    for _ in range(30):
        loss = causal_lm_loss(model(**inputs), labels, attention_mask=mask)
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    assert all(np.isfinite(losses))
    assert losses[-1] < 0.5 * losses[0], losses
    assert (model.state_dict()["visual_block0_qkv.weight"] - before).abs().max() > 0


def test_bf16_forward_and_backward():
    _, ours, cfg = pair(attention_mask=True)
    ids, pixels, mask = image_batch("left")
    inputs = prepare_inputs(cfg, ids, pixels, GRIDS, mask)
    with torch.no_grad():
        ref = ours(**inputs)
    ours = ours.to(torch.bfloat16).train()
    logits = ours(**inputs)          # float32 pixels and tables into a bf16 model
    assert logits.dtype == torch.bfloat16
    real = mask.bool()
    assert (logits.float() - ref)[real].abs().max() < 0.05 * ref[real].abs().max()
    causal_lm_loss(logits, ids.masked_fill(mask == 0, -100), attention_mask=mask).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in ours.parameters())


# ---------------------------------------------------------------------------
# ONNX
# ---------------------------------------------------------------------------

def _ort_session(graph, types, state_dict):
    import onnx
    import onnxruntime as ort
    from mdl.backends.onnx import emit, load_weights as load_onnx_weights
    proto = emit(graph, types)
    onnx.checker.check_model(proto, full_check=True)
    load_onnx_weights(proto, state_dict)
    return proto, ort.InferenceSession(proto.SerializeToString(), providers=["CPUExecutionProvider"])


def _feeds(inputs):
    return {k: v.numpy() for k, v in inputs.items()}


def test_onnx_vision_encoder_matches_hf():
    hf, _, cfg = pair()
    ours = mdl_compile(build_qwen3_5_vision(cfg.vision), "Vision")().eval()
    load_weights(ours, hf.state_dict(), vision_weight_mapping(cfg.vision), strict=True)
    _, sess = _ort_session(build_qwen3_5_vision(cfg.vision), VISION_TYPES, ours.state_dict())
    _, pixels, _ = image_batch()
    (got,) = sess.run(None, _feeds({"pixel_values": pixels, **vision_inputs(GRIDS, cfg.vision)}))
    with torch.no_grad():
        expected = hf.model.visual(pixels, grid_thw=GRIDS).pooler_output.numpy()
    np.testing.assert_allclose(got, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("moe", [False, True])
def test_onnx_matches_hf(moe):
    hf, ours, cfg = pair(moe=moe)
    proto, sess = _ort_session(build_qwen3_5_for_conditional_generation(cfg), TYPES, ours.state_dict())
    op_types = {n.op_type for n in proto.graph.node}
    assert {"ScatterND", "RotaryEmbedding", "Attention", "LinearAttention"} <= op_types
    ids, pixels, _ = image_batch()
    outs = sess.run(None, _feeds(prepare_inputs(cfg, ids, pixels, GRIDS)))
    with torch.no_grad():
        expected = hf_forward(hf, ids, pixels, output_router_logits=moe)
    np.testing.assert_allclose(outs[0], expected.logits.numpy(), atol=2e-4, rtol=1e-4)
    if moe:
        np.testing.assert_allclose(outs[1], expected.aux_loss.numpy(), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("pad", ["right", "left"])
def test_onnx_padding_matches_hf(pad):
    hf, ours, cfg = pair(attention_mask=True)
    _, sess = _ort_session(build_qwen3_5_for_conditional_generation(cfg, attention_mask=True),
                           MASKED_TYPES, ours.state_dict())
    ids, pixels, mask = image_batch(pad)
    (got,) = sess.run(None, _feeds(prepare_inputs(cfg, ids, pixels, GRIDS, mask)))
    with torch.no_grad():
        expected = hf_forward(hf, ids, pixels, mask).logits.numpy()
    real = mask.bool().numpy()
    np.testing.assert_allclose(got[real], expected[real], atol=2e-4, rtol=1e-4)


def test_inputs_are_in_graph_order():
    cfg = vl_cfg_from_hf(hf_config())
    ids, pixels, mask = image_batch("right")
    graph = build_qwen3_5_for_conditional_generation(cfg, attention_mask=True)
    assert list(prepare_inputs(cfg, ids, pixels, GRIDS, mask)) == graph.inputs
    assert graph.inputs[2:7] == list(VISION_INPUTS)


# ---------------------------------------------------------------------------
# Video
# ---------------------------------------------------------------------------

IMAGE_GRIDS = torch.tensor([[1, 4, 6], [1, 2, 2]])              # 6 and 1 image tokens
VIDEO_GRIDS = torch.tensor([[2, 4, 4], [3, 2, 4]])              # 2 frames x 4 tokens, 3 frames x 2 tokens


def video_batch(pad=None, S=40):
    """Row 0: a video, then an image; row 1: an image, then a video; row 2: text only.
    Each video frame is preceded by (random) timestamp tokens, as the processor writes
    them. With pad="left"/"right", rows 1 and 2 are padded on that side."""
    g = torch.Generator().manual_seed(2)
    ids = torch.randint(0, 150, (3, S), generator=g)
    mask = torch.ones(3, S, dtype=torch.long)
    off = 0
    if pad == "right":
        mask[1, 30:] = 0
        mask[2, 20:] = 0
    elif pad == "left":
        mask[1, :6] = 0
        mask[2, :12] = 0
        off = 6
    ids[0, 3:7] = VIDEO                                        # video 0, frame 0
    ids[0, 10:14] = VIDEO                                      # video 0, frame 1
    ids[0, 20:26] = IMAGE                                      # image 0
    ids[1, off + 2] = IMAGE                                    # image 1
    for f in range(3):                                         # video 1, frames 0-2
        start = off + 6 + 5 * f
        ids[1, start:start + 2] = VIDEO
    pixels = torch.randn(int(IMAGE_GRIDS.prod(-1).sum()), PATCH, generator=g)
    video_pixels = torch.randn(int(VIDEO_GRIDS.prod(-1).sum()), PATCH, generator=g)
    return ids, pixels, video_pixels, mask


def hf_video_forward(hf, ids, pixels, video_pixels, mask=None, **kw):
    types = (ids == IMAGE).int() + 2 * (ids == VIDEO).int()
    return hf(input_ids=ids, pixel_values=pixels, image_grid_thw=IMAGE_GRIDS,
              pixel_values_videos=video_pixels, video_grid_thw=VIDEO_GRIDS,
              attention_mask=mask, mm_token_type_ids=types, **kw)


def video_inputs(cfg, ids, pixels, video_pixels, mask=None):
    return prepare_inputs(cfg, ids, pixels, IMAGE_GRIDS, mask,
                          pixel_values_videos=video_pixels, video_grid_thw=VIDEO_GRIDS)


@pytest.mark.parametrize("pad", [None, "right", "left"])
def test_video_mrope_position_ids_match_hf(pad):
    hf, _, cfg = pair()
    ids, _, _, mask = video_batch(pad)
    m = mask if pad else None
    types = (ids == IMAGE).int() + 2 * (ids == VIDEO).int()
    expected, _ = hf.model.get_rope_index(ids, types, image_grid_thw=IMAGE_GRIDS,
                                          video_grid_thw=VIDEO_GRIDS, attention_mask=m)
    got = mrope_position_ids(ids, IMAGE_GRIDS, cfg, m, video_grid_thw=VIDEO_GRIDS)
    torch.testing.assert_close(got, expected)


def test_video_encoder_matches_hf():
    """Multi-frame grids: attention stays within each frame."""
    hf, _, cfg = pair()
    ours = mdl_compile(build_qwen3_5_vision(cfg.vision), "Vision")().eval()
    load_weights(ours, hf.state_dict(), vision_weight_mapping(cfg.vision), strict=True)
    _, _, video_pixels, _ = video_batch()
    with torch.no_grad():
        expected = hf.model.visual(video_pixels, grid_thw=VIDEO_GRIDS).pooler_output
        got = ours(video_pixels, **vision_inputs(VIDEO_GRIDS, cfg.vision))
    torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("moe", [False, True])
@pytest.mark.parametrize("pad", [None, "right", "left"])
def test_video_logits_match_hf(pad, moe):
    hf, ours, cfg = pair(moe=moe, attention_mask=pad is not None)
    ids, pixels, video_pixels, mask = video_batch(pad)
    m = mask if pad else None
    with torch.no_grad():
        expected = hf_video_forward(hf, ids, pixels, video_pixels, m, output_router_logits=moe)
        got = ours(**video_inputs(cfg, ids, pixels, video_pixels, m))
    logits = got[0] if moe else got
    real = mask.bool() if pad else torch.ones_like(mask, dtype=torch.bool)
    torch.testing.assert_close(logits[real], expected.logits[real], atol=2e-4, rtol=1e-4)
    if moe:
        torch.testing.assert_close(got[1], expected.aux_loss, atol=1e-5, rtol=1e-5)


def test_video_only_matches_hf():
    hf, ours, cfg = pair()
    ids, _, video_pixels, _ = video_batch()
    ids = ids.masked_fill(ids == IMAGE, 5)
    with torch.no_grad():
        expected = hf(input_ids=ids, pixel_values_videos=video_pixels, video_grid_thw=VIDEO_GRIDS,
                      mm_token_type_ids=2 * (ids == VIDEO).int()).logits
        got = ours(**prepare_inputs(cfg, ids, pixel_values_videos=video_pixels, video_grid_thw=VIDEO_GRIDS))
    torch.testing.assert_close(got, expected, atol=2e-4, rtol=1e-4)


@pytest.mark.parametrize("moe", [False, True])
def test_video_training_loss_and_gradients_match_hf(moe):
    hf, ours, cfg = pair(moe=moe, attention_mask=True)
    hf.train(); ours.train()
    ids, pixels, video_pixels, mask = video_batch("right")
    labels = ids.masked_fill((mask == 0) | (ids == IMAGE) | (ids == VIDEO), -100)

    hf_loss = hf_video_forward(hf, ids, pixels, video_pixels, mask, labels=labels,
                               output_router_logits=moe).loss
    out = ours(**video_inputs(cfg, ids, pixels, video_pixels, mask))
    logits, aux = out if moe else (out, None)
    loss = causal_lm_loss(logits, labels, aux, attention_mask=mask,
                          router_aux_loss_coef=cfg.text.router_aux_loss_coef)
    torch.testing.assert_close(loss, hf_loss, atol=1e-5, rtol=1e-5)
    hf_loss.backward(); loss.backward()
    assert_grads_match(hf, ours, vl_weight_mapping(cfg))


@pytest.mark.parametrize("pad", [None, "left"])
def test_video_onnx_matches_hf(pad):
    hf, ours, cfg = pair(attention_mask=pad is not None)
    graph = build_qwen3_5_for_conditional_generation(cfg, attention_mask=pad is not None)
    _, sess = _ort_session(graph, MASKED_TYPES if pad else TYPES, ours.state_dict())
    ids, pixels, video_pixels, mask = video_batch(pad)
    m = mask if pad else None
    (got,) = sess.run(None, _feeds(video_inputs(cfg, ids, pixels, video_pixels, m)))
    with torch.no_grad():
        expected = hf_video_forward(hf, ids, pixels, video_pixels, m).logits.numpy()
    real = (mask.bool() if pad else torch.ones_like(mask, dtype=torch.bool)).numpy()
    np.testing.assert_allclose(got[real], expected[real], atol=2e-4, rtol=1e-4)


def test_prepare_inputs_checks_media_against_the_text():
    cfg = vl_cfg_from_hf(hf_config())
    ids, pixels, video_pixels, _ = video_batch()
    with pytest.raises(ValueError, match="2 images in the text, 1 in image_grid_thw"):
        prepare_inputs(cfg, ids, pixels[:24], IMAGE_GRIDS[:1],
                       pixel_values_videos=video_pixels, video_grid_thw=VIDEO_GRIDS)
    short = ids.clone()
    short[1, 16:18] = 7                                        # drop video 1's last frame
    with pytest.raises(ValueError, match="fewer frames"):
        prepare_inputs(cfg, short, pixels, IMAGE_GRIDS, pixel_values_videos=video_pixels,
                       video_grid_thw=VIDEO_GRIDS)
    with pytest.raises(ValueError, match="text-only"):
        prepare_inputs(cfg, torch.zeros(1, 4, dtype=torch.long))
