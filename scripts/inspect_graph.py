"""
Inspect the IR graph for any built-in model.

Usage:
    uv run python scripts/inspect_graph.py <model> [--emit]

Models:
    modernbert          ModernBERT base encoder
    modernbert-mlm      ModernBERT masked LM head
    llama               LLaMA (tiny default config)
    smollm2             SmolLM2-135M  (fetches config from HF)
    smollm2-360m        SmolLM2-360M
    smollm2-1.7b        SmolLM2-1.7B
    qwen3.5             Qwen3.5 dense text model (tiny default config)
    qwen3.5-moe         Qwen3.5-MoE text model (tiny config, with the training aux loss)
    qwen3.5-vl          Qwen3.5 with the vision encoder, images and video (tiny config)

Flags:
    --emit              also print the generated PyTorch source
    --html [PATH]       write an interactive viewer (default: out/<model>.html)
"""
import sys
sys.path.insert(0, "src")

from mdl.ir.shape import infer_shapes
from mdl.ir.types import TensorType, DType
from mdl.viz import print_graph
from mdl.backends.pytorch import emit

LLAMA_INPUTS = {
    "input_ids":    TensorType(("B", "S"), DType.I64),
    "position_ids": TensorType(("B", "S"), DType.I64),
}

MODERNBERT_INPUTS = {
    "input_ids":               TensorType(("B", "S"), DType.I64),
    "position_ids":            TensorType(("B", "S"), DType.I64),
    "full_attention_mask":     TensorType(("B", 1, "S", "S"), DType.F32),
    "sliding_attention_mask":  TensorType(("B", 1, "S", "S"), DType.F32),
}


def build_graph(model: str):
    if model in ("modernbert", "modernbert-mlm"):
        from mdl.models.modernbert import (
            ModernBertConfig, build_modernbert_base, build_modernbert_for_masked_lm,
        )
        cfg = ModernBertConfig()
        g = build_modernbert_for_masked_lm(cfg) if model == "modernbert-mlm" \
            else build_modernbert_base(cfg)
        return g, MODERNBERT_INPUTS

    if model == "llama":
        from mdl.models.llama import LlamaConfig, build_llama_for_causal_lm
        cfg = LlamaConfig(
            num_hidden_layers=2, hidden_size=64,
            intermediate_size=128, num_attention_heads=4,
            num_key_value_heads=2, vocab_size=1000,
        )
        return build_llama_for_causal_lm(cfg), LLAMA_INPUTS

    if model in ("qwen3.5", "qwen3.5-moe"):
        from mdl.models.qwen3_5 import Qwen35Config, build_qwen3_5_for_causal_lm
        moe = dict(num_experts=8, num_experts_per_tok=2, moe_intermediate_size=32,
                   shared_expert_intermediate_size=64, output_router_logits=True)
        cfg = Qwen35Config(
            num_hidden_layers=4, hidden_size=64, intermediate_size=128,
            num_attention_heads=4, num_key_value_heads=2, head_dim=32,
            linear_num_key_heads=2, linear_num_value_heads=4,
            linear_key_head_dim=16, linear_value_head_dim=16, vocab_size=1000,
            **(moe if model == "qwen3.5-moe" else {}),
        )
        return build_qwen3_5_for_causal_lm(cfg), LLAMA_INPUTS

    if model == "qwen3.5-vl":
        from mdl.models.qwen3_5 import (
            Qwen35Config, Qwen35VisionConfig, Qwen35VLConfig, build_qwen3_5_for_conditional_generation,
        )
        cfg = Qwen35VLConfig(
            text=Qwen35Config(
                num_hidden_layers=4, hidden_size=64, intermediate_size=128,
                num_attention_heads=4, num_key_value_heads=2, head_dim=64,
                linear_num_key_heads=2, linear_num_value_heads=4,
                linear_key_head_dim=16, linear_value_head_dim=16, vocab_size=1000,
                mrope_section=(3, 3, 2),
            ),
            vision=Qwen35VisionConfig(depth=2, hidden_size=32, intermediate_size=64, num_heads=2,
                                      patch_size=4, num_position_embeddings=64, out_hidden_size=64),
            image_token_id=999, video_token_id=998,
        )
        return build_qwen3_5_for_conditional_generation(cfg), {
            "input_ids":                TensorType(("B", "S"), DType.I64),
            "position_ids":             TensorType((3, "B", "S"), DType.I64),
            "pixel_values":             TensorType(("N", cfg.vision.patch_dim), DType.F32),
            "vision_position_ids":      TensorType(("N", 2), DType.I64),
            "vision_pos_embed_indices": TensorType((4, "N"), DType.I64),
            "vision_pos_embed_weights": TensorType((4, "N"), DType.F32),
            "vision_segment_ids":       TensorType(("N",), DType.I64),
        }

    if model.startswith("smollm2"):
        from transformers import AutoConfig
        from mdl.models.smollm2 import _cfg_from_hf
        from mdl.models.llama import build_llama_for_causal_lm

        hf_ids = {
            "smollm2":      "HuggingFaceTB/SmolLM2-135M",
            "smollm2-360m": "HuggingFaceTB/SmolLM2-360M",
            "smollm2-1.7b": "HuggingFaceTB/SmolLM2-1.7B",
        }
        repo = hf_ids.get(model, "HuggingFaceTB/SmolLM2-135M")
        print(f"[mdl] fetching config from {repo} ...")
        hf_cfg = AutoConfig.from_pretrained(repo)
        cfg = _cfg_from_hf(hf_cfg)
        return build_llama_for_causal_lm(cfg), LLAMA_INPUTS

    print(f"Unknown model '{model}'. Run with --help for options.")
    sys.exit(1)


args    = sys.argv[1:]
model   = next((a for i, a in enumerate(args)
                if not a.startswith("--") and (i == 0 or args[i - 1] != "--html")), "modernbert")
do_emit = "--emit" in args
html_path = None
if "--html" in args:
    i = args.index("--html")
    nxt = args[i + 1] if i + 1 < len(args) else None
    html_path = nxt if nxt and not nxt.startswith("--") and nxt != model else f"out/{model}.html"

g, input_shapes = build_graph(model)
shapes = infer_shapes(g, input_shapes)
print_graph(g, shapes=shapes)

if do_emit:
    print("\n" + "─" * 80)
    print(emit(g, class_name=g.name.replace("-", "_")))

if html_path:
    from mdl.viewer import save_html
    print(f"\nViewer: {save_html(g, input_shapes, html_path)}")
