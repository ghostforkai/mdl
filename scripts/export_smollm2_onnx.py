"""
Export SmolLM2-135M to ONNX, load real HF weights, run through ORT,
and compare output against the PyTorch backend.

Usage:
    uv run python scripts/export_smollm2_onnx.py [--out /tmp/smollm2.onnx] [--html smollm2.html]

Produces a .onnx file you can inspect with Netron: https://netron.app
"""
import sys
import argparse
sys.path.insert(0, "src")

import numpy as np
import onnx
import onnxruntime as ort
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from mdl.models.smollm2 import _cfg_from_hf, _weight_mapping
from mdl.models.llama import build_llama_for_causal_lm
from mdl.backends.onnx import emit as onnx_emit
from mdl.backends.pytorch import emit as pt_emit
from mdl.runtime import load_weights
from mdl.ir.types import TensorType, DType

MODEL_ID = "HuggingFaceTB/SmolLM2-135M"

SYMBOLIC_INPUTS = {
    "input_ids":    TensorType(("B", "S"), DType.I64),
    "position_ids": TensorType(("B", "S"), DType.I64),
}


def inject_weights(proto: onnx.ModelProto, hf_sd: dict, mapping: dict) -> int:
    """
    Map HF state_dict tensors into the ONNX initializers.
    ONNX initializers are named {op_name}.weight / {op_name}.bias,
    matching our PyTorch state_dict convention exactly.
    """
    # Invert: our_name → hf_name, then build our_name → np.ndarray
    our_weights = {}
    for our_key, hf_key in mapping.items():
        if hf_key in hf_sd:
            our_weights[our_key] = hf_sd[hf_key].float().numpy()

    loaded = 0
    for init in proto.graph.initializer:
        if init.name in our_weights:
            w   = our_weights[init.name]
            arr = onnx.numpy_helper.to_array(init)
            if arr.shape == w.shape:
                new = onnx.numpy_helper.from_array(w, name=init.name)
                init.CopyFrom(new)
                loaded += 1
    return loaded


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="smollm2.onnx")
    parser.add_argument("--html", metavar="PATH",
                        help="also write an interactive viewer of the graph and its PyTorch/ONNX lowering")
    args = parser.parse_args()

    # --- 1. Build IR graph ---------------------------------------------------
    print(f"Loading config from {MODEL_ID} ...")
    hf_cfg  = AutoConfig.from_pretrained(MODEL_ID)
    cfg     = _cfg_from_hf(hf_cfg)
    graph   = build_llama_for_causal_lm(cfg)
    mapping = _weight_mapping(cfg)
    print(f"  {cfg.num_hidden_layers} layers, hidden={cfg.hidden_size}, "
          f"heads={cfg.num_attention_heads}Q/{cfg.num_key_value_heads}KV")

    # --- 2. Emit ONNX --------------------------------------------------------
    print("Emitting ONNX graph ...")
    proto = onnx_emit(graph, SYMBOLIC_INPUTS)
    print(f"  {len(proto.graph.node)} nodes, {len(proto.graph.initializer)} initializers")

    # --- 3. Inject HF weights ------------------------------------------------
    print(f"Loading weights from {MODEL_ID} ...")
    hf     = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32)
    loaded = inject_weights(proto, hf.state_dict(), mapping)
    print(f"  Injected {loaded}/{len(mapping)} weight tensors")

    # --- 4. Validate and save ------------------------------------------------
    onnx.checker.check_model(proto)
    onnx.save(proto, args.out)
    size_mb = __import__("os").path.getsize(args.out) / 1e6
    print(f"\nSaved: {args.out}  ({size_mb:.1f} MB)")
    print("  → Inspect in Netron: https://netron.app  (drag & drop)")

    # --- 5. ORT inference ----------------------------------------------------
    print("\nRunning ORT inference ...")
    tok          = AutoTokenizer.from_pretrained(MODEL_ID)
    text         = "The quick brown fox jumps over the lazy dog"
    enc          = tok(text, return_tensors="pt")
    input_ids    = enc["input_ids"].numpy()
    position_ids = np.arange(input_ids.shape[1], dtype=np.int64)[None]

    sess    = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {"input_ids": input_ids, "position_ids": position_ids})[0]
    print(f"  Output shape: {ort_out.shape}")
    print(f"  Next token:   {repr(tok.decode([ort_out[0, -1].argmax()]))}")

    # --- 6. Compare against PyTorch backend ----------------------------------
    print("\nComparing against PyTorch backend ...")
    pt_src = pt_emit(graph, class_name="SmolLM2")
    import types
    mod = types.ModuleType("_pt")
    mod.__dict__["__builtins__"] = __builtins__
    exec(pt_src, mod.__dict__)
    pt_model = mod.SmolLM2()
    load_weights(pt_model, hf.state_dict(), mapping)
    pt_model.eval()

    with torch.no_grad():
        pt_out = pt_model(enc["input_ids"], torch.from_numpy(position_ids)).numpy()

    diff = np.abs(ort_out - pt_out)
    print(f"  Max  diff (ORT vs PyTorch): {diff.max():.4e}")
    print(f"  Mean diff (ORT vs PyTorch): {diff.mean():.4e}")

    if diff.max() < 1e-3:
        print("\n[PASS] ORT and PyTorch outputs match ✓")
    else:
        print("\n[WARN] outputs differ — check weight injection or op lowering")
        top = np.unravel_index(diff.argmax(), diff.shape)
        print(f"  worst @ {top}: ORT={ort_out[top]:.4f}  PT={pt_out[top]:.4f}")

    # --- 7. Optional viewer --------------------------------------------------
    if args.html:
        from mdl.viewer import save_html
        result = f"ORT vs PyTorch on real weights: max diff {diff.max():.2e}"
        path = save_html(graph, SYMBOLIC_INPUTS, args.html, backends=("pytorch", "onnx"),
                         subtitle=f"{MODEL_ID} · {cfg.num_hidden_layers} layers",
                         notes={"onnx": result, "pytorch": result})
        print(f"\nViewer: {path}")


if __name__ == "__main__":
    main()
