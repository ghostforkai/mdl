# mdl

**A language for defining deep-learning models once and compiling them to different frameworks.**

You describe a model as a graph of high-level ops (embedding, RMSNorm, grouped-query attention, RoPE, SwiGLU, …).
mdl checks it with symbolic shape inference, then lowers that one graph to each backend:

```
GraphBuilder (Python DSL) ──► IR graph ──► shape inference ──┬──► PyTorch  (generated nn.Module source)
                                                             └──► ONNX     (ModelProto, runs on onnxruntime)
```

## Install

```bash
pip install mdlang
```

The package installs as `mdlang` and you import it as `mdl`. Requires Python 3.11+.

## Development setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/ghostforkai/mdl && cd mdl
uv sync
uv run pytest
```

## Example

```python
import onnx
import torch

from mdl.ir.graph import GraphBuilder
from mdl.ir.shape import infer_shapes
from mdl.ir.types import TensorType, DType
from mdl.runtime import compile
from mdl.backends.onnx import emit as emit_onnx

# 1. Describe the model
b = GraphBuilder("TinyMLP")
x = b.input("x")
h = b.linear(x, in_features=16, out_features=64, name="up")
h = b.silu(h, name="act")
y = b.linear(h, in_features=64, out_features=16, name="down")
b.output(y)
graph = b.build()

# 2. Check shapes symbolically (B and S stay symbolic)
inputs = {"x": TensorType(("B", "S", 16), DType.F32)}
print(infer_shapes(graph, inputs)["down"])     # Tensor[B, S, 16; f32]

# 3a. Compile to PyTorch and run it
Model = compile(graph, "TinyMLP")
print(Model()(torch.randn(2, 5, 16)).shape)    # torch.Size([2, 5, 16])

# 3b. Or export the same graph to ONNX
onnx.save(emit_onnx(graph, inputs), "tiny_mlp.onnx")
```

To see the generated PyTorch source, use `mdl.backends.pytorch.emit(graph)`. To print any built-in model's graph with shapes, run `uv run python scripts/inspect_graph.py llama --emit`.

## How it works

| Layer | Where | What it does |
|---|---|---|
| DSL | `mdl.ir.graph.GraphBuilder` | Each call appends one typed op. Python loops and conditionals run at build time (a `for` over layers unrolls). |
| IR | `mdl.ir.ops`, `mdl.ir.graph` | A flat, ordered list of op dataclasses. Values are named edges. `If` / `ForLoop` / `WhileLoop` hold subgraphs. |
| Shapes | `mdl.ir.shape.infer_shapes` | Propagates symbolic dims (`B`, `S`) through every op and raises `ShapeError` naming the op that doesn't fit. |
| PyTorch | `mdl.backends.pytorch` | Builds a Python AST: parameters in `__init__`, statements in `forward`. `mdl.runtime.compile` turns it into a live class, and `load_weights` maps a state dict onto it. |
| ONNX | `mdl.backends.onnx` | Breaks ops down into standard ONNX nodes, or fuses them into ONNX Runtime contrib ops (RoPE + attention → `com.microsoft.GroupQueryAttention`). Removes dead nodes. |

**Ops:** Embedding, Linear, LayerNorm, RMSNorm, Dropout, Reshape, Transpose, Chunk, Unbind, Gather, Add, Mul, GELU, SiLU, Softmax, QKV projection (fused and separate), full / sliding-window / grouped-query attention, causal mask, RoPE, GLU, CLS and masked-mean pooling, If / ForLoop / WhileLoop, and cross-entropy / MSE / BCE losses.

## Models

| Model | Builder | With real Hugging Face weights |
|---|---|---|
| Llama (GQA, RoPE, SwiGLU) | `mdl.models.llama` | Logits and gradients match `transformers` (tests, random weights) |
| SmolLM2 | `mdl.models.smollm2` | Generates text: `scripts/run_smollm2.py`. ONNX matches PyTorch: `scripts/export_smollm2_onnx.py` |
| SmolLM3 (per-layer NoPE) | `mdl.models.smollm3` | Logits match HF: `scripts/run_smollm3.py` (gated model, needs `huggingface-cli login`) |
| ModernBERT (global + sliding attention) | `mdl.models.modernbert` | Loads and runs: `scripts/run_modernbert.py` |

The scripts download real weights from the Hugging Face Hub.

The generated PyTorch modules can be trained. Tests compare loss and every gradient with `transformers`' Llama, and also cover bf16/fp16 and dropout.

## Known limitations

- **Tied embeddings aren't shared.** The IR can't express shared weights, so `lm_head` and the embedding are separate parameters. Loading pretrained weights still works, but training unties them.
- **Initialization** uses PyTorch defaults, not the model's own scheme (for example, Llama's normal(0, 0.02)). This matters when training from scratch.
- **No padding mask input** on the Llama graphs. Batches must be unpadded or packed.
- **ONNX:** unused constants are left in the file (onnxruntime warns about them). Only the Llama-family attention path has been checked end to end.
- **No KV cache:** the graphs are for full-sequence forward passes.

## Development

```bash
uv run pytest                                  # full test suite
uv run python scripts/inspect_graph.py llama   # print an IR graph with inferred shapes
```

## License

[Apache 2.0](LICENSE)
