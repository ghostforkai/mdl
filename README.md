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

## Viewing a model

`mdl.viewer` writes a single self-contained HTML page showing the IR graph next to every stage of compilation. Click an op to see the line of model code that created it, its inferred shapes, and everything each backend turned it into. If shape inference or a backend fails, the page still opens, and the failing op is highlighted.

```python
from mdl.viewer import save_html

save_html(graph, inputs, "tiny_mlp.html")
```

![The viewer: the IR graph on the left, the selected op's generated PyTorch code on the right](https://raw.githubusercontent.com/ghostforkai/mdl/main/docs/viewer.png)

The scripts can write one too:

```bash
uv run python scripts/inspect_graph.py llama --html          # → out/llama.html
uv run python scripts/export_smollm2_onnx.py --html smollm2.html
```

## How it works

| Layer | Where | What it does |
|---|---|---|
| DSL | `mdl.ir.graph.GraphBuilder` | Each call appends one typed op. Python loops and conditionals run at build time (a `for` over layers unrolls). |
| IR | `mdl.ir.ops`, `mdl.ir.graph` | A flat, ordered list of op dataclasses, grouped by family (core, attention, linear attention, MoE, vision, …). Values are named edges. `If` / `ForLoop` / `WhileLoop` hold subgraphs. |
| Shapes | `mdl.ir.shape.infer_shapes` | Propagates symbolic dims (`B`, `S`) through every op, using each op's own `infer` rule, and raises `ShapeError` naming the op that doesn't fit. |
| PyTorch | `mdl.backends.pytorch` | Builds a Python AST from per-op lowerings registered by family: parameters in `__init__`, statements in `forward`. `mdl.runtime.compile` turns it into a live class, and `load_weights` maps a state dict onto it. |
| ONNX | `mdl.backends.onnx` | Per-op lowerings registered by family break ops down into standard ONNX nodes, or fuses them into ONNX Runtime contrib ops (RoPE + attention → `com.microsoft.GroupQueryAttention`, experts → `com.microsoft.MoE`). Gated DeltaNet uses the standard `LinearAttention` op (opset 27). Removes dead nodes. `save` puts weights over 2 GiB in a sidecar `.data` file. |

**Ops:** Embedding, Linear, LayerNorm, RMSNorm, Dropout, Reshape, Transpose, Chunk, Unbind, Gather, Add, Mul, GELU, SiLU, Softmax, QKV projection (fused and separate), full / sliding-window / grouped-query attention, causal and padding masks, RoPE (full or partial, 3D multimodal, 2D vision), GLU, Gated DeltaNet (causal conv, gated delta rule, gated RMSNorm), top-k mixture of experts with load-balancing loss, patch embedding, interpolated position embeddings, per-image / per-frame attention masks, image and video features scattered into the token sequence, CLS and masked-mean pooling, If / ForLoop / WhileLoop, and cross-entropy / MSE / BCE losses.

## Models

| Model | Builder | Example |
|---|---|---|
| Llama (GQA, RoPE, SwiGLU) | `mdl.models.llama` | |
| SmolLM2 | `mdl.models.smollm2` | `scripts/run_smollm2.py`, `scripts/export_smollm2_onnx.py` |
| SmolLM3 (per-layer NoPE) | `mdl.models.smollm3` | `scripts/run_smollm3.py` |
| ModernBERT (global + sliding attention) | `mdl.models.modernbert` | `scripts/run_modernbert.py` |
| Qwen3.5, dense text (Gated DeltaNet + gated attention) | `mdl.models.qwen3_5` | |
| Qwen3.5-MoE, text (routed + shared experts) | `mdl.models.qwen3_5` | |
| Qwen3.5 and Qwen3.5-MoE with images and video (ViT encoder, 3D MRoPE) | `mdl.models.qwen3_5` | |

The example scripts load pretrained weights from the Hugging Face Hub.

The generated PyTorch modules support training. Tests check loss and gradients against `transformers`, including bf16/fp16 and dropout. MoE models also output the load-balancing loss, and `mdl.models.qwen3_5.causal_lm_loss` combines it with cross-entropy, taking padding into account.

## Development

```bash
uv run pytest                                  # full test suite
uv run python scripts/inspect_graph.py llama   # print an IR graph with inferred shapes
```

## License

[Apache 2.0](LICENSE)
