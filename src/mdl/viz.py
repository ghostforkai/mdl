from __future__ import annotations
from rich.console import Console
from rich.table import Table
from rich.text import Text
from rich import box
from .ir.graph import Graph
from .ir import ops as op_module

console = Console()

# Color per op category
_OP_COLORS = {
    "Embedding":               "bright_magenta",
    "Linear":                  "cyan",
    "LayerNorm":               "yellow",
    "RMSNorm":                 "yellow",
    "Dropout":                 "bright_black",
    "QKVProject":              "bright_cyan",
    "RoPEEmbedding":           "green",
    "ApplyRoPE":               "green",
    "FullAttention":           "bright_green",
    "SlidingWindowAttention":  "bright_green",
    "SeparateQKVProject":      "bright_cyan",
    "GQAAttention":            "bright_green",
    "CausalMask":              "blue",
    "GLULinear":               "bright_yellow",
    "GELU":                    "bright_yellow",
    "SiLU":                    "bright_yellow",
    "Softmax":                 "bright_yellow",
    "Add":                     "white",
    "Mul":                     "white",
    "Reshape":                 "bright_black",
    "Transpose":               "bright_black",
    "Chunk":                   "bright_black",
    "Unbind":                  "bright_black",
    "CLSPool":                 "blue",
    "MaskedMean":              "blue",
    "Gather":                  "blue",
    "CrossEntropyLoss":        "red",
    "MSELoss":                 "red",
    "BCEWithLogitsLoss":       "red",
}

def _color(op_type: str) -> str:
    return _OP_COLORS.get(op_type, "white")


def _op_detail(op) -> str:
    """One-line summary of the op's key hyperparameters."""
    t = type(op).__name__
    if t == "Embedding":
        return f"vocab={op.vocab_size}, dim={op.embedding_dim}"
    if t == "Linear":
        return f"{op.in_features} → {op.out_features}, bias={op.bias}"
    if t in ("LayerNorm", "RMSNorm"):
        return f"dim={op.normalized_dim}, eps={op.eps}"
    if t == "Dropout":
        return f"p={op.p}"
    if t == "QKVProject":
        return f"hidden={op.hidden_size}, heads={op.num_heads}, head_dim={op.head_dim}"
    if t == "RoPEEmbedding":
        return f"θ={op.rope_theta}, type={op.layer_type}"
    if t == "ApplyRoPE":
        return f"unsqueeze_dim={op.unsqueeze_dim}"
    if t == "FullAttention":
        return f"heads={op.num_heads}, head_dim={op.head_dim}, dropout={op.dropout}"
    if t == "SlidingWindowAttention":
        return f"heads={op.num_heads}, window={op.window_size}, dropout={op.dropout}"
    if t == "GLULinear":
        return f"{op.in_features} → {op.out_features}, act={op.activation}"
    if t == "Reshape":
        return f"shape={op.shape}"
    if t == "Transpose":
        return f"dims=({op.dim0},{op.dim1})"
    if t == "Chunk":
        return f"chunks={op.chunks}, dim={op.dim}"
    if t in ("CrossEntropyLoss",):
        return f"ignore_index={op.ignore_index}"
    return ""


def _fmt_shape(typ) -> str:
    if typ is None:
        return ""
    shape = ", ".join(str(d) for d in typ.shape)
    return f"[{shape}]" if shape else "scalar"


def print_graph(graph: Graph, *, title: str | None = None,
                shapes: dict | None = None) -> None:
    t = Table(
        title=title or f"[bold]{graph.name}[/bold]",
        box=box.SIMPLE_HEAD,
        show_lines=False,
        header_style="bold white",
        expand=False,
    )
    t.add_column("#",       style="bright_black", width=4, justify="right")
    t.add_column("Op",      width=26)
    t.add_column("Name",    style="bold white", width=24)
    t.add_column("Inputs",  style="bright_black", width=44)
    t.add_column("Output shape" if shapes else "Outputs",
                 style="bright_black", width=36)
    t.add_column("Detail",  style="dim white")

    for i, op in enumerate(graph.ops):
        ot = op.op_type()
        color = _color(ot)

        if shapes:
            out_col = ", ".join(
                f"{o} {_fmt_shape(shapes.get(o))}" for o in op.outputs
            )
        else:
            out_col = ", ".join(op.outputs)

        t.add_row(
            str(i),
            Text(ot, style=color),
            op.name,
            ", ".join(op.inputs),
            out_col,
            _op_detail(op),
        )

    console.print()
    console.print(t)
    console.print(
        f"  [bright_black]inputs:[/]  {', '.join(graph.inputs)}\n"
        f"  [bright_black]outputs:[/] {', '.join(graph.outputs)}\n"
        f"  [bright_black]{len(graph.ops)} ops · {len(graph.values)} values[/]\n"
    )
