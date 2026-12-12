"""
PyTorch backend — emits a self-contained .py file containing an nn.Module.

Usage:
    from mdl.backends.pytorch import emit
    source = emit(graph, class_name="MyModel")
    open("my_model.py", "w").write(source)

Each op family has a module here that registers its lowering (see registry.py).
Importing them in this order also fixes the order of the emitted helper code.
"""
from . import core, tensor, attention, linear_attention, moe, padding, vision, control_flow, loss  # noqa: F401
from .emit import emit

__all__ = ["emit"]
