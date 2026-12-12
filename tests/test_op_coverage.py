"""
Every IR op is complete: a shape rule, a GraphBuilder method, and a lowering in each
backend. Catches a forgotten piece when adding an op, before a model happens to use it.
"""
import inspect

import pytest

import mdl.backends.onnx  # noqa: F401  (registers the lowerings)
import mdl.backends.pytorch  # noqa: F401
from mdl.backends.onnx.registry import LOWER
from mdl.backends.pytorch.registry import FORWARD, INIT
from mdl.ir import ops as O
from mdl.ir.graph import GraphBuilder

OPS = O.all_op_types()
NAMES = {cls.__name__ for cls in OPS}


def test_every_op_is_exported():
    assert NAMES <= set(O.__all__)
    assert all(getattr(O, name) is cls for cls in OPS for name in [cls.__name__])


@pytest.mark.parametrize("cls", OPS, ids=lambda c: c.__name__)
def test_op_has_a_shape_rule(cls):
    assert cls.infer is not O.Op.infer, f"{cls.__name__} has no infer()"


@pytest.mark.parametrize("cls", OPS, ids=lambda c: c.__name__)
def test_op_has_a_builder_method(cls):
    assert cls.__name__ in inspect.getsource(GraphBuilder), f"no GraphBuilder method creates {cls.__name__}"


@pytest.mark.parametrize("cls", OPS, ids=lambda c: c.__name__)
def test_op_has_a_pytorch_lowering(cls):
    assert cls.__name__ in FORWARD


@pytest.mark.parametrize("cls", OPS, ids=lambda c: c.__name__)
def test_op_has_an_onnx_lowering(cls):
    assert cls.__name__ in LOWER


def test_registries_name_only_real_ops():
    assert set(FORWARD) <= NAMES
    assert set(INIT) <= NAMES
    assert set(LOWER) <= NAMES
