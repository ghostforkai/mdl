# Working on mdl

Standards for anyone, human or agent, changing this repo.

## What goes in the repo

- Only what's meant to ship: the `mdl` package, its tests, docs, and the scripts that are part of the project (`run_*`, `export_*`, `inspect_graph.py`).
- One-off checks, debugging, comparisons and experiments stay out. Keep them as untracked local files or in a scratch directory, even when they were useful to verify something. Don't add a new script to `scripts/` unless asked.
- Work in progress stays untracked until it's ready and asked for: currently the llama.cpp backend (`src/mdl/backends/llamacpp.py`, its tests and scripts), `scripts/walkthrough.py`, `scripts/debug_*`, `lib/`, `.python-version`.
- Generated files (`out/`, `*.onnx`, `*.onnx.data`, compiled C++) are never committed.

## Writing

- This is a real project, not a prototype. No "proof of concept", "experimental" or "WIP" wording in the README or docs.
- The README describes what the project does. No limitations, known-issues or other negative sections. Don't open GitHub issues for limitations either.
- Keep the README models table to Model | Builder | Example.

## Before claiming or estimating

- Read the code first: ours, and upstream (transformers, onnx, onnxruntime) when a claim depends on it. Check the installed version or the source rather than relying on memory, and run a quick experiment when behaviour is unclear.
- Report results as measured. If something wasn't run end to end (e.g. a real checkpoint), say so.

## Adding a model or op

- Ops are grouped by family (core, tensor, attention, padding, linear_attention, moe, vision, control_flow, loss), with the same module names in `mdl/ir/ops/`, `mdl/backends/pytorch/` and `mdl/backends/onnx/`. A new op goes in its family's module in each, or in a new family module imported by each package's `__init__.py`.
- Every new op gets: the dataclass with its shape rule as `infer()` (`mdl/ir/ops/<family>.py`, exported from `mdl/ir/ops/__init__.py`), a `GraphBuilder` method (`mdl/ir/graph.py`), and a lowering in each backend: `@forward` (plus `@module_init` if it owns parameters, and `helper(...)` for emitted helper code) in `mdl/backends/pytorch/<family>.py`, `@lowering` in `mdl/backends/onnx/<family>.py`. `tests/test_op_coverage.py` fails until all of these exist.
- Test against Hugging Face transformers with a tiny random config. Perturb all weights so default initialisations can't hide a wrong mapping or formula. Compare:
  - logits, for PyTorch and for ONNX in onnxruntime, at several sequence lengths;
  - training loss and every parameter's gradient (the PyTorch output must stay trainable);
  - that the weight mapping covers every parameter on both sides.
- Generated PyTorch must train correctly: real initialisation, dtype-safe (bf16/fp16), dropout only in training mode, auxiliary losses exposed where the reference model has them.

## Development

```bash
uv sync
uv run pytest
```

- Python 3.11+. The package is published as `mdlang` and imported as `mdl`.
- Run the full suite before committing.

## Git and releases

- Commit only when asked. Never push, tag, release or publish without explicit confirmation each time.
- Commits are made as `ghostforkai` (set in the repo's local git config).
- PyPI releases go through the GitHub release workflow (`.github/workflows/publish.yml`), never from a local build: a local build can pick up untracked files.
