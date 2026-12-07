# RDo-LIPO

Write a randomized algorithm once in Lean, then prove, run and ship it. LIPO is only the example.

With [RandomDo](https://github.com/LeanMachineLearning/RandomDo), `LIPO.lipoM` is a single `rdo`
program, polymorphic in the monad. Its readings are the following.

* `m := Measure` gives its law, on which to prove its properties (coming).
* `m := VariatesIO` samples from it, in pure Lean.
* [Nerodia](https://github.com/leanprover/nerodia) exports it as the Python package `lipo`, which
  calls back a Python objective.

```python
import lipo

lipo.lipo(lambda x: -(x - 0.3) ** 2, 1.4, 0, 1, 20)  # [(x, f(x)), ...]
```

![LIPO run from Python](assets/lipo.svg)

The figure is drawn by `figure_lipo.py`, every point coming from the Python package. Nerodia needs
a shared CPython 3.14 (make sure to use your system Python).

```bash
uv run python figure_lipo.py
```
