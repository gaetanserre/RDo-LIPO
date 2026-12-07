/-
Copyright (c) 2026 Gaëtan Serré. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Gaëtan Serré
-/
module

public import RDoLIPO.Basic
public import RDoLIPO.VariatesPyIO

/-!
# Python bindings of LIPO

The Python module `lipo` runs `LIPO.lipoM` on an objective given as a Python function. Python
argument names must be ASCII, so the Lipschitz constant `κ` is named `kappa`.

Each evaluation of the objective calls Python, which may raise an exception. The program is
therefore run in `VariatesPyIO`, the sampling monad of `VariatesIO` over `PyIO` instead of `IO`, so
that an exception of the objective reaches the caller unchanged.

## Main definitions

* `LIPO.Python.VariatesPyIO`: the sampling monad of Variates over `PyIO`.
* `LIPO.Python.lipo_float`: LIPO on a Python function, exported as `lipo.lipo`.
-/

open scoped Nerodia

/-- LIPO in one dimension. -/
py_module "lipo"

public section

open MeasureTheory Nerodia

namespace LIPO.Python

/-- Run LIPO on the Python function `f` over `[a, b)` with the Lipschitz constant `kappa`, until
`n` evaluations of `f`. Return the evaluated points `(x, f(x))` in order. -/
@[py_module_fn "lipo"]
def lipo (f : Float → PyIO Float) (kappa a b : Float) (n : ℕ) :
    PyIO (List (Float × Float)) :=
  IO.runVariates (lipoM (m := VariatesPyIO) (VariatesPyIO.liftPyIO ∘ f) kappa a b n)

end LIPO.Python
