/-
Copyright (c) 2026 Gaëtan Serré. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Gaëtan Serré
-/
module

public import RDoLIPO.Basic
public import RDoLIPO.ForNerodia

/-!
# The sampling monad `VariatesPyIO`

`VariatesPyIO` is `VariatesIO` over `PyIO` instead of `IO`. A program read at
`m := VariatesPyIO` samples with the generators of Variates and may call Python, for instance to
evaluate an objective. An exception raised by Python then reaches the caller unchanged.

## Main definitions

* `VariatesPyIO`: the pseudorandom monad of Variates over `PyIO`.
* `VariatesPyIO.liftPyIO`: run an action of `PyIO` in `VariatesPyIO`.
-/

public section

open MeasureTheory Nerodia

/-- The pseudorandom monad of `VariatesIO`, with `PyIO` as base monad instead of `IO`. -/
abbrev VariatesPyIO : (α : Type) → [MeasurableSpace α] → Type := PseudoRandT VariatesTag PCG64 PyIO

/-- Run an action of `PyIO` in `VariatesPyIO`, leaving the generator unchanged. -/
def VariatesPyIO.liftPyIO {α : Type} [MeasurableSpace α] (x : PyIO α) : VariatesPyIO α :=
  PseudoRandT.ofState fun g ↦ (·, g) <$> x

/-- The uniform sampler of Variates. Its errors become Python exceptions. -/
instance : HasUniformInterval VariatesPyIO Float where
  uniformInterval a b := PseudoRandT.ofState fun g ↦
    (fun p ↦ (p.1, p.2.down)) <$> Nerodia.IO.toPyIO ((Variates.uniform a b).run ⟨g⟩)
