/-
Copyright (c) 2026 Gaëtan Serré. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Gaëtan Serré
-/
module

public import Nerodia

/-!
# Python pairs, lists and functions

Nerodia converts the arguments and the results of `@[py_module_fn]` functions from a fixed set of
Lean types. This file adds pairs, returned as Python tuples, and lists, returned as Python lists,
whenever their elements can be returned. It also adds Python functions of a `float` as arguments,
received as functions `Float → PyIO Float`.

## Implementation notes

The typings are `tuple` and `list`, without the types of the elements. Nerodia evaluates a type
annotation to a string literal by reduction, and a string built by concatenation from the
annotations of the elements does not reduce to a literal. The precise signature of a function,
such as `-> list[tuple[float, float]]`, is given with `@[py_module_fn "name" (sig := "...")]`.
-/

public section

namespace Nerodia.Internal

/-- A pair is returned as a Python `tuple` of length 2. -/
instance {α β : Type} {T U : Typing} [MkCPyResult α T] [MkCPyResult β U] :
    MkCPyResult (α × β) tuple where
  mkCPyResult p := PyIO.toCPyIO do
    let a ← MkCPyResult.mkCPyResult p.1
    let b ← MkCPyResult.mkCPyResult p.2
    mkPyTuple #[a.toPyObject, b.toPyObject]

/-- A list is returned as a Python `list`. -/
instance {α : Type} {T : Typing} [MkCPyResult α T] : MkCPyResult (List α) list where
  mkCPyResult l := PyIO.toCPyIO do
    let xs ← l.toArray.mapM fun a ↦ return (← MkCPyResult.mkCPyResult a).toPyObject
    mkPyList xs

/-- A Python function of a `float` is received as a function `Float → PyIO Float`, which calls it.
Its result must be an `int` or a `float`, otherwise the call raises a `TypeError`. An exception
raised by the Python function propagates through `PyIO`. -/
instance : OfPyArg (Float → PyIO Float) (typeHint ⟨"Callable[[float], float]"⟩) where
  ofPyArg fn i f := return fun x ↦ do
    let y ← f.call1 (← mkPyFloat x)
    if y ⦂ int then
      return (← y.float).toFloat
    else if h : y ⦂ float then
      return (y.attachType h).toFloat
    else
      let actual ← (← y.getType).getQualName
      raisePyTypeError s!"{fn} argument {i} must return int or float, got {actual}"

end Nerodia.Internal
