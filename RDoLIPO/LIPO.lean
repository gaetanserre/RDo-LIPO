/-
Copyright (c) 2026 Gaëtan Serré. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Gaëtan Serré
-/
module

public import RandomDo

/-!
# The LIPO algorithm in one dimension

LIPO (Malherbe and Vayatis, 2017) maximizes a `κ`-Lipschitz function `f` on an interval `[a, b)`.
At each iteration, it draws a candidate `x` uniformly in `[a, b)`. Let `(Xᵢ)` be the points
evaluated so far. The candidate is evaluated only if it is a potential maximizer, that is if
`max_j f(Xⱼ) ≤ min_i f(Xᵢ) + κ |x - Xᵢ|`. The algorithm stops after `n` evaluations of `f`.

The program is written once over an arbitrary measurable space monad `m` and scalar type `R`.
Read at `m := Measure` and `R := ℝ`, it is the law of the evaluations. Read at
`m := VariatesIO` and `R := Float`, it samples.

## Main definitions

* `LIPO.isPotentialMaximizer`: the LIPO acceptance test of a candidate.
* `LIPO.lipoM`: the LIPO algorithm for an objective evaluated in the monad, such as a Python
  function.
* `LIPO.lipo`: the LIPO algorithm, which returns the evaluated points in order.
-/

set_option linter.hashCommand false

@[expose] public section

open MeasureTheory Distributions

namespace LIPO

variable {R : Type} [ScalarArith R] [Max R] [LE R] [DecidableLE R]

/-- The distance `|x - y|` between two scalars, written with `max` so that it only needs `-`. -/
def distance (x y : R) : R := max (x - y) (y - x)

/-- The evaluation of largest value among `points`, the first one in case of a tie, or `none` if
there is none. -/
def argmax? : List (R × R) → Option (R × R)
  | [] => none
  | p :: ps => some <| ps.foldl (fun best q ↦ if q.2 ≤ best.2 then best else q) p

/-- The LIPO test: `x` is a potential maximizer of a `κ`-Lipschitz function evaluated at `points`
if the Lipschitz upper bound `min_i f(Xᵢ) + κ |x - Xᵢ|` at `x` is at least `max_j f(Xⱼ)`. Every
point is a potential maximizer when nothing has been evaluated yet. -/
def isPotentialMaximizer (κ : R) (points : List (R × R)) (x : R) : Bool :=
  match argmax? points with
  | none => true
  | some (_, best) => points.all fun p ↦ decide (best ≤ p.2 + κ * distance x p.1)

variable {m : (α : Type) → [MeasurableSpace α] → Type*} [MeasurableSpaceMonad m]
  [MeasurableSpaceLoop m] [HasUniformInterval m R]

/-- The LIPO algorithm on `[a, b)` for a `κ`-Lipschitz function, whose evaluation `f` is an action
of `m`. It draws candidates uniformly in `[a, b)` and evaluates `f` at the potential maximizers
until `n` evaluations. It returns the evaluated points with their values, in the order of
evaluation. -/
def lipoM (f : R → m R) (κ a b : R) (n : ℕ) : m (List (R × R)) := rdo
  let mut points : List (R × R) := []
  while points.length < n rdo
    let x ← uniformInterval (m := m) a b
    if isPotentialMaximizer κ points x then
      let y ← f x
      points := (x, y) :: points
  return points.reverse

/-- The LIPO algorithm on `[a, b)` for a `κ`-Lipschitz function `f`. It draws candidates uniformly
in `[a, b)` and evaluates `f` at the potential maximizers until `n` evaluations. It returns the
evaluated points with their values, in the order of evaluation. -/
def lipo (f : R → R) (κ a b : R) (n : ℕ) : m (List (R × R)) :=
  lipoM (fun x ↦ mPure (f x)) κ a b n

end LIPO
