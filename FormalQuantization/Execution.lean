module

public import FormalQuantization.Verifiers.IntervalVerifier
public import FormalQuantization.Verifiers.MagnitudeVerifier
public import FormalQuantization.Verifiers.SymbolicVerifier
public import Mathlib.Algebra.GCDMonoid.Finset
public import Mathlib.Algebra.Order.Field.Basic
public import Mathlib.Data.Finset.Fold

import Mathlib.Algebra.BigOperators.Field
import Mathlib.Data.Nat.Cast.Field
import Mathlib.Data.Rat.Floor
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
Executable refinements of the original rational verifiers.

Cached states and shared denominators reduce arithmetic costs. Outward rounding
limits coefficient growth. Equality and soundness proofs connect these
implementations to the original verifiers.

The final certificate encloses the original symbolic bound and bounds its
distance from the fast result. Neither bound models activation rounding
during inference.
-/

@[expose] public section

namespace FormalQuantization.Execution

/-! Cached propagation and equality with the original verifiers. -/

/-- Arrays are built at the state level, before constructing lookup functions.
This prevents function arity expansion from repeating evaluation per lookup. -/
def arrayFunction
    {length : ℕ}
    {Value : Type}
    (entries : Array Value)
    (h_size : entries.size = length) : Fin length → Value :=
  fun index => entries[index.val]'(by simpa only [h_size] using index.isLt)

theorem array_function_ofFn
    {length : ℕ}
    {Value : Type}
    (values : Fin length → Value) :
    arrayFunction (Array.ofFn values) (Array.size_ofFn ..) = values := by
  funext index
  simp [arrayFunction]

def cacheMagnitude
    {length : ℕ}
    (state : MagnitudeVerifier.ActivationBound length) :
    MagnitudeVerifier.ActivationBound length :=
  let magnitude := Array.ofFn state.magnitude
  let error := Array.ofFn state.error

  {
    magnitude := arrayFunction magnitude (Array.size_ofFn ..)
    error := arrayFunction error (Array.size_ofFn ..)
  }

theorem cache_magnitude_eq
    {length : ℕ}
    (state : MagnitudeVerifier.ActivationBound length) :
    cacheMagnitude state = state := by
  cases state
  simp [cacheMagnitude, array_function_ofFn]

def cacheInterval
    {length : ℕ}
    (state : IntervalVerifier.ActivationBound length) :
    IntervalVerifier.ActivationBound length :=
  let activationLower := Array.ofFn state.activationLower
  let activationUpper := Array.ofFn state.activationUpper
  let errorLower := Array.ofFn state.errorLower
  let errorUpper := Array.ofFn state.errorUpper

  {
    activationLower := arrayFunction activationLower (Array.size_ofFn ..)
    activationUpper := arrayFunction activationUpper (Array.size_ofFn ..)
    errorLower := arrayFunction errorLower (Array.size_ofFn ..)
    errorUpper := arrayFunction errorUpper (Array.size_ofFn ..)
  }

theorem cache_interval_eq
    {length : ℕ}
    (state : IntervalVerifier.ActivationBound length) :
    cacheInterval state = state := by
  cases state
  simp [cacheInterval, array_function_ofFn]

def cacheExpression
    {length : ℕ}
    (expression : AffineExpression length) :
    AffineExpression length :=
  let weights := Array.ofFn expression.weights

  {
    weights := arrayFunction weights (Array.size_ofFn ..)
    bias := expression.bias
  }

theorem cache_expression_eq
    {length : ℕ}
    (expression : AffineExpression length) :
    cacheExpression expression = expression := by
  cases expression
  simp [cacheExpression, array_function_ofFn]

def cacheSymbolic
    {startDim length : ℕ}
    (state : SymbolicVerifier.ActivationBound startDim length) :
    SymbolicVerifier.ActivationBound startDim length :=
  let activationLower :=
    Array.ofFn (fun index => cacheExpression (state.activationLower index))
  let activationUpper :=
    Array.ofFn (fun index => cacheExpression (state.activationUpper index))
  let errorLower :=
    Array.ofFn (fun index => cacheExpression (state.errorLower index))
  let errorUpper :=
    Array.ofFn (fun index => cacheExpression (state.errorUpper index))

  {
    activationLower := arrayFunction activationLower (Array.size_ofFn ..)
    activationUpper := arrayFunction activationUpper (Array.size_ofFn ..)
    errorLower := arrayFunction errorLower (Array.size_ofFn ..)
    errorUpper := arrayFunction errorUpper (Array.size_ofFn ..)
  }

theorem cache_symbolic_eq
    {startDim length : ℕ}
    (state : SymbolicVerifier.ActivationBound startDim length) :
    cacheSymbolic state = state := by
  cases state
  simp [cacheSymbolic, array_function_ofFn, cache_expression_eq]

def propagateCached
    {Context : Type}
    {State : ℕ → Type}
    {inputDim outputDim : ℕ}
    {architecture : Architecture inputDim outputDim}
    (propagation : BoundPropagation Context State)
    (cache : {length : ℕ} → State length → State length)
    (state : State inputDim)
    (original quantized : Parameters architecture) : State outputDim :=
  match original, quantized with
  | .empty, .empty => state

  | .linear originalLayer originalRest,
    .linear quantizedLayer quantizedRest =>
      propagateCached propagation cache
        (cache (propagation.propagateLinear state originalLayer quantizedLayer))
        originalRest quantizedRest

  | .relu originalRest, .relu quantizedRest =>
      propagateCached propagation cache
        (cache (propagation.propagateRelu state)) originalRest quantizedRest

theorem propagate_cached_eq
    {Context : Type}
    {State : ℕ → Type}
    {inputDim outputDim : ℕ}
    {architecture : Architecture inputDim outputDim}
    (propagation : BoundPropagation Context State)
    (cache : {length : ℕ} → State length → State length)
    (h_cache : ∀ {length : ℕ} (state : State length), cache state = state)
    (state : State inputDim)
    (original quantized : Parameters architecture) :
    propagateCached propagation cache state original quantized =
      propagation.propagateNetwork state original quantized := by
  match original, quantized with
  | .empty, .empty => rfl

  | .linear originalLayer originalRest,
    .linear quantizedLayer quantizedRest =>
      simp only [propagateCached, BoundPropagation.propagateNetwork, h_cache]
      exact propagate_cached_eq propagation cache h_cache _
        originalRest quantizedRest

  | .relu originalRest, .relu quantizedRest =>
      simp only [propagateCached, BoundPropagation.propagateNetwork, h_cache]
      exact propagate_cached_eq propagation cache h_cache _
        originalRest quantizedRest

def magnitudeBound
    {inputDim outputDim : ℕ}
    {architecture : Architecture inputDim outputDim}
    (domain : InputDomain inputDim)
    (original quantized : Parameters architecture) : ℚ :=
  let state := propagateCached MagnitudeVerifier.propagation cacheMagnitude
    (MagnitudeVerifier.convertDomain domain) original quantized

  Finset.univ.fold max 0 state.error

theorem magnitude_bound_eq
    {inputDim outputDim : ℕ}
    {architecture : Architecture inputDim outputDim}
    (domain : InputDomain inputDim)
    (original quantized : Parameters architecture) :
    magnitudeBound domain original quantized =
      MagnitudeVerifier.bound domain original quantized := by
  unfold magnitudeBound MagnitudeVerifier.bound
  rw [propagate_cached_eq _ _ cache_magnitude_eq]

def intervalBound
    {inputDim outputDim : ℕ}
    {architecture : Architecture inputDim outputDim}
    (domain : InputDomain inputDim)
    (original quantized : Parameters architecture) : ℚ :=
  let state := propagateCached IntervalVerifier.propagation cacheInterval
    (IntervalVerifier.convertDomain domain) original quantized

  Finset.univ.fold max 0 (max |state.errorLower| |state.errorUpper|)

theorem interval_bound_eq
    {inputDim outputDim : ℕ}
    {architecture : Architecture inputDim outputDim}
    (domain : InputDomain inputDim)
    (original quantized : Parameters architecture) :
    intervalBound domain original quantized =
      IntervalVerifier.bound domain original quantized := by
  unfold intervalBound IntervalVerifier.bound
  rw [propagate_cached_eq _ _ cache_interval_eq]

def symbolicStateBound
    {startDim length : ℕ}
    (domain : InputDomain startDim)
    (state : SymbolicVerifier.ActivationBound startDim length) : ℚ :=
  let lower := fun index =>
    AffineBounds.domainLowerBound (state.errorLower index) domain
  let upper := fun index =>
    AffineBounds.domainUpperBound (state.errorUpper index) domain

  Finset.univ.fold max 0 (max |lower| |upper|)

theorem symbolic_state_bound_holds
    {startDim length : ℕ}
    (domain : InputDomain startDim)
    (state : SymbolicVerifier.ActivationBound startDim length)
    (input : Vec startDim)
    (h_domain : domain.Contains input)
    (original quantized : Vec length)
    (h_state : state.Holds input original quantized)
    (index : Fin length) :
    |original index - quantized index| ≤ symbolicStateBound domain state := by
  have h_lower :=
    (AffineBounds.domain_range_bounds
      (state.errorLower index) domain input h_domain).1
  have h_upper :=
    (AffineBounds.domain_range_bounds
      (state.errorUpper index) domain input h_domain).2
  have h_error := h_state.2 index

  apply le_trans
    (abs_le_max_abs_abs (h_lower.trans h_error.1) (h_error.2.trans h_upper))
  unfold symbolicStateBound
  rw [Finset.le_fold_max]
  exact Or.inr ⟨index, Finset.mem_univ index, le_rfl⟩

def symbolicBound
    {inputDim outputDim : ℕ}
    {architecture : Architecture inputDim outputDim}
    (domain : InputDomain inputDim)
    (original quantized : Parameters architecture) : ℚ :=
  let state := propagateCached (SymbolicVerifier.propagation domain)
    cacheSymbolic (SymbolicVerifier.startBound inputDim) original quantized

  symbolicStateBound domain state

theorem symbolic_bound_eq
    {inputDim outputDim : ℕ}
    {architecture : Architecture inputDim outputDim}
    (domain : InputDomain inputDim)
    (original quantized : Parameters architecture) :
    symbolicBound domain original quantized =
      SymbolicVerifier.bound domain original quantized := by
  unfold symbolicBound symbolicStateBound SymbolicVerifier.bound
  rw [propagate_cached_eq _ _ cache_symbolic_eq]

/-- The first affine layer is exact, so its symbolic coefficients can be read
directly instead of multiplying a dense matrix by the symbolic identity. -/
def linearSymbolicState
    {inputDim outputDim : ℕ}
    (original quantized : Linear inputDim outputDim) :
    SymbolicVerifier.ActivationBound inputDim outputDim :=
  let activation := fun index =>
    {
      weights := original.weight index
      bias := original.bias index
      : AffineExpression inputDim
    }
  let error := fun index =>
    {
      weights := original.weight index - quantized.weight index
      bias := original.bias index - quantized.bias index
      : AffineExpression inputDim
    }
  ⟨activation, activation, error, error⟩

theorem linear_symbolic_state_holds
    {inputDim outputDim : ℕ}
    (original quantized : Linear inputDim outputDim) (input : Vec inputDim) :
    (linearSymbolicState original quantized).Holds input
      (original.forward input) (quantized.forward input) := by
  constructor
  · intro index
    simp [linearSymbolicState, AffineExpression.evaluate, Linear.forward,
      Matrix.mulVec]

  · intro index
    have h_evaluation :
        ((linearSymbolicState original quantized).errorLower index).evaluate
          input =
          (original.forward input - quantized.forward input) index := by
      simp [linearSymbolicState, AffineExpression.evaluate, Linear.forward,
        Matrix.mulVec, sub_dotProduct]
      ring

    exact ⟨le_of_eq h_evaluation, le_of_eq h_evaluation.symm⟩

/- Share denominators across affine coefficients so weighted sums use integer
arithmetic internally and normalize each resulting coefficient only once. -/
namespace SharedDenominator

theorem expression_ext
    {length : ℕ}
    {first second : AffineExpression length}
    (h_weights : first.weights = second.weights)
    (h_bias : first.bias = second.bias) : first = second := by
  cases first
  cases second
  simp_all

theorem scaled_fraction
    (numerator : ℤ) (denominator common : ℕ)
    (h_divides : denominator ∣ common) (h_common : common ≠ 0) :
    mkRat (numerator * Int.ofNat (common / denominator)) common =
      mkRat numerator denominator := by
  have h_denominator : denominator ≠ 0 :=
    ne_zero_of_dvd_ne_zero h_common h_divides
  have h_common_cast : (common : ℚ) ≠ 0 := by exact_mod_cast h_common
  have h_denominator_cast : (denominator : ℚ) ≠ 0 := by
    exact_mod_cast h_denominator

  simp only [Rat.mkRat_eq_divInt, Rat.divInt_eq_div, Int.cast_mul,
    Int.ofNat_eq_natCast, Int.cast_natCast, Nat.cast_div_charZero h_divides]
  field_simp

structure SharedExpression (length : ℕ) where
  denominator : ℕ
  denominator_ne_zero : denominator ≠ 0
  weights : Fin length → ℤ
  bias : ℤ

def decode
    {length : ℕ}
    (expression : SharedExpression length) : AffineExpression length :=
  {
    weights := fun index =>
      mkRat (expression.weights index) expression.denominator
    bias := mkRat expression.bias expression.denominator
  }

def encode
    {length : ℕ}
    (expression : AffineExpression length) : SharedExpression length :=
  let denominator := Nat.lcm expression.bias.den
    (Finset.univ.lcm fun index => (expression.weights index).den)
  let weights := Array.ofFn fun index =>
    (expression.weights index).num *
      Int.ofNat (denominator / (expression.weights index).den)

  {
    denominator
    denominator_ne_zero := by
      apply Nat.lcm_ne_zero expression.bias.den_nz
      simp only [Finset.lcm_ne_zero_iff, Finset.mem_univ, forall_const]
      exact fun index => (expression.weights index).den_nz
    weights := Execution.arrayFunction weights (Array.size_ofFn ..)
    bias := expression.bias.num * Int.ofNat (denominator / expression.bias.den)
  }

theorem decode_encode
    {length : ℕ}
    (expression : AffineExpression length) :
    decode (encode expression) = expression := by
  have h_denominator := (encode expression).denominator_ne_zero
  have h_rational (value : ℚ) : mkRat value.num value.den = value := by
    simp only [Rat.mkRat_eq_divInt, Rat.divInt_eq_div, Int.cast_natCast,
      Rat.num_div_den]

  apply expression_ext
  · funext index
    simp only [decode, encode, Execution.array_function_ofFn]
    rw [scaled_fraction, h_rational]
    · exact (Finset.dvd_lcm (Finset.mem_univ index)).trans
        (Nat.dvd_lcm_right ..)
    · exact h_denominator

  · simp only [decode, encode]
    rw [scaled_fraction, h_rational]
    · exact Nat.dvd_lcm_left ..
    · exact h_denominator

def component
    {length : ℕ}
    (index : Option (Fin length)) : AffineExpression length →+ ℚ where
  toFun expression := match index with
    | none => expression.bias
    | some index => expression.weights index
  map_zero' := by cases index <;> rfl
  map_add' := by intros; cases index <;> rfl

def numerator
    {length : ℕ}
    (expression : SharedExpression length)
    (index : Option (Fin length)) : ℤ :=
  match index with
  | none => expression.bias
  | some index => expression.weights index

theorem component_decode
    {length : ℕ}
    (expression : SharedExpression length)
    (index : Option (Fin length)) :
    component index (decode expression) =
      mkRat (numerator expression index) expression.denominator := by
  cases index <;> rfl

theorem component_smul
    {length : ℕ}
    (index : Option (Fin length))
    (scalar : ℚ)
    (expression : AffineExpression length) :
    component index (scalar • expression) =
      scalar * component index expression := by
  cases index <;> rfl

def weightedSum
    {startDim length : ℕ}
    (weights : Vec length)
    (expressions : Fin length → SharedExpression startDim) :
    AffineExpression startDim :=
  let selected := Array.ofFn expressions
  let expressions := arrayFunction selected (Array.size_ofFn ..)

  let denominator := Finset.univ.lcm fun index =>
    (weights index).den * (expressions index).denominator
  let factors := Array.ofFn fun index =>
    (weights index).num *
      Int.ofNat
        (denominator / ((weights index).den * (expressions index).denominator))
  let factors := Execution.arrayFunction factors (Array.size_ofFn ..)

  {
    weights := fun coordinate =>
      mkRat (∑ index, factors index * (expressions index).weights coordinate)
        denominator
    bias :=
      mkRat (∑ index, factors index * (expressions index).bias) denominator
  }

theorem weighted_sum_eq
    {startDim length : ℕ}
    (weights : Vec length)
    (expressions : Fin length → SharedExpression startDim) :
    weightedSum weights expressions =
      ∑ index, weights index • decode (expressions index) := by
  let denominator := Finset.univ.lcm fun index =>
    (weights index).den * (expressions index).denominator
  have h_denominator : denominator ≠ 0 := by
    simp only [denominator, Finset.lcm_ne_zero_iff, Finset.mem_univ,
      forall_const]
    exact fun index => Nat.mul_ne_zero
      (weights index).den_nz (expressions index).denominator_ne_zero

  have h_component (coordinate : Option (Fin startDim)) :
      component coordinate (weightedSum weights expressions) =
        component coordinate
          (∑ index, weights index • decode (expressions index)) := by
    have h_left :
        component coordinate (weightedSum weights expressions) =
          mkRat (∑ index,
            ((weights index).num *
              Int.ofNat (denominator /
                ((weights index).den * (expressions index).denominator))) *
              numerator (expressions index) coordinate) denominator := by
      cases coordinate <;>
        simp [component, weightedSum, numerator, denominator,
          Execution.array_function_ofFn]

    rw [h_left, map_sum]
    simp only [component_smul, component_decode, Rat.mkRat_eq_divInt,
      Rat.divInt_eq_div, Int.cast_natCast, Int.cast_sum, Finset.sum_div]
    apply Finset.sum_congr rfl
    intro index _

    have h_divides :
        (weights index).den * (expressions index).denominator ∣ denominator :=
      Finset.dvd_lcm (Finset.mem_univ index)
    have h_scaled := scaled_fraction
      ((weights index).num * numerator (expressions index) coordinate)
      _ denominator h_divides h_denominator
    simp only [Rat.mkRat_eq_divInt, Rat.divInt_eq_div, Int.cast_mul,
      Int.ofNat_eq_natCast, Int.cast_natCast, Nat.cast_mul] at h_scaled
    rw [Int.cast_mul, Int.cast_mul, Int.ofNat_eq_natCast, Int.cast_natCast,
      mul_right_comm, h_scaled]
    rw [mul_div_mul_comm, Rat.num_div_den]

  apply expression_ext
  · funext index
    exact h_component (some index)
  · exact h_component none

def weightedLower
    {startDim length : ℕ}
    (weights : Vec length)
    (lower upper : Fin length → SharedExpression startDim) :
    AffineExpression startDim :=
  weightedSum weights
    (fun index => if 0 ≤ weights index then lower index else upper index)

def propagateLinear
    {startDim inputDim outputDim : ℕ}
    (state : SymbolicVerifier.ActivationBound startDim inputDim)
    (original quantized : Linear inputDim outputDim) :
    SymbolicVerifier.ActivationBound startDim outputDim :=
  let activationLower :=
    Array.ofFn fun index => encode (state.activationLower index)
  let activationUpper :=
    Array.ofFn fun index => encode (state.activationUpper index)
  let errorLower := Array.ofFn fun index => encode (state.errorLower index)
  let errorUpper := Array.ofFn fun index => encode (state.errorUpper index)

  let lower := Execution.arrayFunction activationLower (Array.size_ofFn ..)
  let upper := Execution.arrayFunction activationUpper (Array.size_ofFn ..)
  let errorLower := Execution.arrayFunction errorLower (Array.size_ofFn ..)
  let errorUpper := Execution.arrayFunction errorUpper (Array.size_ofFn ..)

  {
    activationLower := fun index =>
      weightedLower (original.weight index) lower upper +
      AffineExpression.constant (original.bias index)
    activationUpper := fun index =>
      weightedLower (original.weight index) upper lower +
      AffineExpression.constant (original.bias index)

    errorLower := fun index =>
      weightedLower (original.weight index - quantized.weight index)
        lower upper +
      weightedLower (quantized.weight index) errorLower errorUpper +
      AffineExpression.constant (original.bias index - quantized.bias index)

    errorUpper := fun index =>
      weightedLower (original.weight index - quantized.weight index)
        upper lower +
      weightedLower (quantized.weight index) errorUpper errorLower +
      AffineExpression.constant (original.bias index - quantized.bias index)
  }

theorem propagate_linear_eq
    {startDim inputDim outputDim : ℕ}
    (state : SymbolicVerifier.ActivationBound startDim inputDim)
    (original quantized : Linear inputDim outputDim) :
    propagateLinear state original quantized =
      SymbolicVerifier.propagateLinear state original quantized := by
  unfold propagateLinear weightedLower
  simp only [Execution.array_function_ofFn]
  simp_rw [weighted_sum_eq]
  simp only [SymbolicVerifier.propagateLinear,
    AffineBounds.weightedSumLowerBound, AffineBounds.weightedSumUpperBound,
    apply_ite, decode_encode, Pi.sub_apply]

def propagation
    {startDim : ℕ}
    (domain : InputDomain startDim) :
    BoundPropagation { input : Vec startDim // domain.Contains input }
      (SymbolicVerifier.ActivationBound startDim) :=
  { SymbolicVerifier.propagation domain with
    propagateLinear := propagateLinear
    propagate_linear_holds := fun input state original quantized
        originalInput quantizedInput h_state => by
      rw [propagate_linear_eq]
      exact SymbolicVerifier.propagate_linear_holds state input.val
        original quantized originalInput quantizedInput h_state
  }

theorem propagation_eq
    {startDim : ℕ}
    (domain : InputDomain startDim) :
    propagation domain = SymbolicVerifier.propagation domain := by
  have h_linear :
      @propagateLinear startDim =
        @SymbolicVerifier.propagateLinear startDim := by
    funext inputDim outputDim state original quantized
    exact propagate_linear_eq state original quantized
  simp only [propagation, h_linear]
  rfl

end SharedDenominator

def symbolicFromState
    {startDim inputDim outputDim : ℕ}
    {architecture : Architecture inputDim outputDim}
    (domain : InputDomain startDim)
    (initial : SymbolicVerifier.ActivationBound startDim inputDim)
    (original quantized : Parameters architecture) : ℚ :=
  let state := propagateCached (SharedDenominator.propagation domain)
    cacheSymbolic (cacheSymbolic initial) original quantized

  symbolicStateBound domain state

theorem symbolic_from_state_holds
    {startDim inputDim outputDim : ℕ}
    {architecture : Architecture inputDim outputDim}
    (domain : InputDomain startDim)
    (initial : SymbolicVerifier.ActivationBound startDim inputDim)
    (original quantized : Parameters architecture)
    (input : Vec startDim) (h_domain : domain.Contains input)
    (originalInput quantizedInput : Vec inputDim)
    (h_initial : initial.Holds input originalInput quantizedInput)
    (index : Fin outputDim) :
    |original.forward originalInput index -
      quantized.forward quantizedInput index| ≤
      symbolicFromState domain initial original quantized := by
  have h_output := (SymbolicVerifier.propagation domain).propagate_network_holds
    ⟨input, h_domain⟩ initial original quantized
    originalInput quantizedInput h_initial

  unfold symbolicFromState
  rw [SharedDenominator.propagation_eq, cache_symbolic_eq,
    propagate_cached_eq _ _ cache_symbolic_eq]
  exact symbolic_state_bound_holds domain _ input h_domain _ _ h_output index

/- Round only the verifier's affine coefficients. The original networks and
input domain are unchanged, and every rounding step preserves their bounds. -/
namespace RoundedSymbolic

def roundingDenominator : ℕ := 2 ^ 32

theorem rounding_denominator_positive : (0 : ℚ) < roundingDenominator := by
  norm_num [roundingDenominator]

def roundLower
    (value : ℚ) : ℚ :=
  mkRat (value * roundingDenominator).floor roundingDenominator

def roundUpper
    (value : ℚ) : ℚ :=
  mkRat (value * roundingDenominator).ceil roundingDenominator

theorem round_lower_le
    (value : ℚ) : roundLower value ≤ value := by
  have h := Int.floor_le (value * roundingDenominator)
  change ((value * roundingDenominator).floor : ℚ) ≤
    value * roundingDenominator at h
  simpa only [roundLower, Rat.mkRat_eq_divInt, Rat.divInt_eq_div,
    Int.cast_natCast, div_le_iff₀ rounding_denominator_positive] using h

theorem le_round_upper
    (value : ℚ) : value ≤ roundUpper value := by
  have h := Rat.le_ceil (x := value * roundingDenominator)
  simpa only [roundUpper, Rat.mkRat_eq_divInt, Rat.divInt_eq_div,
    Int.cast_natCast, le_div_iff₀ rounding_denominator_positive] using h

theorem round_lower_error
    (value : ℚ) : value - roundLower value < 1 / roundingDenominator := by
  have h := Int.lt_floor_add_one (value * roundingDenominator)
  change value * roundingDenominator <
    ((value * roundingDenominator).floor : ℚ) + 1 at h
  simp only [roundLower, Rat.mkRat_eq_divInt, Rat.divInt_eq_div,
    Int.cast_natCast]
  apply (lt_div_iff₀ rounding_denominator_positive).mpr
  rw [sub_mul, div_mul_cancel₀ _ (ne_of_gt rounding_denominator_positive)]
  linarith

theorem round_upper_error
    (value : ℚ) : roundUpper value - value < 1 / roundingDenominator := by
  have h := Rat.ceil_lt (x := value * roundingDenominator)
  simp only [roundUpper, Rat.mkRat_eq_divInt, Rat.divInt_eq_div,
    Int.cast_natCast]
  apply (lt_div_iff₀ rounding_denominator_positive).mpr
  rw [sub_mul, div_mul_cancel₀ _ (ne_of_gt rounding_denominator_positive)]
  linarith

def roundExpression
    {length : ℕ}
    (round : ℚ → ℚ)
    (expression : AffineExpression length) : AffineExpression length :=
  Execution.cacheExpression {
    weights := fun index => round (expression.weights index)
    bias := round expression.bias
  }

theorem round_expression_lower_le
    {length : ℕ}
    (expression : AffineExpression length)
    (input : Vec length)
    (h_input : ∀ index, 0 ≤ input index) :
    (roundExpression roundLower expression).evaluate input ≤
      expression.evaluate input := by
  simp only [roundExpression, Execution.cache_expression_eq,
    AffineExpression.evaluate, dotProduct]
  apply add_le_add
  · apply Finset.sum_le_sum
    intro index _
    exact mul_le_mul_of_nonneg_right (round_lower_le _) (h_input index)
  · exact round_lower_le _

theorem round_expression_le_upper
    {length : ℕ}
    (expression : AffineExpression length)
    (input : Vec length)
    (h_input : ∀ index, 0 ≤ input index) :
    expression.evaluate input ≤
      (roundExpression roundUpper expression).evaluate input := by
  simp only [roundExpression, Execution.cache_expression_eq,
    AffineExpression.evaluate, dotProduct]
  apply add_le_add
  · apply Finset.sum_le_sum
    intro index _
    exact mul_le_mul_of_nonneg_right (le_round_upper _) (h_input index)
  · exact le_round_upper _

theorem round_expression_lower_error
    {length : ℕ}
    (expression : AffineExpression length)
    (input : Vec length)
    (h_input : ∀ index, 0 ≤ input index ∧ input index ≤ 1) :
    expression.evaluate input -
      (roundExpression roundLower expression).evaluate input ≤
      (length + 1 : ℚ) / roundingDenominator := by
  simp only [roundExpression, Execution.cache_expression_eq,
    AffineExpression.evaluate, dotProduct]
  rw [add_sub_add_comm, ← Finset.sum_sub_distrib]

  have h_sum :
      (∑ index, (expression.weights index * input index -
        roundLower (expression.weights index) * input index)) ≤
        (length : ℚ) * (1 / roundingDenominator) := by
    calc
      _ ≤ ∑ _index : Fin length, (1 : ℚ) / roundingDenominator := by
        apply Finset.sum_le_sum
        intro index _
        rw [← sub_mul]
        exact (mul_le_mul_of_nonneg_right
          (le_of_lt (round_lower_error _)) (h_input index).1).trans
          (mul_le_of_le_one_right
            (le_of_lt (one_div_pos.mpr rounding_denominator_positive))
            (h_input index).2)
      _ = _ := by simp

  have h_bias := le_of_lt (round_lower_error expression.bias)
  calc
    _ ≤ (length : ℚ) * (1 / roundingDenominator) + 1 / roundingDenominator :=
      add_le_add h_sum h_bias
    _ = _ := by ring

theorem round_expression_upper_error
    {length : ℕ}
    (expression : AffineExpression length)
    (input : Vec length)
    (h_input : ∀ index, 0 ≤ input index ∧ input index ≤ 1) :
    (roundExpression roundUpper expression).evaluate input -
      expression.evaluate input ≤ (length + 1 : ℚ) / roundingDenominator := by
  simp only [roundExpression, Execution.cache_expression_eq,
    AffineExpression.evaluate, dotProduct]
  rw [add_sub_add_comm, ← Finset.sum_sub_distrib]

  have h_sum :
      (∑ index, (roundUpper (expression.weights index) * input index -
        expression.weights index * input index)) ≤
        (length : ℚ) * (1 / roundingDenominator) := by
    calc
      _ ≤ ∑ _index : Fin length, (1 : ℚ) / roundingDenominator := by
        apply Finset.sum_le_sum
        intro index _
        rw [← sub_mul]
        exact (mul_le_mul_of_nonneg_right
          (le_of_lt (round_upper_error _)) (h_input index).1).trans
          (mul_le_of_le_one_right
            (le_of_lt (one_div_pos.mpr rounding_denominator_positive))
            (h_input index).2)
      _ = _ := by simp

  have h_bias := le_of_lt (round_upper_error expression.bias)
  calc
    _ ≤ (length : ℚ) * (1 / roundingDenominator) + 1 / roundingDenominator :=
      add_le_add h_sum h_bias
    _ = _ := by ring

def roundState
    {startDim length : ℕ}
    (state : SymbolicVerifier.ActivationBound startDim length) :
    SymbolicVerifier.ActivationBound startDim length :=
  let activationLower := Array.ofFn fun index =>
    roundExpression roundLower (state.activationLower index)
  let activationUpper := Array.ofFn fun index =>
    roundExpression roundUpper (state.activationUpper index)

  let errorLower := Array.ofFn fun index =>
    roundExpression roundLower (state.errorLower index)
  let errorUpper := Array.ofFn fun index =>
    roundExpression roundUpper (state.errorUpper index)

  {
    activationLower :=
      Execution.arrayFunction activationLower (Array.size_ofFn ..)
    activationUpper :=
      Execution.arrayFunction activationUpper (Array.size_ofFn ..)
    errorLower := Execution.arrayFunction errorLower (Array.size_ofFn ..)
    errorUpper := Execution.arrayFunction errorUpper (Array.size_ofFn ..)
  }

theorem round_state_holds
    {startDim length : ℕ}
    (state : SymbolicVerifier.ActivationBound startDim length)
    (input : Vec startDim)
    (h_nonnegative : ∀ index, 0 ≤ input index)
    (original quantized : Vec length)
    (h_state : state.Holds input original quantized) :
    (roundState state).Holds input original quantized := by
  simp only [roundState, Execution.array_function_ofFn,
    SymbolicVerifier.ActivationBound.Holds, AffineBounds.VectorBounded,
    Vec.Bounded] at h_state ⊢

  constructor
  · intro index
    exact ⟨
      (round_expression_lower_le _ input h_nonnegative).trans
        (h_state.1 index).1,
      ((h_state.1 index).2).trans
        (round_expression_le_upper _ input h_nonnegative)
    ⟩

  · intro index
    exact ⟨
      (round_expression_lower_le _ input h_nonnegative).trans
        (h_state.2 index).1,
      ((h_state.2 index).2).trans
        (round_expression_le_upper _ input h_nonnegative)
    ⟩

def propagateNetwork
    {startDim inputDim outputDim : ℕ}
    {architecture : Architecture inputDim outputDim}
    (domain : InputDomain startDim)
    (state : SymbolicVerifier.ActivationBound startDim inputDim)
    (original quantized : Parameters architecture) :
    SymbolicVerifier.ActivationBound startDim outputDim :=
  match original, quantized with
  | .empty, .empty => state

  | .linear originalLayer originalRest,
    .linear quantizedLayer quantizedRest =>
      let next :=
        SharedDenominator.propagateLinear state originalLayer quantizedLayer
      propagateNetwork domain (roundState next) originalRest quantizedRest

  | .relu originalRest, .relu quantizedRest =>
      let next := SymbolicVerifier.propagateRelu state domain
      propagateNetwork domain (roundState next) originalRest quantizedRest

theorem propagate_network_holds
    {startDim inputDim outputDim : ℕ}
    {architecture : Architecture inputDim outputDim}
    (domain : InputDomain startDim)
    (state : SymbolicVerifier.ActivationBound startDim inputDim)
    (original quantized : Parameters architecture)
    (input : Vec startDim)
    (h_domain : domain.Contains input)
    (h_nonnegative : ∀ index, 0 ≤ input index)
    (originalInput quantizedInput : Vec inputDim)
    (h_state : state.Holds input originalInput quantizedInput) :
    (propagateNetwork domain state original quantized).Holds input
      (original.forward originalInput) (quantized.forward quantizedInput) := by
  match original, quantized with
  | .empty, .empty => exact h_state

  | .linear originalLayer originalRest,
    .linear quantizedLayer quantizedRest =>
      apply propagate_network_holds domain _ originalRest quantizedRest
        input h_domain h_nonnegative
      apply round_state_holds _ input h_nonnegative
      rw [Execution.SharedDenominator.propagate_linear_eq]
      exact SymbolicVerifier.propagate_linear_holds state input
        originalLayer quantizedLayer originalInput quantizedInput h_state

  | .relu originalRest, .relu quantizedRest =>
      apply propagate_network_holds domain _ originalRest quantizedRest
        input h_domain h_nonnegative
      apply round_state_holds _ input h_nonnegative
      exact SymbolicVerifier.propagate_relu_holds state domain input
        originalInput quantizedInput h_domain h_state

def bound
    {inputDim outputDim : ℕ}
    {architecture : Architecture inputDim outputDim}
    (domain : InputDomain inputDim)
    (original quantized : Parameters architecture) : ℚ :=
  match original, quantized with
  | .linear originalLayer originalRest,
    .linear quantizedLayer quantizedRest =>
      let initial := Execution.linearSymbolicState originalLayer quantizedLayer
      let output :=
        propagateNetwork domain (roundState initial) originalRest quantizedRest
      symbolicStateBound domain output

  | .empty, .empty => Execution.symbolicBound domain .empty .empty

  | .relu originalRest, .relu quantizedRest =>
      Execution.symbolicBound domain (.relu originalRest) (.relu quantizedRest)

theorem bound_holds
    {inputDim outputDim : ℕ}
    {architecture : Architecture inputDim outputDim}
    (domain : InputDomain inputDim)
    (original quantized : Parameters architecture)
    (input : Vec inputDim)
    (h_domain : domain.Contains input)
    (h_nonnegative : ∀ index, 0 ≤ input index)
    (index : Fin outputDim) :
    |original.forward input index - quantized.forward input index| ≤
      bound domain original quantized := by
  cases original with
  | linear originalLayer originalRest =>
      cases quantized with
      | linear quantizedLayer quantizedRest =>
          let initial :=
            Execution.linearSymbolicState originalLayer quantizedLayer
          have h_initial := Execution.linear_symbolic_state_holds
            originalLayer quantizedLayer input
          have h_rounded :=
            round_state_holds initial input h_nonnegative _ _ h_initial

          have h_output := propagate_network_holds domain (roundState initial)
            originalRest quantizedRest input h_domain h_nonnegative
            _ _ h_rounded
          exact symbolic_state_bound_holds
            domain _ input h_domain _ _ h_output index

  | empty =>
      cases quantized
      rw [bound, Execution.symbolic_bound_eq]
      exact SymbolicVerifier.bound_holds
        domain .empty .empty input h_domain index

  | relu originalRest =>
      cases quantized with
      | relu quantizedRest =>
          rw [bound, Execution.symbolic_bound_eq]
          exact SymbolicVerifier.bound_holds domain
            (.relu originalRest) (.relu quantizedRest) input h_domain index

end RoundedSymbolic

/-! Public symbolic entry points and their network error guarantees. -/

def exactSymbolicBound
    {inputDim outputDim : ℕ}
    {architecture : Architecture inputDim outputDim}
    (domain : InputDomain inputDim)
    (original quantized : Parameters architecture) : ℚ :=
  match original, quantized with
  | .linear originalLayer originalRest,
    .linear quantizedLayer quantizedRest =>
      symbolicFromState domain
        (linearSymbolicState originalLayer quantizedLayer)
        originalRest quantizedRest

  | .empty, .empty => symbolicBound domain .empty .empty

  | .relu originalRest, .relu quantizedRest =>
      symbolicBound domain (.relu originalRest) (.relu quantizedRest)

theorem exact_symbolic_bound_holds
    {inputDim outputDim : ℕ}
    {architecture : Architecture inputDim outputDim}
    (domain : InputDomain inputDim)
    (original quantized : Parameters architecture)
    (input : Vec inputDim)
    (h_domain : domain.Contains input)
    (index : Fin outputDim) :
    |original.forward input index - quantized.forward input index| ≤
      exactSymbolicBound domain original quantized := by
  cases original with
  | empty =>
      cases quantized
      simp only [exactSymbolicBound, symbolic_bound_eq]
      exact SymbolicVerifier.bound_holds
        domain .empty .empty input h_domain index

  | linear originalLayer originalRest =>
      cases quantized with
      | linear quantizedLayer quantizedRest =>
          exact symbolic_from_state_holds domain _ originalRest quantizedRest
            input h_domain _ _
            (linear_symbolic_state_holds originalLayer quantizedLayer input)
            index

  | relu originalRest =>
      cases quantized with
      | relu quantizedRest =>
          simp only [exactSymbolicBound, symbolic_bound_eq]
          exact SymbolicVerifier.bound_holds domain
            (.relu originalRest) (.relu quantizedRest) input h_domain index

def fastSymbolicBound
    {inputDim outputDim : ℕ}
    {architecture : Architecture inputDim outputDim}
    (domain : InputDomain inputDim)
    (original quantized : Parameters architecture) : ℚ :=
  if ∀ index, 0 ≤ domain.lower index then
    RoundedSymbolic.bound domain original quantized
  else
    exactSymbolicBound domain original quantized

theorem fast_symbolic_bound_holds
    {inputDim outputDim : ℕ}
    {architecture : Architecture inputDim outputDim}
    (domain : InputDomain inputDim)
    (original quantized : Parameters architecture)
    (input : Vec inputDim)
    (h_domain : domain.Contains input)
    (index : Fin outputDim) :
    |original.forward input index - quantized.forward input index| ≤
      fastSymbolicBound domain original quantized := by
  by_cases h_nonnegative : ∀ index, 0 ≤ domain.lower index
  · rw [fastSymbolicBound, ite_eq_left h_nonnegative]
    exact RoundedSymbolic.bound_holds domain original quantized input h_domain
      (fun index => (h_nonnegative index).trans (h_domain index).1) index
  · rw [fastSymbolicBound, ite_eq_right h_nonnegative]
    exact exact_symbolic_bound_holds
      domain original quantized input h_domain index

/- Enclose the original, unrounded symbolic calculation. Reference values appear
only in types and proofs. Execution uses rational interval endpoints. -/
namespace SymbolicCertificate

/-! Scalar enclosures, certified comparisons, and outward rounding. -/

structure Enclosure (value : ℚ) where
  lower : ℚ
  upper : ℚ
  lower_le : lower ≤ value
  le_upper : value ≤ upper

namespace Enclosure

def exact (value : ℚ) : Enclosure value := ⟨value, value, le_rfl, le_rfl⟩

def add
    {first second : ℚ}
    (left : Enclosure first)
    (right : Enclosure second) :
    Enclosure (first + second) :=
  ⟨left.lower + right.lower, left.upper + right.upper,
    add_le_add left.lower_le right.lower_le,
    add_le_add left.le_upper right.le_upper⟩

def negate
    {value : ℚ}
    (interval : Enclosure value) : Enclosure (-value) :=
  ⟨-interval.upper, -interval.lower,
    neg_le_neg interval.le_upper, neg_le_neg interval.lower_le⟩

def subtract
    {first second : ℚ}
    (left : Enclosure first)
    (right : Enclosure second) :
    Enclosure (first - second) :=
  ⟨left.lower - right.upper, left.upper - right.lower,
    sub_le_sub left.lower_le right.le_upper,
    sub_le_sub left.le_upper right.lower_le⟩

def scale
    {value : ℚ}
    (scalar : ℚ)
    (interval : Enclosure value) : Enclosure (scalar * value) :=
  if h_nonnegative : 0 ≤ scalar then
    ⟨scalar * interval.lower, scalar * interval.upper,
      mul_le_mul_of_nonneg_left interval.lower_le h_nonnegative,
      mul_le_mul_of_nonneg_left interval.le_upper h_nonnegative⟩
  else
    ⟨scalar * interval.upper, scalar * interval.lower,
      mul_le_mul_of_nonpos_left interval.le_upper (le_of_not_ge h_nonnegative),
      mul_le_mul_of_nonpos_left interval.lower_le (le_of_not_ge h_nonnegative)⟩

def multiply
    {first second : ℚ}
    (left : Enclosure first)
    (right : Enclosure second) :
    Enclosure (first * second) :=
  let lowerProduct := scale left.lower right
  let upperProduct := scale left.upper right

  {
    lower := min lowerProduct.lower upperProduct.lower
    upper := max lowerProduct.upper upperProduct.upper
    lower_le := by
      by_cases h_nonnegative : 0 ≤ second
      · exact (min_le_left ..).trans
          (lowerProduct.lower_le.trans
            (mul_le_mul_of_nonneg_right left.lower_le h_nonnegative))
      · exact (min_le_right ..).trans
          (upperProduct.lower_le.trans
            (mul_le_mul_of_nonpos_right left.le_upper
              (le_of_not_ge h_nonnegative)))

    le_upper := by
      by_cases h_nonnegative : 0 ≤ second
      · exact (mul_le_mul_of_nonneg_right left.le_upper h_nonnegative).trans
          (upperProduct.le_upper.trans (le_max_right ..))
      · exact (mul_le_mul_of_nonpos_right
          left.lower_le (le_of_not_ge h_nonnegative)).trans
          (lowerProduct.le_upper.trans (le_max_left ..))
  }

def reciprocal
    {value : ℚ}
    (interval : Enclosure value) : Option (Enclosure (1 / value)) :=
  if h_positive : 0 < interval.lower then
    some ⟨1 / interval.upper, 1 / interval.lower,
      one_div_le_one_div_of_le
        (h_positive.trans_le interval.lower_le) interval.le_upper,
      one_div_le_one_div_of_le h_positive interval.lower_le⟩
  else
    none

def divide
    {first second : ℚ}
    (left : Enclosure first)
    (right : Enclosure second) :
    Option (Enclosure (first / second)) := do
  let inverse ← reciprocal right
  return (show Enclosure (first / second) from
    (by simpa only [div_eq_mul_inv, one_mul] using multiply left inverse))

@[inline] def maximum
    {first second : ℚ}
    (left : Enclosure first)
    (right : Enclosure second) :
    Enclosure (max first second) :=
  ⟨max left.lower right.lower, max left.upper right.upper,
    max_le_max left.lower_le right.lower_le,
    max_le_max left.le_upper right.le_upper⟩

@[inline] def minimum
    {first second : ℚ}
    (left : Enclosure first)
    (right : Enclosure second) :
    Enclosure (min first second) :=
  ⟨min left.lower right.lower, min left.upper right.upper,
    min_le_min left.lower_le right.lower_le,
    min_le_min left.le_upper right.le_upper⟩

@[inline] def absolute
    {value : ℚ}
    (interval : Enclosure value) : Enclosure |value| :=
  {
    lower := max 0 (max interval.lower (-interval.upper))
    upper := max |interval.lower| |interval.upper|
    lower_le := max_le (abs_nonneg _)
      (max_le (interval.lower_le.trans (le_abs_self _))
        ((neg_le_neg interval.le_upper).trans (neg_le_abs _)))
    le_upper := abs_le_max_abs_abs interval.lower_le interval.le_upper
  }

def sum
    {length : ℕ}
    {values : Fin length → ℚ}
    (intervals : ∀ index, Enclosure (values index)) :
    Enclosure (∑ index, values index) :=
  ⟨∑ index, (intervals index).lower, ∑ index, (intervals index).upper,
    Finset.sum_le_sum (fun index _ => (intervals index).lower_le),
    Finset.sum_le_sum (fun index _ => (intervals index).le_upper)⟩

def compare
    {first second : ℚ}
    (left : Enclosure first)
    (right : Enclosure second) :
    Option (Decidable (first ≤ second)) :=
  if h_order : left.upper ≤ right.lower then
    some (.isTrue (left.le_upper.trans (h_order.trans right.lower_le)))
  else if h_reverse : right.upper < left.lower then
    some (.isFalse
      (not_le_of_gt
        (right.le_upper.trans_lt (h_reverse.trans_le left.lower_le))))
  else
    none

-- Use a finer rounding grid to enclose the unrounded reference.
def precisionDenominator : ℕ := 2 ^ 160

theorem precision_denominator_positive : (0 : ℚ) < precisionDenominator := by
  norm_num [precisionDenominator]

@[inline] def round
    {value : ℚ}
    (interval : Enclosure value) : Enclosure value :=
  {
    lower :=
      mkRat (interval.lower * precisionDenominator).floor precisionDenominator
    upper :=
      mkRat (interval.upper * precisionDenominator).ceil precisionDenominator
    lower_le := by
      apply le_trans _ interval.lower_le
      have h_floor := Int.floor_le (interval.lower * precisionDenominator)
      change ((interval.lower * precisionDenominator).floor : ℚ) ≤
        interval.lower * precisionDenominator at h_floor
      simpa only [Rat.mkRat_eq_divInt, Rat.divInt_eq_div, Int.cast_natCast,
        div_le_iff₀ precision_denominator_positive] using h_floor

    le_upper := by
      apply le_trans interval.le_upper
      have h_ceiling := Rat.le_ceil (x := interval.upper * precisionDenominator)
      simpa only [Rat.mkRat_eq_divInt, Rat.divInt_eq_div, Int.cast_natCast,
        le_div_iff₀ precision_denominator_positive] using h_ceiling
  }

end Enclosure

structure EnclosureArray
    {length : ℕ}
    (values : Fin length → ℚ) where
  entries : Array (ℚ × ℚ)
  size_eq : entries.size = length
  contains : ∀ index, (arrayFunction entries size_eq index).1 ≤ values index ∧
    values index ≤ (arrayFunction entries size_eq index).2

@[inline] def EnclosureArray.get
    {length : ℕ}
    {values : Fin length → ℚ}
    (cache : EnclosureArray values)
    (index : Fin length) : Enclosure (values index) :=
  ⟨(arrayFunction cache.entries cache.size_eq index).1,
    (arrayFunction cache.entries cache.size_eq index).2,
    (cache.contains index).1, (cache.contains index).2⟩

def cacheEnclosures
    {length : ℕ}
    {values : Fin length → ℚ}
    (intervals : ∀ index, Enclosure (values index)) : EnclosureArray values :=
  {
    entries := Array.ofFn fun index =>
      ((intervals index).lower, (intervals index).upper)
    size_eq := Array.size_ofFn ..
    contains := by
      intro index
      simpa only [Execution.array_function_ofFn] using
        ⟨(intervals index).lower_le, (intervals index).le_upper⟩
  }

structure Expression
    {length : ℕ}
    (reference : AffineExpression length) where
  weights : ∀ index, Enclosure (reference.weights index)
  bias : Enclosure reference.bias

namespace Expression

def exact
    {length : ℕ}
    (reference : AffineExpression length) : Expression reference :=
  ⟨fun index => Enclosure.exact (reference.weights index),
    Enclosure.exact reference.bias⟩

def constant
    {length : ℕ}
    {value : ℚ}
    (interval : Enclosure value) :
    Expression (AffineExpression.constant (length := length) value) :=
  ⟨fun _ => Enclosure.exact 0, interval⟩

def add
    {length : ℕ}
    {first second : AffineExpression length}
    (left : Expression first)
    (right : Expression second) : Expression (first + second) :=
  ⟨fun index => Enclosure.add (left.weights index) (right.weights index),
    Enclosure.add left.bias right.bias⟩

def subtract
    {length : ℕ}
    {first second : AffineExpression length}
    (left : Expression first)
    (right : Expression second) : Expression (first - second) :=
  ⟨fun index => Enclosure.subtract (left.weights index) (right.weights index),
    Enclosure.subtract left.bias right.bias⟩

def scale
    {length : ℕ}
    {value : ℚ}
    {reference : AffineExpression length}
    (scalar : Enclosure value)
    (expression : Expression reference) : Expression (value • reference) :=
  ⟨fun index => Enclosure.multiply scalar (expression.weights index),
    Enclosure.multiply scalar expression.bias⟩

@[inline] def round
    {length : ℕ}
    {reference : AffineExpression length}
    (expression : Expression reference) :
    Expression reference :=
  let weights :=
    cacheEnclosures (fun index => Enclosure.round (expression.weights index))
  ⟨weights.get, Enclosure.round expression.bias⟩

@[inline] def domainLower
    {length : ℕ}
    {reference : AffineExpression length}
    (expression : Expression reference)
    (domain : InputDomain length) :
    Enclosure (AffineBounds.domainLowerBound reference domain) :=
  Enclosure.add
    (Enclosure.sum fun index =>
      Enclosure.minimum
        (by simpa only [mul_comm] using
          Enclosure.scale (domain.lower index) (expression.weights index))
        (by simpa only [mul_comm] using
          Enclosure.scale (domain.upper index) (expression.weights index)))
    expression.bias

@[inline] def domainUpper
    {length : ℕ}
    {reference : AffineExpression length}
    (expression : Expression reference)
    (domain : InputDomain length) :
    Enclosure (AffineBounds.domainUpperBound reference domain) :=
  Enclosure.add
    (Enclosure.sum fun index =>
      Enclosure.maximum
        (by simpa only [mul_comm] using
          Enclosure.scale (domain.lower index) (expression.weights index))
        (by simpa only [mul_comm] using
          Enclosure.scale (domain.upper index) (expression.weights index)))
    expression.bias

@[inline] def reluLower
    {length : ℕ}
    {reference : AffineExpression length}
    (expression : Expression reference)
    (domain : InputDomain length) :
    Option (Expression (AffineBounds.reluLowerBound reference domain)) := do
  let lower := domainLower expression domain
  let upper := domainUpper expression domain
  let decision ← Enclosure.compare (Enclosure.negate lower) upper
  match decision with
  | .isTrue h_branch =>
      return (by
        simpa only [AffineBounds.reluLowerBound, ite_eq_left h_branch] using
          expression)

  | .isFalse h_branch =>
      return (by
        simpa only [AffineBounds.reluLowerBound, ite_eq_right h_branch] using
          constant (Enclosure.exact 0))

@[inline] def reluUpper
    {length : ℕ}
    {reference : AffineExpression length}
    (expression : Expression reference)
    (domain : InputDomain length) :
    Option (Expression (AffineBounds.reluUpperBound reference domain)) := do
  let lower := domainLower expression domain
  let upper := domainUpper expression domain
  let inactive ← Enclosure.compare upper (Enclosure.exact 0)
  match inactive with
  | .isTrue h_inactive =>
      return (by
        simpa only [AffineBounds.reluUpperBound, ite_eq_left h_inactive] using
          constant (Enclosure.exact 0))

  | .isFalse h_inactive =>
      let active ← Enclosure.compare (Enclosure.exact 0) lower
      match active with
      | .isTrue h_active =>
          return (by
            simpa only [AffineBounds.reluUpperBound, ite_eq_right h_inactive,
              ite_eq_left h_active] using expression)

      | .isFalse h_active =>
          let slope ← Enclosure.divide upper (Enclosure.subtract upper lower)
          return (by
            simpa only [AffineBounds.reluUpperBound, ite_eq_right h_inactive,
              ite_eq_right h_active] using
              scale slope (subtract expression (constant lower)))

end Expression

structure ExpressionArray
    {startDim length : ℕ}
    (references : Fin length → AffineExpression startDim) where
  entries : Array ((Fin startDim → ℚ × ℚ) × ℚ × ℚ)
  size_eq : entries.size = length
  weights_contain : ∀ index coordinate,
    ((arrayFunction entries size_eq index).1 coordinate).1 ≤
      (references index).weights coordinate ∧
    (references index).weights coordinate ≤
      ((arrayFunction entries size_eq index).1 coordinate).2
  bias_contains : ∀ index,
    (arrayFunction entries size_eq index).2.1 ≤ (references index).bias ∧
    (references index).bias ≤ (arrayFunction entries size_eq index).2.2

@[inline] def ExpressionArray.get
    {startDim length : ℕ}
    {references : Fin length → AffineExpression startDim}
    (cache : ExpressionArray references)
    (index : Fin length) : Expression (references index) :=
  let endpoints := arrayFunction cache.entries cache.size_eq index
  {
    weights := fun coordinate =>
      ⟨(endpoints.1 coordinate).1, (endpoints.1 coordinate).2,
        (cache.weights_contain index coordinate).1,
        (cache.weights_contain index coordinate).2⟩
    bias := ⟨endpoints.2.1, endpoints.2.2,
      (cache.bias_contains index).1, (cache.bias_contains index).2⟩
  }

def cacheExpressions
    {startDim length : ℕ}
    {references : Fin length → AffineExpression startDim}
    (expressions : ∀ index, Expression (references index)) :
    ExpressionArray references :=
  let entries := Array.ofFn fun index =>
    let expression := Expression.round (expressions index)
    (fun coordinate =>
      ((expression.weights coordinate).lower,
        (expression.weights coordinate).upper),
      expression.bias.lower, expression.bias.upper)
  {
    entries
    size_eq := Array.size_ofFn ..
    weights_contain := by
      intro index coordinate
      simpa only [entries, Execution.array_function_ofFn] using
        ⟨((Expression.round (expressions index)).weights coordinate).lower_le,
          ((Expression.round (expressions index)).weights coordinate).le_upper⟩

    bias_contains := by
      intro index
      simpa only [entries, Execution.array_function_ofFn] using
        ⟨(Expression.round (expressions index)).bias.lower_le,
          (Expression.round (expressions index)).bias.le_upper⟩
  }

-- Match directly to avoid repeated recursive lookups through Fin.cases.
def collect : {length : ℕ} → {Value : Fin length → Type} →
    (∀ index, Option (Value index)) → Option (∀ index, Value index)
  | 0, _, _ => some (fun index => Fin.elim0 index)
  | length + 1, _, values => do
      let first ← values 0
      let rest ← collect (fun index : Fin length => values index.succ)
      return fun index => match index with
        | ⟨0, _⟩ => first
        | ⟨value + 1, bound⟩ => rest ⟨value, Nat.lt_of_succ_lt_succ bound⟩

structure EncodedExpression
    {length : ℕ}
    (reference : AffineExpression length) where
  lower : SharedDenominator.SharedExpression length
  upper : SharedDenominator.SharedExpression length
  contains : ∀ coordinate,
    SharedDenominator.component coordinate (SharedDenominator.decode lower) ≤
      SharedDenominator.component coordinate reference ∧
    SharedDenominator.component coordinate reference ≤
      SharedDenominator.component coordinate (SharedDenominator.decode upper)

namespace EncodedExpression

def encode
    {length : ℕ}
    {reference : AffineExpression length}
    (expression : Expression reference) :
    EncodedExpression reference :=
  let lower : AffineExpression length :=
    ⟨fun index => (expression.weights index).lower, expression.bias.lower⟩
  let upper : AffineExpression length :=
    ⟨fun index => (expression.weights index).upper, expression.bias.upper⟩
  {
    lower := SharedDenominator.encode lower
    upper := SharedDenominator.encode upper
    contains := by
      intro coordinate
      simp only [SharedDenominator.decode_encode]
      cases coordinate with
      | none => exact ⟨expression.bias.lower_le, expression.bias.le_upper⟩
      | some index =>
          exact ⟨(expression.weights index).lower_le,
            (expression.weights index).le_upper⟩
  }

def weightedSum
    {startDim length : ℕ}
    (weights : Vec length)
    {references : Fin length → AffineExpression startDim}
    (expressions : ∀ index, EncodedExpression (references index)) :
    Expression (∑ index, weights index • references index) :=
  let lower := SharedDenominator.weightedSum weights
    (fun index =>
      if 0 ≤ weights index then
        (expressions index).lower
      else
        (expressions index).upper)
  let upper := SharedDenominator.weightedSum weights
    (fun index =>
      if 0 ≤ weights index then
        (expressions index).upper
      else
        (expressions index).lower)

  have h_lower (coordinate : Option (Fin startDim)) :
      SharedDenominator.component coordinate lower ≤
        SharedDenominator.component coordinate
          (∑ index, weights index • references index) := by
    simp only [lower, SharedDenominator.weighted_sum_eq, map_sum,
      SharedDenominator.component_smul]
    apply Finset.sum_le_sum
    intro index _
    by_cases h_sign : 0 ≤ weights index
    · simp only [ite_eq_left h_sign]
      exact mul_le_mul_of_nonneg_left
        ((expressions index).contains coordinate).1 h_sign
    · simp only [ite_eq_right h_sign]
      exact mul_le_mul_of_nonpos_left
        ((expressions index).contains coordinate).2 (le_of_not_ge h_sign)

  have h_upper (coordinate : Option (Fin startDim)) :
      SharedDenominator.component coordinate
        (∑ index, weights index • references index) ≤
        SharedDenominator.component coordinate upper := by
    simp only [upper, SharedDenominator.weighted_sum_eq, map_sum,
      SharedDenominator.component_smul]
    apply Finset.sum_le_sum
    intro index _
    by_cases h_sign : 0 ≤ weights index
    · simp only [ite_eq_left h_sign]
      exact mul_le_mul_of_nonneg_left
        ((expressions index).contains coordinate).2 h_sign
    · simp only [ite_eq_right h_sign]
      exact mul_le_mul_of_nonpos_left
        ((expressions index).contains coordinate).1 (le_of_not_ge h_sign)

  {
    weights := fun index =>
      ⟨lower.weights index, upper.weights index,
        h_lower (some index), h_upper (some index)⟩
    bias := ⟨lower.bias, upper.bias, h_lower none, h_upper none⟩
  }

def weightedLower
    {startDim length : ℕ}
    (weights : Vec length)
    {lower upper : Fin length → AffineExpression startDim}
    (lowerExpressions : ∀ index, EncodedExpression (lower index))
    (upperExpressions : ∀ index, EncodedExpression (upper index)) :
    Expression (AffineBounds.weightedSumLowerBound weights lower upper) :=
  weightedSum weights fun index =>
    if h_sign : 0 ≤ weights index then
      by simpa only [ite_eq_left h_sign] using lowerExpressions index
    else
      by simpa only [ite_eq_right h_sign] using upperExpressions index

def weightedUpper
    {startDim length : ℕ}
    (weights : Vec length)
    {lower upper : Fin length → AffineExpression startDim}
    (lowerExpressions : ∀ index, EncodedExpression (lower index))
    (upperExpressions : ∀ index, EncodedExpression (upper index)) :
    Expression (AffineBounds.weightedSumUpperBound weights lower upper) :=
  weightedLower weights upperExpressions lowerExpressions

end EncodedExpression

structure EncodedArray
    {startDim length : ℕ}
    (references : Fin length → AffineExpression startDim) where
  entries : Array
    (SharedDenominator.SharedExpression startDim ×
      SharedDenominator.SharedExpression startDim)
  size_eq : entries.size = length
  contains : ∀ index coordinate,
    SharedDenominator.component coordinate
      (SharedDenominator.decode (arrayFunction entries size_eq index).1) ≤
      SharedDenominator.component coordinate (references index) ∧
    SharedDenominator.component coordinate (references index) ≤
      SharedDenominator.component coordinate
        (SharedDenominator.decode (arrayFunction entries size_eq index).2)

@[inline] def EncodedArray.get
    {startDim length : ℕ}
    {references : Fin length → AffineExpression startDim}
    (cache : EncodedArray references)
    (index : Fin length) : EncodedExpression (references index) :=
  ⟨(arrayFunction cache.entries cache.size_eq index).1,
    (arrayFunction cache.entries cache.size_eq index).2, cache.contains index⟩

def encodeExpressions
    {startDim length : ℕ}
    {references : Fin length → AffineExpression startDim}
    (expressions : ∀ index, Expression (references index)) :
    EncodedArray references :=
  {
    entries := Array.ofFn fun index =>
      let expression := EncodedExpression.encode (expressions index)
      (expression.lower, expression.upper)
    size_eq := Array.size_ofFn ..
    contains := by
      intro index coordinate
      simpa only [Execution.array_function_ofFn] using
        (EncodedExpression.encode (expressions index)).contains coordinate
  }

structure State
    {startDim length : ℕ}
    (reference : SymbolicVerifier.ActivationBound startDim length) where
  activationLower : ∀ index, Expression (reference.activationLower index)
  activationUpper : ∀ index, Expression (reference.activationUpper index)
  errorLower : ∀ index, Expression (reference.errorLower index)
  errorUpper : ∀ index, Expression (reference.errorUpper index)

namespace State

@[inline] def round
    {startDim length : ℕ}
    {reference : SymbolicVerifier.ActivationBound startDim length}
    (state : State reference) : State reference :=
  let activationLower := cacheExpressions state.activationLower
  let activationUpper := cacheExpressions state.activationUpper
  let errorLower := cacheExpressions state.errorLower
  let errorUpper := cacheExpressions state.errorUpper

  {
    activationLower := activationLower.get
    activationUpper := activationUpper.get
    errorLower := errorLower.get
    errorUpper := errorUpper.get
  }

def linear
    {inputDim outputDim : ℕ}
    (original quantized : Linear inputDim outputDim) :
    State (linearSymbolicState original quantized) :=
  round {
    activationLower := fun index =>
      Expression.exact
        ((linearSymbolicState original quantized).activationLower index)
    activationUpper := fun index =>
      Expression.exact
        ((linearSymbolicState original quantized).activationUpper index)

    errorLower := fun index =>
      Expression.exact
        ((linearSymbolicState original quantized).errorLower index)
    errorUpper := fun index =>
      Expression.exact
        ((linearSymbolicState original quantized).errorUpper index)
  }

@[inline] def propagateLinear
    {startDim inputDim outputDim : ℕ}
    {reference : SymbolicVerifier.ActivationBound startDim inputDim}
    (state : State reference)
    (original quantized : Linear inputDim outputDim) :
    State (SymbolicVerifier.propagateLinear reference original quantized) :=
  let activationLower := encodeExpressions state.activationLower
  let activationUpper := encodeExpressions state.activationUpper
  let errorLower := encodeExpressions state.errorLower
  let errorUpper := encodeExpressions state.errorUpper

  round {
    activationLower := fun index =>
      Expression.add
        (EncodedExpression.weightedLower (original.weight index)
          activationLower.get activationUpper.get)
        (Expression.constant (Enclosure.exact (original.bias index)))
    activationUpper := fun index =>
      Expression.add
        (EncodedExpression.weightedUpper (original.weight index)
          activationLower.get activationUpper.get)
        (Expression.constant (Enclosure.exact (original.bias index)))

    errorLower := fun index =>
      Expression.add
        (Expression.add
          (EncodedExpression.weightedLower
            (original.weight index - quantized.weight index)
            activationLower.get activationUpper.get)
          (EncodedExpression.weightedLower (quantized.weight index)
            errorLower.get errorUpper.get))
        (Expression.constant
          (Enclosure.exact (original.bias index - quantized.bias index)))

    errorUpper := fun index =>
      Expression.add
        (Expression.add
          (EncodedExpression.weightedUpper
            (original.weight index - quantized.weight index)
            activationLower.get activationUpper.get)
          (EncodedExpression.weightedUpper (quantized.weight index)
            errorLower.get errorUpper.get))
        (Expression.constant
          (Enclosure.exact (original.bias index - quantized.bias index)))
  }

def conjunction
    {first second : Prop}
    (left : Option (Decidable first))
    (right : Unit → Option (Decidable second)) :
    Option (Decidable (first ∧ second)) := do
  let decision ← left
  match decision with
  | .isFalse h_first => return .isFalse (fun h_both => h_first h_both.1)
  | .isTrue h_first =>
      let decision ← right ()
      match decision with
      | .isFalse h_second => return .isFalse (fun h_both => h_second h_both.2)
      | .isTrue h_second => return .isTrue ⟨h_first, h_second⟩

@[inline] def jointlyActive
    {startDim length : ℕ}
    {reference : SymbolicVerifier.ActivationBound startDim length}
    (state : State reference)
    (domain : InputDomain startDim)
    (index : Fin length) :
    Option
      (Decidable (SymbolicVerifier.reluJointlyActive reference domain index)) :=
  conjunction
    (Enclosure.compare (Enclosure.exact 0)
      (Expression.domainLower (state.activationLower index) domain))
    (fun _ => Enclosure.compare (Enclosure.exact 0)
      (Expression.domainLower
        (Expression.subtract
          (state.activationLower index) (state.errorUpper index)) domain))

@[inline] def jointlyInactive
    {startDim length : ℕ}
    {reference : SymbolicVerifier.ActivationBound startDim length}
    (state : State reference)
    (domain : InputDomain startDim)
    (index : Fin length) :
    Option (Decidable
      (SymbolicVerifier.reluJointlyInactive reference domain index)) :=
  conjunction
    (Enclosure.compare
      (Expression.domainUpper (state.activationUpper index) domain)
      (Enclosure.exact 0))
    (fun _ => Enclosure.compare
      (Expression.domainUpper
        (Expression.subtract
          (state.activationUpper index) (state.errorLower index)) domain)
      (Enclosure.exact 0))

@[inline] def reluErrorLower
    {startDim length : ℕ}
    {reference : SymbolicVerifier.ActivationBound startDim length}
    (state : State reference)
    (domain : InputDomain startDim)
    (index : Fin length) :
    Option (Expression
      (SymbolicVerifier.reluErrorLowerBound reference domain index)) := do
  let active ← jointlyActive state domain index
  match active with
  | .isTrue h_active =>
      return (by
        simpa only [SymbolicVerifier.reluErrorLowerBound,
          ite_eq_left h_active] using
          state.errorLower index)

  | .isFalse h_active =>
      let inactive ← jointlyInactive state domain index
      match inactive with
      | .isTrue h_inactive =>
          return (by
            simpa only [SymbolicVerifier.reluErrorLowerBound,
              ite_eq_right h_active, ite_eq_left h_inactive] using
              Expression.constant (Enclosure.exact 0))

      | .isFalse h_inactive =>
          let upper ← Expression.reluUpper (state.errorLower index) domain
          return (by
            simpa only [SymbolicVerifier.reluErrorLowerBound,
              ite_eq_right h_active, ite_eq_right h_inactive] using
              Expression.subtract (state.errorLower index) upper)

@[inline] def reluErrorUpper
    {startDim length : ℕ}
    {reference : SymbolicVerifier.ActivationBound startDim length}
    (state : State reference)
    (domain : InputDomain startDim)
    (index : Fin length) :
    Option (Expression
      (SymbolicVerifier.reluErrorUpperBound reference domain index)) := do
  let active ← jointlyActive state domain index
  match active with
  | .isTrue h_active =>
      return (by
        simpa only [SymbolicVerifier.reluErrorUpperBound,
          ite_eq_left h_active] using
          state.errorUpper index)

  | .isFalse h_active =>
      let inactive ← jointlyInactive state domain index
      match inactive with
      | .isTrue h_inactive =>
          return (by
            simpa only [SymbolicVerifier.reluErrorUpperBound,
              ite_eq_right h_active, ite_eq_left h_inactive] using
              Expression.constant (Enclosure.exact 0))

      | .isFalse h_inactive =>
          let upper ← Expression.reluUpper (state.errorUpper index) domain
          return (by
            simpa only [SymbolicVerifier.reluErrorUpperBound,
              ite_eq_right h_active, ite_eq_right h_inactive] using upper)

@[inline] def propagateRelu
    {startDim length : ℕ}
    {reference : SymbolicVerifier.ActivationBound startDim length}
    (state : State reference)
    (domain : InputDomain startDim) :
    Option (State (SymbolicVerifier.propagateRelu reference domain)) := do
  let activationLower ←
    collect (fun index =>
      Expression.reluLower (state.activationLower index) domain)
  let activationUpper ←
    collect (fun index =>
      Expression.reluUpper (state.activationUpper index) domain)

  let errorLower ← collect (fun index => reluErrorLower state domain index)
  let errorUpper ← collect (fun index => reluErrorUpper state domain index)

  return round ⟨activationLower, activationUpper, errorLower, errorUpper⟩

def propagateNetwork
    {startDim inputDim outputDim : ℕ}
    {architecture : Architecture inputDim outputDim}
    {reference : Unit → SymbolicVerifier.ActivationBound startDim inputDim}
    (domain : InputDomain startDim)
    (state : State (reference ()))
    (original quantized : Parameters architecture) :
    Option (State ((SymbolicVerifier.propagation domain).propagateNetwork
      (reference ()) original quantized)) :=
  match original, quantized with
  | .empty, .empty => some state

  | .linear originalLayer originalRest,
    .linear quantizedLayer quantizedRest =>
      propagateNetwork
        (reference := fun _ => SymbolicVerifier.propagateLinear
          (reference ()) originalLayer quantizedLayer)
        domain (propagateLinear state originalLayer quantizedLayer)
        originalRest quantizedRest

  | .relu originalRest, .relu quantizedRest => do
      let next ← propagateRelu state domain
      propagateNetwork
        (reference := fun _ =>
          SymbolicVerifier.propagateRelu (reference ()) domain)
        domain next originalRest quantizedRest

end State

/-! Enclose the original bound and certify the total rounding gap. -/

@[inline] def maximum
    {length : ℕ}
    {values : Fin length → ℚ}
    (intervals : ∀ index, Enclosure (values index)) :
    Enclosure (Finset.univ.fold max 0 values) :=
  {
    lower := Finset.univ.fold max 0 (fun index => (intervals index).lower)
    upper := Finset.univ.fold max 0 (fun index => (intervals index).upper)
    lower_le := by
      rw [Finset.fold_max_le]
      constructor
      · rw [Finset.le_fold_max]; exact (Or.inl le_rfl)
      · intro index h_index
        rw [Finset.le_fold_max]
        exact (Or.inr ⟨index, h_index, (intervals index).lower_le⟩)

    le_upper := by
      rw [Finset.fold_max_le]
      constructor
      · rw [Finset.le_fold_max]; exact (Or.inl le_rfl)
      · intro index h_index
        rw [Finset.le_fold_max]
        exact (Or.inr ⟨index, h_index, (intervals index).le_upper⟩)
  }

@[inline] def stateBound
    {startDim length : ℕ}
    {reference : SymbolicVerifier.ActivationBound startDim length}
    (domain : InputDomain startDim)
    (state : State reference) :
    Enclosure (symbolicStateBound domain reference) :=
  maximum fun index => Enclosure.maximum
    (Enclosure.absolute
      (Expression.domainLower (state.errorLower index) domain))
    (Enclosure.absolute
      (Expression.domainUpper (state.errorUpper index) domain))

theorem linear_symbolic_state_eq
    {inputDim outputDim : ℕ}
    (original quantized : Linear inputDim outputDim) :
    linearSymbolicState original quantized =
      SymbolicVerifier.propagateLinear (SymbolicVerifier.startBound inputDim)
        original quantized := by
  unfold linearSymbolicState SymbolicVerifier.propagateLinear
    SymbolicVerifier.startBound
  dsimp only

  have h_ext {first second : AffineExpression inputDim}
      (h_component : ∀ coordinate,
        SharedDenominator.component coordinate first =
          SharedDenominator.component coordinate second) :
      first = second := by
    apply SharedDenominator.expression_ext
    · funext coordinate
      exact h_component (some coordinate)
    · exact h_component none

  congr 1 <;> funext index <;> apply h_ext <;> intro coordinate
  all_goals
    simp only [AffineBounds.weightedSumLowerBound,
      AffineBounds.weightedSumUpperBound, ite_self, map_add, map_sum,
      SharedDenominator.component_smul]
    cases coordinate <;>
      simp [SharedDenominator.component, AffineExpression.variable,
        AffineExpression.constant]

theorem symbolic_bound_from_linear
    {inputDim hiddenDim outputDim : ℕ}
    {architecture : Architecture hiddenDim outputDim}
    (domain : InputDomain inputDim)
    (originalLayer quantizedLayer : Linear inputDim hiddenDim)
    (originalRest quantizedRest : Parameters architecture) :
    SymbolicVerifier.bound domain
      (.linear originalLayer originalRest)
      (.linear quantizedLayer quantizedRest) =
      symbolicStateBound domain
        ((SymbolicVerifier.propagation domain).propagateNetwork
          (linearSymbolicState originalLayer quantizedLayer)
          originalRest quantizedRest) := by
  change symbolicStateBound domain
    ((SymbolicVerifier.propagation domain).propagateNetwork
      (SymbolicVerifier.startBound inputDim)
      (.linear originalLayer originalRest)
      (.linear quantizedLayer quantizedRest)) = _
  rw [linear_symbolic_state_eq]
  rfl

def bound
    {inputDim outputDim : ℕ}
    {architecture : Architecture inputDim outputDim}
    (domain : InputDomain inputDim)
    (original quantized : Parameters architecture) :
    Option (Enclosure (SymbolicVerifier.bound domain original quantized)) :=
  match original, quantized with
  | .linear originalLayer originalRest,
    .linear quantizedLayer quantizedRest => do
      let state ← State.propagateNetwork
        (reference := fun _ => linearSymbolicState originalLayer quantizedLayer)
        domain (State.linear originalLayer quantizedLayer)
        originalRest quantizedRest
      return (by rw [symbolic_bound_from_linear]; exact stateBound domain state)

  | _, _ => none

def gap
    {reference : ℚ}
    (rounded : ℚ)
    (interval : Enclosure reference) : ℚ :=
  max |rounded - interval.lower| |rounded - interval.upper|

theorem gap_holds
    {reference : ℚ}
    (rounded : ℚ)
    (interval : Enclosure reference) :
    |rounded - reference| ≤ gap rounded interval := by
  have h_gap := abs_le_max_abs_abs
    (sub_le_sub_left interval.le_upper rounded)
    (sub_le_sub_left interval.lower_le rounded)
  simpa only [gap, max_comm] using h_gap

theorem symbolic_gap_holds
    {inputDim outputDim : ℕ}
    {architecture : Architecture inputDim outputDim}
    (domain : InputDomain inputDim)
    (original quantized : Parameters architecture)
    (interval : Enclosure (SymbolicVerifier.bound domain original quantized)) :
    |fastSymbolicBound domain original quantized -
      SymbolicVerifier.bound domain original quantized| ≤
      gap (fastSymbolicBound domain original quantized) interval :=
  gap_holds _ interval

theorem gap_within_tolerance
    {reference : ℚ}
    (rounded tolerance : ℚ)
    (interval : Enclosure reference)
    (h_tolerance : 0 ≤ tolerance)
    (h_gap : gap rounded interval ≤ tolerance * interval.lower) :
    |rounded - reference| ≤ tolerance * reference :=
  (gap_holds rounded interval).trans
    (h_gap.trans (mul_le_mul_of_nonneg_left interval.lower_le h_tolerance))

end SymbolicCertificate

end FormalQuantization.Execution
