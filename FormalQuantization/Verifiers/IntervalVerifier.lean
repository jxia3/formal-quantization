module

public import FormalQuantization.Framework.BoundPropagation
public import FormalQuantization.Framework.Network
public import FormalQuantization.Framework.ScalarBounds
public import Mathlib.Algebra.Order.Group.Abs
public import Mathlib.Data.Finset.Fold

@[expose] public section

namespace FormalQuantization.IntervalVerifier

structure ActivationBound (length : ℕ) where
  activationLower : Vec length
  activationUpper : Vec length
  errorLower : Vec length
  errorUpper : Vec length

def ActivationBound.Holds
    {length : ℕ}
    (bound : ActivationBound length)
    (original quantized : Vec length) : Prop :=
  original.Bounded bound.activationLower bound.activationUpper ∧
  (original - quantized).Bounded bound.errorLower bound.errorUpper

def propagateLinear
    {inputDim outputDim : ℕ}
    (bound : ActivationBound inputDim)
    (original quantized : Linear inputDim outputDim) :
    ActivationBound outputDim :=

  let activationLower := fun d =>
    ScalarBounds.weightedSumLowerBound
      (original.weight d)
      bound.activationLower
      bound.activationUpper +
    original.bias d
  let activationUpper := fun d =>
    ScalarBounds.weightedSumUpperBound
      (original.weight d)
      bound.activationLower
      bound.activationUpper +
    original.bias d

  let errorLower := fun a =>
    ScalarBounds.weightedSumLowerBound
      (fun b => original.weight a b - quantized.weight a b)
      bound.activationLower
      bound.activationUpper +
    ScalarBounds.weightedSumLowerBound
      (quantized.weight a)
      bound.errorLower
      bound.errorUpper +
    (original.bias a - quantized.bias a)
  let errorUpper := fun a =>
    ScalarBounds.weightedSumUpperBound
      (fun b => original.weight a b - quantized.weight a b)
      bound.activationLower
      bound.activationUpper +
    ScalarBounds.weightedSumUpperBound
      (quantized.weight a)
      bound.errorLower
      bound.errorUpper +
    (original.bias a - quantized.bias a)

  { activationLower, activationUpper, errorLower, errorUpper }

theorem propagate_linear_holds
    {inputDim outputDim : ℕ}
    (bound : ActivationBound inputDim)
    (original quantized : Linear inputDim outputDim)
    (originalInput quantizedInput : Vec inputDim)
    (h_bound_holds : bound.Holds originalInput quantizedInput) :
    (propagateLinear bound original quantized).Holds
      (original.forward originalInput)
      (quantized.forward quantizedInput) := by

  dsimp only [ActivationBound.Holds] at h_bound_holds
  rcases h_bound_holds with ⟨h_activation_bound, h_error_bound⟩
  dsimp only [ActivationBound.Holds, Vec.Bounded, propagateLinear]

  apply And.intro
  {
    intro outputIndex
    simp [Linear.forward]
    apply ScalarBounds.weighted_sum_range_bounds
    exact h_activation_bound
  }
  {
    intro outputIndex
    have h_weight_error := ScalarBounds.weighted_sum_range_bounds
      (fun d => original.weight outputIndex d - quantized.weight outputIndex d)
      originalInput
      bound.activationLower
      bound.activationUpper
      h_activation_bound
    have h_input_error := ScalarBounds.weighted_sum_range_bounds
      (quantized.weight outputIndex)
      (originalInput - quantizedInput)
      bound.errorLower
      bound.errorUpper
      h_error_bound

    simp only [Linear.forward_difference]
    simp [add_sub_assoc]
    apply And.intro
    . exact add_le_add h_weight_error.left h_input_error.left
    . exact add_le_add h_weight_error.right h_input_error.right
  }

def propagateRelu
    {length : ℕ}
    (bound : ActivationBound length) : ActivationBound length :=
  {
    activationLower := fun d => max (bound.activationLower d) 0
    activationUpper := fun d => max (bound.activationUpper d) 0
    errorLower := fun d =>
      ScalarBounds.reluErrorLowerBound
        (bound.activationLower d)
        (bound.activationUpper d)
        (bound.errorLower d)
    errorUpper := fun d =>
      ScalarBounds.reluErrorUpperBound
        (bound.activationLower d)
        (bound.activationUpper d)
        (bound.errorUpper d)
  }

theorem propagate_relu_holds
    {length : ℕ}
    (bound : ActivationBound length)
    (original quantized : Vec length)
    (h_bound_holds : bound.Holds original quantized) :
    (propagateRelu bound).Holds (Vec.relu original) (Vec.relu quantized) := by

  dsimp only [ActivationBound.Holds, Vec.Bounded] at h_bound_holds
  rcases h_bound_holds with ⟨h_activation_bound, h_error_bound⟩
  dsimp only [ActivationBound.Holds, Vec.Bounded, propagateRelu, Vec.relu]

  apply And.intro
  {
    intro index
    apply And.intro
    . exact max_le_max (h_activation_bound index).left le_rfl
    . exact max_le_max (h_activation_bound index).right le_rfl
  }
  {
    intro index
    apply ScalarBounds.relu_error_range_bounds
    . exact (h_activation_bound index).left
    . exact (h_activation_bound index).right
    . exact (h_error_bound index).left
    . exact (h_error_bound index).right
  }

def propagation : BoundPropagation Unit ActivationBound where
  Holds := fun _ bound original quantized =>
    ActivationBound.Holds bound original quantized

  propagateLinear := propagateLinear

  propagate_linear_holds :=
    fun _ bound original quantized originalInput quantizedInput h_bound_holds =>
      propagate_linear_holds
        bound
        original
        quantized
        originalInput
        quantizedInput
        h_bound_holds

  propagateRelu := propagateRelu

  propagate_relu_holds := fun _ bound original quantized h_bound_holds =>
    propagate_relu_holds bound original quantized h_bound_holds

def convertDomain
    {length : ℕ}
    (domain : InputDomain length) : ActivationBound length :=
  {
    activationLower := domain.lower
    activationUpper := domain.upper
    errorLower := fun _ => 0
    errorUpper := fun _ => 0
  }

def bound
    {inputDim outputDim : ℕ}
    {arch : Architecture inputDim outputDim}
    (domain : InputDomain inputDim)
    (original quantized : Parameters arch) : ℚ :=
  let outputBound := propagation.propagateNetwork
    (convertDomain domain)
    original
    quantized
  (Finset.univ : Finset (Fin outputDim)).fold
    max
    0
    (max |outputBound.errorLower| |outputBound.errorUpper|)

theorem bound_holds
    {inputDim outputDim : ℕ}
    {arch : Architecture inputDim outputDim}
    (domain : InputDomain inputDim)
    (original quantized : Parameters arch)
    (input : Vec inputDim)
    (h_input_domain : domain.Contains input)
    (index : Fin outputDim) :
    |original.forward input index - quantized.forward input index| ≤
      bound domain original quantized := by

  have h_input_holds : (convertDomain domain).Holds input input := by
    dsimp only [ActivationBound.Holds, convertDomain]
    apply And.intro
    . exact h_input_domain
    . simp [Vec.Bounded]
  have h_output_holds := propagation.propagate_network_holds
    ()
    (convertDomain domain)
    original
    quantized
    input
    input
    h_input_holds

  rcases h_output_holds with ⟨_, h_error_bound⟩
  rcases h_error_bound index with ⟨h_error_lower, h_error_upper⟩
  apply le_trans (abs_le_max_abs_abs h_error_lower h_error_upper)

  dsimp only [bound]
  rw [Finset.le_fold_max]
  right
  use index
  apply And.intro
  . exact Finset.mem_univ index
  . exact le_rfl

end FormalQuantization.IntervalVerifier
