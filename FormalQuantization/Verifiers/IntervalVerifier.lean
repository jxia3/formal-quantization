module

public import FormalQuantization.Framework.BoundPropagation
public import FormalQuantization.Framework.Network
public import FormalQuantization.Framework.ScalarBounds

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
  ∀ d : Fin length,
    bound.activationLower d ≤ original d ∧
    original d ≤ bound.activationUpper d ∧
    bound.errorLower d ≤ original d - quantized d ∧
    original d - quantized d ≤ bound.errorUpper d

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

  dsimp only [ActivationBound.Holds] at *
  intro outputIndex
  simp only [forall_and] at h_bound_holds
  rcases h_bound_holds with ⟨
    h_activation_lower,
    h_activation_upper,
    h_error_lower,
    h_error_upper
  ⟩
  dsimp only [propagateLinear]

  have h_activation_bounds := ScalarBounds.weighted_sum_range_bounds
    (original.weight outputIndex)
    originalInput
    bound.activationLower
    bound.activationUpper
    (fun d => And.intro (h_activation_lower d) (h_activation_upper d))
  have h_weight_error := ScalarBounds.weighted_sum_range_bounds
    (fun d => original.weight outputIndex d - quantized.weight outputIndex d)
    originalInput
    bound.activationLower
    bound.activationUpper
    (fun d => And.intro (h_activation_lower d) (h_activation_upper d))
  have h_input_error := ScalarBounds.weighted_sum_range_bounds
    (quantized.weight outputIndex)
    (originalInput - quantizedInput)
    bound.errorLower
    bound.errorUpper
    (fun d => And.intro (h_error_lower d) (h_error_upper d))

  repeat' apply And.intro
  {
    simp [Linear.forward, Matrix.mulVec_apply_eq_sum]
    exact h_activation_bounds.left
  }
  {
    simp [Linear.forward, Matrix.mulVec_apply_eq_sum]
    exact h_activation_bounds.right
  }
  {
    rw [←Pi.sub_apply
      (original.forward originalInput)
      (quantized.forward quantizedInput)
      outputIndex]
    rw [Linear.forward_difference]
    simp [Matrix.mulVec_apply_eq_sum, add_sub_assoc]
    exact add_le_add h_weight_error.left h_input_error.left
  }
  {
    rw [←Pi.sub_apply
      (original.forward originalInput)
      (quantized.forward quantizedInput)
      outputIndex]
    rw [Linear.forward_difference]
    simp [Matrix.mulVec_apply_eq_sum, add_sub_assoc]
    exact add_le_add h_weight_error.right h_input_error.right
  }

def propagateRelu
    {length : ℕ}
    (bound : ActivationBound length) : ActivationBound length :=
  {
    activationLower := fun d => max (bound.activationLower d) 0
    activationUpper := fun d => max (bound.activationUpper d) 0
    errorLower := fun d => min (bound.errorLower d) 0
    errorUpper := fun d => max (bound.errorUpper d) 0
  }

theorem propagate_relu_holds
    {length : ℕ}
    (bound : ActivationBound length)
    (original quantized : Vec length)
    (h_bound_holds : bound.Holds original quantized) :
    (propagateRelu bound).Holds (Vec.relu original) (Vec.relu quantized) := by

  dsimp only [ActivationBound.Holds] at *
  intro d
  rcases h_bound_holds d with ⟨
    h_activation_lower,
    h_activation_upper,
    h_error_lower,
    h_error_upper
  ⟩
  dsimp only [propagateRelu]

  have h_difference_bounds := ScalarBounds.relu_difference_bounds
    (original d)
    (quantized d)

  repeat' apply And.intro
  . exact max_le_max h_activation_lower le_rfl
  · exact max_le_max h_activation_upper le_rfl
  · exact le_trans
      (min_le_min h_error_lower le_rfl)
      h_difference_bounds.left
  · exact le_trans
      h_difference_bounds.right
      (max_le_max h_error_upper le_rfl)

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

def convert_domain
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
    (convert_domain domain)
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
    |original.forward input index - quantized.forward input index|
      ≤ bound domain original quantized := by

  have h_input_holds : (convert_domain domain).Holds input input := by
    dsimp only [ActivationBound.Holds]
    intro d
    repeat' apply And.intro
    · exact (h_input_domain d).left
    · exact (h_input_domain d).right
    · simp [convert_domain]
    · simp [convert_domain]

  have h_output_holds := propagation.propagate_network_holds
    ()
    (convert_domain domain)
    original
    quantized
    input
    input
    h_input_holds

  rcases h_output_holds index with ⟨_, _, h_error_lower, h_error_upper⟩
  apply le_trans (abs_le_max_abs_abs h_error_lower h_error_upper)
  dsimp only [bound]
  rw [Finset.le_fold_max]
  right
  use index
  apply And.intro
  . exact Finset.mem_univ index
  . exact le_refl _

end FormalQuantization.IntervalVerifier
