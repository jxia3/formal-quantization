module

public import FormalQuantization.Framework.BoundPropagation
public import FormalQuantization.Framework.Network
public import FormalQuantization.Framework.ScalarBounds

@[expose] public section

namespace FormalQuantization.MagnitudeVerifier

structure ActivationBound (length : ℕ) where
  magnitude : Vec length
  error : Vec length

def ActivationBound.Holds
    {length : ℕ}
    (bound : ActivationBound length)
    (original quantized : Vec length) : Prop :=
  ∀ d : Fin length,
    |original d| ≤ bound.magnitude d ∧
    |original d - quantized d| ≤ bound.error d

def propagateLinear
    {inputDim outputDim : ℕ}
    (bound : ActivationBound inputDim)
    (original quantized : Linear inputDim outputDim) :
    ActivationBound outputDim :=
  let magnitude : Vec outputDim := fun a =>
    (∑ b : Fin inputDim, |original.weight a b| * bound.magnitude b) +
    |original.bias a|
  let error : Vec outputDim := fun a =>
    (∑ b : Fin inputDim,
      |original.weight a b - quantized.weight a b| * bound.magnitude b) +
    (∑ b : Fin inputDim, |quantized.weight a b| * bound.error b) +
    |original.bias a - quantized.bias a|
  { magnitude, error }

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
  rcases h_bound_holds with ⟨h_magnitude_bound, h_error_bound⟩
  dsimp only [propagateLinear]

  apply And.intro
  {
    have h_activation_bound :
        |∑ d : Fin inputDim, original.weight outputIndex d * originalInput d| ≤
        ∑ d : Fin inputDim,
          |original.weight outputIndex d| * bound.magnitude d := by
      apply ScalarBounds.weighted_sum_magnitude_bound
      intro inputIndex _
      exact h_magnitude_bound inputIndex

    simp [Linear.forward, Matrix.mulVec_apply_eq_sum]
    apply le_trans (abs_add_le _ _)
    exact add_le_add_left h_activation_bound |original.bias outputIndex|
  }
  {
    have h_weight_error :
        |∑ d : Fin inputDim,
          (original.weight outputIndex d - quantized.weight outputIndex d) *
          originalInput d| ≤
        ∑ d : Fin inputDim,
          |original.weight outputIndex d - quantized.weight outputIndex d| *
          bound.magnitude d := by
      apply ScalarBounds.weighted_sum_magnitude_bound
      intro inputIndex _
      exact h_magnitude_bound inputIndex

    have h_input_error :
        |∑ d : Fin inputDim,
          quantized.weight outputIndex d *
          (originalInput d - quantizedInput d)| ≤
        ∑ d : Fin inputDim,
          |quantized.weight outputIndex d| * bound.error d := by
      apply ScalarBounds.weighted_sum_magnitude_bound
      intro inputIndex _
      exact h_error_bound inputIndex

    rw [←Pi.sub_apply, Linear.forward_difference]
    simp [Matrix.mulVec_apply_eq_sum, add_sub_assoc]
    apply le_trans (abs_add_le _ _)
    apply add_le_add_left
    apply le_trans (abs_add_le _ _)
    exact add_le_add h_weight_error h_input_error
  }

def propagateRelu
    {length : ℕ}
    (bound : ActivationBound length) : ActivationBound length :=
  bound

theorem propagate_relu_holds
    {length : ℕ}
    (bound : ActivationBound length)
    (original quantized : Vec length)
    (h_bound_holds : bound.Holds original quantized) :
    (propagateRelu bound).Holds (Vec.relu original) (Vec.relu quantized) := by

  dsimp only [ActivationBound.Holds] at *
  intro index
  rcases h_bound_holds index with ⟨h_magnitude_bound, h_error_bound⟩
  clear h_bound_holds

  apply And.intro
  . exact le_trans
      (ScalarBounds.relu_absolute_bound (original index))
      h_magnitude_bound
  . exact le_trans
      (ScalarBounds.relu_absolute_difference_bound
        (original index)
        (quantized index))
      h_error_bound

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
    magnitude := fun d => max |domain.lower d| |domain.upper d|
    error := fun _ => 0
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
  (Finset.univ : Finset (Fin outputDim)).fold max 0 outputBound.error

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
    apply And.intro
    . exact abs_le_max_abs_abs (h_input_domain d).left (h_input_domain d).right
    . simp [convert_domain]

  have h_output_holds := propagation.propagate_network_holds
    ()
    (convert_domain domain)
    original
    quantized
    input
    input
    h_input_holds

  apply le_trans (h_output_holds index).right
  dsimp only [bound]
  rw [Finset.le_fold_max]
  right
  use index
  apply And.intro
  . exact Finset.mem_univ index
  . exact le_refl _

end FormalQuantization.MagnitudeVerifier
