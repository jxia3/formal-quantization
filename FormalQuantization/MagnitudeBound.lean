module

public import FormalQuantization.Network
public import FormalQuantization.Properties

@[expose] public section

namespace FormalQuantization.MagnitudeBound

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
  let magnitude : Vec outputDim :=
    fun a =>
      (∑ b : Fin inputDim,
        |original.weight a b| * bound.magnitude b) +
      |original.bias a|
  let error : Vec outputDim :=
    fun a =>
      (∑ b : Fin inputDim,
        |original.weight a b - quantized.weight a b| * bound.magnitude b) +
      (∑ b : Fin inputDim,
        |quantized.weight a b| * bound.error b) +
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

  unfold ActivationBound.Holds at *
  intro outputIndex
  simp only [forall_and] at h_bound_holds
  rcases h_bound_holds with ⟨h_magnitude_bound, h_error_bound⟩
  dsimp only [propagateLinear]

  apply And.intro
  {
    have h_sum_bound :
        |∑ d : Fin inputDim,
          original.weight outputIndex d * originalInput d| ≤
        ∑ d : Fin inputDim,
          |original.weight outputIndex d| * bound.magnitude d := by
      apply Properties.magnitude_sum_bound
      intro inputIndex _
      exact h_magnitude_bound inputIndex

    simp [Linear.forward, Matrix.mulVec_apply_eq_sum]
    apply le_trans (abs_add_le _ _)
    exact add_le_add_left h_sum_bound |original.bias outputIndex|
  }
  {
    have h_weight_error :
        |∑ d : Fin inputDim,
          (original.weight outputIndex d - quantized.weight outputIndex d) *
          originalInput d| ≤
        ∑ d : Fin inputDim,
          |original.weight outputIndex d - quantized.weight outputIndex d| *
          bound.magnitude d := by
      apply Properties.magnitude_sum_bound
      intro inputIndex _
      exact h_magnitude_bound inputIndex

    have h_input_error :
        |∑ d : Fin inputDim,
          quantized.weight outputIndex d
          * (originalInput d - quantizedInput d)| ≤
        ∑ d : Fin inputDim,
          |quantized.weight outputIndex d| * bound.error d := by
      apply Properties.magnitude_sum_bound
      intro inputIndex _
      exact h_error_bound inputIndex

    rw [←Pi.sub_apply, Properties.linear_forward_diff]
    simp [Matrix.mulVec_apply_eq_sum]
    rw [add_sub_assoc]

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

  unfold ActivationBound.Holds at *
  intro index
  rcases h_bound_holds index with ⟨h_magnitude_bound, h_error_bound⟩
  clear h_bound_holds

  apply And.intro
  . exact le_trans
      (Properties.relu_abs_bound (original index))
      h_magnitude_bound
  . exact le_trans
      (Properties.relu_abs_diff_bound (original index) (quantized index))
      h_error_bound

def propagateNetwork
    {inputDim outputDim : ℕ}
    {arch : Architecture inputDim outputDim}
    (bound : ActivationBound inputDim)
    (original quantized : Parameters arch) : ActivationBound outputDim :=
  match original, quantized with
  | .empty, .empty => bound
  | .linear originalLayer originalRest,
    .linear quantizedLayer quantizedRest =>
      propagateNetwork
        (propagateLinear bound originalLayer quantizedLayer)
        originalRest
        quantizedRest
  | .relu originalRest, .relu quantizedRest =>
      propagateNetwork (propagateRelu bound) originalRest quantizedRest

theorem propagate_network_holds
    {inputDim outputDim : ℕ}
    {arch : Architecture inputDim outputDim}
    (bound : ActivationBound inputDim)
    (original quantized : Parameters arch)
    (originalInput quantizedInput : Vec inputDim)
    (h_bound_holds : bound.Holds originalInput quantizedInput) :
    (propagateNetwork bound original quantized).Holds
      (original.forward originalInput)
      (quantized.forward quantizedInput) := by
  match original, quantized with

  | .empty, .empty =>
      simp only [propagateNetwork, Parameters.forward]
      exact h_bound_holds

  | .linear originalLayer originalRest,
    .linear quantizedLayer quantizedRest =>
      have h_layer_holds := propagate_linear_holds
        bound
        originalLayer
        quantizedLayer
        originalInput
        quantizedInput
        h_bound_holds
      simp only [propagateNetwork, Parameters.forward]
      apply propagate_network_holds
      exact h_layer_holds

  | .relu originalRest, .relu quantizedRest =>
      have h_layer_holds := propagate_relu_holds
        bound
        originalInput
        quantizedInput
        h_bound_holds
      simp only [propagateNetwork, Parameters.forward]
      apply propagate_network_holds
      exact h_layer_holds

structure InputDomain (length : ℕ) where
  lower : Vec length
  upper : Vec length

def InputDomain.bound
    {length : ℕ}
    (domain : InputDomain length) : ActivationBound length :=
  {
    magnitude := fun d => max |domain.lower d| |domain.upper d|,
    error := fun _ => 0,
  }

def bound
    {inputDim outputDim : ℕ}
    {arch : Architecture inputDim outputDim}
    (domain : InputDomain inputDim)
    (original quantized : Parameters arch) : ℚ :=
  let outputBound := propagateNetwork domain.bound original quantized
  (Finset.univ : Finset (Fin outputDim)).fold max 0 outputBound.error

theorem bound_holds
    {inputDim outputDim : ℕ}
    {arch : Architecture inputDim outputDim}
    (domain : InputDomain inputDim)
    (original quantized : Parameters arch)
    (input : Vec inputDim)
    (h_input_domain : input ∈ Set.Icc domain.lower domain.upper)
    (index : Fin outputDim) :
    |original.forward input index - quantized.forward input index|
      ≤ bound domain original quantized := by

  have h_input_holds : domain.bound.Holds input input := by
    unfold ActivationBound.Holds
    intro d
    apply And.intro
    . exact abs_le_max_abs_abs
        ((Set.mem_Icc.mp h_input_domain).left d)
        ((Set.mem_Icc.mp h_input_domain).right d)
    . simp [InputDomain.bound]

  have h_output_holds := propagate_network_holds
    domain.bound
    original
    quantized
    input
    input
    h_input_holds

  apply le_trans (h_output_holds index).right
  unfold bound
  apply (Finset.le_fold_max _).mpr
  right
  use index
  apply And.intro
  . exact Finset.mem_univ index
  . exact le_refl _

end FormalQuantization.MagnitudeBound
