module

public import FormalQuantization.BoundPropagation
public import FormalQuantization.Network
public import FormalQuantization.Properties

@[expose] public section

namespace FormalQuantization.IntervalBound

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
  sorry

theorem propagate_linear_holds
    {inputDim outputDim : ℕ}
    (bound : ActivationBound inputDim)
    (original quantized : Linear inputDim outputDim)
    (originalInput quantizedInput : Vec inputDim)
    (h_bound_holds : bound.Holds originalInput quantizedInput) :
    (propagateLinear bound original quantized).Holds
      (original.forward originalInput)
      (quantized.forward quantizedInput) := by
  sorry

def propagateRelu
    {length : ℕ}
    (bound : ActivationBound length) : ActivationBound length :=
  sorry

theorem propagate_relu_holds
    {length : ℕ}
    (bound : ActivationBound length)
    (original quantized : Vec length)
    (h_bound_holds : bound.Holds original quantized) :
    (propagateRelu bound).Holds (Vec.relu original) (Vec.relu quantized) := by
  sorry

def propagation : BoundPropagation where
  State := ActivationBound
  Holds := ActivationBound.Holds
  propagateLinear := propagateLinear
  propagate_linear_holds := propagate_linear_holds
  propagateRelu := propagateRelu
  propagate_relu_holds := propagate_relu_holds

def convert_domain
    {length : ℕ}
    (domain : InputDomain length) : ActivationBound length :=
  {
    activationLower := domain.lower,
    activationUpper := domain.upper,
    errorLower := fun _ => 0,
    errorUpper := fun _ => 0,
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
    (h_input_domain : input ∈ Set.Icc domain.lower domain.upper)
    (index : Fin outputDim) :
    |original.forward input index - quantized.forward input index|
      ≤ bound domain original quantized := by

  have h_input_holds : (convert_domain domain).Holds input input := by
    unfold ActivationBound.Holds
    intro d
    repeat' apply And.intro
    · exact (Set.mem_Icc.mp h_input_domain).left d
    · exact (Set.mem_Icc.mp h_input_domain).right d
    · simp [convert_domain]
    · simp [convert_domain]

  have h_output_holds := propagation.propagate_network_holds
    (convert_domain domain)
    original
    quantized
    input
    input
    h_input_holds

  rcases h_output_holds index with ⟨_, _, h_error_lower, h_error_upper⟩
  apply le_trans (abs_le_max_abs_abs h_error_lower h_error_upper)
  unfold bound
  apply (Finset.le_fold_max _).mpr
  right
  use index
  apply And.intro
  . exact Finset.mem_univ index
  . exact le_refl _

end FormalQuantization.IntervalBound
