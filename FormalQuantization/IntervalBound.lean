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

end FormalQuantization.IntervalBound
