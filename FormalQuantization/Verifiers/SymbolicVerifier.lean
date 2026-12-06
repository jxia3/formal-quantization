module

public import FormalQuantization.Framework.AffineBounds
public import FormalQuantization.Framework.AffineExpression
public import FormalQuantization.Framework.BoundPropagation
public import FormalQuantization.Framework.Network
public import Mathlib.Algebra.Order.Group.Abs
public import Mathlib.Data.Finset.Fold

import FormalQuantization.Framework.ScalarBounds

@[expose] public section

namespace FormalQuantization.SymbolicVerifier

structure ActivationBound (startDim length : ℕ) where
  activationLower : Fin length → AffineExpression startDim
  activationUpper : Fin length → AffineExpression startDim
  errorLower : Fin length → AffineExpression startDim
  errorUpper : Fin length → AffineExpression startDim

def ActivationBound.Holds
    {startDim length : ℕ}
    (bound : ActivationBound startDim length)
    (input : Vec startDim)
    (original quantized : Vec length) : Prop :=
  AffineBounds.VectorBounded
    original
    bound.activationLower
    bound.activationUpper
    input ∧
  AffineBounds.VectorBounded
    (original - quantized)
    bound.errorLower
    bound.errorUpper
    input

def propagateLinear
    {startDim inputDim outputDim : ℕ}
    (bound : ActivationBound startDim inputDim)
    (original quantized : Linear inputDim outputDim) :
    ActivationBound startDim outputDim := by
  sorry

theorem propagate_linear_holds
    {startDim inputDim outputDim : ℕ}
    (bound : ActivationBound startDim inputDim)
    (input : Vec startDim)
    (original quantized : Linear inputDim outputDim)
    (originalInput quantizedInput : Vec inputDim)
    (h_bound_holds : bound.Holds input originalInput quantizedInput) :
    (propagateLinear bound original quantized).Holds
      input
      (original.forward originalInput)
      (quantized.forward quantizedInput) := by
  sorry

def propagateRelu
    {startDim length : ℕ}
    (bound : ActivationBound startDim length)
    (domain : InputDomain startDim) :
    ActivationBound startDim length := by
  sorry

theorem propagate_relu_holds
    {startDim length : ℕ}
    (bound : ActivationBound startDim length)
    (domain : InputDomain startDim)
    (input : Vec startDim)
    (original quantized : Vec length)
    (h_input_domain : domain.Contains input)
    (h_bound_holds : bound.Holds input original quantized) :
    (propagateRelu bound domain).Holds
      input
      (Vec.relu original)
      (Vec.relu quantized) := by
  sorry

def propagation {startDim : ℕ} (domain : InputDomain startDim) :
    BoundPropagation
      { input : Vec startDim // domain.Contains input}
      (ActivationBound startDim) :=
  sorry

def startBound (startDim : ℕ) : ActivationBound startDim startDim :=
  {
    activationLower := AffineExpression.variable
    activationUpper := AffineExpression.variable
    errorLower := fun _ => AffineExpression.constant 0
    errorUpper := fun _ => AffineExpression.constant 0
  }

def bound
    {inputDim outputDim : ℕ}
    {arch : Architecture inputDim outputDim}
    (domain : InputDomain inputDim)
    (original quantized : Parameters arch) : ℚ :=
  sorry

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
  sorry

end FormalQuantization.SymbolicVerifier
