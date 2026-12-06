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
    ActivationBound startDim outputDim :=

  let activationLower := fun d =>
    AffineBounds.weightedSumLowerBound
      (original.weight d)
      bound.activationLower
      bound.activationUpper +
    AffineExpression.constant (original.bias d)
  let activationUpper := fun d =>
    AffineBounds.weightedSumUpperBound
      (original.weight d)
      bound.activationLower
      bound.activationUpper +
    AffineExpression.constant (original.bias d)

  let errorLower := fun a =>
    AffineBounds.weightedSumLowerBound
      (fun b => original.weight a b - quantized.weight a b)
      bound.activationLower
      bound.activationUpper +
    AffineBounds.weightedSumLowerBound
      (quantized.weight a)
      bound.errorLower
      bound.errorUpper +
    AffineExpression.constant (original.bias a - quantized.bias a)
  let errorUpper := fun a =>
    AffineBounds.weightedSumUpperBound
      (fun b => original.weight a b - quantized.weight a b)
      bound.activationLower
      bound.activationUpper +
    AffineBounds.weightedSumUpperBound
      (quantized.weight a)
      bound.errorLower
      bound.errorUpper +
    AffineExpression.constant (original.bias a - quantized.bias a)

  { activationLower, activationUpper, errorLower, errorUpper }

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
    ActivationBound startDim length :=

  let lowerBound := fun (expression : AffineExpression startDim) =>
    AffineBounds.reluLowerBound
      expression
      (AffineBounds.domainLowerBound expression domain)
      (AffineBounds.domainUpperBound expression domain)
  let upperBound := fun (expression : AffineExpression startDim) =>
    AffineBounds.reluUpperBound
      expression
      (AffineBounds.domainLowerBound expression domain)
      (AffineBounds.domainUpperBound expression domain)

  {
    activationLower := fun d => lowerBound (bound.activationLower d)
    activationUpper := fun d => upperBound (bound.activationUpper d)
    errorLower := fun d => -(upperBound (-(bound.errorLower d)))
    errorUpper := fun d => upperBound (bound.errorUpper d)
  }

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
      (ActivationBound startDim) where

  Holds := fun input bound original quantized =>
    ActivationBound.Holds bound input original quantized

  propagateLinear := propagateLinear

  propagate_linear_holds := fun
      input
      bound
      original
      quantized
      originalInput
      quantizedInput
      h_bound_holds =>
    propagate_linear_holds
      bound
      input
      original
      quantized
      originalInput
      quantizedInput
      h_bound_holds

  propagateRelu := fun bound => propagateRelu bound domain

  propagate_relu_holds := fun input bound original quantized h_bound_holds =>
    propagate_relu_holds
      bound
      domain
      input
      original
      quantized
      input.property
      h_bound_holds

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

  let outputBound := (propagation domain).propagateNetwork
    (startBound inputDim)
    original
    quantized
  let errorLower := fun d =>
    AffineBounds.domainLowerBound (outputBound.errorLower d) domain
  let errorUpper := fun d =>
    AffineBounds.domainUpperBound (outputBound.errorUpper d) domain

  (Finset.univ : Finset (Fin outputDim)).fold
    max
    0
    (max |errorLower| |errorUpper|)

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

  have h_input_holds : (startBound inputDim).Holds input input input := by
    simp [
      ActivationBound.Holds,
      AffineBounds.VectorBounded,
      Vec.Bounded,
      startBound,
      AffineExpression.variable_evaluation,
      AffineExpression.constant_evaluation,
    ]

  let outputBound := (propagation domain).propagateNetwork
    (startBound inputDim)
    original
    quantized
  have h_output_holds :
      outputBound.Holds
        input
        (original.forward input)
        (quantized.forward input) :=
    (propagation domain).propagate_network_holds
      (Subtype.mk input h_input_domain)
      (startBound inputDim)
      original
      quantized
      input
      input
      h_input_holds

  have h_domain_lower := AffineBounds.domain_range_bounds
    (outputBound.errorLower index)
    domain
    input
    h_input_domain
  have h_domain_upper := AffineBounds.domain_range_bounds
    (outputBound.errorUpper index)
    domain
    input
    h_input_domain

  rcases h_output_holds with ⟨_, h_error_bound⟩
  rcases h_error_bound index with ⟨h_error_lower, h_error_upper⟩
  apply le_trans
    (abs_le_max_abs_abs
      (h_domain_lower.left.trans h_error_lower)
      (h_error_upper.trans h_domain_upper.right))

  dsimp only [bound]
  rw [Finset.le_fold_max]
  right
  use index
  apply And.intro
  . exact Finset.mem_univ index
  . exact le_rfl

end FormalQuantization.SymbolicVerifier
