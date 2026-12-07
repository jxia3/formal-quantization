module

public import FormalQuantization.Framework.AffineBounds
public import FormalQuantization.Framework.AffineExpression
public import FormalQuantization.Framework.BoundPropagation
public import FormalQuantization.Framework.Network
public import Mathlib.Algebra.Order.Group.Abs
public import Mathlib.Data.Finset.Fold

import FormalQuantization.Framework.ScalarBounds
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.SplitIfs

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

  dsimp only [ActivationBound.Holds] at h_bound_holds
  rcases h_bound_holds with ⟨h_activation_bound, h_error_bound⟩
  dsimp only [
    ActivationBound.Holds,
    AffineBounds.VectorBounded,
    Vec.Bounded,
    propagateLinear,
  ]

  apply And.intro
  {
    intro outputIndex
    simp [
      Linear.forward,
      AffineExpression.add_evaluation,
      AffineExpression.constant_evaluation,
    ]
    apply AffineBounds.weighted_sum_range_bounds
    exact h_activation_bound
  }
  {
    intro outputIndex
    have h_weight_error := AffineBounds.weighted_sum_range_bounds
      (fun d => original.weight outputIndex d - quantized.weight outputIndex d)
      originalInput
      bound.activationLower
      bound.activationUpper
      input
      h_activation_bound
    have h_input_error := AffineBounds.weighted_sum_range_bounds
      (quantized.weight outputIndex)
      (originalInput - quantizedInput)
      bound.errorLower
      bound.errorUpper
      input
      h_error_bound

    simp only [
      Linear.forward_difference,
      AffineExpression.add_evaluation,
      AffineExpression.constant_evaluation,
    ]
    simp [add_sub_assoc]
    apply And.intro
    . exact add_le_add h_weight_error.left h_input_error.left
    . exact add_le_add h_weight_error.right h_input_error.right
  }

abbrev reluJointlyActive
    {startDim length : ℕ}
    (bound : ActivationBound startDim length)
    (domain : InputDomain startDim)
    (index : Fin length) : Prop :=
  0 ≤ AffineBounds.domainLowerBound (bound.activationLower index) domain ∧
  0 ≤ AffineBounds.domainLowerBound
    (bound.activationLower index - bound.errorUpper index)
    domain

abbrev reluJointlyInactive
    {startDim length : ℕ}
    (bound : ActivationBound startDim length)
    (domain : InputDomain startDim)
    (index : Fin length) : Prop :=
  AffineBounds.domainUpperBound (bound.activationUpper index) domain ≤ 0 ∧
  AffineBounds.domainUpperBound
    (bound.activationUpper index - bound.errorLower index)
    domain ≤ 0

def reluErrorLowerBound
    {startDim length : ℕ}
    (bound : ActivationBound startDim length)
    (domain : InputDomain startDim)
    (index : Fin length) : AffineExpression startDim :=
  if reluJointlyActive bound domain index then
    bound.errorLower index
  else if reluJointlyInactive bound domain index then
    AffineExpression.constant 0
  else
    bound.errorLower index -
      AffineBounds.reluUpperBound (bound.errorLower index) domain

def reluErrorUpperBound
    {startDim length : ℕ}
    (bound : ActivationBound startDim length)
    (domain : InputDomain startDim)
    (index : Fin length) : AffineExpression startDim :=
  if reluJointlyActive bound domain index then
    bound.errorUpper index
  else if reluJointlyInactive bound domain index then
    AffineExpression.constant 0
  else
    AffineBounds.reluUpperBound (bound.errorUpper index) domain

def propagateRelu
    {startDim length : ℕ}
    (bound : ActivationBound startDim length)
    (domain : InputDomain startDim) : ActivationBound startDim length :=
  {
    activationLower := fun d =>
      AffineBounds.reluLowerBound (bound.activationLower d) domain
    activationUpper := fun d =>
      AffineBounds.reluUpperBound (bound.activationUpper d) domain
    errorLower := reluErrorLowerBound bound domain
    errorUpper := reluErrorUpperBound bound domain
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

  have h_relu_bounds (expression : AffineExpression startDim) :=
    let h_domain_bounds := AffineBounds.domain_range_bounds
      expression
      domain
      input
      h_input_domain
    AffineBounds.relu_range_bounds
      expression
      (AffineBounds.domainLowerBound expression domain)
      (AffineBounds.domainUpperBound expression domain)
      input
      h_domain_bounds.left
      h_domain_bounds.right

  dsimp only [ActivationBound.Holds] at h_bound_holds
  rcases h_bound_holds with ⟨h_activation_bound, h_error_bound⟩
  dsimp only [
    ActivationBound.Holds,
    AffineBounds.VectorBounded,
    Vec.Bounded,
    propagateRelu,
    Vec.relu,
  ]

  apply And.intro
  {
    intro d
    have h_lower_bound := (h_relu_bounds (bound.activationLower d)).left
    have h_upper_bound := (h_relu_bounds (bound.activationUpper d)).right
    apply And.intro
    . exact le_trans
        h_lower_bound
        (max_le_max (h_activation_bound d).left le_rfl)
    . exact le_trans
        (max_le_max (h_activation_bound d).right le_rfl)
        h_upper_bound
  }
  {
    intro d
    have h_difference_bounds := ScalarBounds.relu_difference_bounds
      (original d)
      (quantized d)
    have h_lower_bound := (h_relu_bounds (bound.errorLower d)).right
    have h_upper_bound := (h_relu_bounds (bound.errorUpper d)).right

    apply And.intro
    {
      calc
        _ ≤ min ((bound.errorLower d).evaluate input) 0 := by
          apply AffineBounds.relu_minimum_lower_bound
          exact h_lower_bound
        _ ≤ min (original d - quantized d) 0 :=
          min_le_min (h_error_bound d).left le_rfl
        _ ≤ _ := h_difference_bounds.left
    }
    {
      calc
        _ ≤ max (original d - quantized d) 0 :=
          h_difference_bounds.right
        _ ≤ max ((bound.errorUpper d).evaluate input) 0 :=
          max_le_max (h_error_bound d).right le_rfl
        _ ≤ _ := h_upper_bound
    }
  }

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
