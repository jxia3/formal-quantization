module

public import FormalQuantization.Framework.AffineExpression
public import FormalQuantization.Framework.Network
public import FormalQuantization.Framework.ScalarBounds
public import Mathlib.Data.Matrix.Mul

import Mathlib.Tactic.Linarith
import Mathlib.Tactic.SplitIfs

@[expose] public section

namespace FormalQuantization.AffineBounds

def domainLowerBound
    {length : ℕ}
    (expression : AffineExpression length)
    (domain : InputDomain length) : ℚ :=
  ScalarBounds.weightedSumLowerBound
    expression.weights
    domain.lower
    domain.upper +
  expression.bias

def domainUpperBound
    {length : ℕ}
    (expression : AffineExpression length)
    (domain : InputDomain length) : ℚ :=
  ScalarBounds.weightedSumUpperBound
    expression.weights
    domain.lower
    domain.upper +
  expression.bias

theorem domain_range_bounds
    {length : ℕ}
    (expression : AffineExpression length)
    (domain : InputDomain length)
    (input : Vec length)
    (h_input_domain : domain.Contains input) :
    domainLowerBound expression domain ≤ expression.evaluate input ∧
    expression.evaluate input ≤ domainUpperBound expression domain := by

  have h_sum_bounds := ScalarBounds.weighted_sum_range_bounds
    expression.weights
    input
    domain.lower
    domain.upper
    h_input_domain

  apply And.intro
  . dsimp only [domainLowerBound, AffineExpression.evaluate]
    exact add_le_add_left h_sum_bounds.left expression.bias
  . dsimp only [domainUpperBound, AffineExpression.evaluate]
    exact add_le_add_left h_sum_bounds.right expression.bias

def VectorBounded
    {startDim length : ℕ}
    (vector : Vec length)
    (lower upper : Fin length → AffineExpression startDim)
    (input : Vec startDim) : Prop :=
  vector.Bounded
    (fun d => (lower d).evaluate input)
    (fun d => (upper d).evaluate input)

def weightedSumLowerBound
    {startDim length : ℕ}
    (weights : Vec length)
    (lower upper : Fin length → AffineExpression startDim) :
    AffineExpression startDim :=
  ∑ d : Fin length, weights d • (if 0 ≤ weights d then lower d else upper d)

def weightedSumUpperBound
    {startDim length : ℕ}
    (weights : Vec length)
    (lower upper : Fin length → AffineExpression startDim) :
    AffineExpression startDim :=
  ∑ d : Fin length, weights d • (if 0 ≤ weights d then upper d else lower d)

theorem weighted_sum_range_bounds
    {startDim length : ℕ}
    (weights values : Vec length)
    (lower upper : Fin length → AffineExpression startDim)
    (input : Vec startDim)
    (h_bound : VectorBounded values lower upper input) :
    (weightedSumLowerBound weights lower upper).evaluate input ≤
      dotProduct weights values ∧
    dotProduct weights values ≤
      (weightedSumUpperBound weights lower upper).evaluate input := by

  dsimp only [weightedSumLowerBound, weightedSumUpperBound, dotProduct]
  simp only [
    ← AffineExpression.linear_map_evaluation input,
    map_sum,
    map_smul,
    smul_eq_mul,
  ]
  simp only [AffineExpression.linear_map_evaluation]

  apply And.intro
  {
    apply Finset.sum_le_sum
    intro d _
    split_ifs with h_weight_bound
    . exact mul_le_mul_of_nonneg_left (h_bound d).left h_weight_bound
    . exact mul_le_mul_of_nonpos_left
        (h_bound d).right
        (le_of_not_ge h_weight_bound)
  }
  {
    apply Finset.sum_le_sum
    intro d _
    split_ifs with h_weight_bound
    . exact mul_le_mul_of_nonneg_left (h_bound d).right h_weight_bound
    . exact mul_le_mul_of_nonpos_left
        (h_bound d).left
        (le_of_not_ge h_weight_bound)
  }

def reluLowerBound
    {length : ℕ}
    (expression : AffineExpression length)
    (lower upper : ℚ) : AffineExpression length :=
  if -lower ≤ upper then
    expression
  else
    AffineExpression.constant 0

def reluUpperBound
    {length : ℕ}
    (expression : AffineExpression length)
    (lower upper : ℚ) : AffineExpression length :=
  if upper ≤ 0 then
    AffineExpression.constant 0
  else if 0 ≤ lower then
    expression
  else
    (upper / (upper - lower)) • (expression - AffineExpression.constant lower)

theorem relu_range_bounds
    {length : ℕ}
    (expression : AffineExpression length)
    (lower upper : ℚ)
    (input : Vec length)
    (h_lower_bound : lower ≤ expression.evaluate input)
    (h_upper_bound : expression.evaluate input ≤ upper) :
    (reluLowerBound expression lower upper).evaluate input ≤
      max (expression.evaluate input) 0 ∧
    max (expression.evaluate input) 0 ≤
      (reluUpperBound expression lower upper).evaluate input := by
  apply And.intro
  {
    dsimp only [reluLowerBound]
    split_ifs
    . exact le_max_left (expression.evaluate input) 0
    . rw [AffineExpression.constant_evaluation]
      exact le_max_right (expression.evaluate input) 0
  }
  {
    dsimp only [reluUpperBound]
    split_ifs with h_negative h_positive
    . simp [
        h_upper_bound.trans h_negative,
        AffineExpression.constant_evaluation,
      ]
    . simp [h_positive.trans h_lower_bound]
    . simp only [
        ← AffineExpression.linear_map_evaluation input,
        map_smul,
        map_sub,
        smul_eq_mul,
      ]
      simp only [
        AffineExpression.linear_map_evaluation,
        AffineExpression.constant_evaluation,
      ]
      apply ScalarBounds.relu_unstable_bound
      . exact And.intro (lt_of_not_ge h_positive) (lt_of_not_ge h_negative)
      . exact h_lower_bound
      . exact h_upper_bound
  }

theorem relu_minimum_lower_bound
    {length : ℕ}
    (expression upper : AffineExpression length)
    (input : Vec length)
    (h_upper_bound : max (expression.evaluate input) 0 ≤ upper.evaluate input) :
    (expression - upper).evaluate input
      ≤ min (expression.evaluate input) 0 := by
  rw [
    ← AffineExpression.linear_map_evaluation input (expression - upper),
    map_sub,
  ]
  simp only [AffineExpression.linear_map_evaluation]
  rw [max_le_iff] at h_upper_bound
  rcases h_upper_bound with ⟨h_expression_bound, h_upper_positive⟩
  apply le_min <;> linarith

end FormalQuantization.AffineBounds
