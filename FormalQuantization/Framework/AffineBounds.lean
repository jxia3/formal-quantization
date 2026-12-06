module

public import FormalQuantization.Framework.AffineExpression
public import FormalQuantization.Framework.Network
public import FormalQuantization.Framework.ScalarBounds
public import Mathlib.Data.Matrix.Mul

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
    AffineExpression startDim := by
  sorry

def weightedSumUpperBound
    {startDim length : ℕ}
    (weights : Vec length)
    (lower upper : Fin length → AffineExpression startDim) :
    AffineExpression startDim := by
  sorry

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
  sorry

def reluLowerBound
    {length : ℕ}
    (expression : AffineExpression length)
    (lower upper : ℚ) : AffineExpression length := by
  sorry

def reluUpperBound
    {length : ℕ}
    (expression : AffineExpression length)
    (lower upper : ℚ) : AffineExpression length := by
  sorry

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
  sorry

end FormalQuantization.AffineBounds
