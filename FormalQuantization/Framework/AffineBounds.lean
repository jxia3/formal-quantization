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
    {originalDim length : ℕ}
    (vector : Vec length)
    (lower upper : Fin length → AffineExpression originalDim)
    (input : Vec originalDim) : Prop :=
  vector.Bounded
    (fun d => (lower d).evaluate input)
    (fun d => (upper d).evaluate input)

def weightedSumLowerBound
    {originalDim length : ℕ}
    (weights : Vec length)
    (lower upper : Fin length → AffineExpression originalDim) :
    AffineExpression originalDim := by
  sorry

def weightedSumUpperBound
    {originalDim length : ℕ}
    (weights : Vec length)
    (lower upper : Fin length → AffineExpression originalDim) :
    AffineExpression originalDim := by
  sorry

theorem weighted_sum_range_bounds
    {originalDim length : ℕ}
    (weights values : Vec length)
    (lower upper : Fin length → AffineExpression originalDim)
    (input : Vec originalDim)
    (h_bound : VectorBounded values lower upper input) :
    (weightedSumLowerBound weights lower upper).evaluate input ≤
      dotProduct weights values ∧
    dotProduct weights values ≤
      (weightedSumUpperBound weights lower upper).evaluate input := by
  sorry

end FormalQuantization.AffineBounds
