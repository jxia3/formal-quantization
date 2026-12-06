module

public import FormalQuantization.Framework.AffineExpression
public import FormalQuantization.Framework.Network
public import FormalQuantization.Framework.ScalarBounds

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

end FormalQuantization.AffineBounds
