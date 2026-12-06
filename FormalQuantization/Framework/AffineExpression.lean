module

public import Mathlib.Algebra.Group.TransferInstance
public import Mathlib.Algebra.Module.LinearMap.Rat
public import Mathlib.Algebra.Module.TransferInstance

public import FormalQuantization.Framework.Network
public import FormalQuantization.Framework.ScalarBounds

@[expose] public section

namespace FormalQuantization

structure AffineExpression (length : ℕ) where
  weights : Vec length
  bias : ℚ

def AffineExpression.toPair
    {length : ℕ} : AffineExpression length ≃ (Vec length × ℚ) where
  toFun expression := (expression.weights, expression.bias)
  invFun pair := {
    weights := pair.fst
    bias := pair.snd
  }
  left_inv := by intro _; rfl
  right_inv := by intro _; rfl

instance {length : ℕ} : AddCommGroup (AffineExpression length) :=
  AffineExpression.toPair.addCommGroup

instance {length : ℕ} : Module ℚ (AffineExpression length) :=
  AffineExpression.toPair.addEquiv.module ℚ

def AffineExpression.constant
    {length : ℕ}
    (value : ℚ) : AffineExpression length :=
  {
    weights := fun _ => 0
    bias := value
  }

def AffineExpression.variable
    {length : ℕ}
    (index : Fin length) : AffineExpression length :=
  {
    weights := fun d => if d = index then 1 else 0
    bias := 0
  }

def AffineExpression.evaluate
    {length : ℕ}
    (expression : AffineExpression length)
    (input : Vec length) : ℚ :=
  (∑ d : Fin length, expression.weights d * input d) + expression.bias

@[simp]
theorem AffineExpression.constant_evaluation
    {length : ℕ}
    (value : ℚ)
    (input : Vec length) :
    (AffineExpression.constant value).evaluate input = value := by
  simp [AffineExpression.evaluate, AffineExpression.constant]

@[simp]
theorem AffineExpression.variable_evaluation
    {length : ℕ}
    (index : Fin length)
    (input : Vec length) :
    (AffineExpression.variable index).evaluate input = input index := by
  simp [AffineExpression.evaluate, AffineExpression.variable]

theorem AffineExpression.add_evaluation
    {length : ℕ}
    (first second : AffineExpression length)
    (input : Vec length) :
    (first + second).evaluate input =
      first.evaluate input + second.evaluate input := by
  have h_weight_sum (d : Fin length) :
    (first + second).weights d = first.weights d + second.weights d := rfl
  have h_bias_sum : (first + second).bias = first.bias + second.bias := rfl
  simp only [
    AffineExpression.evaluate,
    h_weight_sum,
    h_bias_sum,
    add_mul,
    Finset.sum_add_distrib,
  ]
  ac_rfl

def AffineExpression.evaluateLinearMap
    {length : ℕ}
    (input : Vec length) :
    AffineExpression length →ₗ[ℚ] ℚ :=
  (AddMonoidHom.mk'
    (fun expression => expression.evaluate input)
    (fun first second => AffineExpression.add_evaluation first second input)
  ).toRatLinearMap

theorem AffineExpression.linear_map_evaluation
    {length : ℕ}
    (input : Vec length)
    (expression : AffineExpression length) :
    AffineExpression.evaluateLinearMap input expression =
      expression.evaluate input := rfl

def AffineExpression.lowerBound
    {length : ℕ}
    (expression : AffineExpression length)
    (domain : InputDomain length) : ℚ :=
  ScalarBounds.weightedLowerBound expression.weights domain.lower domain.upper +
  expression.bias

def AffineExpression.upperBound
    {length : ℕ}
    (expression : AffineExpression length)
    (domain : InputDomain length) : ℚ :=
  ScalarBounds.weightedUpperBound expression.weights domain.lower domain.upper +
  expression.bias

theorem AffineExpression.range_bounds
    {length : ℕ}
    (expression : AffineExpression length)
    (domain : InputDomain length)
    (input : Vec length)
    (h_input_domain : domain.Contains input) :
    expression.lowerBound domain ≤ expression.evaluate input ∧
    expression.evaluate input ≤ expression.upperBound domain := by
  have h_sum_bounds := ScalarBounds.sum_range_bounds
    expression.weights
    input
    domain.lower
    domain.upper
    h_input_domain
  apply And.intro
  . dsimp only [AffineExpression.lowerBound, AffineExpression.evaluate]
    exact add_le_add_left h_sum_bounds.left expression.bias
  . dsimp only [AffineExpression.upperBound, AffineExpression.evaluate]
    exact add_le_add_left h_sum_bounds.right expression.bias

end FormalQuantization
