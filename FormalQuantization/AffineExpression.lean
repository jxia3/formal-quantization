module

public import Mathlib.Algebra.Group.TransferInstance
public import Mathlib.Algebra.Module.TransferInstance

public import FormalQuantization.Network

@[expose] public section

namespace FormalQuantization

structure AffineExpression (length : ℕ) where
  weights : Vec length
  bias : ℚ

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

end FormalQuantization
