module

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
    weights := fun _ => 0,
    bias := value,
  }

def AffineExpression.variable
    {length : ℕ}
    (index : Fin length) : AffineExpression length :=
  {
    weights := fun d => if d = index then 1 else 0,
    bias := 0,
  }

end FormalQuantization
