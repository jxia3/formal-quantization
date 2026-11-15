import Mathlib.Data.Matrix.Mul
import Mathlib.Data.Rat.Init
import Mathlib.LinearAlgebra.Matrix.Notation

namespace FormalQuantization

abbrev Vec (length : ℕ) := Fin length → ℚ

def relu {length : ℕ} (vector : Vec length) : Vec length :=
  max vector 0

abbrev Mat (rows cols : ℕ) := Matrix (Fin rows) (Fin cols) ℚ

structure Linear (inputDim outputDim : ℕ) where
  weight : Mat outputDim inputDim
  bias : Vec outputDim

def Linear.forward
    {inputDim outputDim : ℕ}
    (linear : Linear inputDim outputDim)
    (input : Vec inputDim) : Vec outputDim :=
  (Matrix.mulVec linear.weight input) + linear.bias

inductive Architecture : ℕ → ℕ → Type where
  | empty (length : ℕ) : Architecture length length
  | linear
        (inputDim outputDim : ℕ)
        {finalDim : ℕ}
        (rest : Architecture outputDim finalDim) :
      Architecture inputDim finalDim
  | relu
        {length finalDim : ℕ}
        (rest : Architecture length finalDim) :
      Architecture length finalDim

end FormalQuantization
