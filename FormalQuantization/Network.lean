import Mathlib.Data.Matrix.Mul
import Mathlib.Data.Rat.Init
import Mathlib.LinearAlgebra.Matrix.Notation

namespace FormalQuantization

abbrev Vec (length : ℕ) := Fin length → ℚ

abbrev Mat (rows cols : ℕ) := Matrix (Fin rows) (Fin cols) ℚ

structure Linear (inputDim outputDim : ℕ) where
  weight : Mat outputDim inputDim
  bias : Vec outputDim

def Linear.forward {inputDim outputDim : ℕ}
    (linear : Linear inputDim outputDim)
    (input : Vec inputDim) : Vec outputDim :=
  (Matrix.mulVec linear.weight input) + linear.bias

def relu {length : ℕ} (vector : Vec length) : Vec length :=
  max vector 0

end FormalQuantization
