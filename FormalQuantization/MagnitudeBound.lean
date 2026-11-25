import FormalQuantization.Network

namespace FormalQuantization.MagnitudeBound

structure ActivationBound (length : ℕ) where
  magnitude : Vec length
  error : Vec length

def ActivationBound.Holds
    {length : ℕ}
    (bound : ActivationBound length)
    (original quantized : Vec length) : Prop :=
  ∀ d : Fin length,
    0 ≤ bound.magnitude d ∧
    0 ≤ bound.error d ∧
    |original d| ≤ bound.magnitude d ∧
    |original d - quantized d| ≤ bound.error d

def propagateLinear
    {inputDim outputDim : ℕ}
    (bound : ActivationBound inputDim)
    (original quantized : Linear inputDim outputDim) :
    ActivationBound outputDim :=
  let magnitude : Vec outputDim :=
    fun a =>
      (∑ b : Fin inputDim,
        |original.weight a b| * bound.magnitude b) +
      |original.bias a|
  let error : Vec outputDim :=
    fun a =>
      (∑ b : Fin inputDim,
        |original.weight a b - quantized.weight a b| * bound.magnitude b) +
      (∑ b : Fin inputDim,
        |quantized.weight a b| * bound.error b) +
      |original.bias a - quantized.bias a|
  { magnitude, error }

def propagateRelu
    {length : ℕ}
    (bound : ActivationBound length) : ActivationBound length :=
  bound

end FormalQuantization.MagnitudeBound
