import FormalQuantization.Network
import FormalQuantization.Properties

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

theorem propagate_linear_holds
    {inputDim outputDim : ℕ}
    (bound : ActivationBound inputDim)
    (original quantized : Linear inputDim outputDim)
    (originalInput quantizedInput : Vec inputDim)
    (h_bound_holds : bound.Holds originalInput quantizedInput) :
    (propagateLinear bound original quantized).Holds
      (original.forward originalInput)
      (quantized.forward quantizedInput) := by
  sorry

def propagateRelu
    {length : ℕ}
    (bound : ActivationBound length) : ActivationBound length :=
  bound

theorem propagate_relu_holds
    {length : ℕ}
    (bound : ActivationBound length)
    (original quantized : Vec length)
    (h_bound_holds : bound.Holds original quantized) :
    (propagateRelu bound).Holds (Vec.relu original) (Vec.relu quantized) := by

  unfold ActivationBound.Holds at *
  intro d
  rcases h_bound_holds d with ⟨
    h_magnitude_domain,
    h_error_domain,
    h_magnitude_bound,
    h_error_bound
  ⟩
  clear h_bound_holds

  repeat' constructor
  . exact h_magnitude_domain
  . exact h_error_domain
  . exact le_trans (Properties.relu_abs_bound (original d)) h_magnitude_bound
  . exact le_trans
      (Properties.relu_abs_diff_bound (original d) (quantized d))
      h_error_bound

end FormalQuantization.MagnitudeBound
