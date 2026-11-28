module

public import FormalQuantization.Network
public import FormalQuantization.Properties

@[expose] public section

namespace FormalQuantization.IntervalBound

structure ActivationBound (length : ℕ) where
  activationLower: Vec length
  activationUpper: Vec length
  errorLower: Vec length
  errorUpper: Vec length

def ActivationBound.Holds
    {length : ℕ}
    (bound : ActivationBound length)
    (original quantized : Vec length) : Prop :=
  ∀ d : Fin length,
    bound.activationLower d ≤ original d ∧
    original d ≤ bound.activationUpper d ∧
    bound.errorLower d ≤ original d - quantized d ∧
    original d - quantized d ≤ bound.errorUpper d

def propagateLinear
    {inputDim outputDim : ℕ}
    (bound : ActivationBound inputDim)
    (original quantized : Linear inputDim outputDim) :
    ActivationBound outputDim :=
  sorry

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
  sorry

theorem propagate_relu_holds
    {length : ℕ}
    (bound : ActivationBound length)
    (original quantized : Vec length)
    (h_bound_holds : bound.Holds original quantized) :
    (propagateRelu bound).Holds (Vec.relu original) (Vec.relu quantized) := by
  sorry

def propagateNetwork
    {inputDim outputDim : ℕ}
    {arch : Architecture inputDim outputDim}
    (bound : ActivationBound inputDim)
    (original quantized : Parameters arch) : ActivationBound outputDim :=
  match original, quantized with
  | .empty, .empty => bound
  | .linear originalLayer originalRest,
    .linear quantizedLayer quantizedRest =>
      propagateNetwork
        (propagateLinear bound originalLayer quantizedLayer)
        originalRest
        quantizedRest
  | .relu originalRest, .relu quantizedRest =>
      propagateNetwork (propagateRelu bound) originalRest quantizedRest

theorem propagate_network_holds
    {inputDim outputDim : ℕ}
    {arch : Architecture inputDim outputDim}
    (bound : ActivationBound inputDim)
    (original quantized : Parameters arch)
    (originalInput quantizedInput : Vec inputDim)
    (h_bound_holds : bound.Holds originalInput quantizedInput) :
    (propagateNetwork bound original quantized).Holds
      (original.forward originalInput)
      (quantized.forward quantizedInput) := by
  match original, quantized with

  | .empty, .empty =>
      simp only [propagateNetwork, Parameters.forward]
      exact h_bound_holds

  | .linear originalLayer originalRest,
    .linear quantizedLayer quantizedRest =>
      have h_layer_holds := propagate_linear_holds
        bound
        originalLayer
        quantizedLayer
        originalInput
        quantizedInput
        h_bound_holds
      simp only [propagateNetwork, Parameters.forward]
      apply propagate_network_holds
      exact h_layer_holds

  | .relu originalRest, .relu quantizedRest =>
      have h_layer_holds := propagate_relu_holds
        bound
        originalInput
        quantizedInput
        h_bound_holds
      simp only [propagateNetwork, Parameters.forward]
      apply propagate_network_holds
      exact h_layer_holds

end FormalQuantization.IntervalBound
