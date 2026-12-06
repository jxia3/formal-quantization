module

public import FormalQuantization.Framework.Network

@[expose] public section

namespace FormalQuantization

structure BoundPropagation (Context : Type) (State : ℕ → Type) where
  Holds
    {length : ℕ}
    (context : Context)
    (state : State length)
    (original quantized : Vec length) : Prop

  propagateLinear
    {inputDim outputDim : ℕ}
    (state : State inputDim)
    (original quantized : Linear inputDim outputDim) : State outputDim

  propagate_linear_holds
    {inputDim outputDim : ℕ}
    (context : Context)
    (state : State inputDim)
    (original quantized : Linear inputDim outputDim)
    (originalInput quantizedInput : Vec inputDim)
    (h_state_holds : Holds context state originalInput quantizedInput) :
    Holds
      context
      (propagateLinear state original quantized)
      (original.forward originalInput)
      (quantized.forward quantizedInput)

  propagateRelu
    {length : ℕ}
    (state : State length) : State length

  propagate_relu_holds
    {length : ℕ}
    (context : Context)
    (state : State length)
    (original quantized : Vec length)
    (h_state_holds : Holds context state original quantized) :
    Holds context (propagateRelu state) (Vec.relu original) (Vec.relu quantized)

def BoundPropagation.propagateNetwork
    {Context : Type}
    {State : ℕ → Type}
    {inputDim outputDim : ℕ}
    {arch : Architecture inputDim outputDim}
    (propagation : BoundPropagation Context State)
    (state : State inputDim)
    (original quantized : Parameters arch) : State outputDim :=
  match original, quantized with
  | .empty, .empty => state
  | .linear originalLayer originalRest,
    .linear quantizedLayer quantizedRest =>
      propagation.propagateNetwork
        (propagation.propagateLinear state originalLayer quantizedLayer)
        originalRest
        quantizedRest
  | .relu originalRest, .relu quantizedRest =>
      propagation.propagateNetwork
        (propagation.propagateRelu state)
        originalRest
        quantizedRest

theorem BoundPropagation.propagate_network_holds
    {Context : Type}
    {State : ℕ → Type}
    {inputDim outputDim : ℕ}
    {arch : Architecture inputDim outputDim}
    (propagation : BoundPropagation Context State)
    (context : Context)
    (state : State inputDim)
    (original quantized : Parameters arch)
    (originalInput quantizedInput : Vec inputDim)
    (h_state_holds :
      propagation.Holds context state originalInput quantizedInput) :
    propagation.Holds
      context
      (propagation.propagateNetwork state original quantized)
      (original.forward originalInput)
      (quantized.forward quantizedInput) := by
  match original, quantized with

  | .empty, .empty =>
      simp only [propagateNetwork, Parameters.forward]
      exact h_state_holds

  | .linear originalLayer originalRest,
    .linear quantizedLayer quantizedRest =>
      have h_layer_holds := propagation.propagate_linear_holds
        context
        state
        originalLayer
        quantizedLayer
        originalInput
        quantizedInput
        h_state_holds
      simp only [propagateNetwork, Parameters.forward]
      apply propagation.propagate_network_holds
      exact h_layer_holds

  | .relu originalRest, .relu quantizedRest =>
      have h_layer_holds := propagation.propagate_relu_holds
        context
        state
        originalInput
        quantizedInput
        h_state_holds
      simp only [propagateNetwork, Parameters.forward]
      apply propagation.propagate_network_holds
      exact h_layer_holds

end FormalQuantization
