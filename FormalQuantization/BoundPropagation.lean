module

public import FormalQuantization.Network

@[expose] public section

namespace FormalQuantization

structure BoundPropagation where
  State (length : ℕ) : Type

  Holds
    {length : ℕ}
    (state : State length)
    (original quantized : Vec length) : Prop

  propagateLinear
    {inputDim outputDim : ℕ}
    (state : State inputDim)
    (original quantized : Linear inputDim outputDim) : State outputDim

  propagate_linear_holds
    {inputDim outputDim : ℕ}
    (state : State inputDim)
    (original quantized : Linear inputDim outputDim)
    (originalInput quantizedInput : Vec inputDim)
    (h_state_holds : Holds state originalInput quantizedInput) :
    Holds (propagateLinear state original quantized)
      (original.forward originalInput)
      (quantized.forward quantizedInput)

  propagateRelu
    {length : ℕ}
    (state : State length) : State length

  propagate_relu_holds
    {length : ℕ}
    (state : State length)
    (original quantized : Vec length)
    (h_state_holds : Holds state original quantized) :
    Holds (propagateRelu state) (Vec.relu original) (Vec.relu quantized)

end FormalQuantization

namespace FormalQuantization.BoundPropagation

end FormalQuantization.BoundPropagation
