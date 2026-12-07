module

public import Mathlib.Data.Matrix.Mul
public import Mathlib.Data.Rat.Init
public import Mathlib.LinearAlgebra.Matrix.Notation

import Mathlib.Tactic.Abel

@[expose] public section

namespace FormalQuantization

abbrev Vec (length : ℕ) := Fin length → ℚ

def Vec.Bounded
    {length : ℕ}
    (vector lower upper : Vec length) : Prop :=
  ∀ d : Fin length, lower d ≤ vector d ∧ vector d ≤ upper d

def Vec.relu {length : ℕ} (vector : Vec length) : Vec length :=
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

theorem Linear.forward_difference
    {inputDim outputDim : ℕ}
    (original quantized : Linear inputDim outputDim)
    (originalInput quantizedInput : Vec inputDim) :
    original.forward originalInput - quantized.forward quantizedInput =
      Matrix.mulVec (original.weight - quantized.weight) originalInput +
      Matrix.mulVec quantized.weight (originalInput - quantizedInput) +
      original.bias - quantized.bias := by
  dsimp only [Linear.forward]
  rw [Matrix.sub_mulVec, Matrix.mulVec_sub]
  abel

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

inductive Parameters :
    {inputDim outputDim : ℕ} →
    Architecture inputDim outputDim → Type where
  | empty {length : ℕ} : Parameters (Architecture.empty length)
  | linear
      {inputDim outputDim finalDim : ℕ}
      {restArch : Architecture outputDim finalDim}
      (layer : Linear inputDim outputDim)
      (restParams : Parameters restArch) :
    Parameters (Architecture.linear inputDim outputDim restArch)
  | relu
      {length finalDim : ℕ}
      {restArch : Architecture length finalDim}
      (restParams : Parameters restArch) :
    Parameters (Architecture.relu restArch)

def Parameters.forward
    {inputDim outputDim : ℕ}
    {arch : Architecture inputDim outputDim}
    (params : Parameters arch)
    (input : Vec inputDim) : Vec outputDim :=
  match params with
  | Parameters.empty => input
  | Parameters.linear layer restParams =>
      restParams.forward (layer.forward input)
  | Parameters.relu restParams => restParams.forward (Vec.relu input)

structure InputDomain (length : ℕ) where
  lower : Vec length
  upper : Vec length

def InputDomain.Contains
    {length : ℕ}
    (domain : InputDomain length)
    (input : Vec length) : Prop :=
  input.Bounded domain.lower domain.upper

end FormalQuantization
