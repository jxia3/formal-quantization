# Formal quantization

Neural networks are commonly quantized after training by rounding their weights to lower-precision numerical
formats, which reduces the amount of compute and memory needed for inference while retaining reasonable
accuracy. Typically, the accuracy and output error of a quantized neural network are empirically compared with
the original neural network on a test dataset. However, this process is heuristic and does not provide formal
guarantees. This project builds a Lean library that formally certifies output error bounds between original
and quantized neural networks. Specifically, given a neural network architecture, original and quantized
parameters approximated as rational matrices, and an input region, the library calculates a rational error
bound and certifies that the maximum absolute difference in each output coordinate falls within the bound. An
empirical study validates that the bounds are non-trivial and compares them with measured accuracy and error.

## Project setup

1. Install the standard Lean toolchain.
2. Create a Python virtual environment with `python -m venv venv`.
3. Activate the virtual environment.
4. Install Python dependencies with `pip install -r requirements.txt`.

# Lean verification

The project implements three separate verifiers for quantization error bounds: activation magnitude,
activation interval, and symbolic bound. Each algorithm initializes a bound state at the input layer of an
architecture and calculates how each subsequent layer changes the bounds, deriving a final state at the output
layer. To abstract common logic, the project implements a bound propagation framework and a series of
numerical theorems used by all the verifiers. The final bound function and theorem shape is:

```lean
def bound
    {inputDim outputDim : ℕ}
    {arch : Architecture inputDim outputDim}
    (domain : InputDomain inputDim)
    (original quantized : Parameters arch) : ℚ

theorem bound_holds
    {inputDim outputDim : ℕ}
    {arch : Architecture inputDim outputDim}
    (domain : InputDomain inputDim)
    (original quantized : Parameters arch)
    (input : Vec inputDim)
    (h_input_domain : domain.Contains input)
    (index : Fin outputDim) :
    |original.forward input index - quantized.forward input index| ≤
      bound domain original quantized
```

This certifies that the maximum difference in any output coordinate between the original and quantized neural
networks is at most a rational upper bound. The project represents weights and activations using rationals,
which approximate floating point numbers, for simplicity. A key condition is that the proof is valid over a
particular input domain, which is reasonable for neural networks because input features are typically
normalized to be within well-defined ranges.

## Neural network definition

Neural network architectures and parameters are represented using separate inductive types with parameters
structured around an architecture. This allows instantiating an architecture with different parameters and
enforcing using dependent types that layer input and output shapes match. Architectures are represented using
a linked list of layers:

```lean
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
```

Each layer type has a separate constructor with the input and output dimensions of the layer. The empty
constructor is at the end of the list and represents a no-op layer. Then, the parameters inductive type simply
wraps the architecture type with concrete weights in each layer:

```lean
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
```

The parameter constructors invoke the corresponding architecture constructors to enforce that the layers are
well-formed and actually follow the architecture. For simplicity, the project only models linear neural
networks with ReLU activations, so only linear layers have weight and bias matrices. This design could be
easily extended to other layers by adding constructors to these inductive types. Once the parameters type is
defined, neural network evaluation is very easy to define:

```lean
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
```

Each layer implements a specific forward operation that is then passed as input to the rest of the network.

## Bound propagation framework

The implemented verification algorithms all carry a bound state through a neural network architecture to
derive a final bound. In particular, each layer is associated with a propagation function and theorem that
takes in a state and bound proposition and returns an updated version that holds for inputs processed by the
layer. This can be elegantly expressed in terms of a common framework that defines these components:

```lean
structure BoundPropagation (Context : Type) (State : ℕ → Type) where
```

The framework structure is parameterized by a context, which each verifier can define to contain the
information they need, and a state, which is a type parameterized by a vector dimension to represent different
layer sizes. Given a state, each verifier proves that a certain predicate holds:

```lean
Holds
  {length : ℕ}
  (context : Context)
  (state : State length)
  (original quantized : Vec length) : Prop
```

This predicate usually states something about the difference between original and quantized activations with
respect to the verification state. Next, the structure contains propagation functions that transform states
and theorems certifying that the functions maintain the predicate across layer transitions. For example, the
function and theorem shape for a linear layer is:

```lean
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
```

The function is straightforward, transforming a state based on the parameters in a layer. The theorem takes
many arguments, but its overall idea is simple: if the predicate holds for the current state and activations,
then after the propagation function and layer is applied, the predicate should still hold given the updated
state and activations. After instantiating the structure for each layer type, the framework provides a network
propagation function and theorem that composes them:

```lean
def BoundPropagation.propagateNetwork
    {Context : Type}
    {State : ℕ → Type}
    {inputDim outputDim : ℕ}
    {arch : Architecture inputDim outputDim}
    (propagation : BoundPropagation Context State)
    (state : State inputDim)
    (original quantized : Parameters arch) : State outputDim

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
      (quantized.forward quantizedInput)
```

With this framework, each verifier can reuse the composition logic and proofs to derive network bounds.

## Activation magnitude verifier

The first verifier bounds the absolute magnitude of activations and errors, using the definitions of how each
layer processes its input to compute updated bounds. The verifier state contains these bounds as vectors, and
a simple proposition expresses the bounds:

```lean
structure ActivationBound (length : ℕ) where
  magnitude : Vec length
  error : Vec length

def ActivationBound.Holds
    {length : ℕ}
    (bound : ActivationBound length)
    (original quantized : Vec length) : Prop :=
  ∀ d : Fin length,
    |original d| ≤ bound.magnitude d ∧
    |original d - quantized d| ≤ bound.error d
```

At the input layer, the magnitude is initialized with the magnitude of the input domain, and the error is
zero. The verifier tracks magnitudes along with errors because in linear layers, the error between the
original and quantized weights is scaled by the input activation magnitude. More formally, let $W$ and $b$ be
weights and biases, where $\hat{W}$ and $\hat{b}$ are quantized. Let $x$ be an input vector, and let $\hat{x}$
be a quantized approximation with errors carried over from previous layers. The difference between original
and quantized outputs is:

```math
\begin{aligned}
(Wx + b) - (\hat{W} \hat{x} + \hat{b}) &= (Wx + b) - (\hat{W} \hat{x} + \hat{b}) + \hat{W} x - \hat{W} x \\
  &= Wx - \hat{W} x + \hat{W} x - \hat{W} \hat{x} + b - \hat{b} \\
  &= (W - \hat{W}) x + \hat{W} (x - \hat{x}) + (b - \hat{b})
\end{aligned}
```

This key equation reveals the three sources of error propagation: error in the weights, error in the
activations, and error in the biases. The activation magnitude verifier uses this equation almost directly.
Let $M$ and $E$ be the magnitudes and errors before a linear layer, then the update equation is:

```math
\begin{gather}
  M' = |W| M + |b| \\
  E' = |W - \hat{W}| M + |\hat{W}| E + |b - \hat{b}|
\end{gather}
```

Because ReLU does not increase the magnitude of its input, the verifier simply carries over existing bounds
for ReLU layers. Then, routine algebraic arguments are used to prove that these linear and ReLU update rules
are correct. The final rational bound is the maximum absolute error in the final layer.

## Activation interval verifier

The second verifier is similar to the activation magnitude verifier except that signed intervals are tracked
instead of absolute magnitudes and errors. The verifier state contains these bounds as pairs of vectors, and
a simple proposition expresses the bounds:

```lean
structure ActivationBound (length : ℕ) where
  activationLower : Vec length
  activationUpper : Vec length
  errorLower : Vec length
  errorUpper : Vec length

def ActivationBound.Holds
    {length : ℕ}
    (bound : ActivationBound length)
    (original quantized : Vec length) : Prop :=
  original.Bounded bound.activationLower bound.activationUpper ∧
  (original - quantized).Bounded bound.errorLower bound.errorUpper
```

The activation bounds are directly initialized with the lower and upper bounds in the input domain, and the
error bounds are initialized at zero. In linear layers, the key update rule is preserved for both lower and
upper bounds, except that negative weights reverse an interval's endpoints. As an example, let $w$ and $x$ be
scalar activations and weights, and let $l$ and $u$ be scalar upper bounds, then:

```math
l \le x \le u \to \min(wl, wu) \le wx \le \max(wl, wu)
```

The minimum and maximum functions account for sign flips. The verifier uses this equation along with
appropriate accounting for biases to update magnitudes and errors. Propagating ReLU is straightforward and
more accurate than the magnitude verifier: ReLU can be directly applied to the activation endpoints, and the
error can be updated based on where the endpoints lie relative to the stable ReLU phases below or above zero.
Let $x$ and $\hat{x}$ be scalar original and quantized activations with $e = x - \hat{x}$ as the error, then:

```math
e' = \text{ReLU}(x) - \text{ReLU}(\hat{x}) = \text{ReLU}(x) - \text{ReLU}(x - e)
```

Intuitively, this update rule allows the error to decrease if the endpoints include the region where ReLU is
inactive, because in that region, all outputs are zero. Again, the verifier proves both linear and ReLU update
rules using routine algebra. Because intervals are more granular than absolute magnitudes, the bounds produced
by the activation interval verifier are more precise than those produced by the magnitude bound verifier.

## Symbolic bound verifier

The third verifier takes the idea of interval bounds and extends it to interval bounds that depend on the
original input to the neural network. Specifically, the bounds are represented as affine functions of the
input. This allows the verifier to track correlations between bounds at different vector indices when they
are combined or compared in deeper layers. The verifier uses an auxiliary affine expression type to define
the state and proposition:

```lean
structure ActivationBound (startDim length : ℕ) where
  activationLower : Fin length → AffineExpression startDim
  activationUpper : Fin length → AffineExpression startDim
  errorLower : Fin length → AffineExpression startDim
  errorUpper : Fin length → AffineExpression startDim

def ActivationBound.Holds
    {startDim length : ℕ}
    (bound : ActivationBound startDim length)
    (input : Vec startDim)
    (original quantized : Vec length) : Prop :=
  AffineBounds.VectorBounded
    original
    bound.activationLower
    bound.activationUpper
    input ∧
  AffineBounds.VectorBounded
    (original - quantized)
    bound.errorLower
    bound.errorUpper
    input
```

The activation bounds are initialized as identity functions for each index in the input vector, and the error
bounds are initialized at zero. For linear layers, the verifier uses the same update rule as the interval
verifier, taking into account sign flips for negative weights, except the lower and upper bounds are
constructed as weighted sums of all the input coefficients. Let $W$ and $b$ be weights and biases, and let
$L(x)$ and $U(x)$ be lower and upper bound vectors, then:

```math
\begin{aligned}
  L'_i(x) &= \sum_j \min\! \left( W_{ij} L_j(x), W_{ij} U_j(x) \right) + b_i \\
  U'_i(x) &= \sum_j \max\! \left( W_{ij} L_j(x), W_{ij} U_j(x) \right) + b_i
\end{aligned}
```

Error bounds are updated using the same formula applied to the activation and error terms in the previously
derived linear error equation. ReLU propagation is also similar to the interval verifier when the activation
is always negative, in which case the error is zero, or when the activation is always positive, in which case
the error bound stays the same. When it crosses zero, ReLU is nonlinear, and the verifier uses a linear
approximation to derive affine bounds. Specifically, ReLU can be bounded above using the line connecting its
values at the two endpoint, and from below by either zero or the original expression. Let $l$ and $u$ be
bounds where $l < 0 < u$, then:

```math
l \le x \le u \to \text{ReLU}(x) \le \frac{u}{u - l}(x - l)
```

These bounds remain affine when $x$ is an affine expression. Both the activation and error bounds follow from
appropriate variations of this expression. Slightly more complex algebra is needed to prove that the linear
and ReLU propagation rules are correct, but most of the proofs are tedious and uninteresting. Representing
bounds as affine expressions allows this verifier to achieve far better bounds than previous verifiers.

# Empirical study

# LLM Usage
