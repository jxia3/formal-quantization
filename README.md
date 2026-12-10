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

## Bound propagation framework

## Magnitude verifier

## Interval verifier

## Symbolic verifier

# Empirical study

# LLM Usage