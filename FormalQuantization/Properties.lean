module

public import Mathlib.Algebra.Order.Group.MinMax
public import Mathlib.Algebra.Order.Ring.Abs
public import Mathlib.Algebra.Order.Ring.Rat
public import Mathlib.Tactic.Abel

public import FormalQuantization.Network

@[expose] public section

namespace FormalQuantization.Properties

theorem magnitude_sum_bound
    {type : Type*}
    (set : Finset type)
    (weights values magnitude : type → ℚ)
    (h_magnitude_bound : ∀ i ∈ set, |values i| ≤ magnitude i) :
    |∑ i ∈ set, weights i * values i| ≤
      ∑ i ∈ set, |weights i| * magnitude i := by
  calc
    _ ≤ ∑ i ∈ set, |weights i * values i| := by
      exact set.abs_sum_le_sum_abs _
    _ = ∑ i ∈ set, |weights i| * |values i| := by
      simp only [abs_mul]
    _ ≤ ∑ i ∈ set, |weights i| * magnitude i := by
      apply Finset.sum_le_sum
      intro index h_set_index
      exact mul_le_mul_of_nonneg_left
        (h_magnitude_bound index h_set_index)
        (abs_nonneg (weights index))

theorem relu_abs_bound (value : ℚ) : |max value 0| ≤ |value| := by
  cases le_total value 0 with
  | inl h_negative => simp [h_negative]
  | inr h_positive => simp [h_positive]

theorem relu_abs_diff_bound (first second : ℚ) :
    |max first 0 - max second 0| ≤ |first - second| := by
  exact abs_max_sub_max_le_abs first second 0

theorem linear_forward_diff
    {inputDim outputDim : ℕ}
    (original quantized : Linear inputDim outputDim)
    (first second : Vec inputDim) :
    original.forward first - quantized.forward second =
      Matrix.mulVec (original.weight - quantized.weight) first +
      Matrix.mulVec quantized.weight (first - second) +
      original.bias - quantized.bias := by
  unfold Linear.forward
  rw [Matrix.sub_mulVec, Matrix.mulVec_sub]
  abel

end FormalQuantization.Properties
