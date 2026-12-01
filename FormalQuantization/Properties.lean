module

public import Mathlib.Algebra.Order.Group.MinMax
public import Mathlib.Algebra.Order.Ring.Abs
public import Mathlib.Algebra.Order.Ring.Rat
import Mathlib.Tactic.Abel
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.SplitIfs

public import FormalQuantization.Network

@[expose] public section

namespace FormalQuantization.Properties

theorem sum_magnitude_bound
    {type : Type*}
    (set : Finset type)
    (weights values magnitude : type → ℚ)
    (h_bound : ∀ i ∈ set, |values i| ≤ magnitude i) :
    |∑ i ∈ set, weights i * values i| ≤
      ∑ i ∈ set, |weights i| * magnitude i := by
  calc
    _ ≤ ∑ i ∈ set, |weights i * values i| := by
      exact set.abs_sum_le_sum_abs (fun i => weights i * values i)
    _ = ∑ i ∈ set, |weights i| * |values i| := by
      simp only [abs_mul]
    _ ≤ ∑ i ∈ set, |weights i| * magnitude i := by
      apply Finset.sum_le_sum
      intro index h_set_index
      exact mul_le_mul_of_nonneg_left
        (h_bound index h_set_index)
        (abs_nonneg (weights index))

theorem value_range_bounds
    (weight value lower upper : ℚ)
    (h_lower_bound : lower ≤ value)
    (h_upper_bound : value ≤ upper) :
    min (weight * lower) (weight * upper) ≤ weight * value ∧
    weight * value ≤ max (weight * lower) (weight * upper) := by
  cases le_total 0 weight with
  | inl h_positive =>
    apply And.intro
    . apply (min_le_left (weight * lower) (weight * upper)).trans
      exact mul_le_mul_of_nonneg_left h_lower_bound h_positive
    . apply (mul_le_mul_of_nonneg_left h_upper_bound h_positive).trans
      exact (le_max_right (weight * lower) (weight * upper))
  | inr h_negative =>
    apply And.intro
    . apply (min_le_right (weight * lower) (weight * upper)).trans
      exact (mul_le_mul_of_nonpos_left h_upper_bound h_negative)
    . apply (mul_le_mul_of_nonpos_left h_lower_bound h_negative).trans
      exact (le_max_left (weight * lower) (weight * upper))

def weightedLowerBound
    {length : ℕ}
    (weights lower upper : Vec length) : ℚ :=
  ∑ d : Fin length, min (weights d * lower d) (weights d * upper d)

def weightedUpperBound
    {length : ℕ}
    (weights lower upper : Vec length) : ℚ :=
  ∑ d : Fin length, max (weights d * lower d) (weights d * upper d)

theorem sum_range_bounds
    {length : ℕ}
    (weights values lower upper : Vec length)
    (h_bound : ∀ d, lower d ≤ values d ∧ values d ≤ upper d) :
    weightedLowerBound weights lower upper ≤
      (∑ d : Fin length, weights d * values d) ∧
    (∑ d : Fin length, weights d * values d) ≤
      weightedUpperBound weights lower upper := by
  dsimp only [weightedLowerBound, weightedUpperBound]
  apply And.intro
  {
    apply Finset.sum_le_sum
    intro d _
    exact (value_range_bounds
      (weights d)
      (values d)
      (lower d)
      (upper d)
      (h_bound d).left
      (h_bound d).right).left
  }
  {
    apply Finset.sum_le_sum
    intro d _
    exact (value_range_bounds
      (weights d)
      (values d)
      (lower d)
      (upper d)
      (h_bound d).left
      (h_bound d).right).right
  }

theorem relu_absolute_bound (value : ℚ) : |max value 0| ≤ |value| := by
  cases le_total value 0 with
  | inl h_negative => simp [h_negative]
  | inr h_positive => simp [h_positive]

theorem relu_absolute_difference_bound (first second : ℚ) :
    |max first 0 - max second 0| ≤ |first - second| := by
  exact abs_max_sub_max_le_abs first second 0

theorem relu_difference_bounds (first second : ℚ) :
    min (first - second) 0 ≤ max first 0 - max second 0 ∧
    max first 0 - max second 0 ≤ max (first - second) 0 := by
  apply And.intro
  . simp only [min_def, max_def]
    split_ifs <;> linarith
  . simp only [max_def]
    split_ifs <;> linarith

theorem linear_forward_difference
    {inputDim outputDim : ℕ}
    (original quantized : Linear inputDim outputDim)
    (first second : Vec inputDim) :
    original.forward first - quantized.forward second =
      Matrix.mulVec (original.weight - quantized.weight) first +
      Matrix.mulVec quantized.weight (first - second) +
      original.bias - quantized.bias := by
  dsimp only [Linear.forward]
  rw [Matrix.sub_mulVec, Matrix.mulVec_sub]
  abel

end FormalQuantization.Properties
