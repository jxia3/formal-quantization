module

public import FormalQuantization.Framework.Network
public import Mathlib.Algebra.Order.Group.MinMax
public import Mathlib.Algebra.Order.Ring.Abs
public import Mathlib.Algebra.Order.Ring.Rat
public import Mathlib.Data.Matrix.Mul

import Mathlib.Tactic.Linarith
import Mathlib.Tactic.SplitIfs

@[expose] public section

namespace FormalQuantization.ScalarBounds

theorem weighted_sum_magnitude_bound
    {type : Type*}
    (set : Finset type)
    (weights values magnitude : type → ℚ)
    (h_bound : ∀ i ∈ set, |values i| ≤ magnitude i) :
    |∑ i ∈ set, weights i * values i| ≤
      ∑ i ∈ set, |weights i| * magnitude i := by
  calc
    _ ≤ ∑ i ∈ set, |weights i * values i| :=
      set.abs_sum_le_sum_abs (fun i => weights i * values i)
    _ = ∑ i ∈ set, |weights i| * |values i| := by
      simp only [abs_mul]
    _ ≤ ∑ i ∈ set, |weights i| * magnitude i := by
      apply Finset.sum_le_sum
      intro index h_set_index
      exact mul_le_mul_of_nonneg_left
        (h_bound index h_set_index)
        (abs_nonneg (weights index))

theorem weighted_scalar_range_bounds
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

def weightedSumLowerBound
    {length : ℕ}
    (weights lower upper : Vec length) : ℚ :=
  ∑ d : Fin length, min (weights d * lower d) (weights d * upper d)

def weightedSumUpperBound
    {length : ℕ}
    (weights lower upper : Vec length) : ℚ :=
  ∑ d : Fin length, max (weights d * lower d) (weights d * upper d)

theorem weighted_sum_range_bounds
    {length : ℕ}
    (weights values lower upper : Vec length)
    (h_bound : values.Bounded lower upper) :
    weightedSumLowerBound weights lower upper ≤ dotProduct weights values ∧
    dotProduct weights values ≤ weightedSumUpperBound weights lower upper := by
  dsimp only [weightedSumLowerBound, weightedSumUpperBound]
  apply And.intro
  {
    apply Finset.sum_le_sum
    intro d _
    exact (weighted_scalar_range_bounds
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
    exact (weighted_scalar_range_bounds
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
    |max first 0 - max second 0| ≤ |first - second| :=
  abs_max_sub_max_le_abs first second 0

theorem relu_difference_bounds (first second : ℚ) :
    min (first - second) 0 ≤ max first 0 - max second 0 ∧
    max first 0 - max second 0 ≤ max (first - second) 0 := by
  apply And.intro
  . simp only [min_def, max_def]
    split_ifs <;> linarith
  . simp only [max_def]
    split_ifs <;> linarith

def reluError (activation error : ℚ) : ℚ :=
  max activation 0 - max (activation - error) 0

def reluErrorLowerBound (activationLower activationUpper errorLower : ℚ) : ℚ :=
  if 0 ≤ errorLower then
    reluError activationLower errorLower
  else
    reluError activationUpper errorLower

def reluErrorUpperBound (activationLower activationUpper errorUpper : ℚ) : ℚ :=
  if 0 ≤ errorUpper then
    reluError activationUpper errorUpper
  else
    reluError activationLower errorUpper

theorem relu_error_range_bounds
    (original quantized : ℚ)
    (activationLower activationUpper errorLower errorUpper : ℚ)
    (h_activation_lower : activationLower ≤ original)
    (h_activation_upper : original ≤ activationUpper)
    (h_error_lower : errorLower ≤ original - quantized)
    (h_error_upper : original - quantized ≤ errorUpper) :
    reluErrorLowerBound activationLower activationUpper errorLower ≤
      max original 0 - max quantized 0 ∧
    max original 0 - max quantized 0 ≤
      reluErrorUpperBound activationLower activationUpper errorUpper := by
  apply And.intro
  . simp only [reluErrorLowerBound, reluError, max_def]
    split_ifs <;> linarith
  . simp only [reluErrorUpperBound, reluError, max_def]
    split_ifs <;> linarith

theorem relu_unstable_bound
    (value lower upper : ℚ)
    (h_unstable : lower < 0 ∧ 0 < upper)
    (h_lower_bound : lower ≤ value)
    (h_upper_bound : value ≤ upper) :
    max value 0 ≤ (upper / (upper - lower)) * (value - lower) := by
  rcases h_unstable with ⟨h_lower_negative, h_upper_positive⟩
  have h_denominator_positive : 0 < upper - lower := by linarith
  apply max_le
  . rw [div_mul_eq_mul_div, le_div_iff₀ h_denominator_positive]
    nlinarith
  . rw [div_mul_eq_mul_div, le_div_iff₀ h_denominator_positive]
    nlinarith

end FormalQuantization.ScalarBounds
