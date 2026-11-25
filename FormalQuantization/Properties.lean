import Mathlib.Algebra.Order.Group.MinMax
import Mathlib.Algebra.Order.Ring.Rat

namespace FormalQuantization.Properties

theorem relu_abs_bound (value : ℚ) : |max value 0| ≤ |value| := by
  cases le_total value 0 with
  | inl h_negative => simp [h_negative]
  | inr h_positive => simp [h_positive]

theorem relu_abs_diff_bound (first second : ℚ) :
    |max first 0 - max second 0| ≤ |first - second| := by
  exact abs_max_sub_max_le_abs first second 0

end FormalQuantization.Properties
