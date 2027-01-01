import Guard
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds
import Mathlib.Analysis.SpecialFunctions.Complex.Arg
import Mathlib.Tactic

open Advice Real
noncomputable section

/-- Squared distance `t` seconds into the present second. -/
def State.gap (s : State ℝ) (t : ℝ) : ℝ :=
  (s.x + t * (s.wx - s.hx)) ^ 2 + (s.y + t * (s.wy - s.hy)) ^ 2

theorem apart_iff (D x y u v : ℝ) :
    apart D x y u v = true ↔ ∀ t : ℝ, 0 ≤ t → D ^ 2 < (x + t * u) ^ 2 + (y + t * v) ^ 2 := by
  unfold apart
  split_ifs with h1 <;> rw [decide_eq_true_iff]
  · constructor
    · intro h t ht
      nlinarith [mul_nonneg ht h1, sq_nonneg (t * u), sq_nonneg (t * v)]
    · intro h
      have := h 0 le_rfl
      nlinarith
  · push Not at h1
    have hs : 0 < u * u + v * v := by
      rcases (add_nonneg (mul_self_nonneg u) (mul_self_nonneg v)).lt_or_eq with h | h
      · exact h
      · have hu : u = 0 := by nlinarith [mul_self_nonneg u, mul_self_nonneg v]
        have hv : v = 0 := by nlinarith [mul_self_nonneg u, mul_self_nonneg v]
        subst hu hv; simp at h1
    have key (t : ℝ) : ((x + t * u) ^ 2 + (y + t * v) ^ 2) * (u * u + v * v)
        = (x * v - y * u) ^ 2 + (t * (u * u + v * v) + (x * u + y * v)) ^ 2 := by ring
    constructor
    · intro h t _
      refine lt_of_mul_lt_mul_right ?_ hs.le
      nlinarith [key t, sq_nonneg (t * (u * u + v * v) + (x * u + y * v))]
    · intro h
      have ht := h (-(x * u + y * v) / (u * u + v * v)) (div_nonneg (by linarith) hs.le)
      have hk := key (-(x * u + y * v) / (u * u + v * v))
      rw [div_mul_cancel₀ _ hs.ne'] at hk
      nlinarith [mul_lt_mul_of_pos_right ht hs]

theorem apartOne_iff (D x y u v : ℝ) :
    apartOne D x y u v = true ↔
      ∀ t : ℝ, 0 ≤ t → t ≤ 1 → D ^ 2 < (x + t * u) ^ 2 + (y + t * v) ^ 2 := by
  have hs0 : 0 ≤ u * u + v * v := add_nonneg (mul_self_nonneg u) (mul_self_nonneg v)
  unfold apartOne
  split_ifs with h1 h2 <;> rw [decide_eq_true_iff]
  · constructor
    · intro h t ht _
      nlinarith [mul_nonneg ht h1, sq_nonneg (t * u), sq_nonneg (t * v)]
    · intro h
      have := h 0 le_rfl zero_le_one
      nlinarith
  · constructor
    · intro h t _ ht
      nlinarith [mul_nonneg (sub_nonneg.2 ht) (sub_nonneg.2 h2),
        mul_nonneg (mul_nonneg (sub_nonneg.2 ht) (sub_nonneg.2 ht)) hs0]
    · intro h
      have := h 1 zero_le_one le_rfl
      nlinarith
  · push Not at h1 h2
    have hs : 0 < u * u + v * v := by linarith
    have key (t : ℝ) : ((x + t * u) ^ 2 + (y + t * v) ^ 2) * (u * u + v * v)
        = (x * v - y * u) ^ 2 + (t * (u * u + v * v) + (x * u + y * v)) ^ 2 := by ring
    constructor
    · intro h t _ _
      refine lt_of_mul_lt_mul_right ?_ hs.le
      nlinarith [key t, sq_nonneg (t * (u * u + v * v) + (x * u + y * v))]
    · intro h
      have ht := h (-(x * u + y * v) / (u * u + v * v)) (div_nonneg (by linarith) hs.le)
        ((div_le_one hs).2 h2.le)
      have hk := key (-(x * u + y * v) / (u * u + v * v))
      rw [div_mul_cancel₀ _ hs.ne'] at hk
      nlinarith [mul_lt_mul_of_pos_right ht hs]

theorem straightOK_iff (D u v : ℝ) (n : ℕ) : ∀ x y : ℝ,
    straightOK D u v n x y = true ↔
      ∀ t : ℝ, (n : ℝ) ≤ t → D ^ 2 < (x + t * u) ^ 2 + (y + t * v) ^ 2 := by
  induction n with
  | zero => intro x y; simpa [straightOK] using apart_iff D x y u v
  | succ n ih =>
    intro x y
    rw [straightOK, ih]
    constructor
    · intro h t ht
      have := h (t - 1) (by push_cast at ht; linarith)
      convert this using 2 <;> ring
    · intro h t ht
      have := h (t + 1) (by push_cast; linarith)
      convert this using 2 <;> ring

theorem secondOK_iff (R : Rules ℝ) (s : State ℝ) :
    s.secondOK R = true ↔ (s.tau = 0 → ∀ t : ℝ, 0 ≤ t → t ≤ 1 → R.keep ^ 2 < s.gap t) := by
  unfold State.secondOK State.gap
  by_cases h : s.tau = 0 <;> simp [h, apartOne_iff]

/-- A way out is still there one second later. -/
theorem escape_step (R : Rules ℝ) (s : State ℝ) (h : hasEscape R s = true) :
    ∃ a ∈ [level, left, right], hasEscape R (s.next R a) = true := by
  simp only [hasEscape, List.any_eq_true, List.mem_range, Bool.or_eq_true] at h ⊢
  obtain ⟨k, hk, h⟩ := h
  rcases k with _ | k
  · refine ⟨level, by simp, 0, by norm_num, Or.inl ?_⟩
    have h : (s.secondOK R && straightOK R.keep ((s.next R level).wx - (s.next R level).hx)
      ((s.next R level).wy - (s.next R level).hy) (s.next R level).tau (s.next R level).x
      (s.next R level).y) = true := by rcases h with h | h <;> simpa [escapes] using h
    rw [Bool.and_eq_true] at h
    have h := (straightOK_iff _ _ _ _ _ _).1 h.2
    set n := s.next R level with hn
    have hnow : n.now = level := rfl
    simp only [escapes, Bool.and_eq_true]
    refine ⟨(secondOK_iff R n).2 fun h0 t ht _ => h t (by simpa [h0] using ht), ?_⟩
    rw [straightOK_iff]
    intro t ht
    have := h (t + 1) (by
      simp only [State.next] at ht
      have : (n.tau : ℝ) ≤ ((n.tau - 1 : ℕ) : ℝ) + 1 := by exact_mod_cast (by omega : n.tau ≤ n.tau - 1 + 1)
      linarith)
    simp only [State.next, hnow, turned]
    convert this using 2 <;> ring
  · rcases h with h | h
    · rw [escapes, Bool.and_eq_true] at h
      exact ⟨left, by simp, k, by omega, Or.inl h.2⟩
    · rw [escapes, Bool.and_eq_true] at h
      exact ⟨right, by simp, k, by omega, Or.inr h.2⟩

theorem escape_now (R : Rules ℝ) (s : State ℝ) (h : hasEscape R s = true) :
    s.secondOK R = true := by
  simp only [hasEscape, List.any_eq_true, List.mem_range, Bool.or_eq_true] at h
  obtain ⟨k, _, h⟩ := h
  rcases k with _ | k <;> rcases h with h | h <;>
    · rw [escapes, Bool.and_eq_true] at h; exact h.1

theorem advise_keeps (R : Rules ℝ) (w : Advice) (s : State ℝ) (h : hasEscape R s = true) :
    hasEscape R (s.next R (advise R w s)) = true := by
  obtain ⟨a, ha, h⟩ := escape_step R s h
  unfold advise
  cases hf : [w, level, left, right].find? fun a => hasEscape R (s.next R a) with
  | some b => simpa using List.find?_some hf
  | none =>
    have := List.find?_eq_none.1 hf a (List.mem_cons_of_mem _ ha)
    exact absurd h this

/-- **Safety.** If there is a way out at the start, the two never come within `keep` of each other
at the same height, whatever advice is wished for, and however long they fly. -/
theorem never_close (R : Rules ℝ) (wish : ℕ → Advice) (s : State ℝ) (h : hasEscape R s = true)
    (n : ℕ) (h0 : (fly R wish s n).tau = 0) (t : ℝ) (ht : 0 ≤ t) (ht1 : t ≤ 1) :
    R.keep ^ 2 < (fly R wish s n).gap t := by
  have key : ∀ n, hasEscape R (fly R wish s n) = true := by
    intro n
    induction n with
    | zero => exact h
    | succ n ih => exact advise_keeps R _ _ ih
  exact (secondOK_iff R _).1 (escape_now R _ (key n)) h0 t ht ht1

#print axioms never_close
