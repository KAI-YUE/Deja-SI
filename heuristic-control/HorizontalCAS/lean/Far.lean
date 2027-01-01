import Proof

open Advice Real
noncomputable section

/-- Turns of 1.5 and 3 degrees in a second; 500 ft to keep. -/
def flight : Rules ℝ where
  c1 := cos (π / 120)
  s1 := sin (π / 120)
  c2 := cos (π / 60)
  s2 := sin (π / 60)
  keep := 500

theorem turned_norm (a : Advice) (x y : ℝ) :
    (turned flight a x y).1 ^ 2 + (turned flight a x y).2 ^ 2 = x ^ 2 + y ^ 2 := by
  have h1 := sin_sq_add_cos_sq (π / 120)
  have h2 := sin_sq_add_cos_sq (π / 60)
  cases a <;> simp only [turned, flight]
  · linear_combination (x ^ 2 + y ^ 2) * h1
  · linear_combination (x ^ 2 + y ^ 2) * h1
  · linear_combination (x ^ 2 + y ^ 2) * h2
  · linear_combination (x ^ 2 + y ^ 2) * h2

/-- The heading after `k` more seconds of advice `a`. -/
def after (a : Advice) : ℕ → ℝ × ℝ → ℝ × ℝ
  | 0, h => h
  | k + 1, h => after a k (turned flight a h.1 h.2)

theorem after_norm (a : Advice) (k : ℕ) : ∀ h : ℝ × ℝ,
    (after a k h).1 ^ 2 + (after a k h).2 ^ 2 = h.1 ^ 2 + h.2 ^ 2 := by
  induction k with
  | zero => intro h; rfl
  | succ k ih => intro h; rw [after, ih, turned_norm]

theorem dot_le {a b c d : ℝ} (h1 : a ^ 2 + b ^ 2 = 200 ^ 2) (h2 : c ^ 2 + d ^ 2 = 200 ^ 2) :
    |a * c + b * d| ≤ 200 ^ 2 := by
  rw [abs_le]
  constructor <;> nlinarith [sq_nonneg (a - c), sq_nonneg (b - d), sq_nonneg (a + c), sq_nonneg (b + d)]

/-- Far along some heading means far. -/
theorem far_of_dot {x y a b : ℝ} (h : a ^ 2 + b ^ 2 = 200 ^ 2) (hd : 500 * 200 < -(x * a + y * b)) :
    500 ^ 2 < x ^ 2 + y ^ 2 := by
  have h1 : (x * a + y * b) ^ 2 ≤ (x ^ 2 + y ^ 2) * 200 ^ 2 := by
    rw [← h]; nlinarith [sq_nonneg (x * b - y * a)]
  nlinarith

/-- Flying away at equal speed is safe for ever. -/
theorem away {x y a b c d : ℝ} (h : a ^ 2 + b ^ 2 = 200 ^ 2) (hw : c ^ 2 + d ^ 2 = 200 ^ 2)
    (hd : 500 * 200 < -(x * a + y * b)) (t : ℝ) (ht : 0 ≤ t) :
    500 ^ 2 < (x + t * (c - a)) ^ 2 + (y + t * (d - b)) ^ 2 := by
  by_cases hc : x * a + y * b ≤ x * c + y * d
  · have := far_of_dot h hd
    nlinarith [mul_nonneg ht (sub_nonneg.2 hc), sq_nonneg (t * (c - a)), sq_nonneg (t * (d - b))]
  · push Not at hc
    have e : (x + t * (c - a)) * (a + c) + (y + t * (d - b)) * (b + d)
        = x * (a + c) + y * (b + d) := by linear_combination t * hw - t * h
    have h2 : 500 * 400 < -((x + t * (c - a)) * (a + c) + (y + t * (d - b)) * (b + d)) := by
      rw [e]; linarith
    have h3 := (abs_le.1 (dot_le h hw)).2
    set X := x + t * (c - a)
    set Y := y + t * (d - b)
    have h4 : (X * (a + c) + Y * (b + d)) ^ 2 ≤ (X ^ 2 + Y ^ 2) * ((a + c) ^ 2 + (b + d) ^ 2) := by
      nlinarith [sq_nonneg (X * (b + d) - Y * (a + c))]
    have h5 : (a + c) ^ 2 + (b + d) ^ 2 ≤ 400 ^ 2 := by nlinarith
    have h6 : (X ^ 2 + Y ^ 2) * ((a + c) ^ 2 + (b + d) ^ 2) ≤ (X ^ 2 + Y ^ 2) * 400 ^ 2 :=
      mul_le_mul_of_nonneg_left h5 (by positivity)
    nlinarith

theorem escapes_of_dot (a : Advice) (k : ℕ) : ∀ s : State ℝ,
    s.hx ^ 2 + s.hy ^ 2 = 200 ^ 2 → s.wx ^ 2 + s.wy ^ 2 = 200 ^ 2 →
    (500 + 400 * ((k : ℝ) + 1)) * 200 <
      -(s.x * (after a k (turned flight s.now s.hx s.hy)).1
        + s.y * (after a k (turned flight s.now s.hx s.hy)).2) →
    escapes flight a k s = true := by
  have one (s : State ℝ) (g : ℝ × ℝ) (k : ℕ) (hg : g.1 ^ 2 + g.2 ^ 2 = 200 ^ 2)
      (hh : s.hx ^ 2 + s.hy ^ 2 = 200 ^ 2) (hw : s.wx ^ 2 + s.wy ^ 2 = 200 ^ 2)
      (hd : (500 + 400 * ((k : ℝ) + 1)) * 200 < -(s.x * g.1 + s.y * g.2)) :
      s.secondOK flight = true ∧
        (500 + 400 * (k : ℝ)) * 200 <
          -((s.x + (s.wx - s.hx)) * g.1 + (s.y + (s.wy - s.hy)) * g.2) := by
    have a1 := abs_le.1 (dot_le hh hg)
    have a2 := abs_le.1 (dot_le hw hg)
    have hk : (0 : ℝ) ≤ k := k.cast_nonneg
    refine ⟨(secondOK_iff _ _).2 fun _ t h0 h1 => far_of_dot hg ?_, by nlinarith⟩
    nlinarith [mul_nonneg h0 (by linarith : 0 ≤ 2 * 200 ^ 2 + ((s.hx * g.1 + s.hy * g.2) - (s.wx * g.1 + s.wy * g.2)))]
  induction k with
  | zero =>
    intro s hh hw hd
    have hg := (turned_norm s.now s.hx s.hy).trans hh
    have := one s (turned flight s.now s.hx s.hy) 0 hg hh hw (by simpa [after] using hd)
    simp only [escapes, Bool.and_eq_true]
    refine ⟨this.1, (straightOK_iff _ _ _ _ _ _).2 fun t ht => ?_⟩
    have t2 := this.2
    rw [Nat.cast_zero, mul_zero, add_zero] at t2
    exact away hg hw t2 t ((Nat.cast_nonneg _).trans ht)
  | succ k ih =>
    intro s hh hw hd
    have hg := (turned_norm s.now s.hx s.hy).trans hh
    have := one s (after a (k + 1) (turned flight s.now s.hx s.hy)) (k + 1)
      ((after_norm _ _ _).trans hg) hh hw hd
    rw [escapes, Bool.and_eq_true]
    refine ⟨this.1, ih _ hg hw ?_⟩
    have h2 := this.2
    push_cast at h2
    simpa [State.next, after] using h2

theorem polar (x y : ℝ) : ∃ p : ℝ, -π < p ∧ p ≤ π ∧
    x = √(x ^ 2 + y ^ 2) * cos p ∧ y = √(x ^ 2 + y ^ 2) * sin p := by
  have hn : ‖(⟨x, y⟩ : ℂ)‖ = √(x ^ 2 + y ^ 2) := by
    rw [Complex.norm_def, Complex.normSq_mk]; ring_nf
  refine ⟨Complex.arg ⟨x, y⟩, Complex.neg_pi_lt_arg _, Complex.arg_le_pi _, ?_, ?_⟩
  · rw [← hn, Complex.norm_mul_cos_arg]
  · rw [← hn, Complex.norm_mul_sin_arg]

theorem after_left (v : ℝ) (k : ℕ) : ∀ p : ℝ,
    after left k (v * cos p, v * sin p) = (v * cos (p + k * (π / 60)), v * sin (p + k * (π / 60))) := by
  induction k with
  | zero => intro p; simp [after]
  | succ k ih =>
    intro p
    have : turned flight left (v * cos p) (v * sin p)
        = (v * cos (p + π / 60), v * sin (p + π / 60)) := by
      simp only [turned, flight, cos_add, sin_add]; ext <;> ring
    rw [after, this, ih]
    push_cast; ring_nf

theorem after_right (v : ℝ) (k : ℕ) : ∀ p : ℝ,
    after right k (v * cos p, v * sin p) = (v * cos (p - k * (π / 60)), v * sin (p - k * (π / 60))) := by
  induction k with
  | zero => intro p; simp [after]
  | succ k ih =>
    intro p
    have : turned flight right (v * cos p) (v * sin p)
        = (v * cos (p - π / 60), v * sin (p - π / 60)) := by
      simp only [turned, flight, cos_sub, sin_sub]; ext <;> ring
    rw [after, this, ih]
    push_cast; ring_nf

/-- The nearest whole number of turns is at most half a turn off. -/
theorem nearest (d : ℝ) (h0 : 0 ≤ d) (h1 : d ≤ π) :
    ∃ k : ℕ, k < 61 ∧ 0.997 < cos (k * (π / 60) - d) := by
  have hp := pi_pos
  have hw : (0 : ℝ) < π / 60 := by positivity
  have hq : 0 ≤ d / (π / 60) + 1 / 2 := by positivity
  refine ⟨⌊d / (π / 60) + 1 / 2⌋₊, ?_, ?_⟩
  · rw [Nat.floor_lt hq]
    have : d / (π / 60) ≤ 60 := by rw [div_le_iff₀ hw]; linarith
    push_cast; linarith
  · have a1 := Nat.floor_le hq
    have a2 := Nat.lt_floor_add_one (d / (π / 60) + 1 / 2)
    set k : ℝ := (⌊d / (π / 60) + 1 / 2⌋₊ : ℝ)
    have e : d = d / (π / 60) * (π / 60) := by field_simp
    have b1 : k * (π / 60) - d ≤ π / 120 := by nlinarith
    have b2 : -(π / 120) ≤ k * (π / 60) - d := by nlinarith
    have := one_sub_sq_div_two_le_cos (x := k * (π / 60) - d)
    have h4 := pi_le_four
    nlinarith

/-- **Far enough.** At equal speed, 25,000 ft always leaves a way out. -/
theorem way_out (s : State ℝ) (hh : s.hx ^ 2 + s.hy ^ 2 = 200 ^ 2)
    (hw : s.wx ^ 2 + s.wy ^ 2 = 200 ^ 2) (hr : 25000 ^ 2 ≤ s.x ^ 2 + s.y ^ 2) :
    hasEscape flight s = true := by
  have hg := (turned_norm s.now s.hx s.hy).trans hh
  obtain ⟨p, -, -, p1, p2⟩ := polar (turned flight s.now s.hx s.hy).1 (turned flight s.now s.hx s.hy).2
  rw [hg, sqrt_sq (by norm_num)] at p1 p2
  obtain ⟨q, -, -, q1, q2⟩ := polar s.x s.y
  have hR : 25000 ≤ √(s.x ^ 2 + s.y ^ 2) := le_sqrt_of_sq_le hr
  set r := √(s.x ^ 2 + s.y ^ 2)
  obtain ⟨d, d1, d2, d3, d4⟩ := polar (cos (q + π - p)) (sin (q + π - p))
  rw [cos_sq_add_sin_sq, sqrt_one, one_mul] at d3 d4
  have hp : turned flight s.now s.hx s.hy = (200 * cos p, 200 * sin p) := Prod.ext p1 p2
  have fin (k : ℕ) (hk : k < 61) (c : ℝ) (hc : 0.997 < c) :
      (500 + 400 * ((k : ℝ) + 1)) * 200 < r * 200 * c := by
    have : (k : ℝ) ≤ 60 := by exact_mod_cast Nat.lt_succ_iff.1 hk
    nlinarith
  simp only [hasEscape, List.any_eq_true, List.mem_range, Bool.or_eq_true]
  have q3 : cos (q - p) = -cos d := by
    rw [← d3, show q + π - p = (q - p) + π by ring, cos_add_pi, neg_neg]
  have q4 : sin (q - p) = -sin d := by
    rw [← d4, show q + π - p = (q - p) + π by ring, sin_add_pi, neg_neg]
  rcases le_total 0 d with h | h
  · obtain ⟨k, hk, hc⟩ := nearest d h d2
    refine ⟨k, hk, Or.inl (escapes_of_dot _ _ s hh hw ?_)⟩
    rw [hp, after_left]
    have e : cos (k * (π / 60) - d) = -(cos q * cos (p + k * (π / 60)) + sin q * sin (p + k * (π / 60))) := by
      rw [← cos_sub, show q - (p + k * (π / 60)) = (q - p) - k * (π / 60) by ring, cos_sub (q - p), q3, q4, cos_sub]
      ring
    have := fin k hk _ hc
    rw [e] at this
    rw [q1, q2]
    linarith
  · obtain ⟨k, hk, hc⟩ := nearest (-d) (by linarith) (by linarith)
    refine ⟨k, hk, Or.inr (escapes_of_dot _ _ s hh hw ?_)⟩
    rw [hp, after_right]
    have e : cos (k * (π / 60) - -d) = -(cos q * cos (p - k * (π / 60)) + sin q * sin (p - k * (π / 60))) := by
      rw [← cos_sub, show q - (p - k * (π / 60)) = (q - p) + k * (π / 60) by ring, cos_add (q - p), q3, q4, sub_neg_eq_add, cos_add]
      ring
    have := fin k hk _ hc
    rw [e] at this
    rw [q1, q2]
    linarith

/-- **The two together.** Two aircraft at 200 ft/s, the other one flying straight, 25,000 ft apart at
the start in any direction: at the same height they never come within 500 ft, for any wishes. -/
theorem safe_from_afar (wish : ℕ → Advice) (s : State ℝ) (hh : s.hx ^ 2 + s.hy ^ 2 = 200 ^ 2)
    (hw : s.wx ^ 2 + s.wy ^ 2 = 200 ^ 2) (hr : 25000 ^ 2 ≤ s.x ^ 2 + s.y ^ 2)
    (n : ℕ) (h0 : (fly flight wish s n).tau = 0) (t : ℝ) (ht : 0 ≤ t) (ht1 : t ≤ 1) :
    500 ^ 2 < (fly flight wish s n).gap t :=
  never_close flight wish s (way_out s hh hw hr) n h0 t ht ht1

#print axioms safe_from_afar
