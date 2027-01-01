/-!
The guard. It lets an advice through only if a way out is still left afterwards.
No imports: the same text runs on floating-point numbers and is proved for real numbers in `Proof.lean`.
-/

inductive Advice | level | weakLeft | weakRight | left | right
deriving DecidableEq, Repr, Inhabited

open Advice

/-- Cosine and sine of the weak and the strong turn in one second, and the distance to keep. -/
structure Rules (K : Type) where
  (c1 s1 c2 s2 keep : K)

/-- Where the other aircraft is, the two velocities, the advice being followed,
and the seconds until both are at the same height. -/
structure State (K : Type) where
  (x y hx hy wx wy : K)
  now : Advice
  tau : Nat

section
variable {K : Type} [Add K] [Sub K] [Mul K] [Neg K] [OfNat K 0] [LT K] [LE K]
  [DecidableRel (α := K) (· < ·)] [DecidableRel (α := K) (· ≤ ·)]

def turned (R : Rules K) (a : Advice) (x y : K) : K × K :=
  match a with
  | level => (x, y)
  | weakLeft => (R.c1 * x - R.s1 * y, R.s1 * x + R.c1 * y)
  | weakRight => (R.c1 * x + R.s1 * y, R.c1 * y - R.s1 * x)
  | left => (R.c2 * x - R.s2 * y, R.s2 * x + R.c2 * y)
  | right => (R.c2 * x + R.s2 * y, R.c2 * y - R.s2 * x)

/-- One second passes. The advice given now takes hold one second later. -/
def State.next (R : Rules K) (s : State K) (a : Advice) : State K :=
  let h := turned R s.now s.hx s.hy
  { x := s.x + (s.wx - s.hx), y := s.y + (s.wy - s.hy), hx := h.1, hy := h.2,
    wx := s.wx, wy := s.wy, now := a, tau := s.tau - 1 }

/-- More than `D` apart from now on, flying straight. -/
def apart (D x y u v : K) : Bool :=
  if 0 ≤ x * u + y * v then decide (D * D < x * x + y * y)
  else decide (D * D * (u * u + v * v) < (x * v - y * u) * (x * v - y * u))

/-- More than `D` apart during one second. -/
def apartOne (D x y u v : K) : Bool :=
  if 0 ≤ x * u + y * v then decide (D * D < x * x + y * y)
  else if u * u + v * v ≤ -(x * u + y * v) then
    decide (D * D < (x + u) * (x + u) + (y + v) * (y + v))
  else decide (D * D * (u * u + v * v) < (x * v - y * u) * (x * v - y * u))

def State.secondOK (R : Rules K) (s : State K) : Bool :=
  s.tau != 0 || apartOne R.keep s.x s.y (s.wx - s.hx) (s.wy - s.hy)

/-- Straight on for ever, counted from the moment of equal height. -/
def straightOK (D u v : K) : Nat → K → K → Bool
  | 0, x, y => apart D x y u v
  | n + 1, x, y => straightOK D u v n (x + u) (y + v)

/-- Advise `a` for `k` seconds, then straight on for ever. -/
def escapes (R : Rules K) (a : Advice) : Nat → State K → Bool
  | 0, s => s.secondOK R &&
      let n := s.next R level
      straightOK R.keep (n.wx - n.hx) (n.wy - n.hy) n.tau n.x n.y
  | k + 1, s => s.secondOK R && escapes R a k (s.next R a)

def hasEscape (R : Rules K) (s : State K) : Bool :=
  (List.range 61).any fun k => escapes R left k s || escapes R right k s

/-- Follow the wish if it leaves a way out. Otherwise take a way out. -/
def advise (R : Rules K) (wish : Advice) (s : State K) : Advice :=
  (([wish, level, left, right].find? fun a => hasEscape R (s.next R a))).getD wish

/-- `n` seconds of flight. The wishes may come from anything at all. -/
def fly (R : Rules K) (wish : Nat → Advice) (s : State K) : Nat → State K
  | 0 => s
  | n + 1 => let t := fly R wish s n; t.next R (advise R (wish n) t)
end
