import Guard
open Advice
def rules : Rules Float := ⟨Float.cos (3.141592653589793/120), Float.sin (3.141592653589793/120), Float.cos (3.141592653589793/60), Float.sin (3.141592653589793/60), 500⟩
def kinds : Array Advice := #[level, weakLeft, weakRight, left, right]
/-- Reads `x y heading now tau wish` per line, whole numbers (heading in hundredths of a degree). -/
partial def loop (i o : IO.FS.Stream) : IO Unit := do
  let l ← i.getLine
  if l.isEmpty then return
  let v := (l.trimAscii.toString.splitOn " ").map fun w => w.toInt!
  match v with
  | [x, y, p, q, t, w] =>
    let a := Float.ofInt p * 3.141592653589793 / 18000
    let s : State Float := ⟨.ofInt x, .ofInt y, 200, 0, 200 * a.cos, 200 * a.sin, kinds[q.toNat]!, t.toNat⟩
    let g := advise rules kinds[w.toNat]! s
    o.putStrLn s!"{if hasEscape rules s then 1 else 0} {kinds.idxOf g}"
  | _ => throw (.userError "bad line")
  loop i o
def main : IO Unit := do loop (← IO.getStdin) (← IO.getStdout)
