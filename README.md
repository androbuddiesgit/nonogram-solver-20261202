![](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)
![](https://make.fun/badge/nonogram-solver-01-run-20261202/androbuddiesgit/nonogram-solver-20261202/rank.svg)
![](https://make.fun/badge/nonogram-solver-01-run-20261202/androbuddiesgit/nonogram-solver-20261202/reward.svg)
[](https://make.fun)

# Nonogram solver

A deterministic nonogram solver for make.fun `nonogram-solver-01-run-20261202`
($150, 50 paid places). Node 22 runs `node main.ts` at the repository root;
it answers all 10 instances in one run, well inside the 60-second wall.

## How it works

- **Exact line solving.** Each row/column is walked as a `(block, run-length)`
  state machine; a forward/backward dynamic program over those states finds
  every cell all valid placements agree on. Verified against brute force on
  5,000 random small lines (0 mismatches).
- **Propagation.** Solved cells are queued to their crossing lines until the
  grid reaches a fixed point. Propagation only re-solves lines that carry new
  information, so search nodes stay cheap.
- **Probing.** At shallow search depths, every line with few placements is
  tried placement-by-placement with propagation; placements that contradict
  are dead, and the cells the survivors agree on are forced.
- **Search.** When propagation stalls, the solver branches on the most
  constrained line (fewest placements) and recurses, placements in a fixed
  deterministic order.
- **Belief-propagation-guided search (the 60–70 tier).** Line solving alone
  forces ~0 of ~4,000 cells there and every line has >= 10^4 placements, so
  the v1 search never finishes those puzzles (verified: the old solver
  fails i007 even with 100M work units). Instead, loopy belief propagation
  (sum-product over the row/column factor graph, per-line forward-backward
  DP in probability domain) gives every cell a log-odds belief; the search
  branches on the strongest belief, likely value first, and refreshes the
  beliefs at shallow depths. No BP fix is ever committed — every decision is
  an ordinary trail decision the search can undo. Two variants run in
  sequence on a failure: A refreshes beliefs at shallow depths only, B also
  refreshes every 25 levels (rescues instances whose search descends ~1000
  levels on stale beliefs, but hurts others), budget split A 1.0M / B 1.5M
  work units per instance. Measured: the old solver needed >100M units and
  434 s for i007 without solving it; BP-guided search solves it in ~340k
  units / ~1.5 s.
- **Deterministic budget.** All limits are counted in work units (line solves,
  enumerated placements, search nodes, line-marginal DP calls) — the wall
  clock, environment and files outside `/input`, `/output`, `/bot`, `/tmp`
  are never read, so two runs write byte-identical output. If the budget
  runs out on a puzzle, the solver still emits a well-formed grid (the
  propagated partial grid) so the instance stays answered in format.

## Practice score

Practice set (kit): **1,000,000 / 1,000,000** — all 10 instances solved
(~7 s wall on this machine). Also verified 1,000,000 on four freshly drawn
sets from the kit's own generator (different seeds, same tiers), 40/40
instances solved, worst set ~14 s wall — so the score should hold on the
freshly drawn scored set too, with ample margin under the 60 s wall.

## Layout

- `main.ts` — the whole solver (single file, no dependencies)
- `.makefun/owner.json` — payout wallet
