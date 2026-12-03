# Nonogram Solver

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/kui123456789/makefun-nonogram-solver/rank.svg)](https://make.fun/leaderboard/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/kui123456789/makefun-nonogram-solver/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

A from-scratch nonogram (paint-by-numbers) solver for the make.fun
bounty `nonogram-solver-01-run-20261202`. One run answers all 10
instances of a set in well under the 60-second wall budget, and two runs
write byte-identical outputs.

## How it works

- **Exact line solving.** For every row and column, a forward/backward
  dynamic program over the clue's blocks considers every placement
  consistent with the known cells. A cell is forced only when it agrees
  in all consistent placements. Propagation runs to a fixed point.
  The line solver is verified against brute-force enumeration on
  thousands of random lines.
- **Exact backtracking (small puzzles).** Puzzles up to 1000 cells are
  solved by deterministic backtracking: branch on the line with the
  fewest consistent placements, try its placements best-first, ordered
  by agreement with the crossing lines' exact fill marginals.
- **CDCL SAT solver (larger puzzles).** A MiniSAT-style solver written
  from scratch: block-start encoding of each line's clue (each block
  starts exactly once, blocks in order, cells linked to covering
  blocks), binary clauses as implication lists, watched literals for
  long clauses, VSIDS branching, phase saving, 1-UIP clause learning
  with LBD, and Luby restarts. Decision phases are initialised from the
  exact row/column fill marginals. Search is bounded by a fixed,
  work-counted conflict budget (never the wall clock), so runs are
  deterministic.
- **Fallback.** A puzzle not solved inside its budget still gets a
  format-valid grid (line propagation applied, the rest empty), so the
  entry always passes the format gate.

## Practice-set results

| instance | size | result |
|----------|------|--------|
| i001–i004 | 22×17 – 30×24 | solved |
| i005 | 44×43 | solved |
| i006 | 49×40 | solved |
| i007–i010 | 60×67 – 65×69 | not solved within budget |

Practice score **600,000 / 1,000,000** (house baseline line-guess:
200,000), whole set in ~16 seconds on this machine.

## Run

```sh
node main.ts
```

Reads puzzles from `/input/<id>/puzzle.txt` (or
`$MAKEFUN_INPUT_DIR`) and writes `/output/<id>/solution.txt` (or
`$MAKEFUN_OUTPUT_DIR`). Node 22, standard library only, no network.
