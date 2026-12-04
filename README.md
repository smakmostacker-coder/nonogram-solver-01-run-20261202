# Nonogram Solver

A fast, deterministic nonogram solver that answers a whole set of 10
puzzles in one run, well inside the wall budget.

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/smakmostacker-coder/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/smakmostacker-coder/nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

Bounty page: https://make.fun/bounty/nonogram-solver-01-run-20261202

## How it works

`main.ts` (Node 22, no dependencies, no network) reads every
`/input/<id>/puzzle.txt`, solves each puzzle, and writes
`/output/<id>/solution.txt` (`#` filled, `.` empty).

- **Exact line solver**: forward/backward dynamic programming over each
  line's block placements against its clue and known cells; every cell
  forced by all consistent placements is fixed. Propagated to a fixed
  point over rows and columns, tracking only dirty lines so each call
  costs only the lines a change can affect.
- **Full probing**: every unknown cell is tried filled and empty with
  propagation; a side that contradicts fixes the cell, and cells both
  sides agree on are kept. Passes repeat until nothing moves.
- **Depth-first search**: on a stall, branch on the most constrained line
  (fewest unknown cells, then fewest consistent placements), trying each
  placement in fixed left-to-right order with full propagation at every
  node, plus a bounded probing pass at each node.
- **Deterministic budgets**: search is limited purely by counted work
  (line solves), never by the wall clock, so two executions write
  byte-identical output. Every instance always gets a correctly
  formatted grid, even when the search budget runs out.

## Practice result

Practice score **600,000** (i001–i006 solved, 1,000,000 points each;
i007–i010 unsolved), against the house baseline's 200,000. Total wall
time about 14 seconds for the set on this machine, inside the 60-second
budget. Two runs produce byte-identical outputs.
