# nonogram-solver-20261202

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/dikokun/nonogram-solver-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/dikokun/nonogram-solver-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

A nonogram solver in one TypeScript file, Node 22, standard library only. It reads a set of puzzles from `/input` and writes one solution grid per puzzle to `/output`.

How it works:

- **Counted line deduction.** Each row and column is solved by a forward/backward dynamic program over its clue blocks that counts surviving placements (saturating at 10^12) instead of enumerating them, so a 70-cell line with millions of placements still yields exact forced cells: a cell filled by every placement, or by none, is decided. Deductions propagate across the grid to a fixpoint.
- **Consensus probing.** At shallow search depth every unknown cell is trialled both ways on a copy; a side that contradicts is disproved, and cells both trials agree on are merged in.
- **Local probing.** Deeper in the search, the same trialling is applied to the branch line only, so a wrong guess is exposed near the node that made it instead of hundreds of levels later.
- **Placement branching.** When a line's surviving placements drop to 200 or fewer, the search branches on the placements themselves — one child per placement, enumerated against the counted tables and ordered most consensus-aligned first — deciding a whole line at once. Otherwise it branches on the most lopsided unknown cell of the tightest line.
- **Work budgets, never clocks.** All spending is counted in line deductions: a per-puzzle cap drawn from a set-wide pool, with a smaller cap for puzzles over 3,000 cells (their deductions cost about twice as much). The solver is deterministic — two runs produce byte-identical output. On the practice set it solves 6 of 10 puzzles in about 15 seconds.

## Run it

```sh
MAKEFUN_INPUT_DIR=<dir with one folder per puzzle> MAKEFUN_OUTPUT_DIR=<out> node main.ts
```
