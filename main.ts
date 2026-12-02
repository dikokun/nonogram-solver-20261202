// Nonogram solver: counted block-DP lines, consensus probing, search.
//
// Reads every puzzle under MAKEFUN_INPUT_DIR (default /input), one
// directory per instance holding puzzle.txt ("width height", then the
// row clues, then the column clues; a clue of 0 means an empty line),
// and writes solution.txt under MAKEFUN_OUTPUT_DIR (default /output):
// one line per row, '#' for a filled cell, '.' for an empty one.
//
// A line is deduced by a forward/backward dynamic program over
// (block, position), counting — with a cap — how many placements of
// the clue list fit each prefix and suffix of the line under its
// known cells. Joining the two tables gives, per cell, how many
// surviving placements fill it and how many leave it empty: a zero
// count forces the other value, the line's total is its surviving
// placement count, and the per-cell counts say which value most
// placements agree on. That is the complete placement-intersection
// deduction in O(blocks x length) per line — no placement
// enumeration, which dies combinatorially on lines with many small
// runs. Propagation runs a dirty-line worklist to a fixpoint, seeded
// with just the lines through newly set cells so trials stay cheap.
// Probing tries unknown cells both ways on scratch copies: a value
// whose propagation contradicts is excluded, and any cell the two
// trials agree on is set as well. The search probes at shallow depth
// and branches on the most lopsided unknown cell of the line with
// the fewest surviving placements, majority value first. All budgets
// are counted in line deductions, never in wall time, so two runs on
// the same input produce byte-identical output.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Work budgets (deterministic counters, not clocks). The ten puzzles
// share one 60 second wall budget on the grader; the calibration
// target is the full practice set inside 20 seconds locally, and the
// caps keep one pathological puzzle from eating the set. Work is
// counted in line deductions.
const COUNT_CAP = 1e12; // placement counts saturate here
const PROBE_WORK_BUDGET = 250000; // line deductions spent probing, per call site
const LOCAL_PROBE_BUDGET = 20000; // per search node, probing its branch line
const PLACEMENT_BRANCH_MAX = 200; // branch on a line's placements at or below this count
// The set's ten puzzles share one wall budget, so work is rationed:
// a per-puzzle cap, drawn from a set-wide pool that is spent as the
// run proceeds. Measured on the practice set, the six solvable
// puzzles spend about 118k deductions between them and the hardest
// of them needs 103k, so the cap sits at 150k: every hard puzzle
// gets a full, equal share instead of the first hard puzzle eating
// the pool and the later ones starving at a few hundred, and the
// pool (800k) never binds before the per-puzzle caps do. Total
// worst case is about 718k deductions, near 20 seconds locally.
const PER_PUZZLE_WORK_BUDGET = 150_000;
const BIG_PUZZLE_WORK_BUDGET = 70_000; // puzzles over 3,000 cells
const SET_WORK_BUDGET = 800_000;
let setWorkLeft = SET_WORK_BUDGET;

interface Puzzle {
  width: number;
  height: number;
  rowClues: number[][];
  colClues: number[][];
}

function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split("\n");
  const [width, height] = lines[0].split(" ").map(Number);
  const clue = (l: string): number[] =>
    l.trim() === "0" ? [] : l.trim().split(/\s+/).map(Number);
  const rowClues = lines.slice(1, 1 + height).map(clue);
  const colClues = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rowClues, colClues };
}

interface LineInfo {
  isRow: boolean;
  index: number;
  clues: number[];
  cells: Int32Array; // grid indices, in line order
  unknown: number; // unknown cells at the last deduction
  placements: number; // surviving placements, capped (last deduction)
  fillCount: Float64Array; // placements filling each cell (last deduction)
}

class Solver {
  puzzle: Puzzle;
  grid: Int8Array;
  lines: LineInfo[];
  rowLines: LineInfo[];
  colLines: LineInfo[];
  work: number;
  budget: number; // line deductions this puzzle may spend
  fwd: Float64Array;
  bwd: Float64Array;

  constructor(puzzle: Puzzle) {
    this.puzzle = puzzle;
    this.grid = new Int8Array(puzzle.width * puzzle.height);
    this.lines = [];
    this.rowLines = [];
    this.colLines = [];
    const { width, height } = puzzle;
    for (let y = 0; y < height; y++) {
      const cells = new Int32Array(width);
      for (let x = 0; x < width; x++) cells[x] = y * width + x;
      const li: LineInfo = {
        isRow: true, index: y, clues: puzzle.rowClues[y], cells,
        unknown: width, placements: 0, fillCount: new Float64Array(width),
      };
      this.rowLines.push(li);
      this.lines.push(li);
    }
    for (let x = 0; x < width; x++) {
      const cells = new Int32Array(height);
      for (let y = 0; y < height; y++) cells[y] = y * width + x;
      const li: LineInfo = {
        isRow: false, index: x, clues: puzzle.colClues[x], cells,
        unknown: height, placements: 0, fillCount: new Float64Array(height),
      };
      this.colLines.push(li);
      this.lines.push(li);
    }
    const maxK = Math.max(...this.lines.map((l) => l.clues.length));
    const maxL = Math.max(width, height);
    this.fwd = new Float64Array((maxK + 1) * (maxL + 1));
    this.bwd = new Float64Array((maxK + 1) * (maxL + 2));
    this.work = 0;
    // A deduction on a 65-wide line costs about twice one on a
    // 30-wide line, so the giant puzzles (over 3,000 cells) draw a
    // smaller cap: at the measured rates the whole set then lands
    // near 15 seconds locally, a quarter of the grader's wall,
    // instead of the big four's burn alone eating half of it. The
    // cap is a function of the puzzle's own size — deterministic.
    const cellCount = width * height;
    const cap = cellCount > 3000 ? BIG_PUZZLE_WORK_BUDGET : PER_PUZZLE_WORK_BUDGET;
    this.budget = Math.min(cap, setWorkLeft);
  }

  // Complete counted deduction for one line against the grid. Writes
  // forced cells; returns cells newly set, or false on contradiction.
  solveLine(line: LineInfo, grid: Int8Array): number | false {
    this.work++;
    const L = line.cells.length;
    const clues = line.clues;
    const k = clues.length;
    const cells = line.cells;
    const filledPref = new Int32Array(L + 1);
    const emptyPref = new Int32Array(L + 1);
    const known = new Int8Array(L);
    for (let i = 0; i < L; i++) {
      known[i] = grid[cells[i]];
      filledPref[i + 1] = filledPref[i] + (known[i] === FILLED ? 1 : 0);
      emptyPref[i + 1] = emptyPref[i] + (known[i] === EMPTY ? 1 : 0);
    }
    const noFilled = (a: number, b: number) => filledPref[b] - filledPref[a] === 0;
    const noEmpty = (a: number, b: number) => emptyPref[b] - emptyPref[a] === 0;
    const W1 = L + 1;
    const W2 = L + 2;
    const fwd = this.fwd;
    const bwd = this.bwd;
    // fwd[j][i]: placements of blocks 0..j-1 inside cells [0, i).
    // The tables are shared scratch across lines, so the boundary
    // cells the recurrences read but never write (fwd[j][0] for
    // j >= 1, bwd[j][L] for j < k) are zeroed explicitly — their
    // true value is 0, and a stale count from another line would
    // invent placements that do not exist.
    for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
    for (let j = 1; j <= k; j++) {
      const len = clues[j - 1];
      for (let i = 1; i <= L; i++) {
        let ways = 0;
        if (known[i - 1] !== FILLED) ways += fwd[j * W1 + i - 1];
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          if (j === 1) ways += fwd[s];
          else if (s >= 1 && known[s - 1] !== FILLED) ways += fwd[(j - 1) * W1 + s - 1];
        }
        fwd[j * W1 + i] = Math.min(COUNT_CAP, ways);
      }
    }
    const total = fwd[k * W1 + L];
    if (total === 0) return false;
    // bwd[j][i]: placements of blocks j..k-1 inside cells [i, L).
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
    for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clues[j];
      for (let i = L - 1; i >= 0; i--) {
        let ways = 0;
        if (known[i] !== FILLED) ways += bwd[j * W2 + i + 1];
        const e = i + len;
        if (e <= L && noEmpty(i, e)) {
          if (j === k - 1) ways += bwd[k * W2 + e];
          else if (e < L && known[e] !== FILLED) ways += bwd[(j + 1) * W2 + e + 1];
        }
        bwd[j * W2 + i] = Math.min(COUNT_CAP, ways);
      }
    }
    // Per-cell fill counts: for every feasible start of every block,
    // add (ways to reach the start) x (ways to complete after it) to
    // the block's whole span, via a difference array.
    const fillMark = new Float64Array(L + 1);
    for (let j = 0; j < k; j++) {
      const len = clues[j];
      for (let s = 0; s + len <= L; s++) {
        if (!noEmpty(s, s + len)) continue;
        const left = j === 0
          ? fwd[s]
          : s >= 1 && known[s - 1] !== FILLED
            ? fwd[j * W1 + s - 1]
            : 0;
        if (left === 0) continue;
        const e = s + len;
        const right = j === k - 1
          ? bwd[k * W2 + e]
          : e < L && known[e] !== FILLED
            ? bwd[(j + 1) * W2 + e + 1]
            : 0;
        if (right === 0) continue;
        const ways = Math.min(COUNT_CAP, left * right);
        fillMark[s] += ways;
        fillMark[e] -= ways;
      }
    }
    let changed = 0;
    let unknown = 0;
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += fillMark[c];
      const fill = Math.min(COUNT_CAP, run);
      line.fillCount[c] = fill;
      const empty = total - fill;
      if (fill === 0 && empty <= 0) return false;
      if (fill > 0 && empty > 0) {
        unknown++;
        continue;
      }
      const v = fill > 0 ? FILLED : EMPTY;
      if (known[c] === UNKNOWN) {
        grid[cells[c]] = v;
        changed++;
      } else if (known[c] !== v) {
        return false;
      }
    }
    line.unknown = unknown;
    line.placements = total;
    return changed;
  }

  // Propagate to a fixpoint. With a seed (the lines through newly
  // set cells) only those lines start dirty.
  propagate(grid: Int8Array, seed?: LineInfo[]): boolean {
    const { width } = this.puzzle;
    const start = seed ?? this.lines;
    const inQueue = new Set<LineInfo>(start);
    const queue = [...start];
    while (queue.length > 0) {
      const line = queue.pop() as LineInfo;
      inQueue.delete(line);
      const unknownBefore: number[] = [];
      for (const cell of line.cells) {
        if (grid[cell] === UNKNOWN) unknownBefore.push(cell);
      }
      const changed = this.solveLine(line, grid);
      if (changed === false) return false;
      if (changed > 0) {
        for (const cell of unknownBefore) {
          if (grid[cell] !== UNKNOWN) {
            const cross = line.isRow
              ? this.colLines[cell % width]
              : this.rowLines[Math.floor(cell / width)];
            if (!inQueue.has(cross)) {
              inQueue.add(cross);
              queue.push(cross);
            }
          }
        }
      }
    }
    return true;
  }

  isSolved(grid: Int8Array): boolean {
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return false;
    return true;
  }

  seedOf(cell: number): LineInfo[] {
    const { width } = this.puzzle;
    return [
      this.rowLines[Math.floor(cell / width)],
      this.colLines[cell % width],
    ];
  }

  // One trial: copy the grid, set the cell, propagate. Null on
  // contradiction.
  trial(grid: Int8Array, cell: number, value: number): Int8Array | null {
    const t = Int8Array.from(grid);
    t[cell] = value;
    return this.propagate(t, this.seedOf(cell)) ? t : null;
  }

  // Probing with consensus merging, repeated until a full pass moves
  // nothing; capped in line deductions. False on contradiction.
  probe(grid: Int8Array): boolean {
    const budgetEnd = Math.min(this.work + PROBE_WORK_BUDGET, this.budget);
    for (let moved = true; moved; ) {
      moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        if (this.work >= budgetEnd) return true;
        const a = this.trial(grid, cell, FILLED);
        if (a !== null && this.isSolved(a)) {
          grid.set(a);
          return true;
        }
        const b = this.trial(grid, cell, EMPTY);
        if (a === null && b === null) return false;
        if (a === null || b === null) {
          const winner = (a ?? b) as Int8Array;
          grid.set(winner);
          if (!this.propagate(grid)) return false;
          moved = true;
          continue;
        }
        if (this.isSolved(b)) {
          grid.set(b);
          return true;
        }
        let changed = false;
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a[i] !== UNKNOWN && a[i] === b[i]) {
            grid[i] = a[i];
            changed = true;
          }
        }
        if (changed) {
          if (!this.propagate(grid)) return false;
          moved = true;
        }
      }
    }
    return true;
  }

  // Enumerate a line's surviving placements against the grid, up to
  // cap of them, most consensus-aligned first. The backward count
  // table is rebuilt for this line (the same recurrence solveLine
  // uses) and prunes every start that cannot complete, so the walk
  // only ever visits starts that belong to a real placement. Each
  // placement comes back as one value per line position. Returns
  // null when the line is already contradicted.
  enumeratePlacements(line: LineInfo, grid: Int8Array, cap: number): Int8Array[] | null {
    const L = line.cells.length;
    const clues = line.clues;
    const k = clues.length;
    const cells = line.cells;
    const filledPref = new Int32Array(L + 1);
    const emptyPref = new Int32Array(L + 1);
    const known = new Int8Array(L);
    for (let i = 0; i < L; i++) {
      known[i] = grid[cells[i]];
      filledPref[i + 1] = filledPref[i] + (known[i] === FILLED ? 1 : 0);
      emptyPref[i + 1] = emptyPref[i] + (known[i] === EMPTY ? 1 : 0);
    }
    const noFilled = (a: number, b: number) => filledPref[b] - filledPref[a] === 0;
    const noEmpty = (a: number, b: number) => emptyPref[b] - emptyPref[a] === 0;
    const W2 = L + 2;
    const bwd = this.bwd;
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
    for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clues[j];
      for (let i = L - 1; i >= 0; i--) {
        let ways = 0;
        if (known[i] !== FILLED) ways += bwd[j * W2 + i + 1];
        const e = i + len;
        if (e <= L && noEmpty(i, e)) {
          if (j === k - 1) ways += bwd[k * W2 + e];
          else if (e < L && known[e] !== FILLED) ways += bwd[(j + 1) * W2 + e + 1];
        }
        bwd[j * W2 + i] = Math.min(COUNT_CAP, ways);
      }
    }
    if (k > 0 && bwd[0] === 0) return null;
    const out: Int8Array[] = [];
    const starts = new Int32Array(k);
    const walk = (j: number, from: number): void => {
      if (out.length >= cap) return;
      if (j === k) {
        // from can be L + 1 when the last block ends flush at the
        // line's end; the tail is then empty and trivially clear
        if (from <= L && !noFilled(from, L)) return;
        const p = new Int8Array(L).fill(EMPTY);
        for (let b = 0; b < k; b++) {
          for (let i = 0; i < clues[b]; i++) p[starts[b] + i] = FILLED;
        }
        out.push(p);
        return;
      }
      const len = clues[j];
      for (let s = from; s + len <= L; s++) {
        // the gap before this block is all empty in the placement;
        // once a known filled cell falls inside it, every later
        // start keeps it inside, so the scan can stop there
        if (!noFilled(from, s)) break;
        if (!noEmpty(s, s + len)) continue;
        const e = s + len;
        const rest = j === k - 1
          ? noFilled(e, L) ? 1 : 0
          : e < L && known[e] !== FILLED
            ? bwd[(j + 1) * W2 + e + 1]
            : 0;
        if (rest === 0) continue;
        starts[j] = s;
        walk(j + 1, e + 1);
        if (out.length >= cap) return;
      }
    };
    walk(0, 0);
    // Most consensus-aligned first: a placement scores the counted
    // support for the value it gives every cell of the line.
    const total = line.placements;
    const score = (p: Int8Array): number => {
      let s = 0;
      for (let i = 0; i < L; i++) {
        s += p[i] === FILLED ? line.fillCount[i] : total - line.fillCount[i];
      }
      return s;
    };
    out.sort((a, b) => score(b) - score(a));
    return out;
  }

  // Local probing: trial both values of every unknown cell of one
  // line, merging what the trials agree on and taking the surviving
  // side where the other contradicts. A wrong guess near the root of
  // a deep search otherwise survives hundreds of levels before it
  // contradicts; trialling the very line the search is about to
  // branch on exposes the contradiction here, at this node, while
  // the guess that caused it is still on the stack. False on
  // contradiction; the per-node spend is capped in line deductions.
  probeLine(grid: Int8Array, line: LineInfo): boolean {
    const budgetEnd = Math.min(this.work + LOCAL_PROBE_BUDGET, this.budget);
    for (const cell of line.cells) {
      if (grid[cell] !== UNKNOWN) continue;
      if (this.work >= budgetEnd) return true;
      const a = this.trial(grid, cell, FILLED);
      if (a !== null && this.isSolved(a)) {
        grid.set(a);
        return true;
      }
      const b = this.trial(grid, cell, EMPTY);
      if (a === null && b === null) return false;
      if (a === null || b === null) {
        grid.set((a ?? b) as Int8Array);
        if (!this.propagate(grid)) return false;
        continue;
      }
      if (this.isSolved(b)) {
        grid.set(b);
        return true;
      }
      let changed = false;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN && a[i] !== UNKNOWN && a[i] === b[i]) {
          grid[i] = a[i];
          changed = true;
        }
      }
      if (changed && !this.propagate(grid)) return false;
    }
    return true;
  }

  // The line with the fewest surviving placements among those that
  // still hold an unknown cell — the search's branch line. Reads the
  // per-line metadata, so the grid must be freshly propagated.
  branchLine(): LineInfo | null {
    let best: LineInfo | null = null;
    for (const line of this.lines) {
      if (line.unknown === 0) continue;
      if (best === null || line.placements < best.placements) best = line;
    }
    return best;
  }

  unknownCount(grid: Int8Array): number {
    let n = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
    return n;
  }

  // Depth-first search: settle (propagate, plus probing at shallow
  // depth), probe the branch line at every depth, then branch on
  // the most lopsided unknown cell of that line, majority first.
  search(grid: Int8Array, depth: number, seed?: LineInfo[]): boolean {
    if (!this.propagate(grid, seed)) return false;
    if (depth <= 2) {
      if (!this.probe(grid)) return false;
      // Probing runs its trials on copies that share the line
      // objects, so the per-line metadata (unknown counts, placement
      // counts, fill counts) afterwards describes the last trial,
      // not this grid. A full propagation refreshes every line
      // before the branch choice reads that metadata.
      if (!this.propagate(grid)) return false;
    } else {
      // Settle rounds: probe the branch line, and where that sets
      // cells, propagate and probe the new branch line, up to three
      // rounds. The closing propagation refreshes the metadata the
      // branch choice reads, for the same reason as above.
      for (let round = 0; round < 3; round++) {
        const line = this.branchLine();
        if (line === null) break;
        const before = this.unknownCount(grid);
        if (!this.probeLine(grid, line)) return false;
        if (this.isSolved(grid)) break;
        if (!this.propagate(grid)) return false;
        if (this.unknownCount(grid) === before) break;
      }
    }
    if (this.isSolved(grid)) {
      this.grid.set(grid);
      return true;
    }
    // Placement branching: when the branch line's surviving
    // placements are few enough to try them all, one child per
    // placement replaces the cell guess — a whole line decided at
    // once, so a wrong line dies in one propagation instead of
    // hundreds of cell levels. Exhaustive when the enumeration
    // matches the counted total exactly, which the cap guarantees:
    // counts at or under the cap are never saturated.
    const branchLn = this.branchLine();
    if (branchLn !== null && branchLn.placements >= 2 &&
        branchLn.placements <= PLACEMENT_BRANCH_MAX) {
      const placements = this.enumeratePlacements(branchLn, grid, PLACEMENT_BRANCH_MAX);
      if (placements !== null && placements.length === branchLn.placements) {
        for (const p of placements) {
          const t = Int8Array.from(grid);
          for (let i = 0; i < p.length; i++) t[branchLn.cells[i]] = p[i];
          if (this.search(t, depth + 1, [branchLn])) return true;
          if (this.work >= this.budget) return false;
        }
        return false;
      }
    }
    if (this.work >= this.budget) return false;
    let bestLine: LineInfo | null = null;
    for (const line of this.lines) {
      if (line.unknown === 0) continue;
      if (bestLine === null || line.placements < bestLine.placements) {
        bestLine = line;
      }
    }
    let branchCell = -1;
    let majority = FILLED;
    if (bestLine !== null) {
      const { width } = this.puzzle;
      let bestSkew = -1;
      for (let i = 0; i < bestLine.cells.length; i++) {
        const cell = bestLine.cells[i];
        if (grid[cell] !== UNKNOWN) continue;
        const cross = bestLine.isRow
          ? this.colLines[cell % width]
          : this.rowLines[Math.floor(cell / width)];
        const ci = cross.cells.indexOf(cell);
        const f = bestLine.fillCount[i] * (cross.fillCount[ci] + 1);
        const e = (bestLine.placements - bestLine.fillCount[i]) *
          (cross.placements - cross.fillCount[ci] + 1);
        const skew = Math.abs(f - e) / (f + e + 1);
        if (skew > bestSkew) {
          bestSkew = skew;
          branchCell = cell;
          majority = f >= e ? FILLED : EMPTY;
        }
      }
    }
    if (branchCell === -1) return false;
    const childSeed = this.seedOf(branchCell);
    const order = majority === FILLED ? [FILLED, EMPTY] : [EMPTY, FILLED];
    for (const value of order) {
      const t = Int8Array.from(grid);
      t[branchCell] = value;
      if (this.search(t, depth + 1, childSeed)) return true;
      if (this.work >= this.budget) return false;
    }
    return false;
  }

  solve(): Int8Array {
    const grid = Int8Array.from(this.grid);
    this.search(grid, 0);
    setWorkLeft -= this.work;
    return this.grid;
  }
}

function gridText(puzzle: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = "";
    for (let x = 0; x < puzzle.width; x++) {
      row += grid[y * puzzle.width + x] === FILLED ? "#" : ".";
    }
    out.push(row);
  }
  return out.join("\n") + "\n";
}

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? "/input";
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
for (const id of readdirSync(INPUT_DIR).sort()) {
  const text = readFileSync(join(INPUT_DIR, id, "puzzle.txt"), "utf8");
  const puzzle = readPuzzle(text);
  const solver = new Solver(puzzle);
  const grid = solver.solve();
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, "solution.txt"), gridText(puzzle, grid));
}
