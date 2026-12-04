// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
//
// Design (written for this entry):
//  - Exact line solver: forward/backward DP over a line's block placements
//    against its clue and known cells; every cell forced by all consistent
//    placements is fixed. Propagated to a fixed point over rows and columns.
//  - On a stall, depth-first search: branch on the undecided line with the
//    fewest consistent placements (counted by a capped DP), trying each
//    placement in fixed left-to-right order with full propagation at every
//    node. If every line has too many placements to enumerate, branch on a
//    single cell of the most constrained line instead.
//  - A bounded probing pass at each search node: for every unknown cell of
//    the branch line, try it filled and empty with propagation; a side that
//    contradicts fixes the cell, and cells both sides agree on are kept.
//  - Search is budgeted purely by counted work (line solves), never by the
//    wall clock, so two executions of the program produce byte-identical
//    output. Every instance always gets a correctly formatted grid, even
//    when the search budget runs out (best-effort fallback).
//
// Input:  /input/<id>/puzzle.txt  ("W H", H row clues, W column clues;
//         an empty clue is the line "0"). Env overrides MAKEFUN_INPUT_DIR /
//         MAKEFUN_OUTPUT_DIR exist for local runs; the grader uses /input
//         and /output. Output: /output/<id>/solution.txt, '#' filled,
//         '.' empty, one line per row.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Work budgets (counted line solves). Deterministic: no clock is read.
const PER_PUZZLE_WORK = 120000;
const GLOBAL_WORK = 650000;
const PROBE_CELL_LIMIT = 40; // probing tries at most this many cells per node
const ENUM_CAP = 96; // enumerate a line's placements only up to this many

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (l: string): number[] => {
    const t = l.trim();
    return t === '0' || t === '' ? [] : t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < height!; y++) rows.push(clue(lines[1 + y]!));
  for (let x = 0; x < width!; x++) cols.push(clue(lines[1 + height! + x]!));
  return { width: width!, height: height!, rows, cols };
}

/** Exact line solver with reusable scratch buffers (max line length N, max blocks K). */
class LineSolver {
  private fwd: Uint8Array;
  private bwd: Uint8Array;
  private canEmpty: Uint8Array;
  private mark: Int32Array;
  private filledPref: Int32Array;
  private emptyPref: Int32Array;
  private ways: Int32Array;

  constructor(maxN: number, maxK: number) {
    this.fwd = new Uint8Array((maxK + 1) * (maxN + 1));
    this.bwd = new Uint8Array((maxK + 1) * (maxN + 2));
    this.canEmpty = new Uint8Array(maxN);
    this.mark = new Int32Array(maxN + 1);
    this.filledPref = new Int32Array(maxN + 1);
    this.emptyPref = new Int32Array(maxN + 1);
    this.ways = new Int32Array((maxK + 1) * (maxN + 1));
  }

  /**
   * Solve one line exactly. `line` holds UNKNOWN/FILLED/EMPTY per cell.
   * Writes the forced value of every cell into `out` (UNKNOWN where the
   * line does not decide it). Returns false on contradiction.
   */
  solve(line: Int8Array | number[], clue: number[], out: Int8Array): boolean {
    const n = line.length;
    const k = clue.length;
    const { fwd, bwd, canEmpty, mark, filledPref, emptyPref } = this;
    // The DP tables are reused across calls: clear them, since the edge
    // entries fwd[j][0] and bwd[j][n] are read but never written below.
    fwd.fill(0);
    bwd.fill(0);
    for (let i = 0; i < n; i++) {
      filledPref[i + 1] = filledPref[i] + (line[i] === FILLED ? 1 : 0);
      emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
    }
    const W1 = n + 1;
    // fwd[j * W1 + i]: first j blocks fit in cells [0, i).
    for (let i = 0; i <= n; i++) fwd[i] = filledPref[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= n; i++) {
        let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
        const s = i - len;
        if (!ok && s >= 0 && emptyPref[i] - emptyPref[s] === 0) {
          ok =
            j === 1
              ? fwd[s] === 1
              : s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
        }
        fwd[base + i] = ok ? 1 : 0;
      }
    }
    if (fwd[k * W1 + n] !== 1) return false;
    // bwd[j * W2 + i]: blocks j..k-1 fit in cells [i, n).
    const W2 = n + 2;
    for (let i = 0; i <= n; i++) bwd[k * W2 + i] = filledPref[n] - filledPref[i] === 0 ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = n - 1; i >= 0; i--) {
        let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
        const e = i + len;
        if (!ok && e <= n && emptyPref[e] - emptyPref[i] === 0) {
          ok =
            j === k - 1
              ? bwd[k * W2 + e] === 1
              : e < n && line[e] !== FILLED && bwd[next + e + 1] === 1;
        }
        bwd[base + i] = ok ? 1 : 0;
      }
    }
    // Cells that may be empty.
    for (let c = 0; c < n; c++) {
      canEmpty[c] = 0;
      if (line[c] === FILLED) continue;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
          canEmpty[c] = 1;
          break;
        }
      }
    }
    // Cells some placement fills: mark block spans, sweep the difference array.
    for (let i = 0; i <= n; i++) mark[i] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      for (let s = 0; s + len <= n; s++) {
        if (emptyPref[s + len] - emptyPref[s] !== 0) continue;
        const left =
          j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right =
          j === k - 1
            ? bwd[k * W2 + e] === 1
            : e < n && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
        if (!right) continue;
        mark[s]++;
        mark[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < n; c++) {
      run += mark[c];
      const f = run > 0;
      const e = canEmpty[c] === 1;
      if (!f && !e) return false;
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return true;
  }

  /** Number of placements of `clue` consistent with `line`, capped at cap + 1. */
  countPlacements(line: Int8Array | number[], clue: number[], cap: number): number {
    const n = line.length;
    const k = clue.length;
    const { ways, filledPref, emptyPref } = this;
    // Reused across calls: clear, since ways[j][0] is read but never written.
    ways.fill(0);
    for (let i = 0; i < n; i++) {
      filledPref[i + 1] = filledPref[i] + (line[i] === FILLED ? 1 : 0);
      emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
    }
    const W1 = n + 1;
    const add = (a: number, b: number): number => {
      const s = a + b;
      return s > cap ? cap + 1 : s;
    };
    for (let i = 0; i <= n; i++) ways[i] = filledPref[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= n; i++) {
        let v = line[i - 1] !== FILLED ? ways[base + i - 1] : 0;
        const s = i - len;
        if (s >= 0 && emptyPref[i] - emptyPref[s] === 0) {
          const w =
            j === 1
              ? ways[s]
              : s >= 1 && line[s - 1] !== FILLED
                ? ways[prev + s - 1]
                : 0;
          v = add(v, w);
        }
        ways[base + i] = v;
      }
    }
    return ways[k * W1 + n];
  }

  /**
   * Enumerate every placement of `clue` consistent with `line` as arrays of
   * block start positions. Stops and returns null once more than `cap`
   * placements exist.
   */
  enumeratePlacements(line: Int8Array | number[], clue: number[], cap: number): number[][] | null {
    const n = line.length;
    const k = clue.length;
    const out: number[][] = [];
    const starts = new Array<number>(k);
    // rec(j, after): place block j (and the rest) with every cell before
    // `after` already settled empty; `after` is the index just past the
    // previous block, so the separator cell after it is inside [after, s).
    const rec = (j: number, after: number): boolean => {
      if (out.length > cap) return false;
      if (j === k) {
        // Trailing cells (separator included) must hold no filled cell.
        for (let i = after; i < n; i++) if (line[i] === FILLED) return true;
        out.push(starts.slice());
        return true;
      }
      const len = clue[j]!;
      // Minimum length the remaining blocks still need.
      let rest = 0;
      for (let t = j + 1; t < k; t++) rest += clue[t]! + 1;
      // A block after the first needs one separator cell after the previous
      // block, so it starts at `after + 1`; the gap check below then covers
      // that separator cell too.
      for (let s = after + (j > 0 ? 1 : 0); s + len + rest <= n; s++) {
        // Gap cells [after, s) must hold no filled cell; a filled cell
        // there can never be covered by this or a later block.
        let bad = false;
        for (let i = after; i < s; i++) {
          if (line[i] === FILLED) {
            bad = true;
            break;
          }
        }
        if (bad) break;
        for (let i = s; i < s + len; i++) {
          if (line[i] === EMPTY) {
            bad = true;
            break;
          }
        }
        if (bad) continue;
        starts[j] = s;
        if (!rec(j + 1, s + len)) return false;
      }
      return true;
    };
    if (!rec(0, 0)) return null;
    return out;
  }
}

type Status = 'solved' | 'stuck' | 'contradiction';

class Solver {
  private puzzle: Puzzle;
  private ls: LineSolver;
  private work = 0; // counted line solves in this puzzle
  private budget: number;
  private exhausted = false;
  private rowDirty: Uint8Array;
  private colDirty: Uint8Array;
  private rowBuf: Int8Array;
  private rowOut: Int8Array;
  private colBuf: Int8Array;
  private colOut: Int8Array;
  private scratchLine: Int8Array;
  private trialRowDirty: Uint8Array;
  private trialColDirty: Uint8Array;
  // Cells propagate() fixed in its current call (UNKNOWN -> known), in
  // order. Lets probing find the cells two trials agree on without
  // scanning the whole grid.
  private changedList: Int32Array;
  private changedLen = 0;

  constructor(puzzle: Puzzle, budget: number) {
    this.puzzle = puzzle;
    this.budget = budget;
    const { width: W, height: H } = puzzle;
    let maxK = 0;
    for (const c of [...puzzle.rows, ...puzzle.cols]) maxK = Math.max(maxK, c.length);
    this.ls = new LineSolver(Math.max(W, H), maxK);
    this.rowDirty = new Uint8Array(H);
    this.colDirty = new Uint8Array(W);
    this.rowBuf = new Int8Array(W);
    this.rowOut = new Int8Array(W);
    this.colBuf = new Int8Array(H);
    this.colOut = new Int8Array(H);
    this.scratchLine = new Int8Array(Math.max(W, H));
    this.trialRowDirty = new Uint8Array(H);
    this.trialColDirty = new Uint8Array(W);
    this.changedList = new Int32Array(W * H);
  }

  get workUsed(): number {
    return this.work;
  }

  get isExhausted(): boolean {
    return this.exhausted;
  }

  /**
   * Propagate line solving to a fixed point. Grid mutated in place.
   * Only lines in the initial dirty sets are solved first; a line is
   * re-solved only after one of its cells changes, so a call that starts
   * from a single changed cell costs only the lines it can affect.
   * With no dirty sets given, every line starts dirty.
   */
  propagate(grid: Int8Array, rowDirtyInit?: Uint8Array, colDirtyInit?: Uint8Array): Status {
    const { width: W, height: H, rows, cols } = this.puzzle;
    this.changedLen = 0;
    if (rowDirtyInit && colDirtyInit) {
      this.rowDirty.set(rowDirtyInit);
      this.colDirty.set(colDirtyInit);
    } else {
      this.rowDirty.fill(1);
      this.colDirty.fill(1);
    }
    for (;;) {
      let changed = false;
      for (let y = 0; y < H; y++) {
        if (!this.rowDirty[y]) continue;
        this.rowDirty[y] = 0;
        // The row is a view of the grid itself: no copy needed.
        const rowBuf = grid.subarray(y * W, (y + 1) * W);
        let unknown = 0;
        for (let x = 0; x < W; x++) if (rowBuf[x] === UNKNOWN) unknown++;
        if (unknown === 0) continue;
        if (++this.work > this.budget) {
          this.exhausted = true;
          return 'stuck';
        }
        if (!this.ls.solve(rowBuf, rows[y]!, this.rowOut)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (this.rowOut[x] !== rowBuf[x]) {
            grid[y * W + x] = this.rowOut[x];
            this.changedList[this.changedLen++] = y * W + x;
            this.colDirty[x] = 1;
            changed = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!this.colDirty[x]) continue;
        this.colDirty[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          this.colBuf[y] = grid[y * W + x];
          if (this.colBuf[y] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > this.budget) {
          this.exhausted = true;
          return 'stuck';
        }
        if (!this.ls.solve(this.colBuf, cols[x]!, this.colOut)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (this.colOut[y] !== this.colBuf[y]) {
            grid[y * W + x] = this.colOut[y];
            this.changedList[this.changedLen++] = y * W + x;
            this.rowDirty[y] = 1;
            changed = true;
          }
        }
      }
      if (!changed) break;
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return this.verify(grid) ? 'solved' : 'contradiction';
  }

  verify(grid: Int8Array): boolean {
    const { width: W, height: H, rows, cols } = this.puzzle;
    const clueOf = (cells: Int8Array | number[]): number[] => {
      const out: number[] = [];
      let run = 0;
      for (const c of cells) {
        if (c === FILLED) run++;
        else if (run > 0) {
          out.push(run);
          run = 0;
        }
      }
      if (run > 0) out.push(run);
      return out;
    };
    const same = (a: number[], b: number[]): boolean =>
      a.length === b.length && a.every((v, i) => v === b[i]);
    for (let y = 0; y < H; y++) {
      if (!same(clueOf(grid.subarray(y * W, (y + 1) * W)), rows[y]!)) return false;
    }
    for (let x = 0; x < W; x++) {
      const col = new Int8Array(H);
      for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
      if (!same(clueOf(col), cols[x]!)) return false;
    }
    return true;
  }

  /**
   * Full probing on a stalled grid: every unknown cell tried filled and
   * empty (row-major order) with incremental propagation; a side that
   * contradicts fixes the cell, and cells both sides agree on are kept.
   * Passes repeat until one moves nothing. Returns the settle status.
   * Deterministic: fixed cell order, fixed work budget.
   */
  probeFull(grid: Int8Array): Status {
    const { width: W, height: H } = this.puzzle;
    const n = grid.length;
    for (;;) {
      let moved = false;
      for (let cell = 0; cell < n; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        if (this.exhausted) return 'stuck';
        const tried: (Int8Array | null)[] = [null, null];
        const changed: (Int32Array | null)[] = [null, null];
        const contradiction: boolean[] = [false, false];
        let solvedGrid: Int8Array | null = null;
        for (let vi = 0; vi < 2; vi++) {
          const g = grid.slice();
          g[cell] = vi === 0 ? FILLED : EMPTY;
          const cy = (cell / W) | 0;
          const cx = cell % W;
          this.trialRowDirty.fill(0);
          this.trialRowDirty[cy] = 1;
          this.trialColDirty.fill(0);
          this.trialColDirty[cx] = 1;
          const st = this.propagate(g, this.trialRowDirty, this.trialColDirty);
          if (st === 'solved') {
            solvedGrid = g;
            break;
          }
          if (st === 'contradiction') contradiction[vi] = true;
          else {
            tried[vi] = g;
            changed[vi] = this.changedList.slice(0, this.changedLen);
          }
        }
        if (solvedGrid) {
          grid.set(solvedGrid);
          return 'solved';
        }
        if (contradiction[0] && contradiction[1]) return 'contradiction';
        if (contradiction[0] || contradiction[1]) {
          grid.set(tried[contradiction[0] ? 1 : 0]!);
          const st = this.propagate(grid);
          if (st !== 'stuck') return st;
          moved = true;
          continue;
        }
        const a = tried[0]!;
        const b = tried[1]!;
        let changedAny = false;
        // Cells both trials fixed to the same value, from either side's list.
        for (const list of [changed[0]!, changed[1]!]) {
          for (let t = 0; t < list.length; t++) {
            const i = list[t]!;
            if (grid[i] === UNKNOWN && a[i] !== UNKNOWN && a[i] === b[i]) {
              grid[i] = a[i];
              changedAny = true;
            }
          }
        }
        if (changedAny) {
          const st = this.propagate(grid);
          if (st !== 'stuck') return st;
          moved = true;
        }
      }
      if (!moved) return 'stuck';
    }
  }

  /**
   * Probing on a stalled grid: for unknown cells of the most constrained
   * line, try both values with propagation; fix what a contradiction rules
   * out, keep what both sides agree on. Returns the settle status of the
   * (possibly improved) grid. Deterministic: fixed cell order, fixed budget.
   */
  probe(grid: Int8Array): Status {
    const { width: W, height: H } = this.puzzle;
    // Find the undecided line with the fewest unknown cells.
    let bestCells: number[] = [];
    let bestCount = Infinity;
    const scan = (isRow: boolean, idx: number, len: number): void => {
      const cells: number[] = [];
      for (let i = 0; i < len; i++) {
        const c = isRow ? idx * W + i : i * W + idx;
        if (grid[c] === UNKNOWN) cells.push(c);
      }
      if (cells.length > 0 && cells.length < bestCount) {
        bestCount = cells.length;
        bestCells = cells;
      }
    };
    for (let y = 0; y < H; y++) scan(true, y, W);
    for (let x = 0; x < W; x++) scan(false, x, H);
    if (bestCells.length === 0) return this.verify(grid) ? 'solved' : 'contradiction';
    const cells = bestCells.slice(0, PROBE_CELL_LIMIT);
    for (const cell of cells) {
      if (grid[cell] !== UNKNOWN) continue;
      if (this.exhausted) return 'stuck';
      const tried: (Int8Array | null)[] = [null, null];
      const changed: (Int32Array | null)[] = [null, null];
      const contradiction: boolean[] = [false, false];
      let solvedGrid: Int8Array | null = null;
      for (let vi = 0; vi < 2; vi++) {
        const g = grid.slice();
        g[cell] = vi === 0 ? FILLED : EMPTY;
        const cy = (cell / W) | 0;
        const cx = cell % W;
        this.trialRowDirty.fill(0);
        this.trialRowDirty[cy] = 1;
        this.trialColDirty.fill(0);
        this.trialColDirty[cx] = 1;
        const st = this.propagate(g, this.trialRowDirty, this.trialColDirty);
        if (st === 'solved') {
          solvedGrid = g;
          break;
        }
        if (st === 'contradiction') contradiction[vi] = true;
        else {
          tried[vi] = g;
          changed[vi] = this.changedList.slice(0, this.changedLen);
        }
      }
      if (solvedGrid) {
        grid.set(solvedGrid);
        return 'solved';
      }
      if (contradiction[0] && contradiction[1]) return 'contradiction';
      if (contradiction[0] || contradiction[1]) {
        const keep = tried[contradiction[0] ? 1 : 0]!;
        grid.set(keep);
        const st = this.propagate(grid);
        if (st !== 'stuck') return st;
        continue;
      }
      // Both sides consistent: keep the cells they agree on.
      const a = tried[0]!;
      const b = tried[1]!;
      let changedAny = false;
      for (const list of [changed[0]!, changed[1]!]) {
        for (let t = 0; t < list.length; t++) {
          const i = list[t]!;
          if (grid[i] === UNKNOWN && a[i] !== UNKNOWN && a[i] === b[i]) {
            grid[i] = a[i];
            changedAny = true;
          }
        }
      }
      if (changedAny) {
        const st = this.propagate(grid);
        if (st !== 'stuck') return st;
      }
    }
    return 'stuck';
  }

  /** Depth-first search. On success `grid` holds a full solution. */
  search(
    grid: Int8Array,
    depth = 0,
    rowDirty?: Uint8Array,
    colDirty?: Uint8Array,
  ): boolean {
    const st = this.propagate(grid, rowDirty, colDirty);
    if (st === 'solved') return true;
    if (st === 'contradiction' || this.exhausted) return false;
    // At the root, full probing first: it finishes several puzzles outright
    // and shrinks the rest before any branching.
    if (depth === 0) {
      const pst = this.probeFull(grid);
      if (pst === 'solved') return true;
      if (pst === 'contradiction' || this.exhausted) return false;
    }
    // Probing first: it often finishes the puzzle without branching.
    {
      const pst = this.probe(grid);
      if (pst === 'solved') return true;
      if (pst === 'contradiction' || this.exhausted) return false;
    }
    // The grid is at a propagation fixed point again here (probe leaves it
    // settled), so branch directly.

    const { width: W, height: H, rows, cols } = this.puzzle;
    // Branch line: among the lines with the fewest unknown cells (a cheap
    // proxy for fewest placements), pick the one with the fewest consistent
    // placements. Counting placements for every line at every node costs
    // more than the search itself, so only the five most constrained lines
    // are counted. Deterministic order throughout.
    const cands: { isRow: boolean; idx: number; unknowns: number }[] = [];
    const consider = (isRow: boolean, idx: number): void => {
      const len = isRow ? W : H;
      let unknown = 0;
      for (let i = 0; i < len; i++) {
        if (grid[isRow ? idx * W + i : i * W + idx] === UNKNOWN) unknown++;
      }
      if (unknown === 0) return;
      const c = { isRow, idx, unknowns: unknown };
      let at = cands.length;
      while (at > 0 && cands[at - 1]!.unknowns > unknown) at--;
      cands.splice(at, 0, c);
      if (cands.length > 5) cands.pop();
    };
    for (let y = 0; y < H; y++) consider(true, y);
    for (let x = 0; x < W; x++) consider(false, x);
    if (cands.length === 0) return false;
    const first = cands[0]!;
    let best: { isRow: boolean; idx: number } | null = null;
    let bestCount = Infinity;
    for (const c of cands) {
      const len = c.isRow ? W : H;
      const line = this.scratchLine.subarray(0, len);
      for (let i = 0; i < len; i++) {
        line[i] = grid[c.isRow ? c.idx * W + i : i * W + c.idx];
      }
      const count = this.ls.countPlacements(
        line,
        c.isRow ? rows[c.idx]! : cols[c.idx]!,
        ENUM_CAP,
      );
      if (count > 1 && count < bestCount) {
        bestCount = count;
        best = { isRow: c.isRow, idx: c.idx };
      }
    }
    // Fall back to the most constrained line when no candidate has a
    // countable few placements.
    const branch = best ?? { isRow: first.isRow, idx: first.idx };
    const len = branch.isRow ? W : H;
    const line = this.scratchLine.subarray(0, len);
    for (let i = 0; i < len; i++) {
      line[i] = grid[branch.isRow ? branch.idx * W + i : i * W + branch.idx];
    }
    const clue = branch.isRow ? rows[branch.idx]! : cols[branch.idx]!;
    if (best && bestCount <= ENUM_CAP) {
      const placements = this.ls.enumeratePlacements(line, clue, ENUM_CAP);
      if (placements && placements.length > 1) {
        for (const starts of placements) {
          if (this.exhausted) return false;
          const g = grid.slice();
          // Apply the placement: blocks filled, everything else empty.
          for (let i = 0; i < len; i++) {
            const c = branch.isRow ? branch.idx * W + i : i * W + branch.idx;
            g[c] = EMPTY;
          }
          for (let j = 0; j < starts.length; j++) {
            for (let i = 0; i < clue[j]!; i++) {
              const c = branch.isRow
                ? branch.idx * W + starts[j]! + i
                : (starts[j]! + i) * W + branch.idx;
              g[c] = FILLED;
            }
          }
          // Only the crossing lines whose cells changed can move.
          const childRowDirty = new Uint8Array(H);
          const childColDirty = new Uint8Array(W);
          if (branch.isRow) {
            for (let x = 0; x < W; x++) {
              if (g[branch.idx * W + x] !== grid[branch.idx * W + x]) childColDirty[x] = 1;
            }
          } else {
            for (let y = 0; y < H; y++) {
              if (g[y * W + branch.idx] !== grid[y * W + branch.idx]) childRowDirty[y] = 1;
            }
          }
          if (this.search(g, depth + 1, childRowDirty, childColDirty)) {
            grid.set(g);
            return true;
          }
          if (this.exhausted) return false;
        }
        return false;
      }
    }
    // Too many placements: branch on the first unknown cell of the line.
    let cell = -1;
    for (let i = 0; i < len; i++) {
      const c = branch.isRow ? branch.idx * W + i : i * W + branch.idx;
      if (grid[c] === UNKNOWN) {
        cell = c;
        break;
      }
    }
    if (cell < 0) return false;
    const cy = (cell / W) | 0;
    const cx = cell % W;
    for (const v of [FILLED, EMPTY]) {
      if (this.exhausted) return false;
      const g = grid.slice();
      g[cell] = v;
      const childRowDirty = new Uint8Array(H);
      const childColDirty = new Uint8Array(W);
      childRowDirty[cy] = 1;
      childColDirty[cx] = 1;
      if (this.search(g, depth + 1, childRowDirty, childColDirty)) {
        grid.set(g);
        return true;
      }
    }
    return false;
  }

  /** Solve one puzzle; always returns a full grid (solution or fallback). */
  solve(): Int8Array {
    const { width: W, height: H } = this.puzzle;
    const grid = new Int8Array(W * H);
    const ok = this.search(grid);
    if (ok && this.verify(grid)) return grid;
    // Fallback: keep whatever propagation settled, fill the rest empty.
    // The grid is always in the required format, so the instance counts
    // as answered even when the search could not finish it.
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) grid[i] = EMPTY;
    return grid;
  }
}

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

let globalWork = 0;
for (const id of readdirSync(INPUT).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8'));
  const remaining = GLOBAL_WORK - globalWork;
  const budget = Math.max(2000, Math.min(PER_PUZZLE_WORK, remaining));
  const solver = new Solver(puzzle, budget);
  const grid = solver.solve();
  globalWork += solver.workUsed;
  const lines: string[] = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    lines.push(row);
  }
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'solution.txt'), lines.join('\n') + '\n');
}
