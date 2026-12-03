// Nonogram solver v3 for the make.fun bounty "Build the best nonogram solver,
// v2 algorithm with retuned work budgets (see solvePuzzle).
// 2 December 2026". Original implementation.
//
// Protocol (from the kit's starter/baseline): input is a directory of
// instances, each holding puzzle.txt; the program writes solution.txt
// beside it. Directories come from MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR
// (defaults /input and /output).
//
// puzzle.txt form (generator/subject/generate.mjs header): "<width> <height>",
// then one line of space-separated block lengths per row (top to bottom),
// then one per column (left to right); an empty line's clue is "0".
// solution.txt: one line per row, top to bottom, each exactly the puzzle
// width, only '#' and '.', newline after each line.
//
// The solver is deterministic by construction: fixed branch order, fixed
// work budgets (line solves), no clock, no randomness, no environment
// reads other than the two sanctioned directories. Two executions on the
// same set therefore write the same bytes.
//
// Method: exact line solving (forward/backward DP over block placements,
// forcing every cell all consistent placements agree on) propagated to a
// fixed point, then depth-first search. Branching picks the line with the
// fewest consistent placements (capped counting DP) and branches over the
// whole line's placements when there are few, else over that line's most
// balanced cell (likelier value first). A second attempt probes at the
// root only (every unknown cell tried both ways, the surviving trial's
// grid adopted on contradiction, agreements intersected) before searching.
// A third attempt, for large puzzles only, is a deterministic noisy sweep:
// whole lines re-solved by DP against crossing-line min-flip costs with
// hash-based noise, reheating from the best grid. Work budgets are counted
// in line solves, flips and moves (never wall time), there is no
// Math.random and no clock read, so two runs agree byte for byte.
// Unsolved puzzles fall back to their propagated partial grid
// (unknowns as '.'), which is format-valid and scores 0 rather than
// failing the format gate.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Propagate outcomes.
const SOLVED = 0;
const STUCK = 1;
const CONTRADICTION = 2;
const OVER_BUDGET = 3;

// ---------------------------------------------------------------- parsing

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const parts = lines[0].trim().split(/\s+/);
  const width = Number(parts[0]);
  const height = Number(parts[1]);
  const clue = (l) => {
    const t = l.trim();
    if (t === '0' || t === '') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows = [];
  const cols = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y] ?? '0'));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x] ?? '0'));
  return { width, height, rows, cols };
}

function gridText(puzzle, grid) {
  const { width, height } = puzzle;
  const out = new Array(height);
  for (let y = 0; y < height; y++) {
    let row = '';
    for (let x = 0; x < width; x++) row += grid[y * width + x] === FILLED ? '#' : '.';
    out[y] = row;
  }
  return out.join('\n') + '\n';
}

function blankText(puzzle) {
  return Array.from({ length: puzzle.height }, () => '.'.repeat(puzzle.width)).join('\n') + '\n';
}

// ------------------------------------------------------------ line solver
//
// Scratch buffers are reused across calls (solveLine is never re-entrant).
// fwd[j][i]: blocks 0..j-1 fit in [0, i). bwd[j][i]: blocks j..k-1 fit in
// [i, L). A cell can be empty iff some split (j, c | c+1) is feasible; a
// cell can be filled iff some feasible block placement covers it (found
// via a difference array over feasible starts).

const lineScratch = {
  fwd: new Uint8Array(0),
  bwd: new Uint8Array(0),
  prefE: new Int32Array(0),
  prefF: new Int32Array(0),
  fillDiff: new Int32Array(0),
};

function ensureScratch(L, k) {
  const needF = (k + 1) * (L + 1);
  if (lineScratch.fwd.length < needF) {
    lineScratch.fwd = new Uint8Array(needF);
    lineScratch.bwd = new Uint8Array(needF);
  }
  if (lineScratch.prefE.length < L + 1) {
    lineScratch.prefE = new Int32Array(L + 1);
    lineScratch.prefF = new Int32Array(L + 1);
  }
  if (lineScratch.fillDiff.length < L + 1) lineScratch.fillDiff = new Int32Array(L + 1);
}

// Solves one line exactly into `out` (same length as `line`).
// Returns false on contradiction.
function solveLine(line, clue, out) {
  const L = line.length;
  const k = clue.length;
  ensureScratch(L, k);
  const fwd = lineScratch.fwd;
  const bwd = lineScratch.bwd;
  const prefE = lineScratch.prefE;
  const prefF = lineScratch.prefF;
  const fillDiff = lineScratch.fillDiff;
  const W = L + 1;
  prefE[0] = 0;
  prefF[0] = 0;
  for (let i = 0; i < L; i++) {
    prefE[i + 1] = prefE[i] + (line[i] === EMPTY ? 1 : 0);
    prefF[i + 1] = prefF[i] + (line[i] === FILLED ? 1 : 0);
  }
  // Boundaries the recurrences below never write (scratch buffers are
  // reused across calls, so they must be set explicitly every call).
  for (let j = 0; j <= k; j++) {
    fwd[j * W] = j === 0 ? 1 : 0;
    bwd[j * W + L] = j === k ? 1 : 0;
  }

  for (let i = 0; i <= L; i++) fwd[i] = prefF[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W;
    const prev = (j - 1) * W;
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      if (fwd[base + i - 1] && line[i - 1] !== FILLED) ok = 1;
      if (!ok) {
        const s = i - len;
        if (s >= 0 && prefE[i] - prefE[s] === 0) {
          if (j === 1) ok = fwd[s] ? 1 : 0;
          else if (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1]) ok = 1;
        }
      }
      fwd[base + i] = ok;
    }
  }
  if (!fwd[k * W + L]) return false;

  for (let i = 0; i <= L; i++) bwd[k * W + i] = prefF[L] - prefF[i] === 0 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W;
    const next = (j + 1) * W;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      if (line[i] !== FILLED && bwd[base + i + 1]) ok = 1;
      if (!ok) {
        const e = i + len;
        if (e <= L && prefE[e] - prefE[i] === 0) {
          if (j === k - 1) ok = bwd[k * W + e] ? 1 : 0;
          else if (e < L && line[e] !== FILLED && bwd[next + e + 1]) ok = 1;
        }
      }
      bwd[base + i] = ok;
    }
  }

  // Feasible block starts, marked into a difference array.
  for (let i = 0; i <= L; i++) fillDiff[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (prefE[s + len] - prefE[s] !== 0) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W + e + 1] === 1;
      if (!right) continue;
      fillDiff[s]++;
      fillDiff[e]--;
    }
  }

  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillDiff[c];
    const canFill = run > 0;
    let canEmpty = 0;
    if (line[c] !== FILLED) {
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W + c] && bwd[j * W + c + 1]) {
          canEmpty = 1;
          break;
        }
      }
    }
    if (!canEmpty && !canFill) return false;
    out[c] = canFill && !canEmpty ? FILLED : !canFill && canEmpty ? EMPTY : line[c];
  }
  return true;
}

// Whether a fully known line satisfies its clue.
function lineConsistent(line, clue) {
  let run = 0;
  let bi = 0;
  for (let i = 0; i <= line.length; i++) {
    const filled = i < line.length && line[i] === FILLED;
    if (filled) run++;
    else if (run > 0) {
      if (bi >= clue.length || clue[bi] !== run) return false;
      bi++;
      run = 0;
    }
  }
  return bi === clue.length;
}

// ------------------------------------------------------- placement counting
//
// Counts / enumerates the placements of a line's blocks consistent with
// its known cells. A placement is a filled mask (BigInt, bit i = cell i).
// Counts are capped at cap+1 so loose lines stay cheap to reject.

const placeScratch = {
  prefE: new Int32Array(0),
  prefF: new Int32Array(0),
  memo: new Int32Array(0),
  suffixMin: new Int32Array(0),
};

function placementPrep(line, clue) {
  const L = line.length;
  const k = clue.length;
  if (placeScratch.prefE.length < L + 1) {
    placeScratch.prefE = new Int32Array(L + 1);
    placeScratch.prefF = new Int32Array(L + 1);
  }
  if (placeScratch.memo.length < (k + 1) * (L + 2)) {
    placeScratch.memo = new Int32Array((k + 1) * (L + 2));
  }
  if (placeScratch.suffixMin.length < k + 1) {
    placeScratch.suffixMin = new Int32Array(k + 1);
  }
  const { prefE, prefF } = placeScratch;
  prefE[0] = 0;
  prefF[0] = 0;
  for (let i = 0; i < L; i++) {
    prefE[i + 1] = prefE[i] + (line[i] === EMPTY ? 1 : 0);
    prefF[i + 1] = prefF[i] + (line[i] === FILLED ? 1 : 0);
  }
  const suffixMin = placeScratch.suffixMin;
  suffixMin[k] = 0;
  for (let j = k - 1; j >= 0; j--) suffixMin[j] = suffixMin[j + 1] + clue[j] + 1;
  suffixMin[k] = 0;
  const memo = placeScratch.memo;
  const MW = L + 2;
  for (let j = 0; j <= k; j++) for (let p = 0; p <= L + 1; p++) memo[j * MW + p] = -1;
  return { L, k, prefE, prefF, memo, MW };
}

function enumPlacements(line, clue, cap) {
  const { L, k, prefE, prefF } = placementPrep(line, clue);
  const suffixMin = placeScratch.suffixMin;
  const out = [];
  const rec = (j, p, mask) => {
    if (out.length >= cap) return;
    if (j === k) {
      if (prefF[L] - prefF[p] === 0) out.push(mask);
      return;
    }
    const len = clue[j];
    const sMin = j === 0 ? 0 : p + 1;
    for (let s = sMin; s + len <= L; s++) {
      if (s + suffixMin[j] > L + 1) break;
      if (prefE[s + len] - prefE[s] !== 0) continue;
      if (prefF[s] - prefF[p] !== 0) continue;
      let m = mask;
      for (let i = s; i < s + len; i++) m |= 1n << BigInt(i);
      rec(j + 1, s + len, m);
      if (out.length >= cap) return;
    }
  };
  rec(0, 0, 0n);
  return out;
}

// ------------------------------------------------------- placement counts
//
// Capped counting DP over a line's placements: fwd/bwd count ways (not
// just feasibility), so for each cell we know in how many consistent
// placements it is filled. Used to pick the most constrained line and
// its most balanced unknown cell for branching.

const COUNT_CAP = 1e9;
const countScratch = {
  fwd: new Float64Array(0),
  bwd: new Float64Array(0),
  prefE: new Int32Array(0),
  prefF: new Int32Array(0),
  fill: new Float64Array(0),
};

function countLine(line, clue) {
  const L = line.length;
  const k = clue.length;
  const need = (k + 1) * (L + 1);
  if (countScratch.fwd.length < need) {
    countScratch.fwd = new Float64Array(need);
    countScratch.bwd = new Float64Array(need);
  }
  if (countScratch.prefE.length < L + 1) {
    countScratch.prefE = new Int32Array(L + 1);
    countScratch.prefF = new Int32Array(L + 1);
    countScratch.fill = new Float64Array(L);
  }
  const fwd = countScratch.fwd;
  const bwd = countScratch.bwd;
  const prefE = countScratch.prefE;
  const prefF = countScratch.prefF;
  const W = L + 1;
  prefE[0] = 0;
  prefF[0] = 0;
  for (let i = 0; i < L; i++) {
    prefE[i + 1] = prefE[i] + (line[i] === EMPTY ? 1 : 0);
    prefF[i + 1] = prefF[i] + (line[i] === FILLED ? 1 : 0);
  }
  for (let j = 0; j <= k; j++) {
    fwd[j * W] = j === 0 ? 1 : 0;
    bwd[j * W + L] = j === k ? 1 : 0;
  }
  for (let i = 0; i <= L; i++) fwd[i] = prefF[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W;
    const prev = (j - 1) * W;
    for (let i = 1; i <= L; i++) {
      let v = line[i - 1] !== FILLED ? fwd[base + i - 1] : 0;
      const s = i - len;
      if (s >= 0 && prefE[i] - prefE[s] === 0) {
        let left;
        if (j === 1) left = fwd[s];
        else left = s >= 1 && line[s - 1] !== FILLED ? fwd[prev + s - 1] : 0;
        v += left;
      }
      fwd[base + i] = v > COUNT_CAP ? COUNT_CAP : v;
    }
  }
  const total = fwd[k * W + L];
  if (total === 0) return { total: 0, fill: null };
  for (let i = 0; i <= L; i++) bwd[k * W + i] = prefF[L] - prefF[i] === 0 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W;
    const next = (j + 1) * W;
    for (let i = L - 1; i >= 0; i--) {
      let v = line[i] !== FILLED ? bwd[base + i + 1] : 0;
      const e = i + len;
      if (e <= L && prefE[e] - prefE[i] === 0) {
        let right;
        if (j === k - 1) right = bwd[k * W + e];
        else right = e < L && line[e] !== FILLED ? bwd[next + e + 1] : 0;
        v += right;
      }
      bwd[base + i] = v > COUNT_CAP ? COUNT_CAP : v;
    }
  }
  const fill = countScratch.fill;
  for (let c = 0; c < L; c++) fill[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (prefE[s + len] - prefE[s] !== 0) continue;
      const left = j === 0 ? fwd[s] : s >= 1 && line[s - 1] !== FILLED ? fwd[j * W + s - 1] : 0;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W + e] : e < L && line[e] !== FILLED ? bwd[(j + 1) * W + e + 1] : 0;
      if (!right) continue;
      const w = Math.min(left * right, COUNT_CAP);
      for (let c = s; c < e; c++) {
        fill[c] += w;
        if (fill[c] > COUNT_CAP) fill[c] = COUNT_CAP;
      }
    }
  }
  return { total, fill: fill.slice(0, L) };
}

// ------------------------------------------------------------ propagation

// Shared per-puzzle working buffers, allocated once per puzzle.
function makeCtx(puzzle) {
  const { width, height } = puzzle;
  return {
    work: 0,
    budget: 0,
    rowDirty: new Uint8Array(height),
    colDirty: new Uint8Array(width),
    rowBuf: new Int8Array(width),
    rowOut: new Int8Array(width),
    colBuf: new Int8Array(height),
    colOut: new Int8Array(height),
  };
}

function solveRowInto(puzzle, grid, y, ctx) {
  const { width, rows } = puzzle;
  const { rowBuf, rowOut } = ctx;
  let unknown = 0;
  for (let x = 0; x < width; x++) {
    const v = grid[y * width + x];
    rowBuf[x] = v;
    if (v === UNKNOWN) unknown++;
  }
  // Every line processed counts against the work budget, including
  // verify-only passes over full lines: without this, deep search on
  // nearly-full grids can spin without ever spending budget.
  ctx.work++;
  if (ctx.work > ctx.budget) return OVER_BUDGET;
  if (unknown === 0) {
    if (!lineConsistent(rowBuf, rows[y])) return CONTRADICTION;
    return STUCK;
  }
  if (!solveLine(rowBuf, rows[y], rowOut)) return CONTRADICTION;
  let changed = false;
  for (let x = 0; x < width; x++) {
    if (rowOut[x] !== rowBuf[x]) {
      grid[y * width + x] = rowOut[x];
      ctx.colDirty[x] = 1;
      changed = true;
    }
  }
  return changed ? SOLVED : STUCK; // SOLVED here means "made progress"
}

function solveColInto(puzzle, grid, x, ctx) {
  const { width, height, cols } = puzzle;
  const { colBuf, colOut } = ctx;
  let unknown = 0;
  for (let y = 0; y < height; y++) {
    const v = grid[y * width + x];
    colBuf[y] = v;
    if (v === UNKNOWN) unknown++;
  }
  // See solveRowInto: every line processed counts against the budget.
  ctx.work++;
  if (ctx.work > ctx.budget) return OVER_BUDGET;
  if (unknown === 0) {
    if (!lineConsistent(colBuf, cols[x])) return CONTRADICTION;
    return STUCK;
  }
  if (!solveLine(colBuf, cols[x], colOut)) return CONTRADICTION;
  let changed = false;
  for (let y = 0; y < height; y++) {
    if (colOut[y] !== colBuf[y]) {
      grid[y * width + x] = colOut[y];
      ctx.rowDirty[y] = 1;
      changed = true;
    }
  }
  return changed ? SOLVED : STUCK;
}

// Propagates `grid` in place to a fixed point. `dirtyRows`/`dirtyCols`
// are index lists of lines to start from, or null for all lines. Returns
// SOLVED (no unknown cells left), STUCK, CONTRADICTION, or OVER_BUDGET.
function propagate(puzzle, grid, ctx, dirtyRows, dirtyCols) {
  const { width, height } = puzzle;
  ctx.rowDirty.fill(0);
  ctx.colDirty.fill(0);
  if (dirtyRows === null) ctx.rowDirty.fill(1);
  else for (const y of dirtyRows) ctx.rowDirty[y] = 1;
  if (dirtyCols === null) ctx.colDirty.fill(1);
  else for (const x of dirtyCols) ctx.colDirty[x] = 1;
  for (;;) {
    let changed = false;
    for (let y = 0; y < height; y++) {
      if (!ctx.rowDirty[y]) continue;
      ctx.rowDirty[y] = 0;
      const r = solveRowInto(puzzle, grid, y, ctx);
      if (r === CONTRADICTION || r === OVER_BUDGET) return r;
      if (r === SOLVED) changed = true;
    }
    for (let x = 0; x < width; x++) {
      if (!ctx.colDirty[x]) continue;
      ctx.colDirty[x] = 0;
      const r = solveColInto(puzzle, grid, x, ctx);
      if (r === CONTRADICTION || r === OVER_BUDGET) return r;
      if (r === SOLVED) changed = true;
    }
    if (!changed) break;
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return STUCK;
  return SOLVED;
}

// ------------------------------------------------------------ branch pick

// The unknown cell of the line (row or column) with the fewest unknown
// cells; ties go to the earliest row, then the earliest column, then the
// earliest cell in the line. Fully deterministic.
function pickBranch(puzzle, grid) {
  const { width, height } = puzzle;
  let best = -1;
  let bestN = Infinity;
  for (let y = 0; y < height; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < width; x++) {
      if (grid[y * width + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * width + x;
      }
    }
    if (n > 0 && n < bestN) {
      bestN = n;
      best = first;
    }
  }
  for (let x = 0; x < width; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < height; y++) {
      if (grid[y * width + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * width + x;
      }
    }
    if (n > 0 && n < bestN) {
      bestN = n;
      best = first;
    }
  }
  return best;
}

// Extracts a line's cells into a scratch array.
function lineCells(puzzle, grid, isRow, index, buf) {
  const { width } = puzzle;
  if (isRow) {
    for (let x = 0; x < width; x++) buf[x] = grid[index * width + x];
    return width;
  }
  for (let y = 0; y < puzzle.height; y++) buf[y] = grid[y * width + index];
  return puzzle.height;
}

// Chooses how to branch at a stuck node. Among the lines with the fewest
// unknown cells, picks the one with the fewest consistent placements
// (count DP). If it has few placements (2..cap), branches over the whole
// line's placements; otherwise branches on that line's most balanced
// unknown cell, trying its more likely value first. Returns
// { kind: 'line', isRow, index, placements } or
// { kind: 'cell', cell, first }.
function chooseBranch(puzzle, grid, cap, ctx) {
  const { width, height, rows, cols } = puzzle;
  const buf = new Int8Array(Math.max(width, height));
  const cands = [];
  for (let y = 0; y < height; y++) {
    let n = 0;
    for (let x = 0; x < width; x++) if (grid[y * width + x] === UNKNOWN) n++;
    if (n > 0) cands.push({ isRow: true, index: y, n });
  }
  for (let x = 0; x < width; x++) {
    let n = 0;
    for (let y = 0; y < height; y++) if (grid[y * width + x] === UNKNOWN) n++;
    if (n > 0) cands.push({ isRow: false, index: x, n });
  }
  cands.sort((a, b) => a.n - b.n || (a.isRow === b.isRow ? a.index - b.index : a.isRow ? -1 : 1));
  const tried = Math.min(cands.length, 4);
  let best = null;
  for (let i = 0; i < tried; i++) {
    const c = cands[i];
    const L = lineCells(puzzle, grid, c.isRow, c.index, buf);
    const line = buf.slice(0, L);
    const clue = c.isRow ? rows[c.index] : cols[c.index];
    ctx.work += 2;
    const { total, fill } = countLine(line, clue);
    if (total === 0) continue;
    if (best === null || total < best.total) best = { isRow: c.isRow, index: c.index, line, clue, total, fill };
  }
  if (best === null) {
    const cell = pickBranch(puzzle, grid);
    return { kind: 'cell', cell, first: FILLED };
  }
  if (best.total <= cap) {
    const placements = enumPlacements(best.line, best.clue, cap);
    if (placements.length === best.total) {
      return { kind: 'line', isRow: best.isRow, index: best.index, placements };
    }
  }
  // Most balanced unknown cell of the most constrained line.
  const { width: W } = puzzle;
  let cell = -1;
  let bestScore = Infinity;
  let first = FILLED;
  for (let c = 0; c < best.line.length; c++) {
    const idx = best.isRow ? best.index * W + c : c * W + best.index;
    if (grid[idx] !== UNKNOWN) continue;
    const score = Math.abs(2 * best.fill[c] - best.total);
    if (score < bestScore) {
      bestScore = score;
      cell = idx;
      first = best.fill[c] * 2 >= best.total ? FILLED : EMPTY;
    }
  }
  if (cell < 0) {
    const fallback = pickBranch(puzzle, grid);
    return { kind: 'cell', cell: fallback, first: FILLED };
  }
  return { kind: 'cell', cell, first };
}

// Applies a placement mask to one line of `grid` (in place).
function applyPlacement(puzzle, grid, isRow, index, mask) {
  const { width, height } = puzzle;
  if (isRow) {
    for (let x = 0; x < width; x++) grid[index * width + x] = (mask >> BigInt(x)) & 1n ? FILLED : EMPTY;
  } else {
    for (let y = 0; y < height; y++) grid[y * width + index] = (mask >> BigInt(y)) & 1n ? FILLED : EMPTY;
  }
}

// ------------------------------------------------------------ probing
//
// Probing on a settled grid (changed in place): unknown cells are tried
// both ways, most-constrained lines first; a value that contradicts is
// ruled out and the surviving trial's whole propagated grid is adopted;
// when neither trial contradicts, the cells both trials agree on are set
// and propagation resumes. Repeats until a full pass moves nothing.
// Returns SOLVED / STUCK / CONTRADICTION / OVER_BUDGET. Deterministic:
// the trial order derives only from the grid.
function probe(puzzle, grid, ctx, maxCells) {
  const { width, height } = puzzle;
  const n = width * height;
  const trialF = new Int8Array(n);
  const trialE = new Int8Array(n);
  for (let pass = 0; pass < 6; pass++) {
    const rowU = new Int32Array(height);
    const colU = new Int32Array(width);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        if (grid[y * width + x] === UNKNOWN) {
          rowU[y]++;
          colU[x]++;
        }
      }
    }
    const cells = [];
    for (let i = 0; i < n; i++) if (grid[i] === UNKNOWN) cells.push(i);
    if (cells.length === 0) return SOLVED;
    cells.sort((a, b) => {
      const sa = Math.min(rowU[(a / width) | 0], colU[a % width]);
      const sb = Math.min(rowU[(b / width) | 0], colU[b % width]);
      return sa - sb || a - b;
    });
    const tried = cells.slice(0, maxCells);
    let moved = false;
    for (const cell of tried) {
      if (grid[cell] !== UNKNOWN) continue;
      const y = (cell / width) | 0;
      const x = cell % width;
      trialF.set(grid);
      trialF[cell] = FILLED;
      const st = propagate(puzzle, trialF, ctx, [y], [x]);
      if (st === OVER_BUDGET) return OVER_BUDGET;
      if (st === SOLVED) {
        grid.set(trialF);
        return SOLVED;
      }
      trialE.set(grid);
      trialE[cell] = EMPTY;
      const stE = propagate(puzzle, trialE, ctx, [y], [x]);
      if (stE === OVER_BUDGET) return OVER_BUDGET;
      if (stE === SOLVED && st === CONTRADICTION) {
        grid.set(trialE);
        return SOLVED;
      }
      if (st === CONTRADICTION && stE === CONTRADICTION) return CONTRADICTION;
      if (st === CONTRADICTION) {
        grid.set(trialE);
        moved = true;
      } else if (stE === CONTRADICTION) {
        grid.set(trialF);
        moved = true;
      } else {
        let changed = false;
        const dirtyR = [];
        const dirtyC = [];
        for (let i = 0; i < n; i++) {
          if (grid[i] === UNKNOWN && trialF[i] !== UNKNOWN && trialF[i] === trialE[i]) {
            grid[i] = trialF[i];
            dirtyR.push((i / width) | 0);
            dirtyC.push(i % width);
            changed = true;
          }
        }
        if (changed) {
          moved = true;
          const st2 = propagate(puzzle, grid, ctx, dirtyR, dirtyC);
          if (st2 === OVER_BUDGET) return OVER_BUDGET;
          if (st2 !== STUCK) return st2;
        }
      }
    }
    if (!moved) break;
  }
  return STUCK;
}

// ------------------------------------------------------------ search
//
// Iterative DFS. Frames hold a grid copy plus the dirty lines for its
// next propagation (null = all lines, for the root). With probing enabled,
// probing runs at every node before branching. Branching tries a line's
// placements in order, or a single cell (likelier value first). Returns
// { status, grid }: SOLVED with the solution, otherwise the most-settled
// partial grid seen (format-valid fallback). Work is counted in line
// solves (plus a small charge per placement count), never wall time.
function search(puzzle, budget, placeCap, probing, probeCells, probeRoot) {
  const { width, height } = puzzle;
  const n = width * height;
  const ctx = makeCtx(puzzle);
  ctx.budget = budget;
  const best = new Int8Array(n);
  let bestKnown = -1;
  const knownCount = (g) => {
    let k = 0;
    for (let i = 0; i < n; i++) if (g[i] !== UNKNOWN) k++;
    return k;
  };
  const root = new Int8Array(n);
  const stack = [{ grid: root, branch: null, next: 0, dirtyR: null, dirtyC: null }];
  while (stack.length > 0) {
    const frame = stack[stack.length - 1];
    if (frame.branch === null) {
      const st = propagate(puzzle, frame.grid, ctx, frame.dirtyR, frame.dirtyC);
      if (st === OVER_BUDGET) return { status: OVER_BUDGET, grid: best };
      if (st === CONTRADICTION) {
        stack.pop();
        continue;
      }
      if (st === SOLVED) return { status: SOLVED, grid: frame.grid };
      if (probing || (probeRoot && stack.length === 1)) {
        const pst = probe(puzzle, frame.grid, ctx, probeRoot && stack.length === 1 ? 100000 : probeCells);
        if (pst === OVER_BUDGET) return { status: OVER_BUDGET, grid: best };
        if (pst === CONTRADICTION) {
          stack.pop();
          continue;
        }
        if (pst === SOLVED) return { status: SOLVED, grid: frame.grid };
      }
      const known = knownCount(frame.grid);
      if (known > bestKnown) {
        bestKnown = known;
        best.set(frame.grid);
      }
      const branch = chooseBranch(puzzle, frame.grid, placeCap, ctx);
      if (branch.kind === 'cell' && branch.cell < 0) {
        stack.pop();
        continue;
      }
      frame.branch = branch;
    }
    const branch = frame.branch;
    if (branch.kind === 'line') {
      if (frame.next >= branch.placements.length) {
        stack.pop();
        continue;
      }
      const child = frame.grid.slice();
      applyPlacement(puzzle, child, branch.isRow, branch.index, branch.placements[frame.next++]);
      stack.push({
        grid: child,
        branch: null,
        next: 0,
        dirtyR: branch.isRow ? [branch.index] : null,
        dirtyC: branch.isRow ? null : [branch.index],
      });
    } else {
      if (frame.next >= 2) {
        stack.pop();
        continue;
      }
      const first = branch.first;
      const value = frame.next++ === 0 ? first : first === FILLED ? EMPTY : FILLED;
      const child = frame.grid.slice();
      child[branch.cell] = value;
      const y = (branch.cell / width) | 0;
      const x = branch.cell % width;
      stack.push({ grid: child, branch: null, next: 0, dirtyR: [y], dirtyC: [x] });
    }
  }
  return { status: STUCK, grid: best };
}

// Three attempts per puzzle: plain DFS first, then root-probing DFS with
// a larger budget, then (large puzzles) the noisy sweep. Work budgets are
// sized by puzzle area so the whole set stays well inside the wall budget.
function solvePuzzle(puzzle) {
  const cells = puzzle.width * puzzle.height;
  // v3 retune: puzzles of 60-70 a side (cells >= 3000) were unsolved on
  // the practice set even at full budgets, while costing ~7s each here;
  // on the slower 1-CPU grader that risks the whole 60s wall. Give them
  // smaller search budgets and a shorter sweep. The 40-50 puzzles
  // (cells < 3000), which v2 does solve, keep v2's budgets exactly.
  const big = cells >= 3000;
  const budget1 = big ? 30000 : Math.min(30000 + cells * 15, 70000);
  const r1 = search(puzzle, budget1, 12, false, 0, false);
  if (r1.status === SOLVED) return r1.grid;
  const budget2 = big ? 35000 : Math.min(45000 + cells * 22, 90000);
  const r2 = search(puzzle, budget2, 16, false, 0, true);
  if (r2.status === SOLVED) return r2.grid;
  if (cells >= 1500) {
    // Locked cells from plain propagation; local search moves the rest.
    const ctx = makeCtx(puzzle);
    ctx.budget = 60000;
    const locked = new Int8Array(cells);
    const st = propagate(puzzle, locked, ctx, null, null);
    if (st === SOLVED) return locked;
    const ns = big ? noisySweep(puzzle, locked, 2500, 4, 3.0, 0.05, 13) : noisySweep(puzzle, locked, 6000, 6, 3.0, 0.05, 13);
    if (ns.cost === 0) return ns.grid;
  }
  // Fallback: the propagated partial grid (unknowns become '.' on output).
  // Prefer the attempt that settled more cells.
  const count = (g) => {
    let n = 0;
    for (let i = 0; i < g.length; i++) if (g[i] !== UNKNOWN) n++;
    return n;
  };
  return count(r2.grid) >= count(r1.grid) ? r2.grid : r1.grid;
}

const LS_INF = 1000000000;

function makeLineTab(L, k) {
  const sz = (k + 1) * (L + 1);
  return {
    A: new Int32Array(sz),
    B: new Int32Array(sz),
    C: new Int32Array(sz),
    D: new Int32Array(sz),
    costF: new Int32Array(L),
    costE: new Int32Array(L),
    pref: new Int32Array(L + 1),
  };
}

// Fills tab for one line (vals: FILLED/EMPTY codes, length L) and returns
// the line's min-flip cost. costF[c]/costE[c] hold the min cost with cell
// c forced filled / empty.
function computeLineTab(vals, clue, tab) {
  const L = vals.length;
  const k = clue.length;
  const W = L + 1;
  const { A, B, C, D, costF, costE, pref } = tab;
  pref[0] = 0;
  for (let i = 0; i < L; i++) pref[i + 1] = pref[i] + (vals[i] === FILLED ? 1 : 0);
  const emptyCost = (i) => (vals[i] === FILLED ? 1 : 0);
  const fillCost = (s, e) => (e - s) - (pref[e] - pref[s]);
  // Prefix tables: B ends with a gap, A unconstrained.
  B[0] = 0;
  for (let i = 1; i <= L; i++) B[i] = B[i - 1] + emptyCost(i - 1);
  for (let i = 0; i <= L; i++) A[i] = B[i];
  for (let j = 1; j <= k; j++) {
    B[j * W] = LS_INF;
    A[j * W] = LS_INF;
  }
  for (let i = 1; i <= L; i++) {
    for (let j = 1; j <= k; j++) {
      const prev = B[j * W + i - 1] < A[j * W + i - 1] ? B[j * W + i - 1] : A[j * W + i - 1];
      B[j * W + i] = prev >= LS_INF ? LS_INF : prev + emptyCost(i - 1);
      let a = B[j * W + i];
      const len = clue[j - 1];
      if (i >= len) {
        const pv = B[(j - 1) * W + i - len];
        if (pv < LS_INF) {
          const v = pv + fillCost(i - len, i);
          if (v < a) a = v;
        }
      }
      A[j * W + i] = a;
    }
  }
  // Suffix tables: C starts with a gap, D unconstrained.
  for (let j = 0; j <= k; j++) {
    C[j * W + L] = j === k ? 0 : LS_INF;
    D[j * W + L] = C[j * W + L];
  }
  for (let i = L - 1; i >= 0; i--) {
    C[k * W + i] = C[k * W + i + 1] + emptyCost(i);
    D[k * W + i] = C[k * W + i];
    for (let j = k - 1; j >= 0; j--) {
      const nxt = C[j * W + i + 1] < D[j * W + i + 1] ? C[j * W + i + 1] : D[j * W + i + 1];
      C[j * W + i] = nxt >= LS_INF ? LS_INF : nxt + emptyCost(i);
      let d = C[j * W + i];
      const len = clue[j];
      if (i + len <= L) {
        const after = C[(j + 1) * W + i + len];
        if (after < LS_INF) {
          const v = fillCost(i, i + len) + after;
          if (v < d) d = v;
        }
      }
      D[j * W + i] = d;
    }
  }
  for (let c = 0; c < L; c++) {
    costE[c] = LS_INF;
    costF[c] = LS_INF;
    // Forcing cell c empty also flips it when it is currently filled.
    const ownEmpty = vals[c] === FILLED ? 1 : 0;
    for (let j = 0; j <= k; j++) {
      const av = A[j * W + c];
      const dv = D[j * W + c + 1];
      if (av < LS_INF && dv < LS_INF) {
        const v = av + dv + ownEmpty;
        if (v < costE[c]) costE[c] = v;
      }
    }
  }
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      const bv = B[j * W + s];
      const cv = C[(j + 1) * W + s + len];
      if (bv >= LS_INF || cv >= LS_INF) continue;
      const v = bv + fillCost(s, s + len) + cv;
      for (let c = s; c < s + len; c++) if (v < costF[c]) costF[c] = v;
    }
  }
  return A[k * W + L];
}

// Verifies a fully assigned grid against every clue.
function gridSatisfies(puzzle, grid) {
  const { width, height, rows, cols } = puzzle;
  const line = new Int8Array(Math.max(width, height));
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) line[x] = grid[y * width + x];
    if (!lineConsistent(line.subarray(0, width), rows[y])) return false;
  }
  for (let x = 0; x < width; x++) {
    for (let y = 0; y < height; y++) line[y] = grid[y * width + x];
    if (!lineConsistent(line.subarray(0, height), cols[x])) return false;
  }
  return true;
}


function hash32(x) {
  x = Math.imul(x ^ (x >>> 16), 0x7feb352d);
  x = Math.imul(x ^ (x >>> 15), 0x846ca68b);
  x ^= x >>> 16;
  return (x >>> 0) / 4294967296;
}

function bestPlacement(wF, wE, clue, locked, isRow, fixed, L) {
  // locked: Int8Array values (UNKNOWN movable) along the line; fixed: the
  // locked values array. Returns { cost, place } with place an Int8Array
  // of FILLED/EMPTY, or null when no placement respects the locks.
  const k = clue.length;
  const W = L + 1;
  const INF = 1e15;
  const G = new Float64Array((k + 1) * W).fill(INF);
  const F = new Float64Array((k + 1) * W).fill(INF);
  const chG = new Int8Array((k + 1) * W).fill(-1);
  const chF = new Int32Array((k + 1) * W).fill(-1);
  const prefF = new Float64Array(W);
  const prefBad = new Int32Array(W);
  for (let i = 0; i < L; i++) {
    prefF[i + 1] = prefF[i] + wF[i];
    prefBad[i + 1] = prefBad[i] + (fixed[i] === EMPTY ? 1 : 0);
  }
  const allowEmpty = (i) => fixed[i] !== FILLED;
  G[0] = 0;
  for (let i = 1; i <= L; i++) {
    if (allowEmpty(i - 1)) {
      G[i] = G[i - 1] + wE[i - 1];
      chG[i] = 0;
    }
  }
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      // G: append an empty cell.
      if (allowEmpty(i - 1)) {
        const a = G[j * W + i - 1];
        const b = F[j * W + i - 1];
        const m = a < b ? a : b;
        if (m < INF) {
          G[j * W + i] = m + wE[i - 1];
          chG[j * W + i] = a <= b ? 0 : 1;
        }
      }
      // F: block j-1 ends at i-1.
      if (i >= len) {
        const s = i - len;
        const prev = G[(j - 1) * W + s];
        if (prev < INF && prefBad[i] - prefBad[s] === 0) {
          F[j * W + i] = prev + (prefF[i] - prefF[s]);
          chF[j * W + i] = s;
        }
      }
    }
  }
  const endG = G[k * W + L];
  const endF = F[k * W + L];
  if (endG >= INF && endF >= INF) return null;
  const place = new Int8Array(L);
  for (let i = 0; i < L; i++) place[i] = EMPTY;
  let j = k;
  let i = L;
  let inGap = endG <= endF;
  while (j > 0 || i > 0) {
    if (inGap) {
      if (i === 0) break;
      const ch = chG[j * W + i];
      if (ch < 0) return null;
      if (ch === 1) { i--; inGap = false; continue; }
      place[i - 1] = EMPTY;
      i--;
    } else {
      const s = chF[j * W + i];
      if (s < 0) return null;
      for (let c = s; c < i; c++) place[c] = FILLED;
      j--;
      i = s;
      inGap = true;
    }
  }
  return { cost: Math.min(endG, endF), place };
}

// ------------------------------------------------------- noisy sweep
//
// Large-neighbourhood search over whole-line placements: each move
// re-solves one line by DP against crossing-line costs perturbed by
// deterministic hash noise (temperature schedule, reheating cycles).
// True cost is tracked exactly; the best grid is kept and cycles restart
// from it. No clock, no Math.random: noise is a hash of (move, cell).

function noisySweep(puzzle, lockedGrid, moveBudget, cycles, noise0, noise1, seedBase) {
  // Returns { grid, cost }: solved grid when cost is 0, else the best
  // grid seen (for residual repair).
  const { width, height, rows, cols } = puzzle;
  const n = width * height;
  const rowTabs = [];
  const colTabs = [];
  for (let y = 0; y < height; y++) rowTabs.push(makeLineTab(width, rows[y].length));
  for (let x = 0; x < width; x++) colTabs.push(makeLineTab(height, cols[x].length));
  const colVals = new Int8Array(height);
  const rowCost = new Int32Array(height);
  const colCost = new Int32Array(width);
  const grid = new Int8Array(n);
  let totalCost = 0;
  const recomputeRow = (y) => {
    const t = computeLineTab(grid.subarray(y * width, (y + 1) * width), rows[y], rowTabs[y]);
    totalCost += t - rowCost[y];
    rowCost[y] = t;
  };
  const recomputeCol = (x) => {
    for (let y = 0; y < height; y++) colVals[y] = grid[y * width + x];
    const t = computeLineTab(colVals, cols[x], colTabs[x]);
    totalCost += t - colCost[x];
    colCost[x] = t;
  };
  const initGrid = () => {
    const line = new Int8Array(Math.max(width, height));
    for (let i = 0; i < n; i++) grid[i] = lockedGrid[i] === UNKNOWN ? EMPTY : lockedGrid[i];
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) line[x] = lockedGrid[y * width + x];
      const r = countLine(line.subarray(0, width), rows[y]);
      if (r.total <= 0) continue;
      for (let x = 0; x < width; x++) {
        const idx = y * width + x;
        if (lockedGrid[idx] === UNKNOWN) grid[idx] = r.fill[x] / r.total >= 0.5 ? FILLED : EMPTY;
      }
    }
  };
  initGrid();
  for (let y = 0; y < height; y++) recomputeRow(y);
  for (let x = 0; x < width; x++) recomputeCol(x);
  let bestCost = totalCost;
  const bestGrid = grid.slice();
  const wF = new Float64Array(Math.max(width, height));
  const wE = new Float64Array(Math.max(width, height));
  const fixed = new Int8Array(Math.max(width, height));
  const cycleLen = Math.max(50, Math.floor(moveBudget / cycles));
  // v3: reheat at the first sweep boundary at/after each cycle length.
  // (The old test, moves % cycleLen === 0 at a boundary, almost never
  // fired, so reheating was effectively dead.)
  let nextRestart = cycleLen;
  let moves = 0;
  const logN0 = Math.log(noise0);
  const logN1 = Math.log(noise1);
  while (moves < moveBudget) {
    if (totalCost === 0) {
      if (gridSatisfies(puzzle, grid)) return { grid: grid.slice(), cost: 0 };
      return { grid: bestGrid, cost: bestCost };
    }
    if (moves > 0 && moves >= nextRestart) {
      nextRestart += cycleLen;
      grid.set(bestGrid);
      totalCost = 0;
      rowCost.fill(0);
      colCost.fill(0);
      for (let y = 0; y < height; y++) recomputeRow(y);
      for (let x = 0; x < width; x++) recomputeCol(x);
    }
    const frac = (moves % cycleLen) / cycleLen;
    const noise = Math.exp(logN0 + (logN1 - logN0) * frac);
    // One row sweep + one column sweep.
    for (let y = 0; y < height && moves < moveBudget; y++) {
      if (rowCost[y] <= 0 && noise < 0.05) continue;
      for (let x = 0; x < width; x++) {
        const nz = (hash32((moves * 2654435761) ^ (x * 40503) ^ seedBase) - 0.5) * 2 * noise;
        wF[x] = colTabs[x].costF[y] - colCost[x] + nz;
        wE[x] = colTabs[x].costE[y] - colCost[x] - nz;
        fixed[x] = lockedGrid[y * width + x];
      }
      const bp = bestPlacement(wF, wE, rows[y], null, true, fixed, width);
      if (bp === null) continue;
      let anyChange = false;
      const changedCols = [];
      for (let x = 0; x < width; x++) {
        const idx = y * width + x;
        if (grid[idx] !== bp.place[x]) { grid[idx] = bp.place[x]; anyChange = true; changedCols.push(x); }
      }
      if (!anyChange) continue;
      recomputeRow(y);
      for (const x of changedCols) recomputeCol(x);
      moves++;
      if (totalCost < bestCost) {
        bestCost = totalCost;
        bestGrid.set(grid);
        if (bestCost === 0 && gridSatisfies(puzzle, grid)) return { grid: grid.slice(), cost: 0 };
      }
    }
    for (let x = 0; x < width && moves < moveBudget; x++) {
      if (colCost[x] <= 0 && noise < 0.05) continue;
      for (let y = 0; y < height; y++) {
        const nz = (hash32((moves * 2246822519) ^ (y * 3266489917) ^ seedBase) - 0.5) * 2 * noise;
        wF[y] = rowTabs[y].costF[x] - rowCost[y] + nz;
        wE[y] = rowTabs[y].costE[x] - rowCost[y] - nz;
        fixed[y] = lockedGrid[y * width + x];
      }
      const bp = bestPlacement(wF, wE, cols[x], null, false, fixed, height);
      if (bp === null) continue;
      let anyChange = false;
      const changedRows = [];
      for (let y = 0; y < height; y++) {
        const idx = y * width + x;
        if (grid[idx] !== bp.place[y]) { grid[idx] = bp.place[y]; anyChange = true; changedRows.push(y); }
      }
      if (!anyChange) continue;
      recomputeCol(x);
      for (const y of changedRows) recomputeRow(y);
      moves++;
      if (totalCost < bestCost) {
        bestCost = totalCost;
        bestGrid.set(grid);
        if (bestCost === 0 && gridSatisfies(puzzle, grid)) return { grid: grid.slice(), cost: 0 };
      }
    }
  }
  return { grid: bestGrid, cost: bestCost };
}

// ------------------------------------------------------------ driver

function main() {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(inputDir).sort();
  const puzzles = [];
  for (const id of ids) {
    try {
      const text = readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8');
      const puzzle = parsePuzzle(text);
      puzzles.push({ id, puzzle });
    } catch {
      // No parseable puzzle: leave no answer file for this id.
    }
  }
  // Placeholders first, so every instance has a format-valid answer even
  // if a later puzzle throws.
  for (const { id, puzzle } of puzzles) {
    mkdirSync(join(outputDir, id), { recursive: true });
    writeFileSync(join(outputDir, id, 'solution.txt'), blankText(puzzle));
  }
  // Smallest puzzles first: more of the set gets solved if work runs out.
  const order = [...puzzles].sort((a, b) => a.puzzle.width * a.puzzle.height - b.puzzle.width * b.puzzle.height);
  for (const { id, puzzle } of order) {
    try {
      const grid = solvePuzzle(puzzle);
      writeFileSync(join(outputDir, id, 'solution.txt'), gridText(puzzle, grid));
    } catch {
      // Placeholder from the first pass stands.
    }
  }
}

main();
