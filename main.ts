// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
// Written from scratch for this bounty. Two phases per instance:
//  1. exact line solving by a bit-parallel dynamic program over (block,
//     run-length) states, queue propagation to a fixed point, cell probing,
//     then deterministic depth-first search (the v1 solver: solves the small
//     and medium instances fast);
//  2. belief-propagation-guided search for the hard 60-70 tier, where line
//     solving alone forces ~0 of ~4,000 cells and every line has >= 10^4
//     placements: loopy belief propagation (sum-product over the row/column
//     factor graph, per-line forward-backward DP) gives every cell a
//     log-odds belief; the search branches on the strongest belief, likely
//     value first, and refreshes the beliefs at shallow depths so the
//     ordering tracks the decisions taken. No BP fix is ever committed:
//     every decision is an ordinary trail decision the search can undo.
//     Two variants run in sequence on a failure: A refreshes beliefs at
//     shallow depths only, B also refreshes every 25 levels (rescues
//     instances whose search descends ~1000 levels on stale beliefs, but
//     hurts others), with the work budget split A 1.0M / B 1.5M units.
// All budgets are counted in work units (line solves, probe trials, search
// nodes, line-marginal DP calls) -- the wall clock, environment and files
// outside /input /output /bot /tmp are never read, so two runs write
// byte-identical output.
//
// Usage (as the grader runs it): node /bot/main.ts
// Local practice: MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const GLOBAL_WORK_CAP = 11_000_000;
const PER_INSTANCE_MAX = 150_000;
/** Work cap for the BP-guided search phase of one instance. */
const BP_INSTANCE_MAX = 2_500_000;
/** Cap for the first BP variant (refresh at shallow depths only). */
const BP_CAP_A = 1_000_000;
/** Minimum budget left for the second BP variant after the first. */
const BP_MIN_B = 1_500_000;
/** Reserve kept for each instance still to come when sizing the BP cap. */
const BP_RESERVE_PER_REMAINING = 800_000;
/** BP sweeps at the root of a hard instance. */
const BP_ROOT_SWEEPS = 30;
/** BP sweeps when refreshing beliefs at a shallow search node. */
const BP_REFRESH_SWEEPS = 5;
/** Refresh beliefs at search depths up to this one. */
const BP_REFRESH_DEPTH = 6;
/** Also refresh beliefs at every multiple of this depth (keeps beliefs fresh
 * on the long descents of hard instances). */
const BP_REFRESH_EVERY = 25;
/** Damping for BP message updates (0 = replace, 1 = freeze). */
const BP_DAMP = 0.5;
/** Work units charged per line-marginal DP call (calibrated: one sweep over
 * ~130 lines costs ~25 ms, about 6,500 old-style units). */
const BP_UNIT_PER_CALL_SHIFT = 7;
/** Branch on a line only when it has at most this many placements. */
const SELECT_CAP = 8;
/** Cell-probe passes per node at the root. */
const PROBE_PASSES_ROOT = 6;
/** Cell-probe passes per node below the root. */
const PROBE_PASSES_DEEP = 3;
/** Full (all-cells) probe passes at depths up to this one. */
const PROBE_FULL_DEPTH = 1;
/** Abort a full probe pass after this many consecutive cells that force nothing. */
const ABORT_QUIET = 600;
/** Max trial cells per probe call below the root (0 = no cap). */
const TRIAL_CAP_DEEP = 400;

type Puzzle = {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
};

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

// ---------------------------------------------------------------------------
// Line state machine (same as the entry v1)
// ---------------------------------------------------------------------------

type LineMachine = {
  n: number;
  k: number;
  clue: number[];
  states: number[][];
  indexOf: Int32Array;
  fillTo: Int32Array;
  emptyTo: Int32Array;
  accepting: number[];
  /** Bit-parallel DP masks over the flat state layout (block, run) in order:
   * fill and block-close are both a +1 index step, empty-between-blocks is a stay.
   * Each mask is 4 uint32 words, bit i = state i (S <= 106 for n <= 70). */
  bitFillResult: number[];
  bitFillSource: number[];
  bitStay: number[];
  bitClose: number[];
  bitAccept: number[];
};

function buildMachine(clue: number[], n: number): LineMachine {
  const k = clue.length;
  const states: number[][] = [];
  const indexOf = new Int32Array((k + 1) * 128).fill(-1);
  const add = (b: number, r: number): number => {
    const id = b * 128 + r;
    if (indexOf[id] !== -1) return indexOf[id]!;
    indexOf[id] = states.length;
    states.push([b, r]);
    return states.length - 1;
  };
  add(0, 0);
  for (let b = 0; b < k; b++) {
    for (let r = 0; r <= clue[b]!; r++) add(b, r);
  }
  add(k, 0);
  const S = states.length;
  const fillTo = new Int32Array(S).fill(-1);
  const emptyTo = new Int32Array(S).fill(-1);
  for (let s = 0; s < S; s++) {
    const [b, r] = states[s]!;
    if (b < k && r < clue[b]!) fillTo[s] = indexOf[b * 128 + (r + 1)]!;
    if (r === 0) emptyTo[s] = s;
    else if (r === clue[b]!) emptyTo[s] = indexOf[(b + 1) * 128]!;
  }
  const accepting: number[] = [];
  if (k === 0) {
    accepting.push(indexOf[0]!);
  } else {
    accepting.push(indexOf[k * 128]!);
    const last = indexOf[(k - 1) * 128 + clue[k - 1]!]!;
    if (last !== accepting[0]) accepting.push(last);
  }
  // Bit masks over the flat state layout: states in order (0,0),(0,1)..(0,c0),
  // (1,0)..(1,c1),..,(k,0). Offsets: state (b,r) sits at off[b]+r.
  // Each mask is 4 uint32 words (bit i = state i).
  const off: number[] = [0];
  for (let b = 0; b < k; b++) off.push(off[b]! + clue[b]! + 1);
  const bitFillResult = [0, 0, 0, 0];
  const bitFillSource = [0, 0, 0, 0];
  const bitStay = [0, 0, 0, 0];
  const bitClose = [0, 0, 0, 0];
  const bitAccept = [0, 0, 0, 0];
  const setBit = (arr: number[], idx: number): void => { arr[idx >> 5]! |= (1 << (idx & 31)); };
  for (let b = 0; b < k; b++) {
    for (let r = 0; r <= clue[b]!; r++) {
      const idx = off[b]! + r;
      if (r >= 1) setBit(bitFillResult, idx);
      if (r < clue[b]!) setBit(bitFillSource, idx);
      if (r === 0) setBit(bitStay, idx);
      if (r === clue[b]! && clue[b]! > 0) setBit(bitClose, idx);
    }
  }
  setBit(bitStay, off[k]!); // (k,0) stays on empty
  setBit(bitAccept, off[k]!);
  if (k > 0) setBit(bitAccept, off[k - 1]! + clue[k - 1]!);
  return { n, k, clue, states, indexOf, fillTo, emptyTo, accepting, bitFillResult, bitFillSource, bitStay, bitClose, bitAccept };
}

type Work = { units: number };

/**
 * Exact line solve, bit-parallel over the state set (4 uint32 words).
 * Writes forced values into `out` (caller-owned, length n). Returns null on
 * contradiction, otherwise `out`. Charges 1 work unit. `fwd`/`bwd` are
 * caller-owned scratch Uint32Arrays, length (n + 1) * 4, reused across calls.
 */
function analyzeLine(m: LineMachine, cells: Int8Array, work: Work, fwd: Uint32Array, bwd: Uint32Array, out: Int8Array): Int8Array | null {
  work.units += 1;
  const n = m.n;
  const fr = m.bitFillResult;
  const fs = m.bitFillSource;
  const st = m.bitStay;
  const cl = m.bitClose;
  const ac = m.bitAccept;
  fwd[0] = 1; fwd[1] = 0; fwd[2] = 0; fwd[3] = 0;
  for (let i = 0; i < n; i++) {
    const b = i * 4;
    const nx = (i + 1) * 4;
    const s0 = fwd[b]!;
    const s1 = fwd[b + 1]!;
    const s2 = fwd[b + 2]!;
    const s3 = fwd[b + 3]!;
    const cell = cells[i]!;
    let r0 = 0;
    let r1 = 0;
    let r2 = 0;
    let r3 = 0;
    if (cell !== EMPTY) {
      r0 = (((s0 << 1) | 0) & fr[0]!) | 0;
      r1 = (((s1 << 1) | (s0 >>> 31)) & fr[1]!) | 0;
      r2 = (((s2 << 1) | (s1 >>> 31)) & fr[2]!) | 0;
      r3 = (((s3 << 1) | (s2 >>> 31)) & fr[3]!) | 0;
    }
    if (cell !== FILLED) {
      r0 = (r0 | (s0 & st[0]!) | (((s0 & cl[0]!) << 1) | 0)) | 0;
      r1 = (r1 | (s1 & st[1]!) | (((s1 & cl[1]!) << 1) | ((s0 & cl[0]!) >>> 31))) | 0;
      r2 = (r2 | (s2 & st[2]!) | (((s2 & cl[2]!) << 1) | ((s1 & cl[1]!) >>> 31))) | 0;
      r3 = (r3 | (s3 & st[3]!) | (((s3 & cl[3]!) << 1) | ((s2 & cl[2]!) >>> 31))) | 0;
    }
    fwd[nx] = r0; fwd[nx + 1] = r1; fwd[nx + 2] = r2; fwd[nx + 3] = r3;
  }
  const e = n * 4;
  if (((fwd[e]! & ac[0]!) | (fwd[e + 1]! & ac[1]!) | (fwd[e + 2]! & ac[2]!) | (fwd[e + 3]! & ac[3]!)) === 0) return null;
  bwd[e] = ac[0]!; bwd[e + 1] = ac[1]!; bwd[e + 2] = ac[2]!; bwd[e + 3] = ac[3]!;
  for (let i = n - 1; i >= 0; i--) {
    const b = i * 4;
    const nx = (i + 1) * 4;
    const t0 = bwd[nx]!;
    const t1 = bwd[nx + 1]!;
    const t2 = bwd[nx + 2]!;
    const t3 = bwd[nx + 3]!;
    const cell = cells[i]!;
    let r0 = 0;
    let r1 = 0;
    let r2 = 0;
    let r3 = 0;
    if (cell !== EMPTY) {
      r0 = (((t0 >>> 1) | (t1 << 31)) & fs[0]!) | 0;
      r1 = (((t1 >>> 1) | (t2 << 31)) & fs[1]!) | 0;
      r2 = (((t2 >>> 1) | (t3 << 31)) & fs[2]!) | 0;
      r3 = ((t3 >>> 1) & fs[3]!) | 0;
    }
    if (cell !== FILLED) {
      r0 = (r0 | (t0 & st[0]!) | ((((t0 >>> 1) | (t1 << 31)) & cl[0]!) | 0)) | 0;
      r1 = (r1 | (t1 & st[1]!) | ((((t1 >>> 1) | (t2 << 31)) & cl[1]!) | 0)) | 0;
      r2 = (r2 | (t2 & st[2]!) | ((((t2 >>> 1) | (t3 << 31)) & cl[2]!) | 0)) | 0;
      r3 = (r3 | (t3 & st[3]!) | (((t3 >>> 1) & cl[3]!) | 0)) | 0;
    }
    bwd[b] = r0; bwd[b + 1] = r1; bwd[b + 2] = r2; bwd[b + 3] = r3;
  }
  for (let i = 0; i < n; i++) {
    const cell = cells[i]!;
    if (cell !== UNKNOWN) { out[i] = cell; continue; }
    const b = i * 4;
    const nx = (i + 1) * 4;
    const s0 = fwd[b]!;
    const s1 = fwd[b + 1]!;
    const s2 = fwd[b + 2]!;
    const s3 = fwd[b + 3]!;
    const t0 = bwd[nx]!;
    const t1 = bwd[nx + 1]!;
    const t2 = bwd[nx + 2]!;
    const t3 = bwd[nx + 3]!;
    const canFill = (((((s0 << 1) | 0) & fr[0]! & t0) | (((s1 << 1) | (s0 >>> 31)) & fr[1]! & t1) | (((s2 << 1) | (s1 >>> 31)) & fr[2]! & t2) | (((s3 << 1) | (s2 >>> 31)) & fr[3]! & t3)) !== 0);
    const canEmpty = (((((s0 & st[0]!) | (((s0 & cl[0]!) << 1) | 0)) & t0) | (((s1 & st[1]!) | (((s1 & cl[1]!) << 1) | ((s0 & cl[0]!) >>> 31))) & t1) | (((s2 & st[2]!) | (((s2 & cl[2]!) << 1) | ((s1 & cl[1]!) >>> 31))) & t2) | (((s3 & st[3]!) | (((s3 & cl[3]!) << 1) | ((s2 & cl[2]!) >>> 31))) & t3)) !== 0);
    if (!canFill && !canEmpty) return null;
    if (canFill && !canEmpty) out[i] = FILLED;
    else if (canEmpty && !canFill) out[i] = EMPTY;
    else out[i] = UNKNOWN;
  }
  return out;
}

/** Enumerate a line's placements, deterministic order, filled first. */
function enumeratePlacements(
  m: LineMachine,
  cells: Int8Array,
  cap: number,
  work: Work,
): { placements: Int8Array[]; capped: boolean } {
  const placements: Int8Array[] = [];
  const cur = new Int8Array(m.n);
  const walk = (i: number, s: number): boolean => {
    if (placements.length >= cap) return true;
    if (i === m.n) {
      if (m.accepting.includes(s)) {
        placements.push(cur.slice());
        work.units += 1;
        if (placements.length >= cap) return true;
      }
      return false;
    }
    const cell = cells[i]!;
    if (cell !== EMPTY) {
      const t = m.fillTo[s]!;
      if (t !== -1) {
        cur[i] = FILLED;
        if (walk(i + 1, t)) return true;
      }
    }
    if (cell !== FILLED) {
      const t = m.emptyTo[s]!;
      if (t !== -1) {
        cur[i] = EMPTY;
        if (walk(i + 1, t)) return true;
      }
    }
    cur[i] = UNKNOWN;
    return false;
  };
  const capped = walk(0, m.indexOf[0]!);
  return { placements, capped };
}

const BP_EPS = 1e-9;
function bpClamp(p: number): number {
  return p < BP_EPS ? BP_EPS : p > 1 - BP_EPS ? 1 - BP_EPS : p;
}
function bpSigmoid(l: number): number {
  const c = l < -40 ? -40 : l > 40 ? 40 : l;
  return 1 / (1 + Math.exp(-c));
}

/**
 * P(cell i filled) for one line, given per-cell weights wF/wE (length n):
 * forward-backward over the line's state machine in probability domain
 * (n <= 70, so plain doubles never underflow). Charges work units.
 * `out` is caller-owned scratch, length n.
 */
function lineMarginals(
  m: LineMachine, cells: Int8Array, wF: Float64Array, wE: Float64Array,
  alpha: Float64Array, beta: Float64Array, out: Float64Array, work: Work,
): Float64Array {
  work.units += Math.max(1, (m.n * m.states.length) >> BP_UNIT_PER_CALL_SHIFT);
  const n = m.n;
  const S = m.states.length;
  const s0 = m.indexOf[0]!;
  for (let s = 0; s < S; s++) alpha[s] = 0;
  alpha[s0] = 1;
  for (let i = 0; i < n; i++) {
    const base = i * S;
    const nxt = (i + 1) * S;
    for (let s = 0; s < S; s++) alpha[nxt + s] = 0;
    for (let s = 0; s < S; s++) {
      const a = alpha[base + s]!;
      if (a === 0) continue;
      if (cells[i] !== EMPTY) {
        const t = m.fillTo[s]!;
        if (t !== -1) alpha[nxt + t] = alpha[nxt + t]! + a * wF[i]!;
      }
      if (cells[i] !== FILLED) {
        const t = m.emptyTo[s]!;
        if (t !== -1) alpha[nxt + t] = alpha[nxt + t]! + a * wE[i]!;
      }
    }
  }
  const bEnd = n * S;
  for (let s = 0; s < S; s++) beta[bEnd + s] = 0;
  for (const a of m.accepting) beta[bEnd + a] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const base = i * S;
    const nxt = (i + 1) * S;
    for (let s = 0; s < S; s++) {
      let v = 0;
      if (cells[i] !== EMPTY) {
        const t = m.fillTo[s]!;
        if (t !== -1) v += wF[i]! * beta[nxt + t]!;
      }
      if (cells[i] !== FILLED) {
        const t = m.emptyTo[s]!;
        if (t !== -1) v += wE[i]! * beta[nxt + t]!;
      }
      beta[base + s] = v;
    }
  }
  for (let i = 0; i < n; i++) {
    const base = i * S;
    const nxt = (i + 1) * S;
    let pf = 0;
    let pe = 0;
    for (let s = 0; s < S; s++) {
      const a = alpha[base + s]!;
      if (a === 0) continue;
      if (cells[i] !== EMPTY) {
        const t = m.fillTo[s]!;
        if (t !== -1) pf += a * wF[i]! * beta[nxt + t]!;
      }
      if (cells[i] !== FILLED) {
        const t = m.emptyTo[s]!;
        if (t !== -1) pe += a * wE[i]! * beta[nxt + t]!;
      }
    }
    const tot = pf + pe;
    out[i] = tot > 0 ? pf / tot : cells[i] === FILLED ? 1 : cells[i] === EMPTY ? 0 : 0.5;
  }
  return out;
}

/**
 * One belief-propagation sweep over the working grid: every row factor updates
 * its messages from the current column messages, then every column factor from
 * the (just updated) row messages (Gauss-Seidel). Messages are log-odds;
 * updates are damped, and the target cell's own incoming weight is divided
 * out of its marginal (cavity message). Returns the largest |log-odds change|,
 * or -1 when the work budget ran out mid-sweep.
 */
function bpSweep(sv: Solver, grid: Int8Array): number {
  const { p } = sv;
  const w = p.width;
  const h = p.height;
  let maxDelta = 0;
  for (let y = 0; y < h; y++) {
    if (sv.work.units > sv.budgetLeft) return -1;
    for (let x = 0; x < w; x++) {
      const idx = y * w + x;
      if (grid[idx] === FILLED) { sv.wF[x] = 1; sv.wE[x] = BP_EPS; }
      else if (grid[idx] === EMPTY) { sv.wF[x] = BP_EPS; sv.wE[x] = 1; }
      else {
        const pc = bpSigmoid(sv.colMsg[idx]!);
        sv.wF[x] = bpClamp(pc);
        sv.wE[x] = 1 - sv.wF[x]!;
      }
    }
    const marg = lineMarginals(sv.rowMachines[y]!, grid.subarray(y * w, (y + 1) * w), sv.wF, sv.wE, sv.alphaF, sv.betaF, sv.margOut, sv.work);
    for (let x = 0; x < w; x++) {
      const idx = y * w + x;
      if (grid[idx] !== UNKNOWN) continue;
      const pf = bpClamp(marg[x]!) / sv.wF[x]!;
      const pe = (1 - bpClamp(marg[x]!)) / sv.wE[x]!;
      const loNew = Math.log(pf / pe);
      const old = sv.rowMsg[idx]!;
      const lo = BP_DAMP * old + (1 - BP_DAMP) * loNew;
      sv.rowMsg[idx] = lo;
      const d = lo - old;
      if (d < 0 ? -d > maxDelta : d > maxDelta) maxDelta = d < 0 ? -d : d;
    }
  }
  for (let x = 0; x < w; x++) {
    if (sv.work.units > sv.budgetLeft) return -1;
    for (let y = 0; y < h; y++) {
      sv.colScratch[y] = grid[y * w + x]!;
      const idx = y * w + x;
      if (grid[idx] === FILLED) { sv.wF[y] = 1; sv.wE[y] = BP_EPS; }
      else if (grid[idx] === EMPTY) { sv.wF[y] = BP_EPS; sv.wE[y] = 1; }
      else {
        const pr = bpSigmoid(sv.rowMsg[idx]!);
        sv.wF[y] = bpClamp(pr);
        sv.wE[y] = 1 - sv.wF[y]!;
      }
    }
    const marg = lineMarginals(sv.colMachines[x]!, sv.colScratch, sv.wF, sv.wE, sv.alphaF, sv.betaF, sv.margOut, sv.work);
    for (let y = 0; y < h; y++) {
      const idx = y * w + x;
      if (grid[idx] !== UNKNOWN) continue;
      const pf = bpClamp(marg[y]!) / sv.wF[y]!;
      const pe = (1 - bpClamp(marg[y]!)) / sv.wE[y]!;
      const loNew = Math.log(pf / pe);
      const old = sv.colMsg[idx]!;
      const lo = BP_DAMP * old + (1 - BP_DAMP) * loNew;
      sv.colMsg[idx] = lo;
      const d = lo - old;
      if (d < 0 ? -d > maxDelta : d > maxDelta) maxDelta = d < 0 ? -d : d;
    }
  }
  return maxDelta;
}

// ---------------------------------------------------------------------------
// Solver state: one working grid, a set-trail for backtracking, reused scratch.
// ---------------------------------------------------------------------------

type Solver = {
  p: Puzzle;
  rowMachines: LineMachine[];
  colMachines: LineMachine[];
  colScratch: Int8Array;
  lineOut: Int8Array;
  /** Bit-parallel DP scratch: 4-word state sets, length (maxLine + 1) * 4. */
  fwdB: Uint32Array;
  bwdB: Uint32Array;
  /** Deterministic spread order of cell indices for probing. */
  probeOrder: Int32Array;
  work: Work;
  budgetLeft: number;
  /** Current unknown count of the working grid. */
  unknown: number;
  /** Trail of grid sets: parallel arrays, trailLen entries live. */
  trailIdx: Int32Array;
  trailOld: Int8Array;
  trailLen: number;
  /** Reused propagation queue (line ids) and in-queue flags. */
  queue: Int32Array;
  qIn: Uint8Array;
  /** Probe intersection stamps, indexed by cell. */
  stamp: Int32Array;
  stampVal: Int8Array;
  stampId: number;
  /** Touched-line stamps for deep probing, indexed by line id. */
  lineStamp: Int32Array;
  lineStampId: number;
  /** Probe capture scratch: changed cells of trial F / E. */
  capFIdx: Int32Array;
  capFVal: Int8Array;
  capEIdx: Int32Array;
  capEVal: Int8Array;
  /** Belief-propagation state (log-odds factor->variable messages). */
  rowMsg: Float64Array;
  colMsg: Float64Array;
  /** BP forward/backward scratch: (maxLine + 1) * maxStates doubles. */
  alphaF: Float64Array;
  betaF: Float64Array;
  /** BP per-cell weights scratch (length maxLine). */
  wF: Float64Array;
  wE: Float64Array;
  /** BP marginal output scratch (length maxLine). */
  margOut: Float64Array;
};

type Status = 'solved' | 'stuck' | 'contradiction' | 'budget';

/** Set a grid cell, recording the old value on the trail. Only call on UNKNOWN cells. */
function setCell(sv: Solver, grid: Int8Array, idx: number, val: number): void {
  const old = grid[idx]!;
  if (old === val) return;
  sv.trailIdx[sv.trailLen] = idx;
  sv.trailOld[sv.trailLen] = old;
  sv.trailLen++;
  grid[idx] = val;
  if (old === UNKNOWN) sv.unknown--;
}

/** Revert the trail to `mark` entries, restoring the grid and unknown count. */
function revertTo(sv: Solver, grid: Int8Array, mark: number, savedUnknown: number): void {
  for (let i = sv.trailLen - 1; i >= mark; i--) {
    grid[sv.trailIdx[i]!] = sv.trailOld[i]!;
  }
  sv.trailLen = mark;
  sv.unknown = savedUnknown;
}

function unknownsIn(cells: Int8Array): number {
  let n = 0;
  for (let i = 0; i < cells.length; i++) if (cells[i] === UNKNOWN) n++;
  return n;
}

/**
 * Propagate the working grid to a fixed point, recording every set on the trail.
 * `seeds` are the lines carrying new information; null seeds every line.
 */
function propagate(sv: Solver, grid: Int8Array, seeds: number[] | null): Status {
  const { p } = sv;
  const w = p.width;
  const h = p.height;
  const totalLines = w + h;
  const queue = sv.queue;
  const inQueue = sv.qIn;
  inQueue.fill(0, 0, totalLines);
  let head = 0;
  let len = 0;
  const enqueue = (line: number): void => {
    if (inQueue[line] === 0) { inQueue[line] = 1; queue[len++] = line; }
  };
  if (seeds === null) {
    for (let l = 0; l < totalLines; l++) enqueue(l);
  } else {
    for (const l of seeds) enqueue(l);
  }
  while (head < len) {
    if (sv.work.units > sv.budgetLeft) return 'budget';
    const line = queue[head++]!;
    inQueue[line] = 0;
    if (line < h) {
      const y = line;
      const cells = grid.subarray(y * w, (y + 1) * w);
      const forced = analyzeLine(sv.rowMachines[y]!, cells, sv.work, sv.fwdB, sv.bwdB, sv.lineOut);
      if (forced === null) return 'contradiction';
      for (let x = 0; x < w; x++) {
        if (cells[x] === UNKNOWN && forced[x] !== UNKNOWN) {
          setCell(sv, grid, y * w + x, forced[x]!);
          enqueue(h + x);
        }
      }
    } else {
      const x = line - h;
      const cells = sv.colScratch;
      for (let y = 0; y < h; y++) cells[y] = grid[y * w + x]!;
      const forced = analyzeLine(sv.colMachines[x]!, cells, sv.work, sv.fwdB, sv.bwdB, sv.lineOut);
      if (forced === null) return 'contradiction';
      for (let y = 0; y < h; y++) {
        if (cells[y] === UNKNOWN && forced[y] !== UNKNOWN) {
          setCell(sv, grid, y * w + x, forced[y]!);
          enqueue(y);
        }
      }
    }
  }
  return sv.unknown === 0 ? 'solved' : 'stuck';
}

const BUDGET_OUT = Symbol('budget-out');

type ProbeResult = {
  status: Status;
  forced: number;
  bestCell: number;
  bestFilledFirst: boolean;
};

/**
 * Cell probing on the working grid. For each trial cell, both values are tried
 * (set + propagate on the trail, then reverted). A contradicting value forces
 * the other (plus every cell the surviving trial forced); when both survive,
 * the cells both trials agree on are forced. Repeats to a fixpoint.
 * `lines` (when given) restricts the probe to unknown cells in those lines;
 * null probes every unknown cell. `maxPasses` bounds the fixpoint loop.
 * `trialCap` bounds the trial cells per pass (0 = no cap); a spread subset
 * is taken when the list is longer. The best branch candidate (most
 * propagation in both trials) is reported.
 */
function cellProbe(sv: Solver, grid: Int8Array, lines: Int32Array | null, maxPasses: number, trialCap: number): ProbeResult {
  const { p } = sv;
  const w = p.width;
  const h = p.height;
  const N = w * h;
  let forcedTotal = 0;
  let bestCell = -1;
  let bestFilledFirst = true;
  let bestScore = -1;
  let bestTotal = -1;

  // Trial list scratch, rebuilt per pass.
  const trialList = new Int32Array(N);
  for (let pass = 0; pass < maxPasses; pass++) {
    if (sv.work.units > sv.budgetLeft) return { status: 'budget', forced: forcedTotal, bestCell, bestFilledFirst };
    // Build the list of unknown cells to trial this pass.
    let tLen = 0;
    if (lines === null) {
      // Spread order: the first cells trialed cover the whole grid, so a
      // dead probe is detected early and an igniting one is not missed.
      for (let i = 0; i < N; i++) {
        const cell = sv.probeOrder[i]!;
        if (grid[cell] === UNKNOWN) trialList[tLen++] = cell;
      }
    } else {
      // Lines are stamped with sv.lineStampId; collect their unknown cells.
      const seenRow = new Uint8Array(h);
      const seenCol = new Uint8Array(w);
      for (let li = 0; li < lines.length; li++) {
        const line = lines[li]!;
        if (line < h) {
          if (seenRow[line] === 1) continue;
          seenRow[line] = 1;
          for (let x = 0; x < w; x++) if (grid[line * w + x] === UNKNOWN) trialList[tLen++] = line * w + x;
        } else {
          const x = line - h;
          if (seenCol[x] === 1) continue;
          seenCol[x] = 1;
          for (let y = 0; y < h; y++) if (grid[y * w + x] === UNKNOWN) trialList[tLen++] = y * w + x;
        }
      }
    }
    if (tLen === 0) break;
    // Cap the trial cells: a spread subset, so a deep node's probe stays cheap.
    if (trialCap > 0 && tLen > trialCap) {
      const step = tLen / trialCap;
      let w = 0;
      for (let i = 0; i < trialCap; i++) trialList[w++] = trialList[Math.floor(i * step)]!;
      tLen = w;
    }
    let passForced = 0;
    let quiet = 0; // consecutive trialed cells that forced nothing (full probe only)
    // Lines forced during this pass, for the next pass's frontier.
    const newLines: number[] = [];
    const markLine = (line: number): void => {
      if (sv.lineStamp[line] !== sv.lineStampId) {
        sv.lineStamp[line] = sv.lineStampId;
        newLines.push(line);
      }
    };
    for (let ti = 0; ti < tLen; ti++) {
      const cell = trialList[ti]!;
      if (grid[cell] !== UNKNOWN) continue;
      if (sv.work.units > sv.budgetLeft) return { status: 'budget', forced: forcedTotal, bestCell, bestFilledFirst };
      const pfBefore = passForced;
      const y = (cell / w) | 0;
      const x = cell % w;
      const seeds = [y, h + x];
      // Trial FILLED.
      sv.work.units += 1;
      let mark = sv.trailLen;
      let savedUnknown = sv.unknown;
      setCell(sv, grid, cell, FILLED);
      const stF = propagate(sv, grid, seeds);
      if (stF === 'solved') {
        // The trial itself is the solution: leave it in place, do not revert.
        return { status: 'solved', forced: forcedTotal, bestCell, bestFilledFirst };
      }
      let capFLen = 0;
      if (stF !== 'contradiction') {
        for (let i = mark; i < sv.trailLen; i++) {
          const idx = sv.trailIdx[i]!;
          sv.capFIdx[capFLen] = idx;
          sv.capFVal[capFLen] = grid[idx]!;
          capFLen++;
        }
      }
      revertTo(sv, grid, mark, savedUnknown);
      // Trial EMPTY.
      sv.work.units += 1;
      mark = sv.trailLen;
      savedUnknown = sv.unknown;
      setCell(sv, grid, cell, EMPTY);
      const stE = propagate(sv, grid, seeds);
      if (stE === 'solved') {
        return { status: 'solved', forced: forcedTotal, bestCell, bestFilledFirst };
      }
      let capELen = 0;
      if (stE !== 'contradiction') {
        for (let i = mark; i < sv.trailLen; i++) {
          const idx = sv.trailIdx[i]!;
          sv.capEIdx[capELen] = idx;
          sv.capEVal[capELen] = grid[idx]!;
          capELen++;
        }
      }
      revertTo(sv, grid, mark, savedUnknown);
      if (stF === 'contradiction' && stE === 'contradiction') {
        return { status: 'contradiction', forced: forcedTotal, bestCell, bestFilledFirst };
      }
      if (stF === 'contradiction' || stE === 'contradiction') {
        // The surviving trial's forced cells are all implied: apply them.
        const survIdx = stF === 'contradiction' ? sv.capEIdx : sv.capFIdx;
        const survVal = stF === 'contradiction' ? sv.capEVal : sv.capFVal;
        const survLen = stF === 'contradiction' ? capELen : capFLen;
        const value = stF === 'contradiction' ? EMPTY : FILLED;
        for (let i = 0; i < survLen; i++) {
          const idx = survIdx[i]!;
          if (grid[idx] === UNKNOWN) {
            setCell(sv, grid, idx, survVal[i]!);
            passForced++;
            markLine((idx / w) | 0);
            markLine(h + (idx % w));
          }
        }
        // The branch cell itself is in the survivor's list; make sure it is set.
        if (grid[cell] === UNKNOWN) {
          setCell(sv, grid, cell, value);
          passForced++;
        }
      } else {
        // Both survive: intersect the changed cells.
        const forcedF = capFLen > 0 ? capFLen - 1 : 0; // exclude the branch cell
        const forcedE = capELen > 0 ? capELen - 1 : 0;
        const score = Math.min(forcedF, forcedE);
        const total = forcedF + forcedE;
        if (score > bestScore || (score === bestScore && total > bestTotal)) {
          bestScore = score;
          bestTotal = total;
          bestCell = cell;
          bestFilledFirst = forcedF >= forcedE;
        }
        sv.stampId++;
        const sid = sv.stampId;
        for (let i = 0; i < capELen; i++) {
          sv.stamp[sv.capEIdx[i]!] = sid;
          sv.stampVal[sv.capEIdx[i]!] = sv.capEVal[i]!;
        }
        for (let i = 0; i < capFLen; i++) {
          const idx = sv.capFIdx[i]!;
          if (sv.stamp[idx] === sid && sv.stampVal[idx] === sv.capFVal[i]! && grid[idx] === UNKNOWN) {
            setCell(sv, grid, idx, sv.capFVal[i]!);
            passForced++;
            markLine((idx / w) | 0);
            markLine(h + (idx % w));
          }
        }
      }
      // A full probe that stops finding forced cells is dead: abort the pass
      // instead of trialing the remaining thousands of cells for nothing.
      if (lines === null) {
        if (passForced === pfBefore) {
          quiet++;
          if (quiet > ABORT_QUIET) break;
        } else {
          quiet = 0;
        }
      }
    }
    forcedTotal += passForced;
    // Fixpoint the main grid after this pass's forced cells.
    if (passForced > 0) {
      const st = propagate(sv, grid, null);
      if (st === 'solved') return { status: 'solved', forced: forcedTotal, bestCell, bestFilledFirst };
      if (st === 'contradiction') return { status: 'contradiction', forced: forcedTotal, bestCell, bestFilledFirst };
      if (st === 'budget') return { status: 'budget', forced: forcedTotal, bestCell, bestFilledFirst };
      if (sv.unknown === 0) return { status: 'solved', forced: forcedTotal, bestCell, bestFilledFirst };
    }
    if (passForced === 0) break;
    // Next pass: if probing a restricted frontier, expand it with new lines.
    if (lines !== null) {
      const expanded = new Int32Array(lines.length + newLines.length);
      expanded.set(lines, 0);
      for (let i = 0; i < newLines.length; i++) expanded[lines.length + i] = newLines[i]!;
      lines = expanded;
    }
  }
  return { status: 'stuck', forced: forcedTotal, bestCell, bestFilledFirst };
}

/** First unknown cell of the line (row or column) with the fewest unknowns. */
function branchCell(p: Puzzle, grid: Int8Array): number {
  const w = p.width;
  const h = p.height;
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < h; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < w; x++) if (grid[y * w + x] === UNKNOWN) {
      n++;
      if (first < 0) first = y * w + x;
    }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  for (let x = 0; x < w; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < h; y++) if (grid[y * w + x] === UNKNOWN) {
      n++;
      if (first < 0) first = y * w + x;
    }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  return best;
}

/**
 * Depth-first search on the single working grid with trail backtracking.
 * Returns the working grid when solved, null when this branch has no solution,
 * or BUDGET_OUT when the work budget ran out.
 */
function search(sv: Solver, grid: Int8Array, seeds: number[] | null, depth: number): Int8Array | null | typeof BUDGET_OUT {
  sv.work.units += 1;
  if (sv.work.units > sv.budgetLeft) return BUDGET_OUT;
  const { p } = sv;
  const w = p.width;
  const h = p.height;
  const mark = sv.trailLen;
  const savedUnknown = sv.unknown;
  let status = propagate(sv, grid, seeds);
  if (status === 'contradiction') { revertTo(sv, grid, mark, savedUnknown); return null; }
  if (status === 'budget') { revertTo(sv, grid, mark, savedUnknown); return BUDGET_OUT; }
  if (status === 'solved') return grid;
  // Cell probing: full at shallow depths, restricted to touched lines deeper.
  let probeLines: Int32Array | null = null;
  if (depth > PROBE_FULL_DEPTH) {
    // Lines touched by this node's propagation (trail entries since mark).
    sv.lineStampId++;
    const lid = sv.lineStampId;
    const touched: number[] = [];
    for (let i = mark; i < sv.trailLen; i++) {
      const idx = sv.trailIdx[i]!;
      const r = (idx / w) | 0;
      const c = idx % w;
      if (sv.lineStamp[r] !== lid) { sv.lineStamp[r] = lid; touched.push(r); }
      if (sv.lineStamp[h + c] !== lid) { sv.lineStamp[h + c] = lid; touched.push(h + c); }
    }
    probeLines = new Int32Array(touched);
  }
  const pr = cellProbe(sv, grid, probeLines, depth === 0 ? PROBE_PASSES_ROOT : PROBE_PASSES_DEEP, depth === 0 ? 0 : TRIAL_CAP_DEEP);
  if (pr.status === 'solved') return grid;
  if (pr.status === 'contradiction') { revertTo(sv, grid, mark, savedUnknown); return null; }
  if (pr.status === 'budget') { revertTo(sv, grid, mark, savedUnknown); return BUDGET_OUT; }
  if (sv.unknown === 0) return grid;
  // Pick the most constrained unsolved line: fewest placements (> 1).
  let bestLine = -1;
  let bestPlacements: Int8Array[] | null = null;
  let bestCount = Infinity;
  for (let y = 0; y < h; y++) {
    const cells = grid.subarray(y * w, (y + 1) * w);
    if (unknownsIn(cells) === 0) continue;
    const { placements, capped } = enumeratePlacements(sv.rowMachines[y]!, cells, SELECT_CAP + 1, sv.work);
    if (placements.length === 0) { revertTo(sv, grid, mark, savedUnknown); return null; }
    if (capped) continue;
    if (placements.length < bestCount) {
      bestCount = placements.length;
      bestLine = y;
      bestPlacements = placements;
      if (bestCount === 2) break;
    }
  }
  if (bestLine === -1) {
    for (let x = 0; x < w; x++) {
      const cells = sv.colScratch;
      for (let y = 0; y < h; y++) cells[y] = grid[y * w + x]!;
      if (unknownsIn(cells) === 0) continue;
      const { placements, capped } = enumeratePlacements(sv.colMachines[x]!, cells, SELECT_CAP + 1, sv.work);
      if (placements.length === 0) { revertTo(sv, grid, mark, savedUnknown); return null; }
      if (capped) continue;
      if (placements.length < bestCount) {
        bestCount = placements.length;
        bestLine = h + x;
        bestPlacements = placements;
        if (bestCount === 2) break;
      }
    }
  }
  if (bestLine !== -1 && bestPlacements !== null) {
    // Branch over the chosen line's placements, trail-based.
    if (bestLine < h) {
      const y = bestLine;
      const colSeeds: number[] = [];
      for (let x = 0; x < w; x++) colSeeds.push(h + x);
      for (const placement of bestPlacements) {
        const m2 = sv.trailLen;
        const u2 = sv.unknown;
        for (let x = 0; x < w; x++) if (grid[y * w + x] === UNKNOWN) setCell(sv, grid, y * w + x, placement[x]!);
        const r = search(sv, grid, colSeeds, depth + 1);
        if (r !== null) return r;
        revertTo(sv, grid, m2, u2);
      }
    } else {
      const x = bestLine - h;
      const rowSeeds: number[] = [];
      for (let y = 0; y < h; y++) rowSeeds.push(y);
      for (const placement of bestPlacements) {
        const m2 = sv.trailLen;
        const u2 = sv.unknown;
        for (let y = 0; y < h; y++) if (grid[y * w + x] === UNKNOWN) setCell(sv, grid, y * w + x, placement[y]!);
        const r = search(sv, grid, rowSeeds, depth + 1);
        if (r !== null) return r;
        revertTo(sv, grid, m2, u2);
      }
    }
    revertTo(sv, grid, mark, savedUnknown);
    return null;
  }
  // No line is branchable: branch on a single cell — the probe's best
  // candidate when it has one, else the first unknown of the shortest line.
  let cell = pr.bestCell;
  let filledFirst = pr.bestFilledFirst;
  if (cell === -1 || grid[cell] !== UNKNOWN) {
    cell = branchCell(p, grid);
    filledFirst = true;
  }
  if (cell === -1) { revertTo(sv, grid, mark, savedUnknown); return null; }
  const cy = (cell / w) | 0;
  const cx = cell % w;
  const values = filledFirst ? [FILLED, EMPTY] : [EMPTY, FILLED];
  for (const value of values) {
    const m2 = sv.trailLen;
    const u2 = sv.unknown;
    setCell(sv, grid, cell, value);
    const r = search(sv, grid, [cy, h + cx], depth + 1);
    if (r !== null) return r;
    revertTo(sv, grid, m2, u2);
  }
  revertTo(sv, grid, mark, savedUnknown);
  return null;
}

/**
 * Belief-propagation-guided depth-first search. At the root, BP runs to give
 * every cell a combined log-odds belief; the search branches on the unknown
 * cell with the strongest belief, likely value first. At shallow depths the
 * beliefs are refreshed (warm-started sweeps on the current grid) so the
 * ordering tracks the decisions taken; refreshes are scoped to the subtree
 * (messages saved and restored). Unlike decimation, no BP fix is ever
 * committed: every decision is an ordinary trail decision the search can undo.
 * Returns the working grid when solved, null when this branch has no solution,
 * or BUDGET_OUT when the work budget ran out.
 */
function searchBP(sv: Solver, grid: Int8Array, seeds: number[] | null, depth: number, periodic: number): Int8Array | null | typeof BUDGET_OUT {
  sv.work.units += 1;
  if (sv.work.units > sv.budgetLeft) return BUDGET_OUT;
  const { p } = sv;
  const w = p.width;
  const h = p.height;
  const mark = sv.trailLen;
  const savedUnknown = sv.unknown;
  const status = propagate(sv, grid, seeds);
  if (status === 'contradiction') { revertTo(sv, grid, mark, savedUnknown); return null; }
  if (status === 'budget') { revertTo(sv, grid, mark, savedUnknown); return BUDGET_OUT; }
  if (status === 'solved') return grid;
  // Beliefs: root run at depth 0, refresh at shallow depths and every
  // BP_REFRESH_EVERY levels below that.
  let savedR: Float64Array | null = null;
  let savedC: Float64Array | null = null;
  if (depth === 0) {
    for (let s = 0; s < BP_ROOT_SWEEPS; s++) {
      const d = bpSweep(sv, grid);
      if (d < 0) { revertTo(sv, grid, mark, savedUnknown); return BUDGET_OUT; }
      if (d < 0.01) break;
    }
  } else if (depth <= BP_REFRESH_DEPTH || (periodic > 0 && depth % periodic === 0)) {
    savedR = sv.rowMsg.slice();
    savedC = sv.colMsg.slice();
    for (let s = 0; s < BP_REFRESH_SWEEPS; s++) {
      const d = bpSweep(sv, grid);
      if (d < 0) {
        sv.rowMsg.set(savedR);
        sv.colMsg.set(savedC);
        revertTo(sv, grid, mark, savedUnknown);
        return BUDGET_OUT;
      }
      if (d < 0.01) break;
    }
  }
  // Branch on the unknown cell with the strongest combined belief.
  let cell = -1;
  let bestAbs = -1;
  let bestVal = FILLED;
  for (let i = 0; i < w * h; i++) {
    if (grid[i] !== UNKNOWN) continue;
    const lo = sv.rowMsg[i]! + sv.colMsg[i]!;
    const a = lo < 0 ? -lo : lo;
    if (a > bestAbs) { bestAbs = a; cell = i; bestVal = lo >= 0 ? FILLED : EMPTY; }
  }
  if (cell === -1) {
    if (savedR !== null) {
      sv.rowMsg.set(savedR);
      sv.colMsg.set(savedC!);
    }
    revertTo(sv, grid, mark, savedUnknown);
    return null;
  }
  const cy = (cell / w) | 0;
  const cx = cell % w;
  const second = bestVal === FILLED ? EMPTY : FILLED;
  let result: Int8Array | null | typeof BUDGET_OUT = null;
  for (const value of [bestVal, second]) {
    const m2 = sv.trailLen;
    const u2 = sv.unknown;
    setCell(sv, grid, cell, value);
    result = searchBP(sv, grid, [cy, h + cx], depth + 1, periodic);
    if (result !== null) break;
    revertTo(sv, grid, m2, u2);
  }
  if (savedR !== null) {
    sv.rowMsg.set(savedR);
    sv.colMsg.set(savedC!);
  }
  if (result === null) revertTo(sv, grid, mark, savedUnknown);
  return result;
}

/** Solve one puzzle; always returns a grid (solved when possible). */
function solvePuzzle(p: Puzzle, work: Work, globalLeft: number, reserve: number): { grid: Int8Array; solved: boolean; workUsed: number } {
  const startUnits = work.units;
  const perInstanceCap = Math.min(PER_INSTANCE_MAX, globalLeft);
  const rowMachines = p.rows.map((c) => buildMachine(c, p.width));
  const colMachines = p.cols.map((c) => buildMachine(c, p.height));
  const maxLine = Math.max(p.width, p.height);
  let maxStates = 0;
  for (const m of [...rowMachines, ...colMachines]) maxStates = Math.max(maxStates, m.states.length);
  const N = p.width * p.height;
  const totalLines = p.width + p.height;
  // Deterministic spread order of cells for probing (fixed-seed shuffle).
  const probeOrder = new Int32Array(N);
  for (let i = 0; i < N; i++) probeOrder[i] = i;
  let seed = 0x9e3779b9;
  const rnd = (): number => {
    seed |= 0; seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  for (let i = N - 1; i > 0; i--) {
    const j = (rnd() * (i + 1)) | 0;
    const tmp = probeOrder[i]!;
    probeOrder[i] = probeOrder[j]!;
    probeOrder[j] = tmp;
  }
  const sv: Solver = {
    p,
    rowMachines,
    colMachines,
    colScratch: new Int8Array(p.height),
    lineOut: new Int8Array(maxLine),
    fwdB: new Uint32Array((maxLine + 1) * 4),
    bwdB: new Uint32Array((maxLine + 1) * 4),
    probeOrder,
    work,
    budgetLeft: startUnits + perInstanceCap,
    unknown: N,
    trailIdx: new Int32Array(4 * N),
    trailOld: new Int8Array(4 * N),
    trailLen: 0,
    // A line can be re-enqueued after dequeue; each forced cell enqueues one
    // crossing line, so totalLines + N entries is a safe bound per call.
    queue: new Int32Array(totalLines + N + 16),
    qIn: new Uint8Array(totalLines),
    stamp: new Int32Array(N),
    stampVal: new Int8Array(N),
    stampId: 0,
    lineStamp: new Int32Array(totalLines),
    lineStampId: 0,
    capFIdx: new Int32Array(N),
    capFVal: new Int8Array(N),
    capEIdx: new Int32Array(N),
    capEVal: new Int8Array(N),
    rowMsg: new Float64Array(N),
    colMsg: new Float64Array(N),
    alphaF: new Float64Array((maxLine + 1) * maxStates),
    betaF: new Float64Array((maxLine + 1) * maxStates),
    wF: new Float64Array(maxLine),
    wE: new Float64Array(maxLine),
    margOut: new Float64Array(maxLine),
};
  const grid = new Int8Array(N);
  let result = search(sv, grid, null, 0);
  if (result !== null && result !== BUDGET_OUT) {
    return { grid: result.slice(), solved: true, workUsed: work.units - startUnits };
  }
  // Phase 2 (hard instances): belief-propagation-guided search, in two
  // variants. Variant A refreshes beliefs at shallow depths only; variant B
  // also refreshes every BP_REFRESH_EVERY levels, which rescues instances
  // whose search descends ~1000 levels on stale beliefs (gen2 i008) but
  // hurts others (gen1 i009/i010), so B runs only when A fails. The old
  // search may return BUDGET_OUT with its branch decisions still on the grid
  // (it reverts only on contradiction/exhaustion), so reset the grid, trail
  // and messages before each attempt; each attempt gets the remaining budget
  // minus a reserve for the instances still to come.
  const resetForBP = (): void => {
    grid.fill(UNKNOWN);
    sv.trailLen = 0;
    sv.unknown = N;
    sv.rowMsg.fill(0);
    sv.colMsg.fill(0);
  };
  const bpStart = work.units;
  const remaining = GLOBAL_WORK_CAP - bpStart;
  const bpTotal = Math.min(BP_INSTANCE_MAX, remaining - reserve);
  if (bpTotal > 50_000) {
    resetForBP();
    const capA = Math.min(BP_CAP_A, Math.max(0, bpTotal - BP_MIN_B));
    if (capA > 50_000) {
      sv.budgetLeft = work.units + capA;
      result = searchBP(sv, grid, null, 0, 0);
      if (result !== null && result !== BUDGET_OUT) {
        return { grid: result.slice(), solved: true, workUsed: work.units - startUnits };
      }
    }
    const leftB = Math.min(bpTotal - (work.units - bpStart), GLOBAL_WORK_CAP - work.units - reserve);
    if (leftB > 50_000) {
      resetForBP();
      sv.budgetLeft = work.units + leftB;
      result = searchBP(sv, grid, null, 0, BP_REFRESH_EVERY);
      if (result !== null && result !== BUDGET_OUT) {
        return { grid: result.slice(), solved: true, workUsed: work.units - startUnits };
      }
    }
  }
  // Budget out or no solution: fall back to the propagated partial grid so the
  // instance is still answered in format.
  const fallbackWork: Work = { units: 0 };
  const fsv: Solver = { ...sv, work: fallbackWork, budgetLeft: 1_000_000, unknown: N, trailLen: 0 };
  const fallback = new Int8Array(N);
  propagate(fsv, fallback, null);
  return { grid: fallback, solved: false, workUsed: work.units - startUnits };
}

/** Render a grid as solution.txt text ('#' filled, '.' anything else). */
function gridText(p: Puzzle, grid: Int8Array): string {
  const lines: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    lines.push(row);
  }
  return lines.join('\n') + '\n';
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const work: Work = { units: 0 };
  const ids = readdirSync(inputDir).sort();
  for (let i = 0; i < ids.length; i++) {
    const id = ids[i]!;
    const puzzle = parsePuzzle(readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8'));
    const globalLeft = GLOBAL_WORK_CAP - work.units;
    const reserve = BP_RESERVE_PER_REMAINING * (ids.length - 1 - i);
    const { grid } = solvePuzzle(puzzle, work, globalLeft, reserve);
    mkdirSync(join(outputDir, id), { recursive: true });
    writeFileSync(join(outputDir, id, 'solution.txt'), gridText(puzzle, grid));
  }
}

main();
