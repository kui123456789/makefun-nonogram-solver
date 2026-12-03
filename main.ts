// Nonogram solver, written from scratch for make.fun nonogram-solver-01.
// Exact line solving by forward/backward DP (every placement of a line's
// blocks consistent with the known cells is considered; a cell is forced
// only when it agrees in all of them), propagation to a fixed point, then
// deterministic backtracking: branch on the line with the fewest consistent
// placements and try its placements best-first, ordered by how well they
// agree with the crossing lines' fill marginals (counted exactly by DP).
// If the fewest count is too large to enumerate, branch on one unknown cell
// of that line, most balanced marginal first. Search is bounded by a fixed
// node budget (work, never the wall clock), so two runs on the same set
// write identical bytes. Only Node built-ins are used.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = -1;
const COUNT_CAP = 100000;
const FILL_CAP = 1e12;
const BRANCH_ENUM_LIMIT = 200000;
const NODES_PER_PUZZLE = 5000;

// ---- scratch buffers (reused; single-threaded, no reentrancy) ---------
const MAXL = 128;
const MAXK = 64;
const STRIDE = MAXL + 1;
const prefBuf = new Uint8Array((MAXK + 1) * STRIDE);
const suffBuf = new Uint8Array((MAXK + 1) * STRIDE);
const cntBuf = new Float64Array((MAXK + 1) * (MAXL + 2));
const fwdBuf = new Float64Array((MAXK + 1) * STRIDE);
const bwdBuf = new Float64Array((MAXK + 1) * STRIDE);
const emptyPrefBuf = new Int32Array(MAXL + 1);
const filledPrefBuf = new Int32Array(MAXL + 1);
const fillOutBuf = new Float64Array(MAXL);

// ---- exact line solver -------------------------------------------------
// known: Int8Array length n, values UNKNOWN/FILLED/EMPTY.
// Returns null on contradiction, else forced Int8Array (FILLED/EMPTY/
// UNKNOWN). Uses prefBuf/suffBuf scratch.
function solveLine(known, clue) {
  const n = known.length;
  const k = clue.length;
  const emptyPref = emptyPrefBuf;
  const filledPref = filledPrefBuf;
  for (let i = 0; i < n; i++) {
    emptyPref[i + 1] = emptyPref[i] + (known[i] === EMPTY ? 1 : 0);
    filledPref[i + 1] = filledPref[i] + (known[i] === FILLED ? 1 : 0);
  }
  emptyPref[0] = 0; filledPref[0] = 0;
  const pref = prefBuf;
  const suff = suffBuf;
  const at = (b, i) => b * STRIDE + i;
  for (let b = 0; b <= k; b++) { pref[at(b, 0)] = 0; suff[at(b, n)] = 0; }
  pref[at(0, 0)] = 1;
  for (let i = 1; i <= n; i++) pref[at(0, i)] = pref[at(0, i - 1)] && known[i - 1] !== FILLED ? 1 : 0;
  for (let b = 1; b <= k; b++) {
    const c = clue[b - 1];
    pref[at(b, 0)] = 0;
    for (let i = 1; i <= n; i++) {
      let ok = 0;
      if (known[i - 1] !== FILLED && pref[at(b, i - 1)]) ok = 1;
      const s = i - c;
      if (s >= 0 && emptyPref[i] - emptyPref[s] === 0) {
        if (b === 1) { if (pref[at(0, s)]) ok = 1; }
        else if (s >= 1 && known[s - 1] !== FILLED && pref[at(b - 1, s - 1)]) ok = 1;
      }
      pref[at(b, i)] = ok;
    }
  }
  suff[at(k, n)] = 1;
  for (let i = n - 1; i >= 0; i--) suff[at(k, i)] = suff[at(k, i + 1)] && known[i] !== FILLED ? 1 : 0;
  for (let b = k - 1; b >= 0; b--) {
    const c = clue[b];
    suff[at(b, n)] = 0;
    for (let i = n - 1; i >= 0; i--) {
      let ok = 0;
      if (known[i] !== FILLED && suff[at(b, i + 1)]) ok = 1;
      const e = i + c;
      if (e <= n && emptyPref[e] - emptyPref[i] === 0) {
        if (b === k - 1) { if (suff[at(k, e)]) ok = 1; }
        else if (e < n && known[e] !== FILLED && suff[at(b + 1, e + 1)]) ok = 1;
      }
      suff[at(b, i)] = ok;
    }
  }
  if (!pref[at(k, n)]) return null;
  const canEmpty = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    if (known[i] === FILLED) continue;
    for (let b = 0; b <= k; b++) {
      if (pref[at(b, i)] && suff[at(b, i + 1)]) { canEmpty[i] = 1; break; }
    }
  }
  const diff = new Int32Array(n + 1);
  for (let b = 0; b < k; b++) {
    const c = clue[b];
    for (let s = 0; s + c <= n; s++) {
      if (emptyPref[s + c] - emptyPref[s] !== 0) continue;
      const preOk = b === 0 ? !!pref[at(0, s)] : (s >= 1 && known[s - 1] !== FILLED && !!pref[at(b, s - 1)]);
      if (!preOk) continue;
      const e = s + c;
      const sufOk = b === k - 1 ? !!suff[at(k, e)] : (e < n && known[e] !== FILLED && !!suff[at(b + 1, e + 1)]);
      if (!sufOk) continue;
      diff[s]++; diff[e]--;
    }
  }
  const forced = new Int8Array(n);
  let run = 0;
  for (let i = 0; i < n; i++) {
    run += diff[i];
    const canFill = run > 0;
    if (canFill && !canEmpty[i]) forced[i] = FILLED;
    else if (canEmpty[i] && !canFill) forced[i] = EMPTY;
    else if (!canFill && !canEmpty[i]) return null;
    else forced[i] = UNKNOWN;
  }
  return forced;
}

// Number of consistent placements of a line, capped at COUNT_CAP.
function countPlacements(known, clue) {
  const n = known.length;
  const k = clue.length;
  const emptyPref = emptyPrefBuf;
  for (let i = 0; i < n; i++) emptyPref[i + 1] = emptyPref[i] + (known[i] === EMPTY ? 1 : 0);
  emptyPref[0] = 0;
  const cnt = cntBuf;
  const cat = (b, i) => b * (MAXL + 2) + i;
  for (let i = n; i >= 0; i--) cnt[cat(k, i)] = 1;
  // cnt[k][i] must be 1 only when no filled cell remains in [i, n)
  {
    let hasFilled = false;
    for (let i = n; i >= 0; i--) {
      if (i < n && known[i] === FILLED) hasFilled = true;
      cnt[cat(k, i)] = hasFilled ? 0 : 1;
    }
  }
  for (let b = k - 1; b >= 0; b--) {
    const c = clue[b];
    cnt[cat(b, n)] = 0;
    cnt[cat(b, n + 1)] = 0;
    for (let i = n - 1; i >= 0; i--) {
      let total = 0;
      if (known[i] !== FILLED) total += cnt[cat(b, i + 1)];
      const e = i + c;
      if (e <= n && emptyPref[e] - emptyPref[i] === 0) {
        if (b === k - 1) total += cnt[cat(k, e)];
        else if (e < n && known[e] !== FILLED) total += cnt[cat(b + 1, e + 1)];
      }
      cnt[cat(b, i)] = total > COUNT_CAP ? COUNT_CAP : total;
    }
  }
  return cnt[cat(0, 0)];
}

// Per-cell fill counts over all consistent placements of a line.
// Writes into fillOutBuf and returns the total placement count (capped).
function fillCounts(known, clue) {
  const n = known.length;
  const k = clue.length;
  const fwd = fwdBuf;
  const bwd = bwdBuf;
  const fat = (b, i) => b * STRIDE + i;
  for (let b = 0; b <= k; b++) { fwd[fat(b, 0)] = 0; bwd[fat(b, n)] = 0; }
  fwd[fat(0, 0)] = 1;
  for (let i = 1; i <= n; i++) fwd[fat(0, i)] = known[i - 1] === FILLED ? 0 : fwd[fat(0, i - 1)];
  for (let b = 1; b <= k; b++) {
    const c = clue[b - 1];
    fwd[fat(b, 0)] = 0;
    for (let i = 1; i <= n; i++) {
      let t = known[i - 1] === FILLED ? 0 : fwd[fat(b, i - 1)];
      const s = i - c;
      if (s >= 0) {
        let cellsOk = true;
        for (let j = s; j < i; j++) if (known[j] === EMPTY) { cellsOk = false; break; }
        if (cellsOk) {
          if (b === 1) t += fwd[fat(0, s)];
          else if (s >= 1 && known[s - 1] !== FILLED) t += fwd[fat(b - 1, s - 1)];
        }
      }
      fwd[fat(b, i)] = t > FILL_CAP ? FILL_CAP : t;
    }
  }
  bwd[fat(k, n)] = 1;
  for (let i = n - 1; i >= 0; i--) bwd[fat(k, i)] = known[i] === FILLED ? 0 : bwd[fat(k, i + 1)];
  for (let b = k - 1; b >= 0; b--) {
    const c = clue[b];
    bwd[fat(b, n)] = 0;
    for (let i = n - 1; i >= 0; i--) {
      let t = known[i] !== FILLED ? bwd[fat(b, i + 1)] : 0;
      const e = i + c;
      if (e <= n) {
        let cellsOk = true;
        for (let j = i; j < e; j++) if (known[j] === EMPTY) { cellsOk = false; break; }
        if (cellsOk) {
          if (b === k - 1) t += bwd[fat(k, e)];
          else if (e < n && known[e] !== FILLED) t += bwd[fat(b + 1, e + 1)];
        }
      }
      bwd[fat(b, i)] = t > FILL_CAP ? FILL_CAP : t;
    }
  }
  const total = fwd[fat(k, n)];
  const fill = fillOutBuf;
  for (let i = 0; i < n; i++) fill[i] = 0;
  for (let b = 0; b < k; b++) {
    const c = clue[b];
    for (let s = 0; s + c <= n; s++) {
      let cellsOk = true;
      for (let j = s; j < s + c; j++) if (known[j] === EMPTY) { cellsOk = false; break; }
      if (!cellsOk) continue;
      const pre = b === 0 ? fwd[fat(0, s)] : (s >= 1 && known[s - 1] !== FILLED ? fwd[fat(b, s - 1)] : 0);
      const e = s + c;
      const suf = b === k - 1 ? bwd[fat(k, e)] : (e < n && known[e] !== FILLED ? bwd[fat(b + 1, e + 1)] : 0);
      const ways = Math.min(pre * suf, FILL_CAP);
      if (ways === 0) continue;
      for (let j = s; j < e; j++) fill[j] += ways;
    }
  }
  return total;
}

// Enumerate all placements of a line consistent with `known` (only called
// when the count is small). Each placement is an Int8Array of FILLED/EMPTY.
function enumeratePlacements(known, clue, limit) {
  const n = known.length;
  const k = clue.length;
  const out = [];
  const cur = new Int8Array(n);
  function rec(i, b) {
    if (out.length >= limit) return;
    if (b === k) {
      for (let j = i; j < n; j++) {
        if (known[j] === FILLED) return;
        cur[j] = EMPTY;
      }
      out.push(Int8Array.from(cur));
      return;
    }
    if (i < n && known[i] !== FILLED) {
      cur[i] = EMPTY;
      rec(i + 1, b);
      if (out.length >= limit) return;
    }
    const c = clue[b];
    const e = i + c;
    if (e <= n) {
      let ok = true;
      for (let j = i; j < e; j++) if (known[j] === EMPTY) { ok = false; break; }
      if (ok && (b === k - 1 || e >= n || known[e] !== FILLED)) {
        const saved = Int8Array.from(cur);
        for (let j = i; j < e; j++) cur[j] = FILLED;
        if (e < n) cur[e] = EMPTY;
        rec(b === k - 1 ? e : e + 1, b + 1);
        cur.set(saved);
      }
    }
  }
  rec(0, 0);
  return out;
}

// ---- puzzle ------------------------------------------------------------
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    width, height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

const lineBuf = new Int8Array(MAXL);

// Propagate line deductions to a fixed point. Mutates grid. Returns false
// on contradiction. `seeds` (optional) lists line indices to start from;
// without it, all lines are seeded.
function propagate(grid, W, H, rows, cols, seeds) {
  const total = W + H;
  const inQ = new Uint8Array(total);
  const queue = new Int32Array(W * H + total + 16);
  let qh = 0, qt = 0;
  const seed = (li) => { if (!inQ[li]) { queue[qt++] = li; inQ[li] = 1; } };
  if (seeds) { for (const li of seeds) seed(li); }
  else { for (let i = 0; i < total; i++) seed(i); }
  while (qh < qt) {
    const li = queue[qh++];
    inQ[li] = 0;
    const isRow = li < H;
    const clue = isRow ? rows[li] : cols[li - H];
    const n = isRow ? W : H;
    if (isRow) {
      const base = li * W;
      for (let x = 0; x < W; x++) lineBuf[x] = grid[base + x];
    } else {
      const x = li - H;
      for (let y = 0; y < H; y++) lineBuf[y] = grid[y * W + x];
    }
    const forced = solveLine(lineBuf.subarray(0, n), clue);
    if (forced === null) return false;
    for (let i = 0; i < n; i++) {
      const f = forced[i];
      if (f === UNKNOWN) continue;
      if (isRow) {
        const idx = li * W + i;
        if (grid[idx] === UNKNOWN) {
          grid[idx] = f;
          seed(H + i);
        } else if (grid[idx] !== f) return false;
      } else {
        const idx = i * W + (li - H);
        if (grid[idx] === UNKNOWN) {
          grid[idx] = f;
          seed(i);
        } else if (grid[idx] !== f) return false;
      }
    }
  }
  return true;
}

function isSolved(grid) {
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return false;
  return true;
}

function lineKnown(grid, W, H, isRow, idx, buf) {
  if (isRow) {
    const base = idx * W;
    for (let x = 0; x < W; x++) buf[x] = grid[base + x];
    return W;
  }
  for (let y = 0; y < H; y++) buf[y] = grid[y * W + idx];
  return H;
}

function applyPlacement(grid, W, H, isRow, idx, placement) {
  if (isRow) {
    const base = idx * W;
    for (let x = 0; x < W; x++) grid[base + x] = placement[x];
  } else {
    for (let y = 0; y < H; y++) grid[y * W + idx] = placement[y];
  }
}

// Deterministic backtracking search. `budget` counts search nodes.
function search(grid, W, H, rows, cols, budget, seeds) {
  if (++budget.used > budget.limit) return 'limit';
  if (!propagate(grid, W, H, rows, cols, seeds)) return null;
  if (isSolved(grid)) return grid;
  const buf = new Int8Array(Math.max(W, H));
  let best = null;
  for (let li = 0; li < H + W; li++) {
    const isRow = li < H;
    const idx = isRow ? li : li - H;
    const n = lineKnown(grid, W, H, isRow, idx, buf);
    let hasUnknown = false;
    for (let i = 0; i < n; i++) if (buf[i] === UNKNOWN) { hasUnknown = true; break; }
    if (!hasUnknown) continue;
    const c = countPlacements(buf.subarray(0, n), isRow ? rows[idx] : cols[idx]);
    if (c <= 1) continue;
    if (best === null || c < best.count) {
      best = { isRow, idx, count: c, known: Int8Array.from(buf.subarray(0, n)) };
      if (c === 2) break;
    }
  }
  if (best === null) return grid;
  const clue = best.isRow ? rows[best.idx] : cols[best.idx];
  const n = best.known.length;
  if (best.count <= BRANCH_ENUM_LIMIT) {
    // Score placements by agreement with the crossing lines' fill
    // marginals (exact DP counts), best first.
    const crossP = new Float64Array(n);
    const cbuf = new Int8Array(Math.max(W, H));
    if (best.isRow) {
      for (let x = 0; x < W; x++) {
        const cn = lineKnown(grid, W, H, false, x, cbuf);
        const tot = fillCounts(cbuf.subarray(0, cn), cols[x]);
        crossP[x] = tot > 0 ? Math.min(0.999999, Math.max(0.000001, fillOutBuf[best.idx] / tot)) : 0.5;
      }
    } else {
      for (let y = 0; y < H; y++) {
        const cn = lineKnown(grid, W, H, true, y, cbuf);
        const tot = fillCounts(cbuf.subarray(0, cn), rows[y]);
        crossP[y] = tot > 0 ? Math.min(0.999999, Math.max(0.000001, fillOutBuf[best.idx] / tot)) : 0.5;
      }
    }
    const placements = enumeratePlacements(best.known, clue, BRANCH_ENUM_LIMIT + 1);
    const scored = placements.map((p) => {
      let s = 0;
      for (let i = 0; i < n; i++) {
        const q = crossP[i];
        s += p[i] === FILLED ? Math.log(q) : Math.log(1 - q);
      }
      return { p, s };
    });
    scored.sort((a, b) => b.s - a.s);
    for (const { p } of scored) {
      const child = Int8Array.from(grid);
      applyPlacement(child, W, H, best.isRow, best.idx, p);
      // Only the crossing lines of the branched line can change.
      const seeds = [];
      if (best.isRow) { seeds.push(best.idx); for (let x = 0; x < W; x++) seeds.push(H + x); }
      else { seeds.push(H + best.idx); for (let y = 0; y < H; y++) seeds.push(y); }
      const r = search(child, W, H, rows, cols, budget, seeds);
      if (r === 'limit') return 'limit';
      if (r !== null) return r;
    }
    return null;
  }
  // Too many placements: branch on one unknown cell of that line, the one
  // whose crossing marginal is closest to a half, likelier value first.
  const cbuf = new Int8Array(Math.max(W, H));
  let cell = -1, cellQ = 0.5, bestBal = 2;
  for (let i = 0; i < n; i++) {
    if (best.known[i] !== UNKNOWN) continue;
    let q = 0.5;
    if (best.isRow) {
      const cn = lineKnown(grid, W, H, false, i, cbuf);
      const tot = fillCounts(cbuf.subarray(0, cn), cols[i]);
      if (tot > 0) q = Math.min(0.999999, Math.max(0.000001, fillOutBuf[best.idx] / tot));
    } else {
      const cn = lineKnown(grid, W, H, true, i, cbuf);
      const tot = fillCounts(cbuf.subarray(0, cn), rows[i]);
      if (tot > 0) q = Math.min(0.999999, Math.max(0.000001, fillOutBuf[best.idx] / tot));
    }
    const bal = Math.abs(q - 0.5);
    if (bal < bestBal) { bestBal = bal; cell = i; cellQ = q; }
  }
  if (cell < 0) return grid;
  const pos = best.isRow ? best.idx * W + cell : cell * W + best.idx;
  const order = cellQ >= 0.5 ? [FILLED, EMPTY] : [EMPTY, FILLED];
  for (const v of order) {
    const child = Int8Array.from(grid);
    child[pos] = v;
    const seeds = best.isRow ? [best.idx, H + cell] : [cell, H + best.idx];
    const r = search(child, W, H, rows, cols, budget, seeds);
    if (r === 'limit') return 'limit';
    if (r !== null) return r;
  }
  return null;
}

function solvePuzzleDFS(puzzle) {
  const { width: W, height: H, rows, cols } = puzzle;
  const grid = new Int8Array(W * H);
  const budget = { used: 0, limit: NODES_PER_PUZZLE };
  const r = search(grid, W, H, rows, cols, budget, null);
  if (r !== null && r !== 'limit') return r;
  // Fallback: format-valid grid (unknowns left empty). Only reached when
  // the node budget is exhausted.
  const out = Int8Array.from(grid);
  for (let i = 0; i < out.length; i++) if (out[i] === UNKNOWN) out[i] = EMPTY;
  return out;
}


// CDCL SAT solver (MiniSAT-style) + nonogram encoding, from scratch.
// Encoding per line: for each block b and feasible start s, a boolean
// S[b][s] (block b starts at s). Clauses:
//  (a) each block starts exactly once (at-least-one long clause + pairwise
//      at-most-one, stored as binary implications),
//  (b) ordering: S[b][s] -> not S[b+1][s'] for s' < s + len_b + 1 (binary),
//  (c) cell link: S[b][s] -> x[cell] for covered cells (binary), and
//      x[cell] -> OR of covering S vars (long clause).
// Binary clauses live in implication lists; long clauses use watched
// literals. Deterministic: fixed budgets counted in conflicts.
// literal encoding: for var v, lit 2v means v=true, 2v+1 means v=false.
// neg(l) = l ^ 1. varOf(l) = l >> 1.
const neg = (l) => l ^ 1;

class CDCL {
  constructor(nVars) {
    this.nVars = nVars;
    this.assign = new Int8Array(nVars).fill(-1); // -1 unassigned, 0 false, 1 true
    this.level = new Int32Array(nVars);
    this.reason = new Int32Array(nVars).fill(-1); // -1 decision, -2 binary, >=0 long clause idx
    this.reasonLit = new Int32Array(nVars).fill(-1); // antecedent lit for binary reasons
    this.phase = new Uint8Array(nVars); // saved phase (0 false, 1 true)
    this.activity = new Float64Array(nVars);
    this.trail = new Int32Array(nVars * 2 + 16);
    this.trailLen = 0;
    this.qhead = 0;
    this.trailLim = []; // start index of each decision level in trail
    this.impl = new Array(nVars * 2); // implication lists per literal
    for (let i = 0; i < nVars * 2; i++) this.impl[i] = [];
    this.clauses = []; // long clauses: { lits: Int32Array, w0, w1 }
    this.watch = new Array(nVars * 2);
    for (let i = 0; i < nVars * 2; i++) this.watch[i] = [];
    this.learned = []; // indices into clauses[] that are learned
    this.varInc = 1;
    this.conflicts = 0;
    this.decisions = 0;
    this.propagations = 0;
    this.restartBase = 1000;
    this.lubyIdx = 1;
    this.conflictsSinceRestart = 0;
    this.ok = true;
    // heap of unassigned vars by activity (binary heap, lazy)
    this.heap = new Int32Array(nVars);
    this.heapPos = new Int32Array(nVars).fill(-1);
    this.heapLen = 0;
    for (let v = 0; v < nVars; v++) this.heapPush(v);
    this.seen = new Uint8Array(nVars);
    this.analyzeStack = [];
    this.lbdSeen = new Int32Array(nVars).fill(0);
    this.lbdStamp = 0;
  }
  heapPush(v) {
    const h = this.heap, pos = this.heapPos;
    let i = this.heapLen++;
    h[i] = v; pos[v] = i;
    const act = this.activity;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (act[h[p]] >= act[h[i]]) break;
      const tmp = h[p]; h[p] = h[i]; h[i] = tmp;
      pos[h[p]] = p; pos[h[i]] = i;
      i = p;
    }
  }
  heapPop() {
    const h = this.heap, pos = this.heapPos;
    const top = h[0];
    pos[top] = -1;
    const last = h[--this.heapLen];
    if (this.heapLen > 0) {
      h[0] = last; pos[last] = 0;
      const act = this.activity;
      let i = 0;
      for (;;) {
        let l = i * 2 + 1, r = l + 1, m = i;
        if (l < this.heapLen && act[h[l]] > act[h[m]]) m = l;
        if (r < this.heapLen && act[h[r]] > act[h[m]]) m = r;
        if (m === i) break;
        const tmp = h[m]; h[m] = h[i]; h[i] = tmp;
        pos[h[m]] = m; pos[h[i]] = i;
        i = m;
      }
    }
    return top;
  }
  heapBump(v) {
    const pos = this.heapPos;
    if (pos[v] < 0) return;
    const h = this.heap, act = this.activity;
    let i = pos[v];
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (act[h[p]] >= act[h[i]]) break;
      const tmp = h[p]; h[p] = h[i]; h[i] = tmp;
      pos[h[p]] = p; pos[h[i]] = i;
      i = p;
    }
  }
  // ---- clause construction ----
  addBinary(a, b) {
    // clause (a OR b): not-a -> b, not-b -> a
    this.impl[neg(a)].push(b);
    this.impl[neg(b)].push(a);
  }
  addClause(lits) {
    if (lits.length === 0) { this.ok = false; return -1; }
    if (lits.length === 1) {
      const idx = this.addUnit(lits[0]);
      return idx;
    }
    if (lits.length === 2) { this.addBinary(lits[0], lits[1]); return -2; }
    const ci = this.clauses.length;
    const arr = Int32Array.from(lits);
    this.clauses.push({ lits: arr, w0: 0, w1: 1 });
    this.watch[neg(arr[0])].push(ci);
    this.watch[neg(arr[1])].push(ci);
    return ci;
  }
  addUnit(lit) {
    const v = lit >> 1;
    const val = (lit & 1) === 0 ? 1 : 0;
    if (this.assign[v] !== -1) {
      if (this.assign[v] !== val) this.ok = false;
      return -1;
    }
    this.assign[v] = val;
    this.level[v] = 0;
    this.reason[v] = -1;
    this.trail[this.trailLen++] = val === 1 ? 2 * v : 2 * v + 1;
    return -1;
  }
  // Flatten implication lists into typed arrays (called once at solve).
  finalizeImpl() {
    const nLits = this.nVars * 2;
    const offs = new Int32Array(nLits + 1);
    let total = 0;
    for (let l = 0; l < nLits; l++) { offs[l] = total; total += this.impl[l].length; }
    offs[nLits] = total;
    const data = new Int32Array(total);
    for (let l = 0; l < nLits; l++) {
      const arr = this.impl[l];
      for (let i = 0; i < arr.length; i++) data[offs[l] + i] = arr[i];
    }
    this.implOff = offs;
    this.implData = data;
    this.impl = null;
  }
  // A long clause even for 2 literals (used for learned binary clauses,
  // which arrive after the implication lists are frozen).
  addLongClause(lits) {
    const ci = this.clauses.length;
    const arr = Int32Array.from(lits);
    this.clauses.push({ lits: arr, w0: 0, w1: 1 });
    this.watch[neg(arr[0])].push(ci);
    this.watch[neg(arr[1])].push(ci);
    return ci;
  }
  // ---- core ----
  litValue(lit) {
    const v = lit >> 1;
    const a = this.assign[v];
    if (a === -1) return -1;
    return ((lit & 1) === 0) === (a === 1) ? 1 : 0;
  }
  enqueue(lit, reason, reasonLit) {
    const v = lit >> 1;
    const val = (lit & 1) === 0 ? 1 : 0;
    if (this.assign[v] !== -1) return this.assign[v] === val;
    this.assign[v] = val;
    this.level[v] = this.trailLim.length;
    this.reason[v] = reason;
    this.reasonLit[v] = reasonLit;
    this.trail[this.trailLen++] = lit;
    return true;
  }
  // Propagate from qhead. Returns conflict clause (array of lits) or null.
  propagate() {
    const assign = this.assign, level = this.level, reason = this.reason, reasonLit = this.reasonLit;
    const trail = this.trail;
    const implOff = this.implOff, implData = this.implData;
    const watch = this.watch, clauses = this.clauses;
    const curLevel = this.trailLim.length;
    while (this.qhead < this.trailLen) {
      const lit = trail[this.qhead++];
      this.propagations++;
      const start = implOff[lit], end = implOff[lit + 1];
      for (let i = start; i < end; i++) {
        const m = implData[i];
        const mv = m >> 1;
        const mval = (m & 1) === 0 ? 1 : 0;
        const av = assign[mv];
        if (av === -1) {
          assign[mv] = mval;
          level[mv] = curLevel;
          reason[mv] = -2;
          reasonLit[mv] = lit;
          trail[this.trailLen++] = m;
        } else if (av !== mval) {
          return [neg(lit), m];
        }
      }
      // long clauses watching lit's negation (their watched literal lit
      // just became false, since lit just became true)
      const wlist = watch[lit];
      let w = 0;
      while (w < wlist.length) {
        const ci = wlist[w];
        const cl = clauses[ci];
        if (cl === null) { w++; continue; }
        // make sure the false literal is at w1
        if (cl.lits[cl.w0] === neg(lit)) { const t = cl.w0; cl.w0 = cl.w1; cl.w1 = t; }
        // if the other watched literal is true, clause is satisfied
        if (this.litValue(cl.lits[cl.w0]) === 1) { w++; continue; }
        // try to find a new literal to watch
        let found = -1;
        for (let k = 0; k < cl.lits.length; k++) {
          if (k === cl.w0 || k === cl.w1) continue;
          if (this.litValue(cl.lits[k]) !== 0) { found = k; break; }
        }
        if (found >= 0) {
          // move watch from neg(lit) to the new literal
          watch[neg(cl.lits[found])].push(ci);
          cl.w1 = found;
          wlist[w] = wlist[wlist.length - 1];
          wlist.pop();
          continue;
        }
        // no replacement: clause is unit or conflicting
        if (this.litValue(cl.lits[cl.w0]) === 0) {
          // all literals false -> conflict
          return Array.from(cl.lits);
        }
        // unit: enqueue the remaining watched literal
        this.enqueue(cl.lits[cl.w0], ci, -1);
        w++;
      }
    }
    return null;
  }
  // 1-UIP analysis. conflict: array of falsified lits. Returns
  // { learnt: Int32Array, backLevel } or null if UNSAT (level 0).
  analyze(conflict) {
    const learnt = [];
    let idx = this.trailLen - 1;
    let pathC = 0;
    let p = -1;
    const seen = this.seen;
    let q = 0;
    const stack = this.analyzeStack;
    stack.length = 0;
    // seed with conflict clause literals
    for (const l of conflict) stack.push(l);
    let backLevel = 0;
    const bumped = [];
    do {
      // resolve with the reason of p (for the first iteration, use the
      // conflict clause itself)
      let reasonLits;
      if (p === -1) {
        reasonLits = conflict;
      } else {
        const pv = p >> 1;
        const r = this.reason[pv];
        if (r === -2) {
          reasonLits = [neg(this.reasonLit[pv]), p];
        } else if (r >= 0) {
          reasonLits = this.clauses[r].lits;
        } else {
          reasonLits = [];
        }
      }
      for (let i = 0; i < reasonLits.length; i++) {
        const l = reasonLits[i];
        if (l === p) continue;
        const v = l >> 1;
        if (!seen[v] && this.level[v] > 0) {
          this.bumpVar(v);
          bumped.push(v);
          seen[v] = 1;
          if (this.level[v] >= this.trailLim.length) {
            pathC++;
          } else {
            learnt.push(l);
            if (this.level[v] > backLevel) backLevel = this.level[v];
          }
        }
      }
      // select next literal to resolve: latest in trail at current level
      while (idx >= 0) {
        const l = this.trail[idx--];
        if (seen[l >> 1]) break;
      }
      p = this.trail[idx + 1];
      seen[p >> 1] = 0;
      pathC--;
    } while (pathC > 0);
    // clear seen flags
    for (const l of learnt) seen[l >> 1] = 0;
    // asserting literal first (the negation of the UIP)
    return { learnt: Int32Array.from([neg(p), ...learnt]), backLevel };
  }
  bumpVar(v) {
    this.activity[v] += this.varInc;
    if (this.activity[v] > 1e100) {
      for (let i = 0; i < this.nVars; i++) this.activity[i] *= 1e-100;
      this.varInc *= 1e-100;
    }
    this.heapBump(v);
  }
  pickBranchingVar() {
    while (this.heapLen > 0) {
      const v = this.heap[0];
      if (this.assign[v] === -1) return v;
      this.heapPop();
    }
    return -1;
  }
  backjump(level) {
    const lim = level === 0 ? 0 : this.trailLim[level];
    for (let i = this.trailLen - 1; i >= lim; i--) {
      const v = this.trail[i] >> 1;
      this.phase[v] = this.assign[v];
      this.assign[v] = -1;
      this.reason[v] = -1;
      if (this.heapPos[v] < 0) this.heapPush(v);
    }
    this.trailLen = lim;
    this.qhead = lim;
    this.trailLim.length = level;
  }
  luby(i) {
    // Luby sequence (1-indexed)
    let k = 1;
    while ((1 << k) - 1 < i) k++;
    if (i === (1 << k) - 1) return 1 << (k - 1);
    return this.luby(i - (1 << (k - 1)) + 1);
  }
  solve(conflictBudget) {
    if (!this.ok) return 'unsat';
    if (!this.implOff) this.finalizeImpl();
    let conflict = this.propagate();
    if (conflict) return 'unsat';
    let restartLimit = this.restartBase * this.luby(this.lubyIdx);
    while (true) {
      if (this.conflicts >= conflictBudget) return 'unknown';
      conflict = this.propagate();
      if (conflict) {
        this.conflicts++;
        this.conflictsSinceRestart++;
        if (this.trailLim.length === 0) return 'unsat';
        const { learnt, backLevel } = this.analyze(conflict);
        this.varInc *= 1 / 0.95;
        // LBD of the learned clause, computed while levels are current
        let lbd = 0;
        {
          this.lbdStamp++;
          for (const l of learnt) {
            const lv = this.level[l >> 1];
            if (this.lbdSeen[lv] !== this.lbdStamp) { this.lbdSeen[lv] = this.lbdStamp; lbd++; }
          }
        }
        this.backjump(backLevel);
        if (learnt.length === 1) {
          this.addUnit(learnt[0]);
        } else if (learnt.length === 2) {
          const ci2 = this.addLongClause(Array.from(learnt));
          this.clauses[ci2].lbd = lbd;
          this.learned.push(ci2);
          this.enqueue(learnt[0], ci2, -1);
        } else {
          const ci = this.addClause(Array.from(learnt));
          this.clauses[ci].lbd = lbd;
          this.learned.push(ci);
          // enqueue the asserting literal
          this.enqueue(learnt[0], ci, -1);
        }
        if (this.conflictsSinceRestart >= restartLimit) {
          this.backjump(0);
          this.lubyIdx++;
          restartLimit = this.restartBase * this.luby(this.lubyIdx);
          this.conflictsSinceRestart = 0;
          this.reduceLearned();
        }
        continue;
      }
      // no conflict: decide
      const v = this.pickBranchingVar();
      if (v === -1) return 'sat';
      this.decisions++;
      this.trailLim.push(this.trailLen);
      const lit = this.phase[v] === 1 ? 2 * v : 2 * v + 1;
      this.enqueue(lit, -1, -1);
    }
  }
  reduceLearned() {
    if (this.learned.length < 5000) return;
    const locked = new Set();
    for (let v = 0; v < this.nVars; v++) {
      if (this.assign[v] !== -1 && this.reason[v] >= 0) locked.add(this.reason[v]);
    }
    // compute LBD for each learned clause and delete the worse half
    const scored = [];
    for (const ci of this.learned) {
      const cl = this.clauses[ci];
      if (!cl) continue;
      scored.push({ ci, lbd: cl.lbd || 99, len: cl.lits.length });
    }
    scored.sort((a, b) => (b.lbd - a.lbd) || (b.len - a.len));
    const keep = new Set();
    const nKeep = Math.floor(scored.length / 2);
    for (let i = scored.length - 1; i >= scored.length - nKeep; i--) keep.add(scored[i].ci);
    const kept = [];
    for (const ci of this.learned) {
      if (locked.has(ci) || keep.has(ci) || this.clauses[ci].lits.length <= 2) { kept.push(ci); continue; }
      // remove from watch lists (mark deleted by emptying lits)
      const cl = this.clauses[ci];
      for (const l of [cl.lits[cl.w0], cl.lits[cl.w1]]) {
        const wl = this.watch[neg(l)];
        const ix = wl.indexOf(ci);
        if (ix >= 0) { wl[ix] = wl[wl.length - 1]; wl.pop(); }
      }
      this.clauses[ci] = null;
    }
    this.learned = kept;
  }
  setInitialPhases(phases, activities) {
    for (let v = 0; v < this.nVars; v++) {
      if (phases) this.phase[v] = phases[v] ? 1 : 0;
      if (activities) this.activity[v] = activities[v];
    }
    // rebuild heap over unassigned vars
    this.heapLen = 0;
    for (let v = 0; v < this.nVars; v++) {
      this.heapPos[v] = -1;
      if (this.assign[v] === -1) this.heapPush(v);
    }
  }
  model() {
    const out = new Int8Array(this.nVars);
    for (let v = 0; v < this.nVars; v++) out[v] = this.assign[v] === 1 ? 1 : 0;
    return out;
  }
}

// ---- line fill marginals (exact DP counts, all cells unknown) ----
// Returns per-cell fill probability for a line (clue) of length n.
function lineMarginals(n, clue) {
  const k = clue.length;
  const CAP = 1e12;
  const fwd = [];
  for (let b = 0; b <= k; b++) fwd.push(new Float64Array(n + 1));
  fwd[0][0] = 1;
  for (let i = 1; i <= n; i++) fwd[0][i] = fwd[0][i - 1];
  for (let b = 1; b <= k; b++) {
    const c = clue[b - 1];
    for (let i = 1; i <= n; i++) {
      let t = fwd[b][i - 1];
      const s2 = i - c;
      if (s2 >= 0) t += b === 1 ? fwd[0][s2] : fwd[b - 1][s2 - 1];
      fwd[b][i] = Math.min(t, CAP);
    }
  }
  const bwd = [];
  for (let b = 0; b <= k; b++) bwd.push(new Float64Array(n + 2));
  for (let i = n; i >= 0; i--) bwd[k][i] = 1;
  for (let b = k - 1; b >= 0; b--) {
    const c = clue[b];
    for (let i = n; i >= 0; i--) {
      let t = i < n ? bwd[b][i + 1] : 0;
      const e = i + c;
      if (e <= n) t += b === k - 1 ? bwd[k][e] : bwd[b + 1][e + 1];
      bwd[b][i] = Math.min(t, CAP);
    }
  }
  const total = fwd[k][n];
  const out = new Float64Array(n);
  for (let b = 0; b < k; b++) {
    const c = clue[b];
    for (let s2 = 0; s2 + c <= n; s2++) {
      const pre = b === 0 ? fwd[0][s2] : fwd[b][s2 - 1];
      const e = s2 + c;
      const suf = b === k - 1 ? bwd[k][e] : bwd[b + 1][e + 1];
      const ways = Math.min(pre * suf, CAP);
      for (let j = s2; j < e; j++) out[j] += ways;
    }
  }
  for (let i = 0; i < n; i++) out[i] = total > 0 ? out[i] / total : 0.5;
  // per-block start marginals: startMarg[b] = Float64Array over starts
  const starts = [];
  for (let b = 0; b < k; b++) {
    const c = clue[b];
    let minS = 0;
    for (let j = 0; j < b; j++) minS += clue[j] + 1;
    let rem = 0;
    for (let j = b; j < k; j++) rem += clue[j] + (j < k - 1 ? 1 : 0);
    const maxS = n - rem;
    const arr = new Float64Array(Math.max(0, maxS - minS + 1));
    for (let s2 = minS; s2 <= maxS; s2++) {
      const pre = b === 0 ? fwd[0][s2] : fwd[b][s2 - 1];
      const e = s2 + c;
      const suf = b === k - 1 ? bwd[k][e] : bwd[b + 1][e + 1];
      arr[s2 - minS] = total > 0 ? Math.min(pre * suf, CAP) / total : 0;
    }
    starts.push({ minS, arr });
  }
  return { cell: out, starts };
}

// Combined row+column marginals per cell, as initial phases for the solver.
function cellMarginals(puzzle) {
  const { width: W, height: H, rows, cols } = puzzle;
  const pRow = new Float64Array(W * H);
  const pCol = new Float64Array(W * H);
  for (let y = 0; y < H; y++) {
    const m = lineMarginals(W, rows[y]).cell;
    for (let x = 0; x < W; x++) pRow[y * W + x] = m[x];
  }
  for (let x = 0; x < W; x++) {
    const m = lineMarginals(H, cols[x]).cell;
    for (let y = 0; y < H; y++) pCol[y * W + x] = m[y];
  }
  const p = new Float64Array(W * H);
  for (let i = 0; i < W * H; i++) {
    const pr = Math.min(0.999, Math.max(0.001, pRow[i]));
    const pc = Math.min(0.999, Math.max(0.001, pCol[i]));
    p[i] = (pr * pc) / (pr * pc + (1 - pr) * (1 - pc));
  }
  return p;
}

// ---- nonogram encoding ----
function buildNonogram(puzzle) {
  const { width: W, height: H, rows, cols } = puzzle;
  // var ids: cells first, then block-start vars per line
  const cellVar = (x, y) => y * W + x;
  let nVars = W * H;
  const lineStarts = []; // per line: array of {var, block, start, len}
  const lines = [];
  for (let y = 0; y < H; y++) lines.push({ clue: rows[y], n: W, isRow: true, idx: y });
  for (let x = 0; x < W; x++) lines.push({ clue: cols[x], n: H, isRow: false, idx: x });
  for (const ln of lines) {
    const starts = [];
    const k = ln.clue.length;
    // prefix sums of clue lengths to bound starts
    for (let b = 0; b < k; b++) {
      const c = ln.clue[b];
      // min start: sum of previous blocks + separators
      let minS = 0;
      for (let j = 0; j < b; j++) minS += ln.clue[j] + 1;
      // max start: n - (remaining blocks + separators)
      let rem = 0;
      for (let j = b; j < k; j++) rem += ln.clue[j] + (j < k - 1 ? 1 : 0);
      const maxS = ln.n - rem;
      for (let s = minS; s <= maxS; s++) {
        starts.push({ v: nVars++, block: b, start: s, len: c });
      }
    }
    lineStarts.push(starts);
  }
  const solver = new CDCL(nVars);
  const startVarOf = (li, b, s) => {
    for (const st of lineStarts[li]) if (st.block === b && st.start === s) return st.v;
    return -1;
  };
  // clauses per line
  for (let li = 0; li < lines.length; li++) {
    const ln = lines[li];
    const k = ln.clue.length;
    const starts = lineStarts[li];
    if (k === 0) {
      // all cells empty
      for (let i = 0; i < ln.n; i++) {
        const cv = ln.isRow ? cellVar(i, ln.idx) : cellVar(ln.idx, i);
        solver.addUnit(2 * cv + 1);
      }
      continue;
    }
    // (a) each block starts exactly once
    for (let b = 0; b < k; b++) {
      const bs = starts.filter((st) => st.block === b);
      if (bs.length === 0) { solver.ok = false; return solver; }
      solver.addClause(bs.map((st) => 2 * st.v));
      for (let i = 0; i < bs.length; i++) {
        for (let j = i + 1; j < bs.length; j++) {
          solver.addBinary(2 * bs[i].v + 1, 2 * bs[j].v + 1);
        }
      }
    }
    // (b) ordering between consecutive blocks
    for (let b = 0; b < k - 1; b++) {
      const cur = starts.filter((st) => st.block === b);
      const nxt = starts.filter((st) => st.block === b + 1);
      for (const st of cur) {
        for (const st2 of nxt) {
          if (st2.start < st.start + st.len + 1) {
            solver.addBinary(2 * st.v + 1, 2 * st2.v + 1);
          }
        }
      }
    }
    // (c) cell linking
    for (let i = 0; i < ln.n; i++) {
      const cv = ln.isRow ? cellVar(i, ln.idx) : cellVar(ln.idx, i);
      const covering = starts.filter((st) => i >= st.start && i < st.start + st.len);
      for (const st of covering) {
        solver.addBinary(2 * st.v + 1, 2 * cv);
      }
      if (covering.length === 0) {
        solver.addUnit(2 * cv + 1);
      } else {
        solver.addClause([2 * cv + 1, ...covering.map((st) => 2 * st.v)]);
      }
    }
  }
  return solver;
}

function solveWithSat(puzzle, conflictBudget, useMarginals) {
  const solver = buildNonogram(puzzle);
  if (useMarginals) {
    const p = cellMarginals(puzzle);
    const phases = new Uint8Array(solver.nVars);
    const acts = new Float64Array(solver.nVars);
    const { width: W, height: H, rows, cols } = puzzle;
    for (let i = 0; i < W * H; i++) {
      phases[i] = p[i] >= 0.5 ? 1 : 0;
      acts[i] = 1 + Math.abs(p[i] - 0.5);
    }
    solver.setInitialPhases(phases, acts);
  }
  const res = solver.solve(conflictBudget);
  if (res !== 'sat') return { status: res, conflicts: solver.conflicts, decisions: solver.decisions, propagations: solver.propagations };
  const model = solver.model();
  const { width: W, height: H } = puzzle;
  const grid = new Int8Array(W * H);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) grid[y * W + x] = model[y * W + x] === 1 ? 1 : -1;
  return { status: 'sat', conflicts: solver.conflicts, decisions: solver.decisions, propagations: solver.propagations, grid };
}

// ---- dispatch ----------------------------------------------------------
// Deterministic work budgets (conflict counts, never the wall clock).
// Small puzzles go to the exact DFS; larger ones to the CDCL SAT solver.
let globalConflictsLeft = 170000;

function verifyGrid(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  const clueOf = (cells) => {
    const out = [];
    let run = 0;
    for (const c of cells) {
      if (c === FILLED) run++;
      else if (run > 0) { out.push(run); run = 0; }
    }
    if (run > 0) out.push(run);
    return out;
  };
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    const row = [];
    for (let x = 0; x < W; x++) row.push(grid[y * W + x]);
    if (!same(clueOf(row), rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    const col = [];
    for (let y = 0; y < H; y++) col.push(grid[y * W + x]);
    if (!same(clueOf(col), cols[x])) return false;
  }
  return true;
}

function fallbackGrid(puzzle) {
  const { width: W, height: H, rows, cols } = puzzle;
  const grid = new Int8Array(W * H);
  propagate(grid, W, H, rows, cols, null);
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) grid[i] = EMPTY;
  return grid;
}

function solvePuzzle(puzzle) {
  const area = puzzle.width * puzzle.height;
  if (area <= 1000) return solvePuzzleDFS(puzzle);
  const cap = area <= 2600 ? 170000 : 2000;
  const budget = Math.min(cap, globalConflictsLeft);
  if (budget <= 0) return fallbackGrid(puzzle);
  const r = solveWithSat(puzzle, budget, true);
  globalConflictsLeft -= r.conflicts;
  if (r.status === 'sat' && r.grid && verifyGrid(puzzle, r.grid)) return r.grid;
  return fallbackGrid(puzzle);
}

function main() {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(I).sort();
  const puzzles = ids.map((id) => ({
    id,
    puzzle: parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')),
  }));
  // Smallest first, so the shared conflict budget goes to the puzzles
  // most likely to be solved within it. Ties break by id (deterministic).
  puzzles.sort((a, b) => (a.puzzle.width * a.puzzle.height - b.puzzle.width * b.puzzle.height) || (a.id < b.id ? -1 : 1));
  for (const { id, puzzle } of puzzles) {
    const grid = solvePuzzle(puzzle);
    const lines = [];
    for (let y = 0; y < puzzle.height; y++) {
      let s = '';
      for (let x = 0; x < puzzle.width; x++) s += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
      lines.push(s);
    }
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), lines.join('\n') + '\n');
  }
}

main();
