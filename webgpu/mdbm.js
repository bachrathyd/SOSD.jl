// Stability boundary ρ = 1 by the multi-dimensional bisection method (MDBM, Bachrathy & Stépán),
// 2-D, one function f = log ρ: evaluate f on a small initial grid, keep the cells whose corner
// values change sign (zeroth-order bracketing, as MultiDimensionalBisectionMethod.jl with
// interpolationorder = 0), split them into 4, evaluate only the new corner points, repeat. Every
// refinement stage's new points are evaluated in ONE batched GPU call.
//
// Refinement (as in MultiDimensionalBisectionMethod.jl v1.2):
// - uniform (tol = 0): every bracketing cell is halved at every iteration;
// - adaptive (tol > 0): a bracketing cell is halved only while its estimated point error is above
//   tol (relative to the box width of each axis). Error indicator ':model': the largest
//   difference, inside the cell, between the linear model (least-squares plane of the 4 corner
//   values) of the parent and that of the cell, as a distance, divided by 4 (the reduction of a
//   smooth function's error by one halving); at least 1/4 of the parent's indicator. Cells of the
//   initial grid and of the neighbour check count as not converged. `iterations` is then the
//   maximal number of halvings.
// - region colour (sdtol > 0): the cells of the stable region (all corners ρ < 1) are kept as well
//   and halved while log10 ρ varies over their corners by more than sdtol: the interior is then
//   coloured from the MDBM points (side data), finer where ρ changes fast.
// Neighbour check (checkneighbour!, directional): a face of a kept cell whose two corners change
// sign is crossed by the boundary, so the cell of the same size behind that face is added (unless
// that area is already covered by a kept cell) and traced further until no new cell appears. This
// recovers branches lost where a coarser cell did not show a sign change. Default: once, at the
// end (few points per round, almost sequential: evalNeighbour, the CPU pool); optionally after
// every iteration. The boundary is drawn by first-order (linear) interpolation of f along the
// cell edges.

const LOG10 = Math.LN10;

/**
 * @param evalBatch async (Float32Array xy) -> Float32Array rho
 * @param opt { neighbour: 'end'|'every'|'off', tol: 0 | relative point tolerance,
 *              sdtol: 0 | log10 ρ spread for the region colour, cancel, onStage, evalNeighbour, init }
 * @returns { segments: [[x0,y0,x1,y1], ...], region: [[x0,y0,x1,y1,l00,l10,l11,l01], ...] (sdtol > 0:
 *            stable cells with log10 ρ at their corners), points: Float32Array xy, rho: Float32Array,
 *            stages: [...], cells, finest }
 */
export async function mdbmBoundary(evalBatch, box, nx0, ny0, iters, opt = {}) {
  const { neighbour = 'end', cancel = () => false, onStage = null, evalNeighbour = evalBatch, init = null,
          tol = 0, sdtol = 0 } = opt;
  const F = 1 << iters;                       // fine lattice units per initial cell
  const NXf = (nx0 - 1) * F, NYf = (ny0 - 1) * F;
  const key = (i, j) => i * (NYf + 1) + j;
  const ckey = (i, j, s) => key(i, j) * 32 + Math.log2(s);     // cell key: corner + size
  const X = (i) => box.x0 + (box.x1 - box.x0) * i / NXf;
  const Y = (j) => box.y0 + (box.y1 - box.y0) * j / NYf;
  const val = new Map();                      // key -> f = log ρ (±50 for overflow / no value)
  const stages = [];
  const allPts = [], allRho = [];
  const logf = (r) => (r > 0 && isFinite(r) ? Math.log(r) : (r > 0 ? 50 : -50));

  async function evalMissing(list, ev = evalBatch) {   // list of [i, j] lattice points
    const need = [], seen = new Set();
    for (const [i, j] of list) {
      const k = key(i, j);
      if (!val.has(k) && !seen.has(k)) { seen.add(k); need.push([i, j]); }
    }
    if (!need.length) return 0;
    const xy = new Float32Array(2 * need.length);
    need.forEach(([i, j], q) => { xy[2 * q] = X(i); xy[2 * q + 1] = Y(j); });
    const rho = await ev(xy);
    need.forEach(([i, j], q) => {
      val.set(key(i, j), logf(rho[q]));
      allPts.push(xy[2 * q], xy[2 * q + 1]); allRho.push(rho[q]);
    });
    return need.length;
  }
  const f = (i, j) => val.get(key(i, j));
  const corners = (c) => [[c.i, c.j], [c.i + c.s, c.j], [c.i + c.s, c.j + c.s], [c.i, c.j + c.s]];
  const brackets = (c) => {
    let pos = false, neg = false;
    for (const [i, j] of corners(c)) { const v = f(i, j); if (v >= 0) pos = true; else neg = true; }
    return pos && neg;
  };
  const stableCell = (c) => corners(c).every(([i, j]) => f(i, j) < 0);
  // spread of log10 ρ over the corners (the side-data criterion)
  const spread = (c) => { const v = corners(c).map(([i, j]) => f(i, j)); return (Math.max(...v) - Math.min(...v)) / LOG10; };

  // linear model of a cell in box-normalized coordinates (x/W, y/H): value at the centre and gradient
  function model(c) {
    const [v0, v1, v2, v3] = corners(c).map(([i, j]) => f(i, j));
    return { a: (v0 + v1 + v2 + v3) / 4, xc: (c.i + c.s / 2) / NXf, yc: (c.j + c.s / 2) / NYf,
             gx: ((v1 + v2) - (v0 + v3)) / 2 / (c.s / NXf), gy: ((v2 + v3) - (v0 + v1)) / 2 / (c.s / NYf) };
  }
  const mval = (m, x, y) => m.a + m.gx * (x - m.xc) + m.gy * (y - m.yc);
  // ':model' indicator of child c against its parent's model mp (normalized distance)
  function modelError(c, mp, parentErr) {
    const mc = model(c), g = Math.hypot(mp.gx, mp.gy);
    let d = 0;
    for (const [i, j] of corners(c)) d = Math.max(d, Math.abs(mval(mp, i / NXf, j / NYf) - mval(mc, i / NXf, j / NYf)));
    const e = g > 0 && isFinite(d) ? d / g / 4 : Infinity;
    return isFinite(parentErr) ? Math.max(e, parentErr / 4) : e;   // initial / neighbour cells: no inherited bound
  }
  // a bracketing cell needs a split; a region cell (stable interior) too, if its colour varies
  const wantSplit = (c) => c.s > 1 && (c.region ? spread(c) > sdtol : (tol > 0 ? c.err > tol : true));

  // boundary segments: edge crossings of f inside each cell (first-order interpolation)
  function segmentsOf(list) {
    const segments = [];
    for (const c of list) {
      if (c.region) continue;
      const P = corners(c), v = P.map(([i, j]) => f(i, j)), pts = [];
      for (let e = 0; e < 4; e++) {
        const a = v[e], b = v[(e + 1) % 4];
        if ((a >= 0) !== (b >= 0)) {
          const t = a / (a - b), A = P[e], B = P[(e + 1) % 4];
          pts.push([X(A[0] + t * (B[0] - A[0])), Y(A[1] + t * (B[1] - A[1]))]);
        }
      }
      if (pts.length >= 2) segments.push([...pts[0], ...pts[1]]);
      if (pts.length === 4) segments.push([...pts[2], ...pts[3]]);
    }
    return segments;
  }
  function regionOf(list) {
    if (!(sdtol > 0)) return null;
    const out = [];
    for (const c of list) {
      if (!c.region && !stableCell(c)) continue;
      const [v0, v1, v2, v3] = corners(c).map(([i, j]) => f(i, j) / LOG10);
      out.push([X(c.i), Y(c.j), X(c.i + c.s), Y(c.j + c.s), v0, v1, v2, v3]);
    }
    return out;
  }
  const result = () => ({ segments: segmentsOf(cells), region: regionOf(cells), points: Float32Array.from(allPts),
                          rho: Float32Array.from(allRho), stages, cells: cells.length, finest: [NXf + 1, NYf + 1] });

  let cells = [];
  // initial grid: evaluated here, or given (init: ρ on the nx0 × ny0 grid, row-major in y, e.g.
  // the brute-force chart)
  if (init) {
    for (let a = 0; a < nx0; a++) for (let b = 0; b < ny0; b++) val.set(key(a * F, b * F), logf(init[b * nx0 + a]));
    stages.push({ stage: 'initial grid (given)', n: 0 });
  } else {
    const pts0 = [];
    for (let a = 0; a < nx0; a++) for (let b = 0; b < ny0; b++) pts0.push([a * F, b * F]);
    stages.push({ stage: 'initial grid', n: await evalMissing(pts0) });
  }
  for (let a = 0; a < nx0 - 1; a++) for (let b = 0; b < ny0 - 1; b++) {
    const c = { i: a * F, j: b * F, s: F, err: Infinity, region: false };
    if (brackets(c)) cells.push(c);
    else if (sdtol > 0 && stableCell(c)) { c.region = true; cells.push(c); }
  }
  onStage?.(stages[stages.length - 1], cells.length, result());

  // neighbour tracing: same-size cells behind sign-changing faces, unless the area is covered
  const FACES = [[0, 3, -1, 0], [1, 2, 1, 0], [0, 1, 0, -1], [3, 2, 0, 1]];   // corner pair, direction
  async function traceNeighbours(label, ev) {
    const bnd = cells.filter((c) => !c.region);
    if (!bnd.length) return;
    const have = new Set(), finer = new Set();          // kept cells; ancestors of kept cells
    for (const c of cells) {
      have.add(ckey(c.i, c.j, c.s));
      for (let s = c.s * 2; s <= F; s *= 2) finer.add(ckey(c.i - (c.i % s), c.j - (c.j % s), s));
    }
    const covered = (i, j, s) => {
      if (have.has(ckey(i, j, s)) || finer.has(ckey(i, j, s))) return true;
      for (let t = s * 2; t <= F; t *= 2) if (have.has(ckey(i - (i % t), j - (j % t), t))) return true;
      return false;
    };
    let front = bnd, added = 0, nEval = 0, rounds = 0;
    while (front.length && !cancel() && cells.length < 400000) {
      const cand = [];
      for (const c of front) {
        const v = corners(c).map(([i, j]) => f(i, j) >= 0), s = c.s;
        for (const [a, b, di, dj] of FACES) {
          if (v[a] === v[b]) continue;
          const i = c.i + di * s, j = c.j + dj * s;
          if (i < 0 || j < 0 || i + s > NXf || j + s > NYf || covered(i, j, s)) continue;
          have.add(ckey(i, j, s));
          cand.push({ i, j, s, err: Infinity, region: false });
        }
      }
      if (!cand.length) break;
      nEval += await evalMissing(cand.flatMap(corners), ev);
      front = cand.filter(brackets);
      added += front.length; rounds++;
      cells = cells.concat(front);
    }
    if (nEval || added) {
      stages.push({ stage: label, n: nEval, added, rounds });
      onStage?.(stages[stages.length - 1], cells.length, result());
    }
  }

  for (let it = 1; it <= iters; it++) {
    if (cancel()) break;
    const split = [], keep = [];
    for (const c of cells) (wantSplit(c) ? split : keep).push(c);
    if (!split.length) break;                       // adaptive: every cell is below the tolerance
    const kids = [];
    for (const c of split) {
      const s = c.s / 2, mp = c.region ? null : model(c);
      for (const [di, dj] of [[0, 0], [1, 0], [0, 1], [1, 1]]) kids.push({ i: c.i + di * s, j: c.j + dj * s, s, mp, perr: c.err });
    }
    const n = await evalMissing(kids.flatMap(corners));
    cells = keep;
    for (const k of kids) {
      if (brackets(k)) {
        cells.push({ i: k.i, j: k.j, s: k.s, region: false, err: k.mp ? modelError(k, k.mp, k.perr) : Infinity });
      } else if (sdtol > 0 && stableCell(k)) {
        cells.push({ i: k.i, j: k.j, s: k.s, region: true, err: 0 });
      }
    }
    stages.push({ stage: `iteration ${it}`, n, split: split.length });
    onStage?.(stages[stages.length - 1], cells.length, result());
    if (neighbour === 'every') await traceNeighbours(`neighbour check ${it}`, evalBatch);
  }
  if (neighbour === 'end' || (neighbour === 'every' && iters === 0)) await traceNeighbours('neighbour check', evalNeighbour);

  return result();
}
