// Rubik's Cube solver entry for make.fun rubiks-cube-solver-01-run-20261206.
// MIT License — this driver is original work (c) 2026 Linda Ayu Pramestika; it reuses the kit's
// two-phase solver (cube.mjs, twophase.mjs) under its MIT licence, see LICENSE and NOTICE.
//
// Strategy: the house baseline takes the two-phase solver's FIRST solution (max 22 moves). The
// kit's solve() keeps searching for shorter ones until a node budget is spent, so this driver
// spends a fixed, deterministic node budget on SIX searches per cube and keeps the shortest
// verified solution:
//   - 3 axes: the cube as drawn, and reoriented so the R/L axis and the F/B axis become U/D
//     (the two-phase subgroup depends on which axis is U/D, so each orientation has a
//     different search profile and a different shortest solution);
//   - direct and inverse: solving the inverse cube and inverting the move sequence back gives
//     a solution of the same length for the original cube, from a different search tree.
// Node budgets (never the wall clock) keep the two graded executions byte-identical: 7,000,000
// nodes per search, 6 searches per cube, 10 cubes = 420,000,000 nodes plus one table build,
// about 26 s on the dev machine, well inside the 60 s wall on one CPU.
// Every solution is verified by replaying it on the cube before it is written; a fallback
// first-solution search covers the (never observed) case of a search returning nothing.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { Cube, moveName } from './cube.mjs';
import { initTables, solve } from './twophase.mjs';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
/** Search nodes per orientation per cube (deterministic budget, not wall time). */
const NODES = 7000000;
/** 14 moves is the smallest possible par (scramble length 16 less 2), so it always scores 1000. */
const STOP_AT = 14;

const FACES = 'URFDLB';
const NORMALS = [[0, 1, 0], [1, 0, 0], [0, 0, 1], [0, -1, 0], [-1, 0, 0], [0, 0, -1]];

/** Position of facelet (r, c) on face f (x right, y up, z toward the viewer). */
function pos(face, r, c) {
  switch (face) {
    case 0: return [c - 1, 1, r - 1];
    case 1: return [1, 1 - r, 1 - c];
    case 2: return [c - 1, 1 - r, 1];
    case 3: return [c - 1, -1, 1 - r];
    case 4: return [-1, 1 - r, c - 1];
    case 5: return [1 - c, 1 - r, -1];
  }
}
/** Facelet index from (face, position). */
function idx(face, x, y, z) {
  let r, c;
  switch (face) {
    case 0: r = z + 1; c = x + 1; break;
    case 1: r = 1 - y; c = 1 - z; break;
    case 2: r = 1 - y; c = x + 1; break;
    case 3: r = 1 - z; c = x + 1; break;
    case 4: r = 1 - y; c = z + 1; break;
    case 5: r = 1 - y; c = 1 - x; break;
  }
  return face * 9 + r * 3 + c;
}
const nidx = (n) => NORMALS.findIndex((m) => m.join() === n.join());

/**
 * Reorient a facelet string: the same cube state with a different axis as U/D. A facelet is
 * (position, normal); the rotation moves both, and the letters are relabelled by sigma (old
 * face -> new face) so centres match their faces again. Returns { facelets, faceMap } where
 * faceMap[newFace] = oldFace, so a move of face f' on the reoriented cube maps back to a move
 * of face faceMap[f'] (same power) on the original cube.
 */
function rotateFacelets(s, rot) {
  const sigma = NORMALS.map((n) => nidx(rot(...n)));
  const faceMap = new Array(6);
  for (let g = 0; g < 6; g++) faceMap[sigma[g]] = g;
  const out = new Array(54);
  for (let f = 0; f < 6; f++) {
    for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) {
      const i = f * 9 + r * 3 + c;
      const p2 = rot(...pos(f, r, c));
      out[idx(sigma[f], ...p2)] = FACES[sigma[FACES.indexOf(s[i])]];
    }
  }
  return { facelets: out.join(''), faceMap };
}
const ROT_ID = (x, y, z) => [x, y, z];
const ROT_X = (x, y, z) => [x, -z, y]; // new U/D = old B/F axis
const ROT_Z = (x, y, z) => [-y, x, z]; // new U/D = old R/L axis
const ROTS = [ROT_ID, ROT_X, ROT_Z];

/** The inverse cube (cubie inversion). A solution S' for C^-1 gives, inverted, a solution for C. */
function invertCube(c) {
  const inv = new Cube();
  for (let i = 0; i < 8; i++) { inv.cp[c.cp[i]] = i; inv.co[c.cp[i]] = (3 - c.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { inv.ep[c.ep[i]] = i; inv.eo[c.ep[i]] = c.eo[i]; }
  return inv;
}
/** Invert one move (quarter <-> counter-quarter, half stays). */
const invertMove = (m) => ((m / 3) | 0) * 3 + (m % 3 === 1 ? 1 : 2 - (m % 3));

initTables();
for (const id of readdirSync(I).sort()) {
  const facelets = readFileSync(join(I, id, 'cube.txt'), 'utf8').trim();
  const orig = Cube.fromFacelets(facelets);
  if (orig === null) throw new Error(`${id}/cube.txt names no cube`);
  const invFacelets = invertCube(orig).toFacelets();

  let best = null;
  let bestLen = Infinity;
  for (const [src, fs] of [['dir', facelets], ['inv', invFacelets]]) {
    for (const rot of ROTS) {
      const { facelets: rf, faceMap } = rotateFacelets(fs, rot);
      const cube = Cube.fromFacelets(rf);
      if (cube === null) throw new Error(`${id}: reoriented cube is invalid`);
      const { moves } = solve(cube, { maxLength: 22, nodes: NODES, first: false });
      if (moves === null) continue;
      let sol;
      if (src === 'dir') {
        sol = moves.map((m) => faceMap[(m / 3) | 0] * 3 + (m % 3));
      } else {
        sol = moves.map((m) => faceMap[(m / 3) | 0] * 3 + (m % 3)).reverse().map(invertMove);
      }
      if (sol.length < bestLen) { bestLen = sol.length; best = sol; }
      if (bestLen <= STOP_AT) break;
    }
    if (bestLen <= STOP_AT) break;
  }
  if (best === null) {
    // Insurance only: the deep searches always find a solution on the practice set, but a
    // scored cube must never be left unanswered.
    const { moves } = solve(orig, { maxLength: 22, first: true });
    if (moves === null) throw new Error(`${id}: no solution found`);
    best = moves;
  }
  const check = Cube.fromFacelets(facelets);
  check.apply(best);
  if (!check.isSolved()) throw new Error(`${id}: solution does not solve the cube`);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), best.map(moveName).join(' ') + '\n');
}
