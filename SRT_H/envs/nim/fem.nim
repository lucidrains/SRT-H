## Shared Stable Neo-Hookean Tetrahedral FEM mesh & XPBD solver (Macklin & Muller 2021).

import std/[math, tables]
import ./math3d

type
  Tet* = object
    idx*: array[4, int32]
    dmInv*: Mat3
    dmInvT*: Mat3 # precomputed transpose -> zero transpose work in hot loop
    restVol*, mu*, lam*, gamma*: float64
    groupId*: int32

  SurfTri* = object
    idx*: array[3, int32]
    tetId*, groupId*: int32

  FemMesh* = object
    pos*, prevPos*, restPos*, vel*: seq[Vec3]
    invMass*: seq[float64]
    groupId*: seq[int32]
    tets*: seq[Tet]
    surfTris*: seq[SurfTri]

proc clear*(m: var FemMesh) =
  m.pos.setLen(0); m.prevPos.setLen(0); m.restPos.setLen(0); m.vel.setLen(0)
  m.invMass.setLen(0); m.groupId.setLen(0)
  m.tets.setLen(0); m.surfTris.setLen(0)

proc addKuhnGrid*(
  m: var FemMesh,
  groupId: int32, nx, ny, nz: int,
  youngModulus, poisson, density: float64,
  minVertMass: float64,
  posFn: proc(fx, fy, fz: float64): Vec3,
  fixedFn: proc(ix, iy, iz, nx, ny, nz: int): bool,
): int =
  ## Appends a conforming Kuhn 5-tet grid to `m` and returns the base vertex index.
  let baseV = m.pos.len
  template vid(ix, iy, iz: int): int32 =
    int32(baseV + (ix * (ny + 1) + iy) * (nz + 1) + iz)

  let muL = youngModulus / (2.0 * (1.0 + poisson))
  let lamL = youngModulus * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson)) + muL
  let gamL = 1.0 + muL / lamL

  for ix in 0..nx:
    let fx = float64(ix) / float64(nx)
    for iy in 0..ny:
      let fy = float64(iy) / float64(ny)
      for iz in 0..nz:
        let p = posFn(fx, fy, float64(iz) / float64(nz))
        m.pos.add(p); m.prevPos.add(p); m.restPos.add(p); m.vel.add(Vec3Zero)
        m.invMass.add(0.0); m.groupId.add(groupId)

  var vmass = newSeq[float64](m.pos.len)

  template addTet(a, b, c0, d0: int32) =
    var c = c0; var d = d0
    var dm = mat3(m.pos[b] - m.pos[a], m.pos[c] - m.pos[a], m.pos[d] - m.pos[a])
    var dt = dm.det()
    if dt < 0.0:
      swap(c, d)
      dm = mat3(m.pos[b] - m.pos[a], m.pos[c] - m.pos[a], m.pos[d] - m.pos[a])
      dt = dm.det()
    if dt >= 1e-18:
      let rv = dt / 6.0
      let tm = rv * density * 0.25
      vmass[a] += tm; vmass[b] += tm; vmass[c] += tm; vmass[d] += tm
      let dmInv = dm.inverse()
      m.tets.add(Tet(
        idx: [a, b, c, d], dmInv: dmInv, dmInvT: dmInv.transpose(),
        restVol: rv, mu: muL, lam: lamL, gamma: gamL, groupId: groupId,
      ))

  for ix in 0..<nx:
    for iy in 0..<ny:
      for iz in 0..<nz:
        let p000 = vid(ix, iy, iz);     let p100 = vid(ix + 1, iy, iz)
        let p010 = vid(ix, iy + 1, iz); let p110 = vid(ix + 1, iy + 1, iz)
        let p001 = vid(ix, iy, iz + 1); let p101 = vid(ix + 1, iy, iz + 1)
        let p011 = vid(ix, iy + 1, iz + 1); let p111 = vid(ix + 1, iy + 1, iz + 1)
        if ((ix + iy + iz) and 1) == 0:
          addTet(p000, p100, p110, p101); addTet(p000, p110, p010, p011)
          addTet(p000, p001, p101, p011); addTet(p111, p110, p101, p011)
          addTet(p000, p110, p101, p011)
        else:
          addTet(p100, p110, p010, p111); addTet(p000, p100, p010, p001)
          addTet(p100, p101, p001, p111); addTet(p010, p011, p001, p111)
          addTet(p100, p010, p001, p111)

  for ix in 0..nx:
    for iy in 0..ny:
      for iz in 0..nz:
        let v = vid(ix, iy, iz)
        m.invMass[v] = if fixedFn(ix, iy, iz, nx, ny, nz): 0.0 else: 1.0 / max(vmass[v], minVertMass)
  baseV

proc extractSurface*(m: var FemMesh) =
  ## Extracts outward-oriented boundary triangles for all tetrahedra in `m`.
  m.surfTris.setLen(0)
  type FaceInfo = object
    count: int
    v: array[3, int32]
    tetId, opp: int32

  var fcount = initOrderedTable[(int32, int32, int32), FaceInfo]()
  const lf = [[1, 2, 3, 0], [0, 3, 2, 1], [0, 1, 3, 2], [0, 2, 1, 3]]
  for ti, t in m.tets:
    for f in 0..3:
      let v0 = t.idx[lf[f][0]]; let v1 = t.idx[lf[f][1]]
      let v2 = t.idx[lf[f][2]]; let opp = t.idx[lf[f][3]]
      var sv = [v0, v1, v2]
      if sv[0] > sv[1]: swap(sv[0], sv[1])
      if sv[1] > sv[2]: swap(sv[1], sv[2])
      if sv[0] > sv[1]: swap(sv[0], sv[1])
      let key = (sv[0], sv[1], sv[2])
      var fi = fcount.getOrDefault(key)
      inc fi.count
      fi.v = [v0, v1, v2]; fi.tetId = int32(ti); fi.opp = opp
      fcount[key] = fi

  for fi in fcount.values:
    if fi.count == 1:
      let a = m.pos[fi.v[0]]; let b = m.pos[fi.v[1]]; let c = m.pos[fi.v[2]]
      var v0 = fi.v[0]; var v1 = fi.v[1]; var v2 = fi.v[2]
      if dot(cross(b - a, c - a), m.pos[fi.opp] - a) > 0.0:
        swap(v1, v2)
      m.surfTris.add(SurfTri(idx: [v0, v1, v2], tetId: fi.tetId, groupId: m.tets[fi.tetId].groupId))

template applyTetGradient(m: var FemMesh, i0, i1, i2, i3: int32, w0, w1, w2, w3: float64,
                          G: Mat3, C, alpha: float64) =
  let g1 = G.c0; let g2 = G.c1; let g3 = G.c2; let g0 = -(g1 + g2 + g3)
  let denom = w0 * norm2(g0) + w1 * norm2(g1) + w2 * norm2(g2) + w3 * norm2(g3) + alpha
  if denom > 1e-14:
    let dl = -C / denom
    m.pos[i0] += (w0 * dl) * g0
    m.pos[i1] += (w1 * dl) * g1
    m.pos[i2] += (w2 * dl) * g2
    m.pos[i3] += (w3 * dl) * g3

proc solveNeoHookean*(m: var FemMesh, invH2: float64) =
  ## Stable Neo-Hookean XPBD projection (deviatoric + hydrostatic).
  for t in m.tets:
    let i0 = t.idx[0]; let i1 = t.idx[1]; let i2 = t.idx[2]; let i3 = t.idx[3]
    let w0 = m.invMass[i0]; let w1 = m.invMass[i1]; let w2 = m.invMass[i2]; let w3 = m.invMass[i3]
    if w0 + w1 + w2 + w3 <= 0.0: continue

    # Deviatoric constraint C_D = ||F||_F
    block:
      let p0 = m.pos[i0]
      let F = mat3(m.pos[i1] - p0, m.pos[i2] - p0, m.pos[i3] - p0) * t.dmInv
      let rS = sqrt(norm2(F.c0) + norm2(F.c1) + norm2(F.c2))
      if rS > 1e-12:
        let invR = 1.0 / rS
        let G = mat3(F.c0 * invR, F.c1 * invR, F.c2 * invR) * t.dmInvT
        applyTetGradient(m, i0, i1, i2, i3, w0, w1, w2, w3, G, rS, invH2 / (t.mu * t.restVol))

    # Hydrostatic constraint C_H = det(F) - gamma
    block:
      let p0 = m.pos[i0]
      let F = mat3(m.pos[i1] - p0, m.pos[i2] - p0, m.pos[i3] - p0) * t.dmInv
      let G = mat3(cross(F.c1, F.c2), cross(F.c2, F.c0), cross(F.c0, F.c1)) * t.dmInvT
      applyTetGradient(m, i0, i1, i2, i3, w0, w1, w2, w3, G, F.det() - t.gamma, invH2 / (t.lam * t.restVol))
