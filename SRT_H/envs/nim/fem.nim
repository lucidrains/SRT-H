## Shared Stable Neo-Hookean Tetrahedral FEM mesh & XPBD solver (Macklin & Muller 2021).

import std/[math, tables]
import ./math3d

type
  Tet* = object
    idx*: array[4, int32]
    dmInv*: Mat3
    dmInvT*: Mat3 # precomputed transpose -> zero transpose work in hot loop
    restVol*, mu*, lam*, gamma*: float64
    fractureStretch*: float64
    groupId*: int32
    alive*: bool

  SurfTri* = object
    idx*: array[3, int32]
    tetId*, groupId*: int32

  SkinWeight* = object
    femIdx*: int32
    w*: float32

  VisTri* = object
    idx*: array[3, int32]
    groupId*: int32

  FemVisualSkin* = object
    built*: bool
    nVerts*: int
    wOff*: seq[int32]
    weights*: seq[SkinWeight]
    tris*: seq[VisTri]
    pos*, restPos*: seq[Vec3]
    bloodStain*, bileStain*, thermalDamage*, temp*: seq[float32]

  FemMesh* = object
    pos*, prevPos*, restPos*, vel*: seq[Vec3]
    invMass*: seq[float64]
    groupId*: seq[int32]
    bloodStain*, bileStain*, temp*, tempScratch*, thermalDamage*: seq[float32]
    tets*: seq[Tet]
    surfTris*: seq[SurfTri]
    vis*: FemVisualSkin
    topologyDirty*, thermalActive*, hasThermalDamage*: bool
    brokenTets*, thermalAblatedTets*: int32

const FemBodyTempC* = 37.0'f32

proc clear*(m: var FemMesh) =
  m.pos.setLen(0); m.prevPos.setLen(0); m.restPos.setLen(0); m.vel.setLen(0)
  m.invMass.setLen(0); m.groupId.setLen(0)
  m.bloodStain.setLen(0); m.bileStain.setLen(0)
  m.temp.setLen(0); m.tempScratch.setLen(0); m.thermalDamage.setLen(0)
  m.tets.setLen(0); m.surfTris.setLen(0)
  m.topologyDirty = false; m.thermalActive = false; m.hasThermalDamage = false
  m.brokenTets = 0'i32; m.thermalAblatedTets = 0'i32
  m.vis.built = false; m.vis.nVerts = 0
  m.vis.wOff.setLen(0); m.vis.weights.setLen(0); m.vis.tris.setLen(0)
  m.vis.pos.setLen(0); m.vis.restPos.setLen(0)
  m.vis.bloodStain.setLen(0); m.vis.bileStain.setLen(0); m.vis.thermalDamage.setLen(0); m.vis.temp.setLen(0)

proc addKuhnGrid*(
  m: var FemMesh,
  groupId: int32, nx, ny, nz: int,
  youngModulus, poisson, density: float64,
  minVertMass: float64,
  posFn: proc(fx, fy, fz: float64): Vec3,
  fixedFn: proc(ix, iy, iz, nx, ny, nz: int): bool,
  fractureStretch: float64 = 0.0,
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
        m.bloodStain.add(0.0'f32); m.bileStain.add(0.0'f32)
        m.temp.add(FemBodyTempC); m.thermalDamage.add(0.0'f32)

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
        restVol: rv, mu: muL, lam: lamL, gamma: gamL,
        fractureStretch: fractureStretch, groupId: groupId, alive: true,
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
    if not t.alive: continue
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

proc addScaledWeights(dst: var seq[SkinWeight], src: openArray[SkinWeight], scale: float32) =
  if scale <= 1e-6'f32: return
  for sw in src:
    let wAdd = sw.w * scale
    if wAdd <= 1e-6'f32: continue
    var found = false
    for k in 0 ..< dst.len:
      if dst[k].femIdx == sw.femIdx:
        dst[k].w += wAdd
        found = true
        break
    if not found:
      dst.add(SkinWeight(femIdx: sw.femIdx, w: wAdd))

proc normalizeWeights(ws: var seq[SkinWeight]) =
  var s = 0.0'f32
  for sw in ws: s += sw.w
  if s > 1e-6'f32:
    let invS = 1.0'f32 / s
    for k in 0 ..< ws.len:
      ws[k].w *= invS

proc loopSubdivideOnce(
  vWeights: seq[seq[SkinWeight]],
  tris: seq[array[3, int32]],
  evenSmooth: float32 = 0.78'f32,
): (seq[seq[SkinWeight]], seq[array[3, int32]]) =
  ## Exact linear Loop subdivision pass returning new sparse vertex skinning weights + 4x triangles.
  let nV = vWeights.len
  type EdgeAcc = object
    a, b: int32
    oppCount: int
    opp0, opp1: int32
    midIdx: int32

  var edges = initOrderedTable[(int32, int32), EdgeAcc]()
  var adj = newSeq[seq[int32]](nV)
  var bndAdj = newSeq[seq[int32]](nV)

  proc addUnique(s: var seq[int32], v: int32) =
    for x in s:
      if x == v: return
    s.add(v)

  for tr in tris:
    for e in 0..2:
      let u0 = tr[e]
      let u1 = tr[(e + 1) mod 3]
      let opp = tr[(e + 2) mod 3]
      let key = if u0 < u1: (u0, u1) else: (u1, u0)
      if key notin edges:
        edges[key] = EdgeAcc(a: key[0], b: key[1], oppCount: 1, opp0: opp, opp1: -1'i32, midIdx: -1'i32)
      else:
        var ea = edges[key]
        if ea.oppCount == 1:
          ea.opp1 = opp
        inc ea.oppCount
        edges[key] = ea
      addUnique(adj[u0], u1)
      addUnique(adj[u1], u0)

  var nextW = newSeq[seq[SkinWeight]](nV + edges.len)
  var nextMid = int32(nV)
  for key, eaIn in edges.mpairs:
    eaIn.midIdx = nextMid
    var mw = newSeqOfCap[SkinWeight](8)
    if eaIn.oppCount == 2 and eaIn.opp1 >= 0:
      addScaledWeights(mw, vWeights[eaIn.a], 0.375'f32)
      addScaledWeights(mw, vWeights[eaIn.b], 0.375'f32)
      addScaledWeights(mw, vWeights[eaIn.opp0], 0.125'f32)
      addScaledWeights(mw, vWeights[eaIn.opp1], 0.125'f32)
    else:
      addScaledWeights(mw, vWeights[eaIn.a], 0.5'f32)
      addScaledWeights(mw, vWeights[eaIn.b], 0.5'f32)
      addUnique(bndAdj[eaIn.a], eaIn.b)
      addUnique(bndAdj[eaIn.b], eaIn.a)
    normalizeWeights(mw)
    nextW[nextMid] = mw
    inc nextMid

  for vi in 0 ..< nV:
    var ew = newSeqOfCap[SkinWeight](8)
    if bndAdj[vi].len == 2:
      addScaledWeights(ew, vWeights[vi], 0.75'f32)
      addScaledWeights(ew, vWeights[bndAdj[vi][0]], 0.125'f32)
      addScaledWeights(ew, vWeights[bndAdj[vi][1]], 0.125'f32)
    elif adj[vi].len >= 3:
      let n = adj[vi].len
      let betaRaw = if n == 3: 3.0'f32 / 16.0'f32 else: 3.0'f32 / (8.0'f32 * float32(n))
      let beta = betaRaw * evenSmooth
      addScaledWeights(ew, vWeights[vi], 1.0'f32 - float32(n) * beta)
      for nb in adj[vi]:
        addScaledWeights(ew, vWeights[nb], beta)
    else:
      ew = vWeights[vi]
    normalizeWeights(ew)
    nextW[vi] = ew

  var nextTris = newSeqOfCap[array[3, int32]](tris.len * 4)
  for tr in tris:
    let (v0, v1, v2) = (tr[0], tr[1], tr[2])
    let k01 = if v0 < v1: (v0, v1) else: (v1, v0)
    let k12 = if v1 < v2: (v1, v2) else: (v2, v1)
    let k20 = if v2 < v0: (v2, v0) else: (v0, v2)
    let m01 = edges[k01].midIdx
    let m12 = edges[k12].midIdx
    let m20 = edges[k20].midIdx
    nextTris.add([v0, m01, m20])
    nextTris.add([v1, m12, m01])
    nextTris.add([v2, m20, m12])
    nextTris.add([m01, m12, m20])

  (nextW, nextTris)

proc buildVisualSkin*(m: var FemMesh, maxGroupLevels: openArray[int] = []) =
  ## Precomputes a sparse Loop-subdivided organic visual skin bound linearly to `m.pos`.
  ## Runs once at anatomy reset; `updateVisualSkin` then runs in O(nVerts) with zero allocs.
  m.vis.built = false
  m.vis.nVerts = 0
  m.vis.wOff.setLen(0); m.vis.weights.setLen(0); m.vis.tris.setLen(0)
  if m.surfTris.len == 0: return

  # Partition base surface triangles by organ groupId so subdivision never bridges distinct organs
  var groupIds: seq[int32]
  for tr in m.surfTris:
    var seen = false
    for g in groupIds:
      if g == tr.groupId: (seen = true; break)
    if not seen: groupIds.add(tr.groupId)

  var allW: seq[seq[SkinWeight]]
  for g in groupIds:
    var localMap = initTable[int32, int32]()
    var gWeights: seq[seq[SkinWeight]]
    var gTris: seq[array[3, int32]]
    var hasFixed = false
    for tr in m.surfTris:
      if tr.groupId != g: continue
      var lt: array[3, int32]
      for k in 0..2:
        let fv = tr.idx[k]
        if m.invMass[fv] <= 0.0: hasFixed = true
        if fv notin localMap:
          let lv = int32(gWeights.len)
          localMap[fv] = lv
          gWeights.add(@[SkinWeight(femIdx: fv, w: 1.0'f32)])
        lt[k] = localMap[fv]
      gTris.add(lt)

    # Free curved focal organs (gallbladder, appendix, sac, bowel) get 2 levels if compact;
    # anchored beds/walls get 1 smooth level so runtime stays >120 FPS on 4-cam CPU rendering.
    var levels =
      if int(g) >= 0 and int(g) < maxGroupLevels.len: maxGroupLevels[int(g)]
      elif (not hasFixed) and gTris.len <= 108: 2
      else: 1
    let smoothFactor = if hasFixed: 0.72'f32 else: 0.82'f32
    for _ in 0 ..< levels:
      (gWeights, gTris) = loopSubdivideOnce(gWeights, gTris, evenSmooth = smoothFactor)

    let baseIdx = int32(allW.len)
    for wv in gWeights:
      allW.add(wv)
    for tr in gTris:
      m.vis.tris.add(VisTri(idx: [baseIdx + tr[0], baseIdx + tr[1], baseIdx + tr[2]], groupId: g))

  m.vis.nVerts = allW.len
  m.vis.wOff.setLen(allW.len + 1)
  var cursor = 0'i32
  for i, wv in allW:
    m.vis.wOff[i] = cursor
    for sw in wv:
      m.vis.weights.add(sw)
      inc cursor
  m.vis.wOff[allW.len] = cursor
  m.vis.pos.setLen(allW.len)
  m.vis.restPos.setLen(allW.len)
  m.vis.bloodStain.setLen(allW.len); m.vis.bileStain.setLen(allW.len)
  m.vis.thermalDamage.setLen(allW.len); m.vis.temp.setLen(allW.len)
  for k in 0 ..< m.vis.nVerts:
    var rp = Vec3Zero
    for j in m.vis.wOff[k] ..< m.vis.wOff[k + 1]:
      let sw = m.vis.weights[j]
      rp += m.restPos[sw.femIdx] * float64(sw.w)
    m.vis.restPos[k] = rp
  m.vis.built = true

proc updateVisualSkin*(m: var FemMesh) =
  ## Evaluates smooth Loop-subdivided visual vertices, rest coordinates, and tissue stains (zero allocs).
  if not m.vis.built:
    m.buildVisualSkin()
    if not m.vis.built: return
  let hasBlood = m.bloodStain.len == m.pos.len
  let hasBile = m.bileStain.len == m.pos.len
  let hasTherm = m.hasThermalDamage and m.thermalDamage.len == m.pos.len and m.temp.len == m.pos.len
  for k in 0 ..< m.vis.nVerts:
    var p = Vec3Zero
    var bs, bi, td = 0.0'f32
    var tp = if hasTherm: 0.0'f32 else: FemBodyTempC
    for j in m.vis.wOff[k] ..< m.vis.wOff[k + 1]:
      let sw = m.vis.weights[j]; let fi = sw.femIdx; let w = float64(sw.w)
      p += m.pos[fi] * w
      if hasBlood: bs += m.bloodStain[fi] * sw.w
      if hasBile: bi += m.bileStain[fi] * sw.w
      if hasTherm: (td += m.thermalDamage[fi] * sw.w; tp += m.temp[fi] * sw.w)
    m.vis.pos[k] = p
    m.vis.bloodStain[k] = bs; m.vis.bileStain[k] = bi
    m.vis.thermalDamage[k] = td; m.vis.temp[k] = tp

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

{.push boundChecks: off, overflowChecks: off, rangeChecks: off.}

proc solveNeoHookean*(m: var FemMesh, invH2: float64, allowFracture = false) =
  ## Stable Neo-Hookean XPBD projection (deviatoric + hydrostatic) with stretch fracture.
  let hasDmg = m.hasThermalDamage and m.thermalDamage.len == m.pos.len
  for ti in 0 ..< m.tets.len:
    if not m.tets[ti].alive: continue
    template t: Tet = m.tets[ti]
    let i0 = t.idx[0]; let i1 = t.idx[1]; let i2 = t.idx[2]; let i3 = t.idx[3]
    let w0 = m.invMass[i0]; let w1 = m.invMass[i1]; let w2 = m.invMass[i2]; let w3 = m.invMass[i3]
    if w0 + w1 + w2 + w3 <= 0.0: continue

    # Deviatoric constraint C_D = ||F||_F (drives mechanical & heat-weakened tet fracture)
    block:
      let p0 = m.pos[i0]
      let F = mat3(m.pos[i1] - p0, m.pos[i2] - p0, m.pos[i3] - p0) * t.dmInv
      let rS = sqrt(norm2(F.c0) + norm2(F.c1) + norm2(F.c2))
      if allowFracture and t.fractureStretch > 0.0:
        let dmg = if hasDmg: 0.25 * float64(m.thermalDamage[i0] + m.thermalDamage[i1] + m.thermalDamage[i2] + m.thermalDamage[i3]) else: 0.0
        if rS > t.fractureStretch * (1.0 - 0.55 * dmg):
          t.alive = false; inc m.brokenTets; m.topologyDirty = true; continue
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

{.pop.}

proc refreshTopologyIfDirty*(m: var FemMesh) =
  ## Re-extracts exposed boundary faces & visual skin only when tets fracture or ablate.
  if not m.topologyDirty: return
  m.topologyDirty = false
  var deg = newSeq[int32](m.pos.len)
  for t in m.tets:
    if t.alive:
      for k in 0..3: inc deg[t.idx[k]]
  for i in 0 ..< m.pos.len:
    if deg[i] == 0'i32 and m.invMass[i] > 0.0: (m.invMass[i] = 0.0; m.vel[i] = Vec3Zero)
  m.extractSurface(); m.buildVisualSkin(); m.updateVisualSkin()

proc applyFemHeat*(
  m: var FemMesh, p0, p1: Vec3, radius, powerCPerS, dt: float64,
): tuple[heated: bool, peakTemp: float32] =
  ## Deposits monopolar RF Joule heat from active electrode segment (p0..p1) into FEM vertices.
  result.peakTemp = FemBodyTempC
  if m.pos.len == 0 or m.temp.len != m.pos.len or radius <= 1e-6: return
  let (r2, invR) = (radius * radius, 1.0 / radius)
  for i in 0 ..< m.pos.len:
    let d2 = pointSegDist2(m.pos[i], p0, p1)
    if d2 < r2:
      let f = float32(1.0 - sqrt(d2) * invR)
      m.temp[i] = min(220.0'f32, m.temp[i] + float32(powerCPerS * dt) * (0.25'f32 + 0.75'f32 * f * f))
      result.heated = true; result.peakTemp = max(result.peakTemp, m.temp[i])
  if result.heated: (m.thermalActive = true; m.hasThermalDamage = true)

proc stepFemThermal*(
  m: var FemMesh, dt: float64, diffRate = 0.28'f32, coolRate = 0.45'f32, ablateGroupMask: uint32 = 0'u32,
): tuple[peakTemp: float32, ablatedMask: uint32] =
  ## Volumetric Pennes bioheat diffusion, Arrhenius denaturation (0..1), and tet vaporization.
  result.peakTemp = FemBodyTempC
  if not m.thermalActive or m.temp.len != m.pos.len: return
  let nv = m.pos.len
  if m.tempScratch.len != nv: m.tempScratch.setLen(nv)
  for i in 0 ..< nv: m.tempScratch[i] = 0.0'f32

  const edges = [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]]
  let kDiff = min(0.006'f32, diffRate * float32(dt))
  for t in m.tets:
    if not t.alive: continue
    for e in edges:
      let (a, b) = (t.idx[e[0]], t.idx[e[1]])
      let flux = (m.temp[b] - m.temp[a]) * kDiff
      m.tempScratch[a] += flux; m.tempScratch[b] -= flux

  let coolDecay = exp(-coolRate * float32(dt))
  var maxT = FemBodyTempC
  for i in 0 ..< nv:
    let tNew = clamp(FemBodyTempC + max(0.0'f32, (m.temp[i] + m.tempScratch[i]) - FemBodyTempC) * coolDecay, FemBodyTempC, 220.0'f32)
    m.temp[i] = tNew; maxT = max(maxT, tNew)
    if tNew > 50.0'f32 and m.thermalDamage[i] < 1.0'f32:
      m.thermalDamage[i] = min(1.0'f32, m.thermalDamage[i] + 0.22'f32 * exp(0.052'f32 * (tNew - 55.0'f32)) * float32(dt))

  if ablateGroupMask != 0'u32:
    for ti in 0 ..< m.tets.len:
      if not m.tets[ti].alive: continue
      let g = m.tets[ti].groupId
      if g < 0'i32 or g >= 31'i32 or ((ablateGroupMask and (1'u32 shl uint32(g))) == 0'u32): continue
      let idx = m.tets[ti].idx
      let maxDmg = max(max(m.thermalDamage[idx[0]], m.thermalDamage[idx[1]]), max(m.thermalDamage[idx[2]], m.thermalDamage[idx[3]]))
      let peakTetT = max(max(m.temp[idx[0]], m.temp[idx[1]]), max(m.temp[idx[2]], m.temp[idx[3]]))
      if maxDmg >= 0.94'f32 and peakTetT >= 120.0'f32:
        m.tets[ti].alive = false; inc m.brokenTets; inc m.thermalAblatedTets
        for k in 0..3: m.thermalDamage[idx[k]] = max(m.thermalDamage[idx[k]], 0.85'f32)
        m.topologyDirty = true; result.ablatedMask = result.ablatedMask or (1'u32 shl uint32(g))

  result.peakTemp = maxT
  if maxT < FemBodyTempC + 0.05'f32: m.thermalActive = false

proc depositFemStain*(
  fem: var FemMesh, p: Vec3, radius: float64, amount: float32, isBile = false,
) =
  ## Deposits persistent wet blood or bile stain onto nearby FEM vertices.
  if amount <= 0.0'f32 or fem.pos.len == 0: return
  let r2 = radius * radius
  let invR = 1.0 / max(radius, 1e-6)
  if isBile:
    if fem.bileStain.len != fem.pos.len: return
    for i in 0 ..< fem.pos.len:
      let d2 = norm2(fem.pos[i] - p)
      if d2 < r2:
        let f = float32(1.0 - sqrt(d2) * invR)
        fem.bileStain[i] = min(1.0'f32, fem.bileStain[i] + amount * f * f)
  else:
    if fem.bloodStain.len != fem.pos.len: return
    for i in 0 ..< fem.pos.len:
      let d2 = norm2(fem.pos[i] - p)
      if d2 < r2:
        let f = float32(1.0 - sqrt(d2) * invR)
        fem.bloodStain[i] = min(1.0'f32, fem.bloodStain[i] + amount * f * f)

proc washFemStain*(fem: var FemMesh, p: Vec3, radius: float64, amount: float32) =
  ## Washes wet blood & bile stains off nearby FEM vertices under saline lavage / suction.
  if amount <= 0.0'f32 or fem.pos.len == 0 or radius <= 1e-6: return
  let r2 = radius * radius
  let invR = 1.0 / radius
  let hasBlood = fem.bloodStain.len == fem.pos.len
  let hasBile = fem.bileStain.len == fem.pos.len
  for i in 0 ..< fem.pos.len:
    let d2 = norm2(fem.pos[i] - p)
    if d2 < r2:
      let f = float32(1.0 - sqrt(d2) * invR)
      let drop = amount * f * f
      if hasBlood and fem.bloodStain[i] > 0.0'f32:
        fem.bloodStain[i] = max(0.0'f32, fem.bloodStain[i] - drop)
      if hasBile and fem.bileStain[i] > 0.0'f32:
        fem.bileStain[i] = max(0.0'f32, fem.bileStain[i] - drop)
