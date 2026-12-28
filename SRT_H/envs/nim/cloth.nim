## Shared XPBD thin-shell / cloth / membrane solver (stretch, shear, isometric bending,
## tearable peritoneal peel fibers, barycentric FEM surface pins, and bimanual cloth grasping).

import std/[algorithm, math]
import ./[math3d, fem, contact]

const
  MaxClothGraspAnchors* = 6

type
  ClothEdge* = object
    i0*, i1*: int32
    restLen*, compliance*: float64

  ClothPin* = object
    vertIdx*: int32
    triIdx*: int32      # index into fem.surfTris (-1 => world fixed pin)
    bw*: array[3, float64]
    worldAnchor*: Vec3
    normalOffset*: float64
    active*: bool

  ClothPeelFiber* = object
    clothVert*: int32
    femVert*: int32
    restLen*, compliance*, maxStretch*: float64
    intact*: bool

  ClothGraspAnchor* = object
    vertIdx*: int32
    xLoc*, yLoc*, zLoc*: float64
    accLamT*: Vec3
    slippedSubstep*, active*: bool

  ClothGrasp* = object
    clothId*: int32     # -1 = none, 0+ = user-defined cloth sheet index
    anchors*: seq[ClothGraspAnchor]
    active*, wasOpenBeforeClose*: bool
    closedEmptyFrames*: int
    actualJawAngle*, clampForce*, shearForce*: float64
    slipEvents*: int
    slipDistMm*: float64

  ClothMesh* = object
    nx*, ny*: int
    pos*, prevPos*, restPos*, vel*: seq[Vec3]
    uv*: seq[array[2, float64]]
    invMass*: seq[float64]
    bloodStain*: seq[float32]
    tris*: seq[array[3, int32]]
    stretchEdges*: seq[ClothEdge]
    bendEdges*: seq[ClothEdge]
    pins*: seq[ClothPin]
    peelFibers*: seq[ClothPeelFiber]
    thickness*: float64

# lifecycle & grid construction

proc clear*(c: var ClothMesh) =
  c.nx = 0
  c.ny = 0
  c.pos.setLen(0)
  c.prevPos.setLen(0)
  c.restPos.setLen(0)
  c.vel.setLen(0)
  c.uv.setLen(0)
  c.invMass.setLen(0)
  c.bloodStain.setLen(0)
  c.tris.setLen(0)
  c.stretchEdges.setLen(0)
  c.bendEdges.setLen(0)
  c.pins.setLen(0)
  c.peelFibers.setLen(0)

proc initClothGrid*(
  c: var ClothMesh,
  nx, ny: int,
  totalMass, stretchCompliance, shearCompliance, bendCompliance, thickness: float64,
  restPosFn: proc(fu, fv: float64): Vec3,
  initPosFn: proc(fu, fv: float64): Vec3,
  fixedFn: proc(iu, iv, nx, ny: int): bool,
) =
  ## Builds a triangulated (nx+1)x(ny+1) XPBD cloth grid with separate rest pose (for
  ## flat unfolded stress-free geometry & UVs) and initial pose (e.g. folded/curled surgical mesh).
  c.clear()
  c.nx = nx
  c.ny = ny
  c.thickness = thickness

  let nVerts = (nx + 1) * (ny + 1)
  let vMass = totalMass / max(1.0, float64(nVerts))
  let vInvMass = 1.0 / max(vMass, 1e-6)

  template vid(iu, iv: int): int32 =
    int32(iv * (nx + 1) + iu)

  for iv in 0..ny:
    let fv = float64(iv) / float64(ny)
    for iu in 0..nx:
      let fu = float64(iu) / float64(nx)
      let rp = restPosFn(fu, fv)
      let ip = initPosFn(fu, fv)
      c.restPos.add(rp)
      c.pos.add(ip)
      c.prevPos.add(ip)
      c.vel.add(Vec3Zero)
      c.uv.add([fu, fv])
      c.invMass.add(if fixedFn(iu, iv, nx, ny): 0.0 else: vInvMass)
      c.bloodStain.add(0.0'f32)

  # triangles & structural + shear edges
  for iv in 0 ..< ny:
    for iu in 0 ..< nx:
      let v00 = vid(iu, iv)
      let v10 = vid(iu + 1, iv)
      let v01 = vid(iu, iv + 1)
      let v11 = vid(iu + 1, iv + 1)
      if ((iu + iv) and 1) == 0:
        c.tris.add([v00, v10, v11])
        c.tris.add([v00, v11, v01])
      else:
        c.tris.add([v00, v10, v01])
        c.tris.add([v10, v11, v01])

      c.stretchEdges.add(ClothEdge(i0: v00, i1: v11, restLen: norm(c.restPos[v11] - c.restPos[v00]), compliance: shearCompliance))
      c.stretchEdges.add(ClothEdge(i0: v10, i1: v01, restLen: norm(c.restPos[v01] - c.restPos[v10]), compliance: shearCompliance))

  for iv in 0 .. ny:
    for iu in 0 ..< nx:
      let
        a = vid(iu, iv)
        b = vid(iu + 1, iv)
      c.stretchEdges.add(ClothEdge(i0: a, i1: b, restLen: norm(c.restPos[b] - c.restPos[a]), compliance: stretchCompliance))

  for iv in 0 ..< ny:
    for iu in 0 .. nx:
      let
        a = vid(iu, iv)
        b = vid(iu, iv + 1)
      c.stretchEdges.add(ClothEdge(i0: a, i1: b, restLen: norm(c.restPos[b] - c.restPos[a]), compliance: stretchCompliance))

  # 2-ring isometric bending edges (unconditionally stable in XPBD, resists unnatural crumpling)
  for iv in 0 .. ny:
    for iu in 0 ..< nx - 1:
      let
        a = vid(iu, iv)
        b = vid(iu + 2, iv)
      c.bendEdges.add(ClothEdge(i0: a, i1: b, restLen: norm(c.restPos[b] - c.restPos[a]), compliance: bendCompliance))
  for iv in 0 ..< ny - 1:
    for iu in 0 .. nx:
      let
        a = vid(iu, iv)
        b = vid(iu, iv + 2)
      c.bendEdges.add(ClothEdge(i0: a, i1: b, restLen: norm(c.restPos[b] - c.restPos[a]), compliance: bendCompliance))

# integration & constraint solvers

proc predictCloth*(c: var ClothMesh, gravity: Vec3, h: float64, floorZ = 0.002, gravityScale = 1.0) =
  let gScaled = gravity * (h * gravityScale)
  for i in 0 ..< c.pos.len:
    c.prevPos[i] = c.pos[i]
    if c.invMass[i] <= 0.0: continue
    c.vel[i] += gScaled
    c.pos[i] += c.vel[i] * h
    if c.pos[i].z < floorZ:
      c.pos[i].z = floorZ

proc updateClothVelocities*(c: var ClothMesh, invH, damping: float64) =
  let scale = invH * damping
  for i in 0 ..< c.pos.len:
    if c.invMass[i] <= 0.0:
      c.vel[i] = Vec3Zero
    else:
      c.vel[i] = (c.pos[i] - c.prevPos[i]) * scale

proc solveEdgeList(pos: var seq[Vec3], invMass: openArray[float64], edges: openArray[ClothEdge], invH2: float64) {.inline.} =
  for e in edges:
    let (w0, w1) = (invMass[e.i0], invMass[e.i1])
    if w0 + w1 <= 0.0: continue
    let d = pos[e.i1] - pos[e.i0]
    let ln = norm(d)
    if ln < 1e-9: continue
    let dl = -(ln - e.restLen) / (w0 + w1 + e.compliance * invH2)
    let dir = d / ln
    pos[e.i0] -= (w0 * dl) * dir
    pos[e.i1] += (w1 * dl) * dir

proc solveClothConstraints*(c: var ClothMesh, fem: var FemMesh, invH2: float64, tissueTears: var int) =
  solveEdgeList(c.pos, c.invMass, c.stretchEdges, invH2)
  solveEdgeList(c.pos, c.invMass, c.bendEdges, invH2)

  # tearable peritoneal peel fibers (cloth <-> FEM surface)
  for f in c.peelFibers.mitems:
    if not f.intact: continue
    let pa = c.pos[f.clothVert]
    let pb = fem.pos[f.femVert]
    let wa = c.invMass[f.clothVert]
    let wb = fem.invMass[f.femVert]
    if wa + wb <= 0.0: continue
    let
      d = pb - pa
      ln = norm(d)
    if ln <= f.restLen: continue
    if ln > f.restLen * f.maxStretch:
      f.intact = false
      inc tissueTears
      continue
    let dl = -(ln - f.restLen) / (wa + wb + f.compliance * invH2)
    let dir = d / ln
    c.pos[f.clothVert] -= (wa * dl) * dir
    fem.pos[f.femVert] += (wb * dl) * dir

  # permanent surgical tack pins (barycentric cloth vertex <-> FEM surface triangle or world anchor)
  let pinAlpha = 8.0e-6 * invH2
  for pin in c.pins:
    if not pin.active: continue
    let wC = c.invMass[pin.vertIdx]
    if wC <= 0.0: continue
    if pin.triIdx >= 0 and pin.triIdx < fem.surfTris.len:
      let tr = fem.surfTris[pin.triIdx]
      let (i0, i1, i2) = (tr.idx[0], tr.idx[1], tr.idx[2])
      let (a, b, cp) = (fem.pos[i0], fem.pos[i1], fem.pos[i2])
      let nOut = normalized(cross(b - a, cp - a), vec3(0.0, -1.0, 0.0))
      let pSurf = a * pin.bw[0] + b * pin.bw[1] + cp * pin.bw[2] + nOut * pin.normalOffset
      let (w0, w1, w2) = (fem.invMass[i0], fem.invMass[i1], fem.invMass[i2])
      let wTri = pin.bw[0] * pin.bw[0] * w0 + pin.bw[1] * pin.bw[1] * w1 + pin.bw[2] * pin.bw[2] * w2
      let denom = wC + wTri + pinAlpha
      if denom <= 1e-14: continue
      let err = c.pos[pin.vertIdx] - pSurf
      let dl = -err / denom
      c.pos[pin.vertIdx] += wC * dl
      fem.pos[i0] -= (w0 * pin.bw[0]) * dl
      fem.pos[i1] -= (w1 * pin.bw[1]) * dl
      fem.pos[i2] -= (w2 * pin.bw[2]) * dl
    else:
      let denom = wC + pinAlpha
      let err = c.pos[pin.vertIdx] - pin.worldAnchor
      c.pos[pin.vertIdx] -= (wC / denom) * err

proc pinClothToFemSurface*(
  c: var ClothMesh, fem: FemMesh, vertIdx: int32, targetGroup: int32,
  normalOffset = 0.0008, preferNormal: Vec3 = Vec3Zero,
): bool =
  ## Finds the closest front-facing FEM surface triangle in `targetGroup` (or any group if < 0)
  ## and pins `vertIdx` to it with barycentric weights.
  if vertIdx < 0 or vertIdx >= c.pos.len: return false
  let p = c.pos[vertIdx]
  let hasPref = norm2(preferNormal) > 0.25
  let prefN = if hasPref: normalized(preferNormal) else: Vec3Zero
  var bestD2 = 1e9
  var bestTri = -1'i32
  var bestBw: array[3, float64]
  for ti, tr in fem.surfTris:
    if targetGroup >= 0 and tr.groupId != targetGroup: continue
    let (a, b, cp) = (fem.pos[tr.idx[0]], fem.pos[tr.idx[1]], fem.pos[tr.idx[2]])
    if hasPref:
      let nOut = normalized(cross(b - a, cp - a))
      if dot(nOut, prefN) < 0.25: continue
    var bw: array[3, float64]
    let q = closestPointTriangleBary(p, a, b, cp, bw)
    let d2 = norm2(p - q)
    if d2 < bestD2:
      bestD2 = d2
      bestTri = int32(ti)
      bestBw = bw
  if bestTri < 0: return false
  c.pins.add(ClothPin(
    vertIdx: vertIdx, triIdx: bestTri, bw: bestBw,
    worldAnchor: p, normalOffset: normalOffset, active: true,
  ))
  true

# cloth <-> FEM surface contact (prevents cloth from sinking behind abdominal wall)

proc solveClothFemContact*(
  c: var ClothMesh, fem: var FemMesh, targetGroup: int32,
  pad = 0.0006, muS = 0.24, muD = 0.18,
) =
  if c.pos.len == 0 or fem.surfTris.len == 0: return
  let broadPad = pad + 0.0022
  let maxDist2 = broadPad * broadPad

  var
    tLo = vec3(1e9, 1e9, 1e9)
    tHi = vec3(-1e9, -1e9, -1e9)
    hasT = false
  for v in 0 ..< fem.pos.len:
    if targetGroup < 0 or fem.groupId[v] == targetGroup:
      let p = fem.pos[v]
      tLo = vec3(min(tLo.x, p.x), min(tLo.y, p.y), min(tLo.z, p.z))
      tHi = vec3(max(tHi.x, p.x), max(tHi.y, p.y), max(tHi.z, p.z))
      hasT = true
  if not hasT: return
  tLo -= vec3(broadPad, broadPad, broadPad)
  tHi += vec3(broadPad, broadPad, broadPad)

  for vi in 0 ..< c.pos.len:
    let wV = c.invMass[vi]
    if wV <= 0.0: continue
    let p = c.pos[vi]
    if p.x < tLo.x or p.x > tHi.x or p.y < tLo.y or p.y > tHi.y or p.z < tLo.z or p.z > tHi.z:
      continue
    for tr in fem.surfTris:
      if targetGroup >= 0 and tr.groupId != targetGroup: continue
      let (i0, i1, i2) = (tr.idx[0], tr.idx[1], tr.idx[2])
      let (a, b, cp) = (fem.pos[i0], fem.pos[i1], fem.pos[i2])
      if not triAabbContains(p, a, b, cp, broadPad): continue
      var bw: array[3, float64]
      let diff = c.pos[vi] - closestPointTriangleBary(c.pos[vi], a, b, cp, bw)
      let dist2 = norm2(diff)
      if dist2 >= maxDist2: continue
      let
        nRaw = cross(b - a, cp - a)
        nLen = norm(nRaw)
      if nLen < 1e-12: continue
      let
        nOut = nRaw / nLen
        sd = dot(diff, nOut)
        dist = sqrt(dist2)
      var
        nContact: Vec3
        pen = 0.0
      if dist < pad and sd >= -1e-6:
        nContact = if dist > 1e-10: diff / dist else: nOut
        pen = pad - dist
      elif bw[0] > 1e-4 and bw[1] > 1e-4 and bw[2] > 1e-4 and sd < 0.0 and sd > -0.0028:
        let pTriPrev = fem.prevPos[i0] * bw[0] + fem.prevPos[i1] * bw[1] + fem.prevPos[i2] * bw[2]
        if dot(c.prevPos[vi] - pTriPrev, nOut) >= -0.0010:
          nContact = nOut
          pen = min(pad - sd, pad + 0.0028)
        else:
          continue
      else:
        continue

      let (w0, w1, w2) = (fem.invMass[i0], fem.invMass[i1], fem.invMass[i2])
      let wSum = wV + bw[0] * bw[0] * w0 + bw[1] * bw[1] * w1 + bw[2] * bw[2] * w2
      if wSum <= 1e-14: continue
      let dlamN = pen / wSum
      c.pos[vi] += (wV * dlamN) * nContact
      fem.pos[i0] -= (w0 * bw[0] * dlamN) * nContact
      fem.pos[i1] -= (w1 * bw[1] * dlamN) * nContact
      fem.pos[i2] -= (w2 * bw[2] * dlamN) * nContact

      # Coulomb surface friction (holds draped mesh softly on abdominal wall)
      let pTriPrev = fem.prevPos[i0] * bw[0] + fem.prevPos[i1] * bw[1] + fem.prevPos[i2] * bw[2]
      let pTriNow = fem.pos[i0] * bw[0] + fem.pos[i1] * bw[1] + fem.pos[i2] * bw[2]
      let rel = (c.pos[vi] - c.prevPos[vi]) - (pTriNow - pTriPrev)
      let relT = rel - dot(rel, nContact) * nContact
      let slip = norm(relT)
      if slip > 1e-10 and muS > 0.0:
        let lamTFull = slip / wSum
        let lamT = if lamTFull <= muS * dlamN: lamTFull else: muD * dlamN
        let corrT = (-lamT / slip) * relT
        c.pos[vi] += wV * corrT
        fem.pos[i0] -= (w0 * bw[0]) * corrT
        fem.pos[i1] -= (w1 * bw[1]) * corrT
        fem.pos[i2] -= (w2 * bw[2]) * corrT

# bimanual compliant cloth pinch grasping (arms 0 & 1 can grasp simultaneously)

func vertInClothList(v: int32, xs: openArray[int32]): bool {.inline.} =
  for x in xs:
    if x == v: return true
  false

proc resetClothGrasp*(cg: var ClothGrasp, initialJaw = 1.0) =
  cg.clothId = -1
  cg.anchors.setLen(0)
  cg.active = false
  cg.wasOpenBeforeClose = initialJaw > 0.40
  cg.closedEmptyFrames = 0
  cg.actualJawAngle = clamp(initialJaw, 0.0, 1.0)
  cg.clampForce = 0.0
  cg.shearForce = 0.0
  cg.slipEvents = 0
  cg.slipDistMm = 0.0

proc releaseClothGrasp*(cg: var ClothGrasp, jawAngle: float64) =
  cg.clothId = -1
  cg.anchors.setLen(0)
  cg.active = false
  cg.clampForce = 0.0
  cg.shearForce = 0.0
  cg.actualJawAngle = clamp(jawAngle, 0.0, 1.0)

proc collectClothGraspedVerts*(cg: ClothGrasp, clothId: int32, outVerts: var seq[int32]) =
  outVerts.setLen(0)
  if not cg.active or cg.clothId != clothId: return
  for anc in cg.anchors:
    if anc.active and not vertInClothList(anc.vertIdx, outVerts):
      outVerts.add(anc.vertIdx)

proc acquireClothGrasp*(
  cg: var ClothGrasp,
  c: ClothMesh,
  clothId: int32,
  g: JawGeometry,
  cmdJaw: float64,
  probePad = 0.0028,
  excludeVerts: openArray[int32] = [],
): bool =
  if cmdJaw > 0.45:
    if cg.clothId == clothId or not cg.active:
      cg.releaseClothGrasp(cmdJaw)
      cg.wasOpenBeforeClose = true
      cg.closedEmptyFrames = 0
    return false
  if cg.active:
    return cg.clothId == clothId
  if cmdJaw >= 0.34 or not cg.wasOpenBeforeClose:
    cg.actualJawAngle = cmdJaw
    return false

  let openHalf = jawHalfAngle(g.profile, 0.80)
  let xBound = g.profile.jawHalfWidth + probePad
  var cands: seq[(float64, ClothGraspAnchor)]

  for vi in 0 ..< c.pos.len:
    if c.invMass[vi] <= 0.0: continue
    if excludeVerts.len > 0 and vertInClothList(int32(vi), excludeVerts): continue
    let rel = c.pos[vi] - g.clevis
    let (xLoc, yLoc, zLoc) = (dot(rel, g.eHinge), dot(rel, g.eOpen), dot(rel, g.eFwd))
    if zLoc < g.profile.biteMinZ - probePad or zLoc > g.profile.biteMaxZ + probePad: continue
    if abs(xLoc) > xBound: continue
    let yLim = g.profile.clevisOffset + max(0.0, zLoc) * tan(openHalf) + g.profile.jawRadius + probePad
    if abs(yLoc) > yLim: continue
    let dz = zLoc - 0.55 * g.profile.jawLength
    let score = xLoc * xLoc + yLoc * yLoc + 0.35 * dz * dz
    cands.add((score, ClothGraspAnchor(
      vertIdx: int32(vi),
      xLoc: clamp(xLoc, -g.profile.jawHalfWidth, g.profile.jawHalfWidth),
      yLoc: clamp(yLoc, -0.0006, 0.0006),
      zLoc: clamp(zLoc, g.profile.biteMinZ, g.profile.jawLength),
      active: true,
    )))

  if cands.len == 0:
    return false

  cands.sort(proc(a, b: (float64, ClothGraspAnchor)): int = cmp(a[0], b[0]))
  cg.anchors.setLen(0)
  for (_, anc) in cands:
    if cg.anchors.len < MaxClothGraspAnchors:
      cg.anchors.add(anc)

  cg.clothId = clothId
  cg.active = cg.anchors.len > 0
  cg.closedEmptyFrames = 0
  cg.active

proc beginSubstepClothGrasp*(cg: var ClothGrasp, cmdJaw: float64, profile: JawProfile) =
  let cj = clamp(cmdJaw, 0.0, 1.0)
  if not cg.active or cg.anchors.len == 0:
    cg.actualJawAngle = cj
    cg.clampForce = 0.0
    return
  var nActive = 0
  for anc in cg.anchors:
    if anc.active: inc nActive
  if nActive == 0 or cj > 0.45:
    cg.releaseClothGrasp(cj)
    if cj > 0.45: cg.wasOpenBeforeClose = true
    return

  let biteFrac = min(1.0, float64(nActive) / 2.5)
  let jawRest = 0.16 + 0.05 * biteFrac
  if cj < jawRest:
    cg.actualJawAngle = (3.0 * cj + jawRest) / 4.0
    cg.clampForce = profile.maxClampForce * clamp((jawRest - cj) / jawRest, 0.0, 1.0) * (0.45 + 0.55 * biteFrac)
  else:
    cg.actualJawAngle = cj
    cg.clampForce = profile.maxClampForce * 0.08 * biteFrac

  for anc in cg.anchors.mitems:
    anc.accLamT = Vec3Zero
    anc.slippedSubstep = false

proc solveClothGrasp*(
  cg: var ClothGrasp, c: var ClothMesh, g: JawGeometry, invH2: float64,
  report: var ContactReport, subTotalF: var Vec3,
) =
  if not cg.active: return
  var nActive = 0
  for anc in cg.anchors:
    if anc.active: inc nActive
  if nActive == 0: return

  let alpha = 1.5e-5 * invH2
  let perAncClamp = cg.clampForce / float64(nActive)
  let lamSlipStatic = (g.profile.muS * perAncClamp) / invH2
  let lamSlipDyn = (g.profile.muD * perAncClamp) / invH2

  for anc in cg.anchors.mitems:
    if not anc.active: continue
    let vi = anc.vertIdx
    let wV = c.invMass[vi]
    if wV <= 0.0: continue

    let pNow = c.pos[vi]
    let halfGap = max(0.00020, jawClearHalfGap(g, anc.zLoc))
    let pTarget = g.clevis + g.eHinge * anc.xLoc + g.eOpen * clamp(anc.yLoc, -halfGap, halfGap) + g.eFwd * anc.zLoc
    let err = pNow - pTarget
    let wDenom = wV + alpha
    let errN = dot(err, g.eOpen) * g.eOpen
    let dlamNVec = -errN / wDenom

    var candT = anc.accLamT - (err - errN) / wDenom
    candT -= dot(candT, g.eOpen) * g.eOpen
    let candMag = norm(candT)
    var newAccT = candT
    if candMag > lamSlipStatic and candMag > 1e-14:
      newAccT = candT * (lamSlipDyn / candMag)
      anc.slippedSubstep = true
    let dlamTot = dlamNVec + (newAccT - anc.accLamT)
    anc.accLamT = newAccT

    c.pos[vi] += wV * dlamTot
    let fOnJaw = (-dlamTot) * invH2
    subTotalF += fOnJaw
    report.force += fOnJaw
    report.torque += cross(pNow - g.clevis, fOnJaw)

proc finalizeSubstepClothGrasp*(
  cg: var ClothGrasp, c: ClothMesh, g: JawGeometry, cmdJaw, invH2: float64,
  subTotalF: Vec3, tearForce: float64, report: var ContactReport,
  maxClothStress: var float64, tissueTears: var int,
) =
  if not cg.active: return
  var
    totalShear = 0.0
    rem = 0
  for anc in cg.anchors.mitems:
    if not anc.active: continue
    totalShear += norm(anc.accLamT) * invH2
    let halfGap = max(0.00020, jawClearHalfGap(g, anc.zLoc))
    anc.yLoc = clamp(anc.yLoc, -halfGap, halfGap)
    if anc.slippedSubstep:
      let
        rel = c.pos[anc.vertIdx] - g.clevis
        dx = dot(rel, g.eHinge) - anc.xLoc
        dz = dot(rel, g.eFwd) - anc.zLoc
      anc.xLoc += dx * 0.65
      anc.zLoc += dz * 0.65
      cg.slipDistMm += hypot(dx, dz) * 1000.0
      if anc.zLoc > g.profile.jawLength + 0.0018 or anc.zLoc < 0.0003 or abs(anc.xLoc) > g.profile.jawHalfWidth + 0.0028:
        anc.active = false
        inc cg.slipEvents
        continue
    inc rem

  cg.shearForce = totalShear
  report.pinchForce = max(report.pinchForce, cg.clampForce)
  let fMag = norm(subTotalF)
  maxClothStress = max(maxClothStress, fMag)

  if rem == 0:
    cg.releaseClothGrasp(cmdJaw)
    return
  if fMag > tearForce:
    inc tissueTears
    cg.releaseClothGrasp(cmdJaw)

# jaw capsule <-> cloth vertex contact

proc solveJawClothContact*(
  c: var ClothMesh, g: JawGeometry, invH2: float64,
  excludeVerts: openArray[int32], report: var ContactReport,
) =
  let caps = [
    (g.uBase, g.uTip, g.profile.jawRadius + c.thickness),
    (g.lBase, g.lTip, g.profile.jawRadius + c.thickness),
  ]
  let alpha = 8.0e-4 * invH2
  for vi in 0 ..< c.pos.len:
    let wV = c.invMass[vi]
    if wV <= 0.0: continue
    if excludeVerts.len > 0 and vertInClothList(int32(vi), excludeVerts): continue
    for cap in caps:
      let
        ab = cap[1] - cap[0]
        l2 = norm2(ab)
      let u = if l2 > 1e-14: clamp(dot(c.pos[vi] - cap[0], ab) / l2, 0.0, 1.0) else: 0.0
      let q = cap[0] + ab * u
      let dVec = c.pos[vi] - q
      let dist = norm(dVec)
      if dist >= cap[2]: continue
      let n = if dist > 1e-10: dVec / dist else: vec3(0.0, -1.0, 0.0)
      let pen = cap[2] - dist
      let dlam = pen / (wV + alpha)
      c.pos[vi] += (wV * dlam) * n
      let f = (-dlam * invH2) * n
      report.force += f
      report.torque += cross(q - g.clevis, f)

proc depositClothStain*(
  cm: var ClothMesh, p: Vec3, radius: float64, amount: float32,
) =
  ## Deposits persistent wet blood stain onto nearby cloth/mesh vertices.
  if amount <= 0.0'f32 or cm.pos.len == 0 or cm.bloodStain.len != cm.pos.len: return
  let r2 = radius * radius
  let invR = 1.0 / max(radius, 1e-6)
  for i in 0 ..< cm.pos.len:
    let d2 = norm2(cm.pos[i] - p)
    if d2 < r2:
      let f = float32(1.0 - sqrt(d2) * invR)
      cm.bloodStain[i] = min(1.0'f32, cm.bloodStain[i] + amount * f * f)

proc washClothStain*(
  cm: var ClothMesh, p: Vec3, radius: float64, amount: float32,
) =
  ## Rinses persistent wet blood stain off peritoneal flaps & surgical meshes during saline lavage.
  if amount <= 0.0'f32 or cm.pos.len == 0 or cm.bloodStain.len != cm.pos.len: return
  let r2 = radius * radius
  let invR = 1.0 / max(radius, 1e-6)
  for i in 0 ..< cm.pos.len:
    if cm.bloodStain[i] <= 0.0'f32: continue
    let d2 = norm2(cm.pos[i] - p)
    if d2 < r2:
      let f = float32(1.0 - sqrt(d2) * invR)
      cm.bloodStain[i] = max(0.0'f32, cm.bloodStain[i] - amount * f)
