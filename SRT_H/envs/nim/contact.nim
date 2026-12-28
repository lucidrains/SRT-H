## Articulated 3-capsule jaw kinematics, spatial hashing, and XPBD contact solvers.

import std/[algorithm, math]
import ./[math3d, fem]

const
  HashSize* = 4096
  HashMask* = HashSize - 1
  MaxPinchAnchors* = 6

# types

type
  SpatialHash* = object
    invCell*: float64
    stamp*: uint32
    cellStamp*: array[HashSize, uint32]
    cellHead*: array[HashSize, int32]
    activeCells*: seq[int32]
    entrySeg*: seq[int32]
    entryNext*: seq[int32]

  JawProfile* = object
    jawLength*, shaftLength*: float64
    shaftRadius*, jawRadius*, jawHalfWidth*, clevisOffset*: float64
    minHalfAngle*, maxHalfAngle*: float64
    muS*, muD*, shaftMuS*, shaftMuD*: float64
    maxClampForce*, minCrossAlign*: float64
    biteMinZ*, biteMaxZ*: float64

  JawGeometry* = object
    clevis*, prevClevis*: Vec3
    eFwd*, eOpen*, eHinge*: Vec3
    eShaft*, prevEShaft*: Vec3
    halfAng*, prevHalfAng*, jawAngle*: float64
    uBase*, uTip*, prevUBase*, prevUTip*: Vec3
    lBase*, lTip*, prevLBase*, prevLTip*: Vec3
    sBack*, sFront*, prevSBack*, prevSFront*: Vec3
    profile*: JawProfile

  JawEnclosure* = object
    enclosed*, aligned*: bool
    uSeg*: float64
    worldPt*: Vec3
    xLoc*, yLoc*, zLoc*: float64
    alignment*, jawGap*, compression*: float64

  PinchAnchor* = object
    vIdx*: array[3, int32]
    bw*: array[3, float64]
    organId*: int32
    xLoc*, yLoc*, zLoc*: float64
    accLamT*: Vec3
    slippedSubstep*, active*: bool

  PinchGrasp* = object
    anchors*: seq[PinchAnchor]
    organId*: int32
    active*, wasOpenBeforeClose*: bool
    closedEmptyFrames*: int
    actualJawAngle*, clampForce*, shearForce*: float64
    slipEvents*: int
    slipDistMm*: float64

  ContactReport* = object
    force*, torque*: Vec3
    pinchForce*, maxContactStress*, toolClashPen*: float64
    organStress*, vesselStress*: array[4, float64]

# tool jaw profiles (5 mm laparoscopic / EndoWrist geometry)

func makeProfile(
  jawLen, shaftLen, shaftR, jawR, jawHW, clevisOff, minAng, maxAng,
  muS, muD, maxClamp, minAlign, biteMinZ, biteMaxZ: float64,
  shaftMuS = 0.16, shaftMuD = 0.12,
): JawProfile {.inline.} =
  JawProfile(
    jawLength: jawLen, shaftLength: shaftLen,
    shaftRadius: shaftR, jawRadius: jawR, jawHalfWidth: jawHW, clevisOffset: clevisOff,
    minHalfAngle: minAng, maxHalfAngle: maxAng,
    muS: muS, muD: muD, shaftMuS: shaftMuS, shaftMuD: shaftMuD,
    maxClampForce: maxClamp, minCrossAlign: minAlign,
    biteMinZ: biteMinZ, biteMaxZ: biteMaxZ,
  )

func profileGrasper*(jawLen = 0.013, shaftLen = 0.085): JawProfile =
  makeProfile(jawLen, shaftLen, 0.0024, 0.00095, 0.0021, 0.00095, 0.02, 0.44, 0.88, 0.68, 7.5, 0.35, 0.0018, jawLen)

func profileDissector*(jawLen = 0.013, shaftLen = 0.085): JawProfile =
  makeProfile(jawLen, shaftLen, 0.0024, 0.00085, 0.0016, 0.00090, 0.02, 0.44, 0.42, 0.30, 5.5, 0.35, 0.0015, jawLen)

func profileClipApplier*(jawLen = 0.013, shaftLen = 0.085): JawProfile =
  makeProfile(jawLen, shaftLen, 0.0026, 0.00090, 0.0023, 0.00105, 0.02, 0.42, 0.60, 0.45, 12.0, 0.45, 0.0015, jawLen + 0.0008)

func profileScissors*(jawLen = 0.013, shaftLen = 0.085): JawProfile =
  makeProfile(jawLen, shaftLen, 0.0024, 0.00080, 0.0017, 0.00095, 0.015, 0.46, 0.38, 0.28, 9.0, 0.40, 0.0015, jawLen + 0.0008)

func profileCautery*(jawLen = 0.013, shaftLen = 0.085): JawProfile =
  makeProfile(jawLen, shaftLen, 0.0024, 0.00090, 0.0021, 0.00095, 0.02, 0.43, 0.55, 0.40, 6.5, 0.40, 0.0015, jawLen + 0.0008)

func profileHookCautery*(jawLen = 0.013, shaftLen = 0.085): JawProfile =
  makeProfile(jawLen, shaftLen, 0.0024, 0.00070, 0.0014, 0.00035, 0.01, 0.03, 0.35, 0.25, 5.0, 0.20, 0.0012, jawLen + 0.0012)

func profileEndoloop*(jawLen = 0.013, shaftLen = 0.085): JawProfile =
  makeProfile(jawLen, shaftLen, 0.0024, 0.00090, 0.0038, 0.00105, 0.02, 0.44, 0.45, 0.35, 10.0, 0.45, 0.0015, jawLen + 0.0025)

func profileNeedleDriver*(jawLen = 0.012, shaftLen = 0.080): JawProfile =
  makeProfile(jawLen, shaftLen, 0.0022, 0.00095, 0.0018, 0.00085, 0.02, 0.42, 0.90, 0.72, 10.0, 0.30, 0.0015, jawLen, 0.25, 0.18)

func profileTacker*(jawLen = 0.011, shaftLen = 0.085): JawProfile =
  ## 5 mm laparoscopic helical tacker (ProTack / AbsorbaTack cylindrical barrel + distal coil tip).
  makeProfile(jawLen, shaftLen, 0.0025, 0.0014, 0.0022, 0.0005, 0.01, 0.05, 0.32, 0.24, 14.0, 0.20, 0.0010, jawLen + 0.0015)

func profileSuctionIrrigator*(jawLen = 0.014, shaftLen = 0.085): JawProfile =
  ## 5 mm laparoscopic atraumatic fenestrated suction-irrigator cannula (trumpet-valve lavage/aspiration).
  makeProfile(jawLen, shaftLen, 0.0025, 0.0011, 0.0018, 0.0004, 0.01, 0.04, 0.24, 0.18, 4.5, 0.20, 0.0010, jawLen + 0.0015)

# inline math, aabb & friction primitives

{.push inline.}

func cellBucket*(ix, iy, iz: int): int =
  int(((uint32(ix) * 73856093'u32) xor (uint32(iy) * 19349663'u32) xor (uint32(iz) * 83492791'u32)) and uint32(HashMask))

template clampFrictionCone*(accLamT: var Vec3, relDisp, n: Vec3, wEff, lamN, muS, muD: float64): Vec3 =
  let relT = relDisp - dot(relDisp, n) * n
  var cand = accLamT - relT / wEff
  cand -= dot(cand, n) * n
  let mag = norm(cand)
  let newLamT = if mag > muS * lamN: cand * ((muD * lamN) / max(mag, 1e-14)) else: cand
  let dlamT = newLamT - accLamT
  accLamT = newLamT
  dlamT

func coulombStep(relDisp, n: Vec3, wSum, dlamN, muS, muD: float64): Vec3 =
  if muS <= 0.0 or dlamN <= 0.0: return Vec3Zero
  let relT = relDisp - dot(relDisp, n) * n
  let slip = norm(relT)
  if slip <= 1e-10: return Vec3Zero
  let lamTFull = slip / wSum
  let lamT = if lamTFull <= muS * dlamN: lamTFull else: muD * dlamN
  (-lamT / slip) * relT

func jawHalfAngle*(p: JawProfile, jawAngle: float64): float64 =
  p.minHalfAngle + clamp(jawAngle, 0.0, 1.0) * (p.maxHalfAngle - p.minHalfAngle)

func jawCenterY*(g: JawGeometry, zLoc: float64): float64 =
  g.profile.clevisOffset + max(0.0, zLoc) * tan(g.halfAng)

func jawClearHalfGap*(g: JawGeometry, zLoc: float64): float64 =
  max(0.0, jawCenterY(g, zLoc) - g.profile.jawRadius)

func vertInList(v: int32, xs: openArray[int32]): bool =
  for x in xs:
    if x == v: return true
  false

proc expandAabb(lo, hi: var Vec3, p: Vec3) =
  lo = vec3(min(lo.x, p.x), min(lo.y, p.y), min(lo.z, p.z))
  hi = vec3(max(hi.x, p.x), max(hi.y, p.y), max(hi.z, p.z))

func aabbDisjoint(loA, hiA, loB, hiB: Vec3, pad: float64): bool =
  hiA.x + pad < loB.x or loA.x - pad > hiB.x or
  hiA.y + pad < loB.y or loA.y - pad > hiB.y or
  hiA.z + pad < loB.z or loA.z - pad > hiB.z

func pointOutsideBox(p, lo, hi: Vec3): bool =
  p.x < lo.x or p.x > hi.x or p.y < lo.y or p.y > hi.y or p.z < lo.z or p.z > hi.z

func triOutsideBox(a, b, c, lo, hi: Vec3): bool =
  max(a.x, max(b.x, c.x)) < lo.x or min(a.x, min(b.x, c.x)) > hi.x or
  max(a.y, max(b.y, c.y)) < lo.y or min(a.y, min(b.y, c.y)) > hi.y or
  max(a.z, max(b.z, c.z)) < lo.z or min(a.z, min(b.z, c.z)) > hi.z

func triPenetration(
  diff, prevDiff, nOut: Vec3, bw: array[3, float64], radius, dist2: float64,
  nContact: var Vec3, pen: var float64,
): bool =
  ## Front-facing exterior contact or shallow swept interior penetration (no back-face phantom hits).
  let sd = dot(diff, nOut)
  let dist = sqrt(dist2)
  if dist < radius and sd >= -1e-6:
    nContact = if dist > 1e-10: diff / dist else: nOut
    pen = radius - dist
    return true
  if bw[0] > 1e-4 and bw[1] > 1e-4 and bw[2] > 1e-4 and
     sd < 0.0 and sd > -0.0020 and dot(prevDiff, nOut) >= -0.0005:
    nContact = nOut
    pen = min(radius - sd, radius + 0.0020)
    return true
  false

proc addWrench(rep: var ContactReport, armVec, f: Vec3, stressMag: float64) =
  rep.force += f
  rep.torque += cross(armVec, f)
  rep.maxContactStress = max(rep.maxContactStress, stressMag)

proc applyActionWrench*(rep: var ContactReport, g: JawGeometry, worldPt, fVec: Vec3, pinch = 0.0) =
  rep.force += fVec
  rep.torque += cross(worldPt - g.clevis, fVec)
  rep.pinchForce = max(rep.pinchForce, pinch)

func segJawMidProj(g: JawGeometry, pA, pB: Vec3): (float64, Vec3, float64, float64, float64) =
  ## Closest point on segment (pA, pB) to jaw mid-axis (x=0, y=0) in local (hinge, open, fwd) frame.
  let ab = pB - pA
  let rA = pA - g.clevis; let rB = pB - g.clevis
  let xA = dot(rA, g.eHinge); let xB = dot(rB, g.eHinge)
  let yA = dot(rA, g.eOpen);  let yB = dot(rB, g.eOpen)
  let dx = xB - xA; let dy = yB - yA
  let denom = dx * dx + dy * dy
  let u = if denom > 1e-14: clamp(-(xA * dx + yA * dy) / denom, 0.0, 1.0) else: 0.5
  let pC = pA + ab * u
  let rel = pC - g.clevis
  (u, pC, dot(rel, g.eHinge), dot(rel, g.eOpen), dot(rel, g.eFwd))

{.pop.}

# spatial hash

proc resetGrid*(g: var SpatialHash, cellSize: float64) =
  g.invCell = 1.0 / max(cellSize, 1e-6)
  inc g.stamp
  if g.stamp == 0'u32:
    zeroMem(addr g.cellStamp[0], sizeof(g.cellStamp))
    g.stamp = 1'u32
  g.activeCells.setLen(0)
  g.entrySeg.setLen(0)
  g.entryNext.setLen(0)

proc insertAabb*(g: var SpatialHash, segId: int32, bmin, bmax: Vec3) =
  if not (isFinite(bmin.x) and isFinite(bmax.x)): return
  let x0 = int(floor(bmin.x * g.invCell)); let y0 = int(floor(bmin.y * g.invCell)); let z0 = int(floor(bmin.z * g.invCell))
  let x1 = min(x0 + 6, int(floor(bmax.x * g.invCell)))
  let y1 = min(y0 + 6, int(floor(bmax.y * g.invCell)))
  let z1 = min(z0 + 6, int(floor(bmax.z * g.invCell)))
  for ix in x0..x1:
    for iy in y0..y1:
      for iz in z0..z1:
        let h = cellBucket(ix, iy, iz)
        let entryIdx = int32(g.entrySeg.len)
        g.entrySeg.add(segId)
        if g.cellStamp[h] != g.stamp:
          g.cellStamp[h] = g.stamp
          g.cellHead[h] = entryIdx
          g.entryNext.add(-1'i32)
          g.activeCells.add(int32(h))
        else:
          g.entryNext.add(g.cellHead[h])
          g.cellHead[h] = entryIdx

# articulated 3-capsule jaw kinematics & enclosure queries

func buildJawGeometry*(
  pos, prevPos: Vec3,
  quat, prevQuat: Quat,
  jawAngle, prevJawAngle: float64,
  profile: JawProfile,
  openAxisLocal = vec3(0.0, 1.0, 0.0),
  shaftDir = Vec3Zero,
  prevShaftDir = Vec3Zero,
): JawGeometry =
  let eFwd = normalized(qRot(quat, vec3(0.0, 0.0, 1.0)))
  let eOpen = normalized(qRot(quat, openAxisLocal))
  let eHinge = normalized(cross(eOpen, eFwd))
  let ang = jawHalfAngle(profile, jawAngle)
  let jl = profile.jawLength; let coff = profile.clevisOffset

  let pFwd = normalized(qRot(prevQuat, vec3(0.0, 0.0, 1.0)))
  let pOpen = normalized(qRot(prevQuat, openAxisLocal))
  let pAng = jawHalfAngle(profile, prevJawAngle)

  let eShaft = if norm2(shaftDir) > 0.25: normalized(shaftDir, eFwd) else: eFwd
  let prevEShaft = if norm2(prevShaftDir) > 0.25: normalized(prevShaftDir, pFwd) else: pFwd

  JawGeometry(
    clevis: pos, prevClevis: prevPos,
    eFwd: eFwd, eOpen: eOpen, eHinge: eHinge,
    eShaft: eShaft, prevEShaft: prevEShaft,
    halfAng: ang, prevHalfAng: pAng, jawAngle: clamp(jawAngle, 0.0, 1.0),
    uBase: pos + eOpen * coff,
    uTip: pos + eOpen * coff + eFwd * (jl * cos(ang)) + eOpen * (jl * sin(ang)),
    prevUBase: prevPos + pOpen * coff,
    prevUTip: prevPos + pOpen * coff + pFwd * (jl * cos(pAng)) + pOpen * (jl * sin(pAng)),
    lBase: pos - eOpen * coff,
    lTip: pos - eOpen * coff + eFwd * (jl * cos(ang)) - eOpen * (jl * sin(ang)),
    prevLBase: prevPos - pOpen * coff,
    prevLTip: prevPos - pOpen * coff + pFwd * (jl * cos(pAng)) - pOpen * (jl * sin(pAng)),
    sBack: pos - eShaft * profile.shaftLength,
    sFront: pos - eShaft * 0.0022,
    prevSBack: prevPos - prevEShaft * profile.shaftLength,
    prevSFront: prevPos - prevEShaft * 0.0022,
    profile: profile,
  )

func packJawState*(g: JawGeometry, pg: PinchGrasp, pinchForce: float64): (array[16, float64], array[3, int32]) =
  var nAnc = 0'i32
  for anc in pg.anchors:
    if anc.active: inc nAnc
  ([
    g.uBase.x, g.uBase.y, g.uBase.z, g.uTip.x, g.uTip.y, g.uTip.z,
    g.lBase.x, g.lBase.y, g.lBase.z, g.lTip.x, g.lTip.y, g.lTip.z,
    pinchForce, pg.clampForce, pg.shearForce, pg.slipDistMm,
  ], [nAnc, pg.slipEvents.int32, pg.organId])

func pointInJawAperture*(
  g: JawGeometry, p: Vec3, objRadius: float64,
  padX = 0.0012, padY = 0.0015, padZ = 0.0010,
): (bool, float64, float64, float64) =
  let rel = p - g.clevis
  let (xLoc, yLoc, zLoc) = (dot(rel, g.eHinge), dot(rel, g.eOpen), dot(rel, g.eFwd))
  let inside =
    zLoc >= g.profile.biteMinZ - padZ and zLoc <= g.profile.biteMaxZ + padZ and
    abs(xLoc) <= g.profile.jawHalfWidth + objRadius + padX and
    abs(yLoc) <= jawCenterY(g, zLoc) + g.profile.jawRadius + objRadius + padY
  (inside, xLoc, yLoc, zLoc)

func vesselSmoothTangent*(pos: openArray[Vec3], segCut: openArray[bool], i: int): Vec3 {.inline.} =
  ## Macroscopic vessel axis across neighboring uncut segments (immune to local kinks).
  var lo = i; var hi = i + 1
  for _ in 0..6:
    if lo > 0 and not segCut[lo - 1]: dec lo
    if hi + 1 < pos.len and not segCut[hi]: inc hi
  let d = pos[hi] - pos[lo]
  let dn = norm(d)
  if dn > 1e-9: d / dn else: normalized(pos[i + 1] - pos[i], vec3(1.0, 0.0, 0.0))

func segmentJawEnclosure*(
  g: JawGeometry, pA, pB: Vec3, segRadius: float64,
  openRefAngle = -1.0, macroDir = Vec3Zero,
): JawEnclosure =
  let ab = pB - pA; let abLen = norm(ab)
  let segDir = if abLen > 1e-9: ab / abLen else: g.eHinge
  let alignSeg = abs(dot(segDir, g.eHinge))
  let align = if norm2(macroDir) > 0.25: min(alignSeg, abs(dot(macroDir, g.eHinge))) else: alignSeg

  let (u, pC, xLoc, yLoc, zLoc) = segJawMidProj(g, pA, pB)
  let gapNow = 2.0 * jawClearHalfGap(g, zLoc)
  let refAng = if openRefAngle >= 0.0: jawHalfAngle(g.profile, openRefAngle) else: max(g.halfAng, g.prevHalfAng)
  let yLimit = g.profile.clevisOffset + max(0.0, zLoc) * tan(refAng) + max(g.profile.jawRadius, segRadius) + 0.0008
  let xLimit = g.profile.jawHalfWidth + segRadius + 0.0010
  let inBounds =
    zLoc >= g.profile.biteMinZ and zLoc <= g.profile.biteMaxZ and
    abs(xLoc) <= xLimit and abs(yLoc) <= yLimit

  let diam = max(2.0 * segRadius, 1e-4)
  JawEnclosure(
    enclosed: inBounds, aligned: align >= g.profile.minCrossAlign,
    uSeg: u, worldPt: pC, xLoc: xLoc, yLoc: yLoc, zLoc: zLoc,
    alignment: align, jawGap: gapNow, compression: clamp((diam - gapNow) / diam, 0.0, 1.0),
  )

func jawTouchesSegment*(g: JawGeometry, pA, pB: Vec3, segRadius: float64, pad = 0.0012): (bool, Vec3) =
  var u, v: float64; var c1, c2: Vec3
  let rLim2 = (g.profile.jawRadius + segRadius + pad) * (g.profile.jawRadius + segRadius + pad)
  closestPointsSegments(g.uBase, g.uTip, pA, pB, u, v, c1, c2)
  if norm2(c1 - c2) <= rLim2: return (true, c1)
  closestPointsSegments(g.lBase, g.lTip, pA, pB, u, v, c1, c2)
  if norm2(c1 - c2) <= rLim2: return (true, c1)
  (false, Vec3Zero)

# capsule <-> deformable fem surface contact

proc solveCapsuleFemContact*(
  fem: var FemMesh,
  capA, capB, prevCapA, prevCapB: Vec3,
  radius, muS, muD: float64,
  clevisPos: Vec3,
  invH2: float64,
  excludeVerts: openArray[int32],
  skipGroupId: int32,
  report: var ContactReport,
  compliance = 1.0e-3,
) =
  let pad = radius + 0.0020
  let maxDist2 = pad * pad
  let alpha = compliance * invH2
  let cLo = vec3(min(capA.x, capB.x) - pad, min(capA.y, capB.y) - pad, min(capA.z, capB.z) - pad)
  let cHi = vec3(max(capA.x, capB.x) + pad, max(capA.y, capB.y) + pad, max(capA.z, capB.z) + pad)

  for tri in fem.surfTris:
    if skipGroupId >= 0 and tri.groupId == skipGroupId: continue
    let (i0, i1, i2) = (tri.idx[0], tri.idx[1], tri.idx[2])
    let (a, b, c) = (fem.pos[i0], fem.pos[i1], fem.pos[i2])
    if triOutsideBox(a, b, c, cLo, cHi): continue
    let (w0, w1, w2) = (fem.invMass[i0], fem.invMass[i1], fem.invMass[i2])
    if w0 + w1 + w2 <= 0.0: continue
    if excludeVerts.len > 0 and (vertInList(i0, excludeVerts) or vertInList(i1, excludeVerts) or vertInList(i2, excludeVerts)):
      continue

    var segU: float64; var cSeg, cTri: Vec3; var bw: array[3, float64]
    closestPointsSegTriangle(capA, capB, a, b, c, segU, cSeg, cTri, bw)
    let diff = cSeg - cTri
    let dist2 = norm2(diff)
    if dist2 >= maxDist2: continue
    let nRaw = cross(b - a, c - a); let nLen = norm(nRaw)
    if nLen < 1e-12: continue
    let nOut = nRaw / nLen

    let pTriPrev = fem.prevPos[i0] * bw[0] + fem.prevPos[i1] * bw[1] + fem.prevPos[i2] * bw[2]
    let pCapPrev = prevCapA * (1.0 - segU) + prevCapB * segU
    var nContact: Vec3; var pen = 0.0
    if not triPenetration(diff, pCapPrev - pTriPrev, nOut, bw, radius, dist2, nContact, pen):
      continue

    let wTri = bw[0] * bw[0] * w0 + bw[1] * bw[1] * w1 + bw[2] * bw[2] * w2
    let wSum = wTri + alpha
    if wSum <= 1e-14 or wTri <= 1e-10: continue

    let dlamN = pen / wSum
    fem.pos[i0] -= (w0 * bw[0] * dlamN) * nContact
    fem.pos[i1] -= (w1 * bw[1] * dlamN) * nContact
    fem.pos[i2] -= (w2 * bw[2] * dlamN) * nContact

    var fTot = (dlamN * invH2) * nContact
    let pTriNow = fem.pos[i0] * bw[0] + fem.pos[i1] * bw[1] + fem.pos[i2] * bw[2]
    let corrT = coulombStep((pTriNow - pTriPrev) - (cSeg - pCapPrev), nContact, wSum, dlamN, muS, muD)
    if norm2(corrT) > 0.0:
      fem.pos[i0] += (w0 * bw[0]) * corrT
      fem.pos[i1] += (w1 * bw[1]) * corrT
      fem.pos[i2] += (w2 * bw[2]) * corrT
      fTot -= corrT * invH2

    let fMag = norm(fTot)
    addWrench(report, cSeg - clevisPos, fTot, fMag)
    if tri.groupId >= 0 and tri.groupId < 4:
      report.organStress[tri.groupId] = max(report.organStress[tri.groupId], fMag)

proc solveJawFemContact*(
  fem: var FemMesh, g: JawGeometry, invH2: float64,
  excludeVerts: openArray[int32], report: var ContactReport, skipGroupId = -1'i32,
) =
  let emptyExcl: array[0, int32] = []
  solveCapsuleFemContact(fem, g.sBack, g.sFront, g.prevSBack, g.prevSFront, g.profile.shaftRadius, g.profile.shaftMuS, g.profile.shaftMuD, g.clevis, invH2, emptyExcl, skipGroupId, report, 8.0e-4)
  solveCapsuleFemContact(fem, g.uBase, g.uTip, g.prevUBase, g.prevUTip, g.profile.jawRadius, g.profile.muS, g.profile.muD, g.clevis, invH2, excludeVerts, skipGroupId, report, 1.0e-3)
  solveCapsuleFemContact(fem, g.lBase, g.lTip, g.prevLBase, g.prevLTip, g.profile.jawRadius, g.profile.muS, g.profile.muD, g.clevis, invH2, excludeVerts, skipGroupId, report, 1.0e-3)

# articulated jaw <-> collapsible hollow-lumen vessel contact

proc solveSingleSegCapsuleVessel(
  pos, prevPos: var seq[Vec3], invMass: openArray[float64], i: int, vesselRadius: float64,
  capA, capB, prevCapA, prevCapB: Vec3, capRadius, muS, muD, compliance: float64,
  clevisPos: Vec3, invH2: float64, vid: int, report: var ContactReport, outSideForce: var float64,
) {.inline.} =
  let (w0, w1) = (invMass[i], invMass[i + 1])
  if w0 + w1 <= 0.0: return
  var u, v: float64; var cVes, cCap: Vec3
  closestPointsSegments(pos[i], pos[i + 1], capA, capB, u, v, cVes, cCap)
  let dVec = cVes - cCap; let dist = norm(dVec)
  let minD = capRadius + vesselRadius
  if dist >= minD: return
  let n = if dist > 1e-10: dVec / dist else: vec3(0.0, -1.0, 0.0)
  let (b0, b1) = (1.0 - u, u)
  let wSum = w0 * b0 * b0 + w1 * b1 * b1 + compliance * invH2
  if wSum <= 1e-14: return

  let dlamN = (minD - dist) / wSum
  pos[i] += (w0 * b0 * dlamN) * n
  pos[i + 1] += (w1 * b1 * dlamN) * n

  var fInst = (-dlamN * invH2) * n
  let relDisp = ((pos[i] * b0 + pos[i + 1] * b1) - (prevPos[i] * b0 + prevPos[i + 1] * b1)) - (cCap - (prevCapA * (1.0 - v) + prevCapB * v))
  let corrT = coulombStep(relDisp, n, wSum, dlamN, muS, muD)
  if norm2(corrT) > 0.0:
    pos[i] += (w0 * b0) * corrT
    pos[i + 1] += (w1 * b1) * corrT
    fInst -= corrT * invH2

  let fMag = norm(fInst)
  outSideForce += dlamN * invH2
  addWrench(report, cCap - clevisPos, fInst, fMag)
  if vid >= 0 and vid < 4:
    report.vesselStress[vid] = max(report.vesselStress[vid], fMag)

proc solveJawVesselContact*(
  pos, prevPos: var seq[Vec3], invMass: openArray[float64], segCut: openArray[bool],
  vesselRadius: float64, g: JawGeometry, invH2: float64, vid: int, report: var ContactReport,
) =
  var shaftF = 0.0
  for i in 0 ..< max(0, pos.len - 1):
    if not segCut[i]:
      solveSingleSegCapsuleVessel(
        pos, prevPos, invMass, i, vesselRadius,
        g.sBack, g.sFront, g.prevSBack, g.prevSFront,
        g.profile.shaftRadius, g.profile.shaftMuS, g.profile.shaftMuD, 2.5e-4,
        g.clevis, invH2, vid, report, shaftF,
      )

  let alpha = 6.0e-4 * invH2
  let pFwd = normalized(g.prevUTip + g.prevLTip - g.prevUBase - g.prevLBase, g.eFwd)
  let pOpen = normalized(g.prevUBase - g.prevLBase, g.eOpen)

  for i in 0 ..< max(0, pos.len - 1):
    if segCut[i]: continue
    let (w0, w1) = (invMass[i], invMass[i + 1])
    if w0 + w1 <= 0.0: continue

    let (uSeg, pC, xLoc, yLoc, zLoc) = segJawMidProj(g, pos[i], pos[i + 1])
    let yCenter = jawCenterY(g, zLoc)
    let yClear = jawClearHalfGap(g, zLoc)

    let prevPC = prevPos[i] * (1.0 - uSeg) + prevPos[i + 1] * uSeg
    let prevRel = prevPC - g.prevClevis
    let prevYLoc = dot(prevRel, pOpen)
    let prevZLoc = dot(prevRel, pFwd)
    let prevYCenter = g.profile.clevisOffset + max(0.0, prevZLoc) * tan(g.prevHalfAng)

    let crossAligned = (vid == 0) or (abs(dot(vesselSmoothTangent(pos, segCut, i), g.eHinge)) >= 0.30)
    let inAperture =
      crossAligned and
      zLoc >= g.profile.biteMinZ - 0.0010 and zLoc <= g.profile.biteMaxZ + 0.0005 and
      abs(xLoc) <= g.profile.jawHalfWidth + vesselRadius + 0.0006 and
      abs(yLoc) <= yCenter + 0.25 * g.profile.jawRadius
    let enteredOpen =
      (yClear > 0.5 * vesselRadius) or
      (prevZLoc <= g.profile.biteMaxZ + 0.0008 and abs(prevYLoc) <= prevYCenter + 0.35 * g.profile.jawRadius)

    if inAperture and enteredOpen:
      let (b0, b1) = (1.0 - uSeg, uSeg)
      let wSum = w0 * b0 * b0 + w1 * b1 * b1 + alpha
      if wSum <= 1e-14: continue

      if yClear < vesselRadius:
        # bilateral collapsible-lumen compression centered on jaw midplane
        let dlamPinch = (vesselRadius - yClear) / wSum
        let pinchF = dlamPinch * invH2
        let dlamCenter = -yLoc / wSum
        let corrY = dlamCenter * g.eOpen
        pos[i] += (w0 * b0) * corrY
        pos[i + 1] += (w1 * b1) * corrY

        let jawMidNow = g.clevis + g.eFwd * zLoc + g.eHinge * xLoc
        let jawMidPrev = g.prevClevis + pFwd * zLoc + cross(pOpen, pFwd) * xLoc
        let relDisp = ((pos[i] * b0 + pos[i + 1] * b1) - prevPC) - (jawMidNow - jawMidPrev)
        var fInst = (-dlamCenter * invH2) * g.eOpen
        let corrT = coulombStep(relDisp, g.eOpen, wSum, dlamPinch, g.profile.muS, g.profile.muD)
        if norm2(corrT) > 0.0:
          pos[i] += (w0 * b0) * corrT
          pos[i + 1] += (w1 * b1) * corrT
          fInst -= corrT * invH2

        let fMag = max(norm(fInst), pinchF)
        report.pinchForce = max(report.pinchForce, pinchF)
        addWrench(report, pC - g.clevis, fInst, fMag)
        if vid >= 0 and vid < 4: report.vesselStress[vid] = max(report.vesselStress[vid], fMag)
      else:
        let yMax = yClear - vesselRadius
        let pushY = if yLoc > yMax: -min(yLoc - yMax, yLoc) elif yLoc < -yMax: min(-yLoc - yMax, -yLoc) else: 0.0
        if abs(pushY) > 1e-9:
          let dlam = pushY / wSum
          let corr = dlam * g.eOpen
          pos[i] += (w0 * b0) * corr; pos[i + 1] += (w1 * b1) * corr
          let fInst = (-dlam * invH2) * g.eOpen
          let fMag = norm(fInst)
          addWrench(report, pC - g.clevis, fInst, fMag)
          if vid >= 0 and vid < 4: report.vesselStress[vid] = max(report.vesselStress[vid], fMag)
    else:
      var upperF, lowerF = 0.0
      solveSingleSegCapsuleVessel(pos, prevPos, invMass, i, vesselRadius, g.uBase, g.uTip, g.prevUBase, g.prevUTip, g.profile.jawRadius, g.profile.muS, g.profile.muD, 6.0e-4, g.clevis, invH2, vid, report, upperF)
      solveSingleSegCapsuleVessel(pos, prevPos, invMass, i, vesselRadius, g.lBase, g.lTip, g.prevLBase, g.prevLTip, g.profile.jawRadius, g.profile.muS, g.profile.muD, 6.0e-4, g.clevis, invH2, vid, report, lowerF)
      if upperF > 0.0 and lowerF > 0.0:
        report.pinchForce = max(report.pinchForce, min(upperF, lowerF))

# tool <-> tool metallic capsule collision

proc solveToolToolContact*(
  g0, g1: JawGeometry, pos0, pos1: var Vec3, rep0, rep1: var ContactReport,
): float64 =
  let caps0 = [(g0.sBack, g0.sFront, g0.profile.shaftRadius), (g0.uBase, g0.uTip, g0.profile.jawRadius), (g0.lBase, g0.lTip, g0.profile.jawRadius)]
  let caps1 = [(g1.sBack, g1.sFront, g1.profile.shaftRadius), (g1.uBase, g1.uTip, g1.profile.jawRadius), (g1.lBase, g1.lTip, g1.profile.jawRadius)]
  var maxPen = 0.0; var totalShift = Vec3Zero
  for c0 in caps0:
    for c1 in caps1:
      var u, v: float64; var pA, pB: Vec3
      closestPointsSegments(c0[0], c0[1], c1[0], c1[1], u, v, pA, pB)
      let dVec = pA - pB; let dist = norm(dVec)
      let minD = c0[2] + c1[2]
      if dist >= minD: continue
      let pen = minD - dist
      maxPen = max(maxPen, pen)
      let n = if dist > 1e-10: dVec / dist else: normalized(pos0 - pos1, vec3(1.0, 0.0, 0.0))
      totalShift += n * (0.45 * pen)
      let fVec = n * min(15.0, pen * 1200.0)
      rep0.force += fVec; rep0.torque += cross(pA - g0.clevis, fVec)
      rep1.force -= fVec; rep1.torque += cross(pB - g1.clevis, -fVec)
  if maxPen > 0.0:
    let sn = norm(totalShift)
    if sn > 0.0025: totalShift *= (0.0025 / sn)
    pos0 += totalShift; pos1 -= totalShift
    rep0.toolClashPen = max(rep0.toolClashPen, maxPen)
    rep1.toolClashPen = max(rep1.toolClashPen, maxPen)
  maxPen

# two-way organ <-> organ and vessel <-> organ surface contact

proc collectOverlapTris(
  fem: FemMesh, targetGroup: int32, ovLo, ovHi: Vec3, candTris: var array[256, int32],
): int =
  for ti in 0 ..< fem.surfTris.len:
    if fem.surfTris[ti].groupId != targetGroup: continue
    let tr = fem.surfTris[ti]
    if triOutsideBox(fem.pos[tr.idx[0]], fem.pos[tr.idx[1]], fem.pos[tr.idx[2]], ovLo, ovHi): continue
    if result < candTris.len:
      candTris[result] = int32(ti)
      inc result

proc resolvePointSurfTri(
  p: var Vec3, prevP: Vec3, wP: float64, fem: var FemMesh, tri: SurfTri,
  radius, broadPad, maxDist2, muS, muD: float64,
) {.inline.} =
  let (i0, i1, i2) = (tri.idx[0], tri.idx[1], tri.idx[2])
  let (a, b, c) = (fem.pos[i0], fem.pos[i1], fem.pos[i2])
  if not triAabbContains(p, a, b, c, broadPad): return
  var bw: array[3, float64]
  let diff = p - closestPointTriangleBary(p, a, b, c, bw)
  let dist2 = norm2(diff)
  if dist2 >= maxDist2: return
  let nRaw = cross(b - a, c - a); let nLen = norm(nRaw)
  if nLen < 1e-12: return
  let nOut = nRaw / nLen
  let pTriPrev = fem.prevPos[i0] * bw[0] + fem.prevPos[i1] * bw[1] + fem.prevPos[i2] * bw[2]

  var nContact: Vec3; var pen = 0.0
  if not triPenetration(diff, prevP - pTriPrev, nOut, bw, radius, dist2, nContact, pen): return

  let (w0, w1, w2) = (fem.invMass[i0], fem.invMass[i1], fem.invMass[i2])
  let wSum = wP + bw[0] * bw[0] * w0 + bw[1] * bw[1] * w1 + bw[2] * bw[2] * w2
  if wSum <= 1e-14: return
  let dlamN = pen / wSum
  p += (wP * dlamN) * nContact
  fem.pos[i0] -= (w0 * bw[0] * dlamN) * nContact
  fem.pos[i1] -= (w1 * bw[1] * dlamN) * nContact
  fem.pos[i2] -= (w2 * bw[2] * dlamN) * nContact

  let pTriNow = fem.pos[i0] * bw[0] + fem.pos[i1] * bw[1] + fem.pos[i2] * bw[2]
  let corrT = coulombStep((p - prevP) - (pTriNow - pTriPrev), nContact, wSum, dlamN, muS, muD)
  if norm2(corrT) > 0.0:
    p += wP * corrT
    fem.pos[i0] -= (w0 * bw[0]) * corrT
    fem.pos[i1] -= (w1 * bw[1]) * corrT
    fem.pos[i2] -= (w2 * bw[2]) * corrT

proc solveOrganOrganContact*(
  fem: var FemMesh, mobileGroup, targetGroup: int32, pad = 0.0004, muS = 0.14, muD = 0.10,
) =
  var mLo = vec3(1e9, 1e9, 1e9); var mHi = vec3(-1e9, -1e9, -1e9)
  var tLo = vec3(1e9, 1e9, 1e9); var tHi = vec3(-1e9, -1e9, -1e9)
  var hasMobile, hasTarget = false
  for v in 0 ..< fem.pos.len:
    let gid = fem.groupId[v]
    if gid == mobileGroup and fem.invMass[v] > 0.0:
      expandAabb(mLo, mHi, fem.pos[v]); hasMobile = true
    elif gid == targetGroup:
      expandAabb(tLo, tHi, fem.pos[v]); hasTarget = true
  let broadPad = pad + 0.0020
  if not (hasMobile and hasTarget) or aabbDisjoint(mLo, mHi, tLo, tHi, broadPad): return

  let ovLo = vec3(max(mLo.x, tLo.x) - broadPad, max(mLo.y, tLo.y) - broadPad, max(mLo.z, tLo.z) - broadPad)
  let ovHi = vec3(min(mHi.x, tHi.x) + broadPad, min(mHi.y, tHi.y) + broadPad, min(mHi.z, tHi.z) + broadPad)
  var candTris: array[256, int32]
  let nCand = collectOverlapTris(fem, targetGroup, ovLo, ovHi, candTris)
  if nCand == 0: return

  let maxDist2 = broadPad * broadPad
  for v in 0 ..< fem.pos.len:
    if fem.groupId[v] != mobileGroup or fem.invMass[v] <= 0.0 or pointOutsideBox(fem.pos[v], ovLo, ovHi): continue
    let wV = fem.invMass[v]
    for ci in 0 ..< nCand:
      resolvePointSurfTri(fem.pos[v], fem.prevPos[v], wV, fem, fem.surfTris[candTris[ci]], pad, broadPad, maxDist2, muS, muD)

proc solveVesselOrganContact*(
  pos, prevPos: var seq[Vec3], invMass: openArray[float64], vesselRadius: float64,
  fem: var FemMesh, targetGroup: int32, muS = 0.14, muD = 0.10,
) =
  if pos.len <= 2: return
  var vLo = vec3(1e9, 1e9, 1e9); var vHi = vec3(-1e9, -1e9, -1e9)
  for i in 1 ..< pos.len - 1:
    if invMass[i] > 0.0: expandAabb(vLo, vHi, pos[i])
  if vLo.x > vHi.x: return

  var tLo = vec3(1e9, 1e9, 1e9); var tHi = vec3(-1e9, -1e9, -1e9)
  var hasTarget = false
  for v in 0 ..< fem.pos.len:
    if fem.groupId[v] == targetGroup:
      expandAabb(tLo, tHi, fem.pos[v]); hasTarget = true
  let broadPad = vesselRadius + 0.0020
  if not hasTarget or aabbDisjoint(vLo, vHi, tLo, tHi, broadPad): return

  let ovLo = vec3(max(vLo.x, tLo.x) - broadPad, max(vLo.y, tLo.y) - broadPad, max(vLo.z, tLo.z) - broadPad)
  let ovHi = vec3(min(vHi.x, tHi.x) + broadPad, min(vHi.y, tHi.y) + broadPad, min(vHi.z, tHi.z) + broadPad)
  var candTris: array[256, int32]
  let nCand = collectOverlapTris(fem, targetGroup, ovLo, ovHi, candTris)
  if nCand == 0: return

  let maxDist2 = broadPad * broadPad
  for i in 1 ..< pos.len - 1:
    let wV = invMass[i]
    if wV <= 0.0 or pointOutsideBox(pos[i], ovLo, ovHi): continue
    for ci in 0 ..< nCand:
      resolvePointSurfTri(pos[i], prevPos[i], wV, fem, fem.surfTris[candTris[ci]], vesselRadius, broadPad, maxDist2, muS, muD)

# multi-station barycentric jaw pinch grasp (compliant aperture + coulomb slip + tear)

proc resetPinchGrasp*(pg: var PinchGrasp, initialJaw = 1.0) =
  pg.anchors.setLen(0)
  pg.organId = -1; pg.active = false
  pg.wasOpenBeforeClose = initialJaw > 0.40
  pg.closedEmptyFrames = 0
  pg.actualJawAngle = clamp(initialJaw, 0.0, 1.0)
  pg.clampForce = 0.0; pg.shearForce = 0.0
  pg.slipEvents = 0; pg.slipDistMm = 0.0

proc releasePinchGrasp*(pg: var PinchGrasp, jawAngle: float64) =
  pg.anchors.setLen(0)
  pg.organId = -1; pg.active = false
  pg.clampForce = 0.0; pg.shearForce = 0.0
  pg.actualJawAngle = clamp(jawAngle, 0.0, 1.0)

proc collectGraspedVerts*(pg: PinchGrasp, outVerts: var seq[int32]) =
  outVerts.setLen(0)
  if not pg.active: return
  for anc in pg.anchors:
    if not anc.active: continue
    for k in 0..2:
      if not vertInList(anc.vIdx[k], outVerts): outVerts.add(anc.vIdx[k])

proc acquirePinchGrasp*(
  pg: var PinchGrasp, fem: FemMesh, g: JawGeometry, cmdJaw: float64, preferredOrganId = -1'i32,
): bool =
  if cmdJaw > 0.45:
    pg.releasePinchGrasp(cmdJaw)
    pg.wasOpenBeforeClose = true; pg.closedEmptyFrames = 0
    return false
  if pg.active: return true
  if cmdJaw >= 0.32 or not pg.wasOpenBeforeClose:
    pg.actualJawAngle = cmdJaw
    return false

  const stations = [0.22, 0.38, 0.54, 0.70, 0.86]
  let openHalf = jawHalfAngle(g.profile, 0.75)
  let xBound = g.profile.jawHalfWidth + 0.0022
  var cands: seq[(float64, PinchAnchor)]

  for sf in stations:
    let zProbe = sf * g.profile.jawLength
    let q = g.clevis + g.eFwd * zProbe
    let yBound = g.profile.clevisOffset + zProbe * tan(openHalf) + g.profile.jawRadius + 0.0020
    let maxProbeR = max(yBound, xBound) + 0.0015
    var bestD2 = maxProbeR * maxProbeR
    var bestAnc: PinchAnchor; var found = false

    for tri in fem.surfTris:
      let (i0, i1, i2) = (tri.idx[0], tri.idx[1], tri.idx[2])
      if fem.invMass[i0] + fem.invMass[i1] + fem.invMass[i2] <= 0.0: continue
      let (a, b, c) = (fem.pos[i0], fem.pos[i1], fem.pos[i2])
      if not triAabbContains(q, a, b, c, maxProbeR): continue
      var bw: array[3, float64]
      let cp = closestPointTriangleBary(q, a, b, c, bw)
      let rel = cp - g.clevis
      let (xLoc, yLoc, zLoc) = (dot(rel, g.eHinge), dot(rel, g.eOpen), dot(rel, g.eFwd))
      if zLoc < g.profile.biteMinZ - 0.0012 or zLoc > g.profile.biteMaxZ + 0.0012 or abs(xLoc) > xBound: continue
      if abs(yLoc) > g.profile.clevisOffset + max(0.0, zLoc) * tan(openHalf) + g.profile.jawRadius + 0.0018: continue
      let scoreD2 = norm2(cp - q) * (if preferredOrganId >= 0 and tri.groupId == preferredOrganId: 0.65 else: 1.0)
      if scoreD2 < bestD2:
        bestD2 = scoreD2; found = true
        bestAnc = PinchAnchor(
          vIdx: [i0, i1, i2], bw: bw, organId: tri.groupId,
          xLoc: clamp(xLoc, -g.profile.jawHalfWidth, g.profile.jawHalfWidth),
          yLoc: yLoc, zLoc: clamp(zLoc, g.profile.biteMinZ, g.profile.jawLength), active: true,
        )
    if found: cands.add((bestD2, bestAnc))

  if cands.len == 0:
    inc pg.closedEmptyFrames
    if pg.closedEmptyFrames >= 8: pg.wasOpenBeforeClose = false
    pg.actualJawAngle = cmdJaw
    return false

  cands.sort(proc(a, b: (float64, PinchAnchor)): int = cmp(a[0], b[0]))
  let primaryOrg = cands[0][1].organId
  pg.anchors.setLen(0)
  for (_, anc) in cands:
    if anc.organId == primaryOrg and pg.anchors.len < MaxPinchAnchors:
      pg.anchors.add(anc)

  pg.organId = primaryOrg; pg.active = pg.anchors.len > 0; pg.closedEmptyFrames = 0
  pg.active

proc updateCompliantJaw*(pg: var PinchGrasp, cmdJaw: float64, profile: JawProfile) =
  let cj = clamp(cmdJaw, 0.0, 1.0)
  if not pg.active or pg.anchors.len == 0:
    pg.actualJawAngle = cj; pg.clampForce = 0.0; return

  var nActive = 0
  for anc in pg.anchors:
    if anc.active: inc nActive
  if nActive == 0: (pg.releasePinchGrasp(cj); return)
  if cj > 0.45: (pg.releasePinchGrasp(cj); pg.wasOpenBeforeClose = true; return)

  let biteFrac = min(1.0, float64(nActive) / 3.0)
  let jawRest = 0.24 + 0.06 * biteFrac
  if cj < jawRest:
    pg.actualJawAngle = (3.2 * cj + jawRest) / 4.2
    pg.clampForce = profile.maxClampForce * clamp((jawRest - cj) / jawRest, 0.0, 1.0) * (0.38 + 0.62 * biteFrac)
  else:
    pg.actualJawAngle = cj
    pg.clampForce = profile.maxClampForce * 0.08 * biteFrac

proc beginSubstepPinchGrasp*(pg: var PinchGrasp, cmdJaw: float64, profile: JawProfile) =
  pg.updateCompliantJaw(cmdJaw, profile)
  for anc in pg.anchors.mitems:
    anc.accLamT = Vec3Zero
    anc.slippedSubstep = false

proc solvePinchGrasp*(
  pg: var PinchGrasp, fem: var FemMesh, g: JawGeometry, invH2: float64,
  report: var ContactReport, subTotalF: var Vec3,
) =
  if not pg.active: return
  var nActive = 0
  for anc in pg.anchors:
    if anc.active: inc nActive
  if nActive == 0: return

  let alpha = 2.0e-5 * invH2
  let perAncClamp = pg.clampForce / float64(nActive)
  let lamSlipStatic = (g.profile.muS * perAncClamp) / invH2
  let lamSlipDyn = (g.profile.muD * perAncClamp) / invH2

  for anc in pg.anchors.mitems:
    if not anc.active: continue
    let (i0, i1, i2) = (anc.vIdx[0], anc.vIdx[1], anc.vIdx[2])
    let (w0, w1, w2) = (fem.invMass[i0], fem.invMass[i1], fem.invMass[i2])
    let (b0, b1, b2) = (anc.bw[0], anc.bw[1], anc.bw[2])
    let wSurf = b0 * b0 * w0 + b1 * b1 * w1 + b2 * b2 * w2
    if wSurf <= 1e-14: continue

    let pSurf = fem.pos[i0] * b0 + fem.pos[i1] * b1 + fem.pos[i2] * b2
    let halfGap = max(0.00025, jawClearHalfGap(g, anc.zLoc))
    let pTarget = g.clevis + g.eHinge * anc.xLoc + g.eOpen * clamp(anc.yLoc, -halfGap, halfGap) + g.eFwd * anc.zLoc
    let err = pSurf - pTarget
    let wDenom = wSurf + alpha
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

    fem.pos[i0] += (w0 * b0) * dlamTot
    fem.pos[i1] += (w1 * b1) * dlamTot
    fem.pos[i2] += (w2 * b2) * dlamTot

    let fOnJaw = (-dlamTot) * invH2
    subTotalF += fOnJaw
    report.force += fOnJaw
    report.torque += cross(pSurf - g.clevis, fOnJaw)

proc finalizeSubstepPinchGrasp*(
  pg: var PinchGrasp, fem: FemMesh, g: JawGeometry, cmdJaw, invH2: float64,
  subTotalF: Vec3, tearForce: float64, report: var ContactReport,
  maxOrganStress: var float64, tissueTears: var int,
) =
  if not pg.active: return
  var totalShear = 0.0; var rem = 0
  for anc in pg.anchors.mitems:
    if not anc.active: continue
    totalShear += norm(anc.accLamT) * invH2
    let halfGap = max(0.00025, jawClearHalfGap(g, anc.zLoc))
    anc.yLoc = clamp(anc.yLoc, -halfGap, halfGap)
    if anc.slippedSubstep:
      let pNow = fem.pos[anc.vIdx[0]] * anc.bw[0] + fem.pos[anc.vIdx[1]] * anc.bw[1] + fem.pos[anc.vIdx[2]] * anc.bw[2]
      let rel = pNow - g.clevis
      let dx = dot(rel, g.eHinge) - anc.xLoc
      let dz = dot(rel, g.eFwd) - anc.zLoc
      anc.xLoc += dx * 0.70; anc.zLoc += dz * 0.70
      pg.slipDistMm += hypot(dx, dz) * 1000.0
      if anc.zLoc > g.profile.jawLength + 0.0012 or anc.zLoc < 0.0005 or abs(anc.xLoc) > g.profile.jawHalfWidth + 0.0022:
        anc.active = false; inc pg.slipEvents; continue
    inc rem

  pg.shearForce = totalShear
  report.pinchForce = max(report.pinchForce, pg.clampForce)
  let fMag = norm(subTotalF)
  maxOrganStress = max(maxOrganStress, fMag)

  if rem == 0: (pg.releasePinchGrasp(cmdJaw); return)
  if fMag > tearForce: (inc tissueTears; pg.releasePinchGrasp(cmdJaw))
