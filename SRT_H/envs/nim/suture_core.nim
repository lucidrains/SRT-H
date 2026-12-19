## Unified Sub-Stepped XPBD Surgical Suturing & Knot-Tying Core.
## Zero-allocation substep hot loop (generation-stamped flat spatial hash).
## Imported from Python via `nimporter_plus` + `nimpy`.

import std/[algorithm, math, sequtils]
import nimpy
import ./[math3d, fem, contact, dvrk, optics, render, appearance, physiology]

type
  GraspKind = enum
    gkNone = 0, gkNeedle = 1, gkSuture = 2, gkTissue = 3

  RigidCylinder = object
    p0, p1: Vec3
    radius, muS, muD: float64
    active: bool

  CurvedNeedle = object
    enabled: bool
    pos, prevPos, vel, omega, invInertiaBody: Vec3
    quat, prevQuat: Quat
    invMass, arcRadius, arcAngle, wireRadius: float64
    numSamples: int

  PiercingAnchor = object
    tetId, lipId: int
    w: array[4, float64]
    s, prevS, lateralForce, axialForce: float64
    isEntry, isExit, torn, active: bool

  NeedleDriver = object
    pos, prevPos, targetPos: Vec3
    quat, prevQuat, targetQuat: Quat
    cmdJawAngle, jawAngle, prevJawAngle, shaftRadius, shaftLength, jawLength: float64
    graspKind: GraspKind
    graspIdx: int
    graspS: float64
    graspLocalPos: Vec3
    graspRelQuat: Quat
    tissueGrasp: PinchGrasp
    graspExclVerts: seq[int32]
    lastGeom: JawGeometry
    arm: DvrkArm
    force, torque: Vec3
    pinchForce: float64

  ContactPair = object
    i, j: int32
    prevNormal: Vec3
    lamN: float64
    lamT: Vec3
    hasPrevNormal: bool

  SimParams = object
    dt: float64
    substeps, solverIters: int
    gravity: Vec3
    sutureRadius, sutureTotalMass: float64
    sutureStretchCompliance, sutureShearCompliance: float64
    sutureBendStiffness, sutureTwistStiffness: float64
    sutureDamping, sutureAngDamping: float64
    sutureMuS, sutureMuD, toolMuS, toolMuD: float64
    tissueYoungModulus, tissuePoisson, tissueDensity, tissueDamping: float64
    punctureForce, tissueSlideMu, tissueCutForce, tissueTearForce, anchorSpacing: float64
    floorZ, floorMuS, floorMuD: float64

  SutureWorld = ref object
    params: SimParams
    numNodes: int
    pos, prevPos, vel, extForce: seq[Vec3]
    invMass, origInvMass: seq[float64]
    segQuat, segPrevQuat, restRelQuat: seq[Quat]
    segOmega: seq[Vec3]
    segInvInertia, segRestLen: seq[float64]
    needle: CurvedNeedle
    pinSwage: bool
    cylinder: RigidCylinder
    fem: FemMesh
    anchors: seq[PiercingAnchor]
    tipInsideLip, tipSeenTetInLip: array[2, bool]
    lastTipTet: array[2, int]
    lipReenterCooldown: array[2, float64]
    lastAnchorTipPos: Vec3
    tipContactForce, maxTissueStress: float64
    punctureEvents, exitEvents, tearEvents, tunnelWarnings, toolCollisions: int
    drivers: array[2, NeedleDriver]
    armConfigured: array[2, bool]
    driversEnabled: bool
    hashGrid: SpatialHash
    pairKeys: seq[uint64]
    selfContacts: seq[ContactPair]
    cylLamN: seq[float64]
    cylLamT: seq[Vec3]
    drvLamN: array[2, seq[float64]]
    drvLamT: array[2, seq[Vec3]]
    drvJawLamN: array[2, seq[float64]]
    drvJawLamT: array[2, seq[Vec3]]
    simTime: float64
    optics: OpticsParams
    appearance: AppearanceParams
    phys: PhysiologyParams
    fb: FrameBuffer

func defaultParams(): SimParams =
  SimParams(
    dt: 1.0 / 60.0, substeps: 25, solverIters: 2,
    gravity: vec3(0.0, 0.0, -9.81),
    sutureRadius: 0.00055, sutureTotalMass: 0.0004,
    sutureStretchCompliance: 0.0, sutureShearCompliance: 1e-6,
    sutureBendStiffness: 1.2e-7, sutureTwistStiffness: 1.0e-7,
    sutureDamping: 4.0, sutureAngDamping: 8.0,
    sutureMuS: 0.40, sutureMuD: 0.32, toolMuS: 0.25, toolMuD: 0.18,
    tissueYoungModulus: 18000.0, tissuePoisson: 0.42, tissueDensity: 1050.0, tissueDamping: 6.0,
    punctureForce: 0.65, tissueSlideMu: 0.22, tissueCutForce: 0.12,
    tissueTearForce: 3.5, anchorSpacing: 0.0022,
    floorZ: -0.002, floorMuS: 0.35, floorMuD: 0.28,
  )

func defaultNeedle(): CurvedNeedle =
  CurvedNeedle(quat: QuatId, prevQuat: QuatId, arcRadius: 0.009, arcAngle: 0.75 * PI, wireRadius: 0.0004, numSamples: 16)

const DriverOpenAxis = vec3(1.0, 0.0, 0.0)

func driverGeom(d: NeedleDriver, jawNow, prevJawNow: float64): JawGeometry {.inline.} =
  buildJawGeometry(
    d.pos, d.prevPos, d.quat, d.prevQuat, jawNow, prevJawNow,
    profileNeedleDriver(d.jawLength, d.shaftLength), openAxisLocal = DriverOpenAxis,
    shaftDir = d.arm.shaftDir, prevShaftDir = d.arm.prevShaftDir,
  )

func driverGeom(d: NeedleDriver): JawGeometry {.inline.} =
  d.driverGeom(d.jawAngle, d.prevJawAngle)

func defaultDriver(armIdx = 0): NeedleDriver =
  let p = vec3(0.0, 0.0, 0.05)
  let rcm = if armIdx == 0: vec3(-0.045, -0.065, 0.115) else: vec3(0.075, -0.065, 0.085)
  var d = NeedleDriver(
    pos: p, prevPos: p, targetPos: p, quat: QuatId, prevQuat: QuatId, targetQuat: QuatId,
    cmdJawAngle: 1.0, jawAngle: 1.0, prevJawAngle: 1.0,
    shaftRadius: 0.0022, shaftLength: 0.08, jawLength: 0.012,
    graspIdx: -1, graspRelQuat: QuatId,
    arm: initDvrkArm(rcm, p - rcm, rcmEnabled = true, rngSeed = uint32(6001 + 1000 * armIdx)),
  )
  d.arm.resetDvrkInstant(p, QuatId, 1.0)
  d.lastGeom = d.driverGeom()
  d.tissueGrasp.resetPinchGrasp(1.0)
  d

# curved needle & driver kinematics

{.push inline.}
func length(n: CurvedNeedle): float64 = n.arcRadius * n.arcAngle

func localPoint(n: CurvedNeedle, s: float64): Vec3 =
  let half = 0.5 * n.arcAngle
  let phi = half - clamp(s, 0.0, n.length()) / n.arcRadius
  vec3(n.arcRadius * (cos(phi) - sin(half) / half), n.arcRadius * sin(phi), 0.0)

func localTangentDs(n: CurvedNeedle, s: float64): Vec3 =
  let phi = 0.5 * n.arcAngle - clamp(s, 0.0, n.length()) / n.arcRadius
  vec3(sin(phi), -cos(phi), 0.0)

func worldPoint(n: CurvedNeedle, s: float64): Vec3 = n.pos + qRot(n.quat, n.localPoint(s))
func worldTangentDs(n: CurvedNeedle, s: float64): Vec3 = qRot(n.quat, n.localTangentDs(s))
func worldTipDir(n: CurvedNeedle): Vec3 = -n.worldTangentDs(0.0)

func genInvMass(n: CurvedNeedle, worldP, dir: Vec3): float64 =
  if n.invMass <= 0.0: return 0.0
  let rn = qInvRot(n.quat, cross(worldP - n.pos, dir))
  n.invMass + rn.x * rn.x * n.invInertiaBody.x + rn.y * rn.y * n.invInertiaBody.y + rn.z * rn.z * n.invInertiaBody.z

proc applyPositionalImpulse(n: var CurvedNeedle, worldP, impulse: Vec3) =
  if n.invMass <= 0.0: return
  let r = worldP - n.pos
  n.pos += impulse * n.invMass
  let tb = qInvRot(n.quat, cross(r, impulse))
  let dt = vec3(tb.x * n.invInertiaBody.x, tb.y * n.invInertiaBody.y, tb.z * n.invInertiaBody.z)
  n.quat = qApplyWorldDtheta(n.quat, qRot(n.quat, dt))

func tipWorld(d: NeedleDriver): Vec3 = d.pos + qRot(d.quat, vec3(0.0, 0.0, d.jawLength))
func shaftBackWorld(d: NeedleDriver): Vec3 = d.pos - d.arm.shaftDir * d.shaftLength
func prevTipWorld(d: NeedleDriver): Vec3 = d.prevPos + qRot(d.prevQuat, vec3(0.0, 0.0, d.jawLength))
func prevShaftBackWorld(d: NeedleDriver): Vec3 = d.prevPos - d.arm.prevShaftDir * d.shaftLength
{.pop.}

# world builders

proc clearAll(w: SutureWorld) =
  w.numNodes = 0
  w.pos.setLen(0); w.prevPos.setLen(0); w.vel.setLen(0)
  w.invMass.setLen(0); w.origInvMass.setLen(0); w.extForce.setLen(0)
  w.segQuat.setLen(0); w.segPrevQuat.setLen(0); w.segOmega.setLen(0)
  w.segInvInertia.setLen(0); w.segRestLen.setLen(0); w.restRelQuat.setLen(0)
  w.needle = defaultNeedle(); w.pinSwage = false
  w.cylinder = RigidCylinder(radius: 0.005, muS: 0.35, muD: 0.30)
  w.fem.clear(); w.anchors.setLen(0)
  w.tipInsideLip = [false, false]; w.tipSeenTetInLip = [false, false]
  w.lastTipTet = [-1, -1]; w.lipReenterCooldown = [0.0, 0.0]
  w.tipContactForce = 0.0; w.maxTissueStress = 0.0
  w.punctureEvents = 0; w.exitEvents = 0; w.tearEvents = 0; w.tunnelWarnings = 0; w.toolCollisions = 0
  for a in 0..1:
    let savedParams = w.drivers[a].arm.params
    let savedSeed = w.drivers[a].arm.rngState
    let keepCfg = w.armConfigured[a]
    w.drivers[a] = defaultDriver(a)
    if keepCfg:
      w.drivers[a].arm.params = savedParams
      w.drivers[a].arm.rngState = savedSeed
      w.drivers[a].arm.updatePortBasis()
  w.driversEnabled = false
  w.simTime = 0.0
  w.fb.opticsScratch.resetOpticsRuntime()
  w.phys.resetPhysiologyRuntime()

proc initSutureImpl(w: SutureWorld, ptsFlat: openArray[float64]) =
  let nPts = ptsFlat.len div 3
  let nSeg = max(0, nPts - 1)
  w.numNodes = nPts
  w.pos.setLen(nPts); w.prevPos.setLen(nPts)
  w.vel = newSeq[Vec3](nPts); w.extForce = newSeq[Vec3](nPts)
  w.invMass = newSeqWith(nPts, float64(max(1, nPts)) / w.params.sutureTotalMass)
  w.origInvMass = w.invMass

  for i in 0 ..< nPts:
    let p = vec3(ptsFlat[3 * i + 0], ptsFlat[3 * i + 1], ptsFlat[3 * i + 2])
    w.pos[i] = p; w.prevPos[i] = p

  w.segQuat.setLen(nSeg); w.segPrevQuat.setLen(nSeg)
  w.segOmega = newSeq[Vec3](nSeg); w.segRestLen.setLen(nSeg); w.segInvInertia.setLen(nSeg)

  var qCurr = QuatId
  let segMass = w.params.sutureTotalMass / float64(max(1, nSeg))
  let r = w.params.sutureRadius
  for i in 0 ..< nSeg:
    let e = w.pos[i + 1] - w.pos[i]; let ln = max(norm(e), 1e-6)
    w.segRestLen[i] = ln
    let dir = e / ln
    qCurr =
      if i == 0: qFromTwoVectors(vec3(0.0, 0.0, 1.0), dir)
      else: qNorm(qMul(qFromTwoVectors(qAxisZ(qCurr), dir), qCurr))
    w.segQuat[i] = qCurr; w.segPrevQuat[i] = qCurr
    w.segInvInertia[i] = 1.0 / max(segMass * (0.5 * r * r + (1.0 / 12.0) * ln * ln), 1e-12)
  w.restRelQuat = newSeqWith(max(0, nSeg - 1), QuatId)

proc initWoundTissueImpl(w: SutureWorld, lipW, lenY, heightZ, cleftHalf: float64, nx, ny, nz: int) =
  w.fem.clear(); w.anchors.setLen(0)
  w.tipInsideLip = [false, false]; w.tipSeenTetInLip = [false, false]
  w.lastTipTet = [-1, -1]; w.lipReenterCooldown = [0.0, 0.0]

  for (lipId, xMin, xMax) in [(0'i32, -(cleftHalf + lipW), -cleftHalf), (1'i32, cleftHalf, cleftHalf + lipW)]:
    let (li, lo, hi) = (lipId, xMin, xMax)
    discard w.fem.addKuhnGrid(
      li, nx, ny, nz,
      w.params.tissueYoungModulus, w.params.tissuePoisson, w.params.tissueDensity, 1e-8,
      proc(fx, fy, fz: float64): Vec3 = vec3(lo + fx * (hi - lo), -0.5 * lenY + fy * lenY, fz * heightZ),
      proc(ix, iy, iz, gx, gy, gz: int): bool =
        (if li == 0: ix == 0 else: ix == gx) or iz == 0 or ((iy == 0 or iy == gy) and iz <= 1),
    )
  w.fem.extractSurface()

# unified needle + suture curve C(s)

func unifiedTotalLen(w: SutureWorld): float64 {.inline.} =
  if w.needle.enabled: result = w.needle.length()
  for l in w.segRestLen: result += l

proc evalCurve(w: SutureWorld, s: float64, outP, outT: var Vec3, isNdl: var bool, segIdx: var int, uSeg: var float64) =
  let lN = if w.needle.enabled: w.needle.length() else: 0.0
  if w.needle.enabled and s <= lN:
    isNdl = true; segIdx = -1; uSeg = 0.0
    outP = w.needle.worldPoint(s); outT = w.needle.worldTangentDs(s)
    return
  isNdl = false
  let rem = max(0.0, s - lN)
  if w.segRestLen.len == 0:
    outP = if w.pos.len == 0: Vec3Zero else: w.pos[0]
    outT = vec3(0.0, 0.0, 1.0); segIdx = 0; uSeg = 0.0
    return
  var acc = 0.0
  for i, segL in w.segRestLen:
    if rem <= acc + segL or i == w.segRestLen.high:
      segIdx = i; uSeg = clamp((rem - acc) / max(segL, 1e-8), 0.0, 1.0)
      outP = w.pos[i] * (1.0 - uSeg) + w.pos[i + 1] * uSeg
      outT = normalized(w.pos[i + 1] - w.pos[i], qAxisZ(w.segQuat[i]))
      return
    acc += segL

func projectOntoCurve(w: SutureWorld, p: Vec3, sHint: float64): float64 =
  let lN = if w.needle.enabled: w.needle.length() else: 0.0
  result = sHint
  var bestD2 = 1e18

  if w.needle.enabled and sHint <= lN + 0.025:
    let m = w.needle.numSamples
    for k in 0 ..< m:
      let s0 = lN * (float64(k) / float64(m)); let s1 = lN * (float64(k + 1) / float64(m))
      let a = w.needle.worldPoint(s0); let ab = w.needle.worldPoint(s1) - a
      let ab2 = norm2(ab)
      let u = if ab2 > 1e-14: clamp(dot(p - a, ab) / ab2, 0.0, 1.0) else: 0.0
      let d2 = norm2(p - (a + ab * u))
      if d2 < bestD2: (bestD2 = d2; result = s0 + u * (s1 - s0))

  var acc = lN
  for i, segL in w.segRestLen:
    if abs((acc + 0.5 * segL) - sHint) <= 0.0045:
      let a = w.pos[i]; let ab = w.pos[i + 1] - a
      let ab2 = norm2(ab)
      let u = if ab2 > 1e-14: clamp(dot(p - a, ab) / ab2, 0.0, 1.0) else: 0.0
      let d2 = norm2(p - (a + ab * u))
      if d2 < bestD2: (bestD2 = d2; result = acc + u * segL)
    acc += segL

# driver grasping

proc attemptDriverGrasp(w: SutureWorld, armId: int) =
  template d: NeedleDriver = w.drivers[armId]
  let tip = d.tipWorld()
  let g = d.driverGeom(max(d.jawAngle, 0.65), max(d.prevJawAngle, 0.65))
  const graspR2 = 0.0045 * 0.0045

  if w.needle.enabled:
    let lN = w.needle.length()
    var bestD2 = 1e9; var bestS = -1.0
    for k in 0..w.needle.numSamples:
      let s = lN * (float64(k) / float64(w.needle.numSamples))
      let wp = w.needle.worldPoint(s)
      let (inMouth, _, _, _) = pointInJawAperture(g, wp, w.needle.wireRadius, padX = 0.0018, padY = 0.0018, padZ = 0.0018)
      let d2 = norm2(wp - tip)
      if (inMouth or d2 < graspR2) and d2 < bestD2: (bestD2 = d2; bestS = s)
    if bestS >= 0.0:
      d.graspKind = gkNeedle; d.graspS = bestS
      d.graspLocalPos = qInvRot(d.quat, w.needle.worldPoint(bestS) - d.pos)
      d.graspRelQuat = qNorm(qMul(qConj(d.quat), w.needle.quat))
      return

  var bestD2 = 1e9; var bestNode = -1
  let other = 1 - armId
  for i in 0 ..< w.numNodes:
    if w.invMass[i] <= 0.0: continue
    if w.drivers[other].graspKind == gkSuture and abs(w.drivers[other].graspIdx - i) <= 1: continue
    let (inMouth, _, _, _) = pointInJawAperture(g, w.pos[i], w.params.sutureRadius, padX = 0.0014, padY = 0.0014, padZ = 0.0008)
    let d2 = norm2(w.pos[i] - tip)
    if (inMouth or d2 < graspR2) and d2 < bestD2: (bestD2 = d2; bestNode = i)
  if bestNode >= 0:
    d.graspKind = gkSuture; d.graspIdx = bestNode; d.graspLocalPos = vec3(0.0, 0.0, d.jawLength)
    return

  if w.fem.surfTris.len > 0:
    if d.tissueGrasp.acquirePinchGrasp(w.fem, g, d.cmdJawAngle):
      d.graspKind = gkTissue
      d.graspIdx = if d.tissueGrasp.anchors.len > 0: int(d.tissueGrasp.anchors[0].vIdx[0]) else: -1
      d.graspLocalPos = vec3(0.0, 0.0, d.jawLength)

# XPBD solvers

proc solveCosseratRod(w: SutureWorld, invH2: float64, reverseSweep: bool) =
  let nSeg = max(0, w.numNodes - 1)
  if nSeg <= 0: return
  let aStretch = w.params.sutureStretchCompliance * invH2
  let aShear = w.params.sutureShearCompliance * invH2

  for stepI in 0 ..< nSeg:
    let i = if reverseSweep: nSeg - 1 - stepI else: stepI
    let invL = 1.0 / w.segRestLen[i]
    let (w0, w1, wq) = (w.invMass[i], w.invMass[i + 1], w.segInvInertia[i])
    let d3 = qAxisZ(w.segQuat[i])
    let C = (w.pos[i + 1] - w.pos[i]) * invL - d3
    let cPar = d3 * dot(C, d3); let cPerp = C - cPar
    let wBase = (w0 + w1) * (invL * invL)
    let wPar = wBase + aStretch; let wPerp = wBase + wq + aShear
    var dlam = Vec3Zero
    if wPar > 1e-14: dlam -= cPar / wPar
    if wPerp > 1e-14: dlam -= cPerp / wPerp
    w.pos[i] -= (w0 * invL) * dlam
    w.pos[i + 1] += (w1 * invL) * dlam
    w.segQuat[i] = qApplyWorldDtheta(w.segQuat[i], -wq * cross(d3, dlam))

  for stepI in 0 ..< nSeg - 1:
    let i = if reverseSweep: nSeg - 2 - stepI else: stepI
    let lBar = 0.5 * (w.segRestLen[i] + w.segRestLen[i + 1])
    let (wq0, wq1) = (w.segInvInertia[i], w.segInvInertia[i + 1])
    var qErr = qMul(qConj(w.restRelQuat[i]), qMul(qConj(w.segQuat[i]), w.segQuat[i + 1]))
    if qErr.w < 0.0: (qErr.x = -qErr.x; qErr.y = -qErr.y; qErr.z = -qErr.z; qErr.w = -qErr.w)
    let denomB = wq0 + wq1 + (lBar / max(w.params.sutureBendStiffness, 1e-12)) * invH2
    let denomT = wq0 + wq1 + (lBar / max(w.params.sutureTwistStiffness, 1e-12)) * invH2
    let corr = vec3(
      if denomB > 1e-14: (2.0 * qErr.x) / denomB else: 0.0,
      if denomB > 1e-14: (2.0 * qErr.y) / denomB else: 0.0,
      if denomT > 1e-14: (2.0 * qErr.z) / denomT else: 0.0,
    )
    w.segQuat[i] = qApplyLocalDtheta(w.segQuat[i], corr * wq0)
    w.segQuat[i + 1] = qApplyLocalDtheta(w.segQuat[i + 1], -corr * wq1)

  for pass in 0..2:
    let rev = ((pass + ord(reverseSweep)) and 1) == 1
    for stepI in 0 ..< nSeg:
      let i = if rev: nSeg - 1 - stepI else: stepI
      let (w0, w1) = (w.invMass[i], w.invMass[i + 1])
      let wSum = w0 + w1 + aStretch * w.segRestLen[i] * w.segRestLen[i]
      if wSum <= 1e-14: continue
      let diff = w.pos[i + 1] - w.pos[i]; let d = norm(diff)
      if d < 1e-12: continue
      let dlam = -(d - w.segRestLen[i]) / wSum
      let n = diff / d
      w.pos[i] -= (w0 * dlam) * n
      w.pos[i + 1] += (w1 * dlam) * n

proc solveSwagePin(w: SutureWorld) =
  let swageP = w.needle.worldPoint(w.needle.length())
  let diff = w.pos[0] - swageP; let d = norm(diff)
  if d > 1e-12:
    let n = diff / d
    let wSut = w.invMass[0]; let wSum = wSut + w.needle.genInvMass(swageP, n)
    if wSum > 1e-14:
      let dlam = -d / wSum
      w.pos[0] += (wSut * dlam) * n
      w.needle.applyPositionalImpulse(swageP, (-dlam) * n)
  if w.numNodes >= 2:
    let axis = cross(qAxisZ(w.segQuat[0]), w.needle.worldTangentDs(w.needle.length()))
    w.segQuat[0] = qApplyWorldDtheta(w.segQuat[0], axis * 0.25)

proc solveDriverGrasps(
  w: SutureWorld, invH2: float64,
  geoms: array[2, JawGeometry],
  subRep: var array[2, ContactReport],
  subGraspF: var array[2, Vec3],
) =
  for a in 0..1:
    template d: NeedleDriver = w.drivers[a]
    let targetP = d.pos + qRot(d.quat, d.graspLocalPos)
    case d.graspKind
    of gkNone: discard
    of gkNeedle:
      if not w.needle.enabled: continue
      let currP = w.needle.worldPoint(d.graspS)
      let err = targetP - currP; let dist = norm(err)
      if dist > 1e-12:
        let n = err / dist
        let dlam = dist / (w.needle.genInvMass(currP, n) + 1e-7 * invH2)
        w.needle.applyPositionalImpulse(currP, dlam * n)
        let f = (-dlam * invH2) * n
        d.force += f; d.pinchForce += norm(f)
      var dq = qMul(qNorm(qMul(d.quat, d.graspRelQuat)), qConj(w.needle.quat))
      if dq.w < 0.0: (dq.x = -dq.x; dq.y = -dq.y; dq.z = -dq.z; dq.w = -dq.w)
      let angErr = vec3(2.0 * dq.x, 2.0 * dq.y, 2.0 * dq.z)
      w.needle.quat = qApplyWorldDtheta(w.needle.quat, angErr * 0.85)
      d.torque += (-angErr * 0.05)
    of gkSuture:
      let idx = d.graspIdx
      if idx < 0 or idx >= w.numNodes or w.invMass[idx] <= 0.0: continue
      let err = targetP - w.pos[idx]; let dist = norm(err)
      if dist > 1e-12:
        let n = err / dist
        let dlam = dist / (w.invMass[idx] + 1e-8 * invH2)
        w.pos[idx] += (w.invMass[idx] * dlam) * n
        let f = (-dlam * invH2) * n
        d.force += f; d.pinchForce += norm(f)
    of gkTissue:
      if d.tissueGrasp.active:
        d.tissueGrasp.solvePinchGrasp(w.fem, geoms[a], invH2, subRep[a], subGraspF[a])
      else:
        d.graspKind = gkNone; d.graspIdx = -1

proc solvePiercingAnchors(w: SutureWorld, invH2: float64) =
  let lTotal = w.unifiedTotalLen()
  for anc in w.anchors.mitems:
    if not anc.active or anc.tetId < 0 or anc.tetId >= w.fem.tets.len: continue
    let t = w.fem.tets[anc.tetId]
    let pTis = w.fem.pos[t.idx[0]] * anc.w[0] + w.fem.pos[t.idx[1]] * anc.w[1] +
               w.fem.pos[t.idx[2]] * anc.w[2] + w.fem.pos[t.idx[3]] * anc.w[3]

    let sNew = w.projectOntoCurve(pTis, anc.s)
    if (sNew <= 0.0001 and anc.prevS > 0.0005) or (sNew >= lTotal - 0.0005 and anc.prevS < lTotal - 0.001):
      anc.active = false; continue
    anc.s = sNew

    var qCur, tang: Vec3; var isNdl: bool; var segI: int; var uSeg: float64
    w.evalCurve(anc.s, qCur, tang, isNdl, segI, uSeg)
    let (b0, b1) = (1.0 - uSeg, uSeg)

    var wTis = 0.0
    for a in 0..3: wTis += anc.w[a] * anc.w[a] * w.fem.invMass[t.idx[a]]

    let err = pTis - qCur
    let errPerp = err - dot(err, tang) * tang
    let dPerp = norm(errPerp)
    var lamPerp = 0.0
    if dPerp > 1e-12:
      let n = errPerp / dPerp
      let wCur = if isNdl: w.needle.genInvMass(qCur, n) else: b0 * b0 * w.invMass[segI] + b1 * b1 * w.invMass[segI + 1]
      let wSum = wTis + wCur + 1e-7 * invH2
      if wSum > 1e-14:
        lamPerp = dPerp / wSum
        for a in 0..3: w.fem.pos[t.idx[a]] -= (w.fem.invMass[t.idx[a]] * anc.w[a] * lamPerp) * n
        if isNdl: w.needle.applyPositionalImpulse(qCur, lamPerp * n)
        else:
          w.pos[segI] += (w.invMass[segI] * b0 * lamPerp) * n
          w.pos[segI + 1] += (w.invMass[segI + 1] * b1 * lamPerp) * n
        let fLat = lamPerp * invH2
        anc.lateralForce = max(anc.lateralForce, fLat)
        w.maxTissueStress = max(w.maxTissueStress, fLat)
        if fLat > w.params.tissueTearForce and not anc.torn: (anc.torn = true; inc w.tearEvents)

    let ds = anc.s - anc.prevS
    if abs(ds) > 1e-10:
      let wCurT = if isNdl: w.needle.genInvMass(qCur, tang) else: b0 * b0 * w.invMass[segI] + b1 * b1 * w.invMass[segI + 1]
      if wTis + wCurT > 1e-14:
        let cutAdd = if isNdl and ds > 0.0: w.params.tissueCutForce / invH2 else: 0.0
        let lamT = min(abs(ds) / (wTis + wCurT), w.params.tissueSlideMu * lamPerp + cutAdd)
        let imp = ((if ds > 0.0: 1.0 else: -1.0) * lamT) * tang
        for a in 0..3: w.fem.pos[t.idx[a]] -= (w.fem.invMass[t.idx[a]] * anc.w[a]) * imp
        if isNdl: w.needle.applyPositionalImpulse(qCur, imp)
        else:
          w.pos[segI] += (w.invMass[segI] * b0) * imp
          w.pos[segI + 1] += (w.invMass[segI + 1] * b1) * imp
        anc.axialForce = max(anc.axialForce, lamT * invH2)

proc solveNeedleTissueSurface(w: SutureWorld, invH2: float64, subTipLamN: var float64) =
  let tip = w.needle.worldPoint(0.0); let tipDir = w.needle.worldTipDir()
  let rPad = w.needle.wireRadius + 0.002
  for tri in w.fem.surfTris:
    let lip = tri.groupId
    if w.tipInsideLip[lip] or w.lipReenterCooldown[lip] > 0.0: continue
    let (a, b, c) = (w.fem.pos[tri.idx[0]], w.fem.pos[tri.idx[1]], w.fem.pos[tri.idx[2]])
    if not triAabbContains(tip, a, b, c, rPad): continue
    let nOut = normalized(cross(b - a, c - a))
    let cp = closestPointTriangle(tip, a, b, c)
    let diff = tip - cp; let signedD = dot(diff, nOut)
    if signedD >= w.needle.wireRadius or norm(diff) >= 0.003: continue
    let wSum = w.needle.genInvMass(tip, nOut) + (w.fem.invMass[tri.idx[0]] + w.fem.invMass[tri.idx[1]] + w.fem.invMass[tri.idx[2]]) / 3.0
    if wSum <= 1e-14: continue

    let dlam = (w.needle.wireRadius - signedD) / wSum
    subTipLamN += dlam
    let fN = subTipLamN * invH2
    w.tipContactForce = max(w.tipContactForce, fN)

    if dot(tipDir, -nOut) > 0.30 and fN >= w.params.punctureForce:
      let tet = w.fem.tets[tri.tetId]
      var bw = [0.25, 0.25, 0.25, 0.25]
      discard tetBarycentric(cp, w.fem.pos[tet.idx[0]], w.fem.pos[tet.idx[1]], w.fem.pos[tet.idx[2]], w.fem.pos[tet.idx[3]], bw)
      var ws = 0.0
      for k in 0..3: (bw[k] = max(0.0, bw[k]); ws += bw[k])
      for k in 0..3: bw[k] /= max(ws, 1e-12)
      w.anchors.add(PiercingAnchor(tetId: tri.tetId, lipId: lip, w: bw, isEntry: true, active: true))
      w.tipInsideLip[lip] = true; w.tipSeenTetInLip[lip] = false
      w.lastTipTet[lip] = tri.tetId; w.lastAnchorTipPos = tip
      inc w.punctureEvents
      break
    else:
      w.needle.applyPositionalImpulse(tip, dlam * nOut)
      let tisImp = (-dlam / 3.0) * nOut
      for k in 0..2: w.fem.pos[tri.idx[k]] += w.fem.invMass[tri.idx[k]] * tisImp

proc updatePiercingStateMachine(w: SutureWorld, h: float64) =
  let tip = w.needle.worldPoint(0.0)
  for lip in 0..1:
    if w.lipReenterCooldown[lip] > 0.0: w.lipReenterCooldown[lip] = max(0.0, w.lipReenterCooldown[lip] - h)
    if not w.tipInsideLip[lip]: continue
    var foundTet = -1; var bw = [0.25, 0.25, 0.25, 0.25]
    for ti, t in w.fem.tets:
      if t.groupId == lip and tetBarycentric(tip, w.fem.pos[t.idx[0]], w.fem.pos[t.idx[1]], w.fem.pos[t.idx[2]], w.fem.pos[t.idx[3]], bw):
        foundTet = ti; break
    if foundTet >= 0:
      w.tipSeenTetInLip[lip] = true; w.lastTipTet[lip] = foundTet
      if norm(tip - w.lastAnchorTipPos) >= w.params.anchorSpacing:
        for k in 0..3: bw[k] = clamp(bw[k], 0.0, 1.0)
        w.anchors.add(PiercingAnchor(tetId: foundTet, lipId: lip, w: bw, active: true))
        w.lastAnchorTipPos = tip
    elif w.tipSeenTetInLip[lip]:
      let prevTi = w.lastTipTet[lip]
      if prevTi >= 0:
        var maxSLip = 0.0
        for anc in w.anchors:
          if anc.active and anc.lipId == lip: maxSLip = max(maxSLip, anc.s)
        if maxSLip > 0.0020:
          let t = w.fem.tets[prevTi]
          var ebw = [0.25, 0.25, 0.25, 0.25]
          discard tetBarycentric(tip, w.fem.pos[t.idx[0]], w.fem.pos[t.idx[1]], w.fem.pos[t.idx[2]], w.fem.pos[t.idx[3]], ebw)
          var ws = 0.0
          for k in 0..3: (ebw[k] = max(0.0, ebw[k]); ws += ebw[k])
          for k in 0..3: ebw[k] /= max(ws, 1e-12)
          w.anchors.add(PiercingAnchor(tetId: prevTi, lipId: lip, w: ebw, s: 0.0005, prevS: 0.0005, isExit: true, active: true))
          inc w.exitEvents
      w.tipInsideLip[lip] = false; w.tipSeenTetInLip[lip] = false
      w.lastTipTet[lip] = -1; w.lipReenterCooldown[lip] = 0.15
    elif norm(tip - w.lastAnchorTipPos) > 0.0025:
      w.tipInsideLip[lip] = false; w.lastTipTet[lip] = -1

# swept self-collision + capsule contacts + exact accumulated Coulomb friction

proc buildSutureSelfContacts(w: SutureWorld) =
  w.selfContacts.setLen(0)
  let nSeg = max(0, w.numNodes - 1)
  if nSeg < 3: return

  let r = w.params.sutureRadius
  let margin = 2.0 * r + 0.0004
  w.hashGrid.resetGrid(max(margin * 2.0, 0.0025))

  for i in 0 ..< nSeg:
    let (a, b, pa, pb) = (w.pos[i], w.pos[i + 1], w.prevPos[i], w.prevPos[i + 1])
    w.hashGrid.insertAabb(
      int32(i),
      vec3(min(min(a.x, b.x), min(pa.x, pb.x)) - margin, min(min(a.y, b.y), min(pa.y, pb.y)) - margin, min(min(a.z, b.z), min(pa.z, pb.z)) - margin),
      vec3(max(max(a.x, b.x), max(pa.x, pb.x)) + margin, max(max(a.y, b.y), max(pa.y, pb.y)) + margin, max(max(a.z, b.z), max(pa.z, pb.z)) + margin),
    )

  w.pairKeys.setLen(0)
  for h in w.hashGrid.activeCells:
    var a = w.hashGrid.cellHead[h]
    while a >= 0:
      let segA = w.hashGrid.entrySeg[a]
      var b = w.hashGrid.entryNext[a]
      while b >= 0:
        let segB = w.hashGrid.entrySeg[b]
        let (i, j) = if segA < segB: (segA, segB) else: (segB, segA)
        if j >= i + 2:
          w.pairKeys.add((uint64(uint32(i)) shl 32) or uint64(uint32(j)))
        b = w.hashGrid.entryNext[b]
      a = w.hashGrid.entryNext[a]

  w.pairKeys.sort()
  let thresh2 = (2.0 * r + 0.0006) * (2.0 * r + 0.0006)
  var prevPk = high(uint64)
  for pk in w.pairKeys:
    if pk == prevPk: continue
    prevPk = pk
    let i = int32(pk shr 32); let j = int32(pk and 0xFFFFFFFF'u64)
    var u0, v0, u1, v1: float64; var c10, c20, c11, c21: Vec3
    closestPointsSegments(w.prevPos[i], w.prevPos[i + 1], w.prevPos[j], w.prevPos[j + 1], u0, v0, c10, c20)
    let d0 = c10 - c20; let d0n2 = norm2(d0)
    closestPointsSegments(w.pos[i], w.pos[i + 1], w.pos[j], w.pos[j + 1], u1, v1, c11, c21)
    if d0n2 < thresh2 or norm2(c11 - c21) < thresh2:
      var cp = ContactPair(i: i, j: j)
      let d0n = sqrt(d0n2)
      if d0n > 1e-10: (cp.prevNormal = d0 / d0n; cp.hasPrevNormal = true)
      w.selfContacts.add(cp)

proc solveSutureSelfContacts(w: SutureWorld) =
  let twoR = 2.0 * w.params.sutureRadius
  for cp in w.selfContacts.mitems:
    let (i, j) = (cp.i, cp.j)
    var u, v: float64; var c1, c2: Vec3
    closestPointsSegments(w.pos[i], w.pos[i + 1], w.pos[j], w.pos[j + 1], u, v, c1, c2)
    let dVec = c1 - c2; let dist = norm(dVec)

    var n: Vec3; var pen = 0.0
    if cp.hasPrevNormal and dot(dVec, cp.prevNormal) < 0.0:
      n = cp.prevNormal; pen = twoR + dist; inc w.tunnelWarnings
    elif dist < twoR:
      n = if dist > 1e-10: dVec / dist elif cp.hasPrevNormal: cp.prevNormal else: vec3(0.0, 0.0, 1.0)
      pen = twoR - dist
    elif cp.lamN <= 0.0: continue
    else:
      n = if dist > 1e-10: dVec / dist elif cp.hasPrevNormal: cp.prevNormal else: vec3(0.0, 0.0, 1.0)

    let (b0, b1, b2, b3) = (1.0 - u, u, 1.0 - v, v)
    let (w0, w1, w2, w3) = (w.invMass[i], w.invMass[i + 1], w.invMass[j], w.invMass[j + 1])
    let wEff = max(w0 * b0 * b0 + w1 * b1 * b1 + w2 * b2 * b2 + w3 * b3 * b3,
                   0.5 * max(max(w0 * b0, w1 * b1), max(w2 * b2, w3 * b3)))
    if wEff <= 1e-14: continue

    if pen > 0.0:
      let dlamN = pen / wEff
      cp.lamN += dlamN
      w.pos[i] += (w0 * b0 * dlamN) * n; w.pos[i + 1] += (w1 * b1 * dlamN) * n
      w.pos[j] -= (w2 * b2 * dlamN) * n; w.pos[j + 1] -= (w3 * b3 * dlamN) * n

    if cp.lamN > 0.0 and w.params.sutureMuS > 0.0:
      let relDisp = ((w.pos[i] * b0 + w.pos[i + 1] * b1) - (w.prevPos[i] * b0 + w.prevPos[i + 1] * b1)) -
                    ((w.pos[j] * b2 + w.pos[j + 1] * b3) - (w.prevPos[j] * b2 + w.prevPos[j + 1] * b3))
      let dlamT = clampFrictionCone(cp.lamT, relDisp, n, wEff, cp.lamN, w.params.sutureMuS, w.params.sutureMuD)
      w.pos[i] += (w0 * b0) * dlamT; w.pos[i + 1] += (w1 * b1) * dlamT
      w.pos[j] -= (w2 * b2) * dlamT; w.pos[j + 1] -= (w3 * b3) * dlamT

proc projectSutureAgainstCapsule(
  w: SutureWorld, capA, capB, capPrevA, capPrevB: Vec3,
  capRadius, muS, muD: float64, exclCenter: int,
  accLamN: var seq[float64], accLamT: var seq[Vec3]
) =
  let minD = capRadius + w.params.sutureRadius
  for i in 0 ..< max(0, w.numNodes - 1):
    if exclCenter >= 0 and (abs(i - exclCenter) <= 1 or abs(i + 1 - exclCenter) <= 1): continue
    var u, v: float64; var cSut, cCap: Vec3
    closestPointsSegments(w.pos[i], w.pos[i + 1], capA, capB, u, v, cSut, cCap)
    let dVec = cSut - cCap; let dist = norm(dVec)
    if dist >= minD and accLamN[i] <= 0.0: continue

    let n = if dist > 1e-10: dVec / dist else: vec3(0.0, 0.0, 1.0)
    let (b0, b1) = (1.0 - u, u); let (w0, w1) = (w.invMass[i], w.invMass[i + 1])
    let wEff = max(w0 * b0 * b0 + w1 * b1 * b1, 0.5 * max(w0 * b0, w1 * b1))
    if wEff <= 1e-14: continue

    if dist < minD:
      let dlamN = (minD - dist) / wEff
      accLamN[i] += dlamN
      w.pos[i] += (w0 * b0 * dlamN) * n; w.pos[i + 1] += (w1 * b1 * dlamN) * n

    if accLamN[i] > 0.0 and muS > 0.0:
      let relDisp = ((w.pos[i] * b0 + w.pos[i + 1] * b1) - (w.prevPos[i] * b0 + w.prevPos[i + 1] * b1)) -
                    (cCap - (capPrevA * (1.0 - v) + capPrevB * v))
      let dlamT = clampFrictionCone(accLamT[i], relDisp, n, wEff, accLamN[i], muS, muD)
      w.pos[i] += (w0 * b0) * dlamT; w.pos[i + 1] += (w1 * b1) * dlamT

proc solveSutureTissueAndFloor(w: SutureWorld, solveFem: bool) =
  if solveFem and w.fem.surfTris.len > 0 and w.fem.pos.len > 0:
    let rS = w.params.sutureRadius
    var tisLo = w.fem.pos[0]; var tisHi = w.fem.pos[0]
    for p in w.fem.pos:
      tisLo = vec3(min(tisLo.x, p.x), min(tisLo.y, p.y), min(tisLo.z, p.z))
      tisHi = vec3(max(tisHi.x, p.x), max(tisHi.y, p.y), max(tisHi.z, p.z))

    var accS = if w.needle.enabled: w.needle.length() else: 0.0
    for i in 0 ..< w.numNodes:
      if i > 0 and i - 1 < w.segRestLen.len: accS += w.segRestLen[i - 1]
      if w.invMass[i] <= 0.0: continue
      let pi = w.pos[i]
      if pi.x < tisLo.x - rS or pi.x > tisHi.x + rS or
         pi.y < tisLo.y - rS or pi.y > tisHi.y + rS or
         pi.z < tisLo.z - rS or pi.z > tisHi.z + rS:
        continue
      var inTunnel = false
      for anc in w.anchors:
        if anc.active and abs(accS - anc.s) < 0.006: (inTunnel = true; break)
      if inTunnel: continue
      for tri in w.fem.surfTris:
        let (a, b, c) = (w.fem.pos[tri.idx[0]], w.fem.pos[tri.idx[1]], w.fem.pos[tri.idx[2]])
        if not triAabbContains(w.pos[i], a, b, c, rS): continue
        let nOut = normalized(cross(b - a, c - a))
        let sd = dot(w.pos[i] - closestPointTriangle(w.pos[i], a, b, c), nOut)
        if sd < rS and sd > -0.003:
          let wSum = w.invMass[i] + (w.fem.invMass[tri.idx[0]] + w.fem.invMass[tri.idx[1]] + w.fem.invMass[tri.idx[2]]) / 3.0
          if wSum > 1e-14:
            let dlam = (rS - sd) / wSum
            w.pos[i] += (w.invMass[i] * dlam) * nOut
            for k in 0..2: w.fem.pos[tri.idx[k]] -= (w.fem.invMass[tri.idx[k]] * dlam / 3.0) * nOut

  let zMin = w.params.floorZ + w.params.sutureRadius
  for i in 0 ..< w.numNodes:
    if w.invMass[i] <= 0.0 or w.pos[i].z >= zMin: continue
    let pen = zMin - w.pos[i].z
    w.pos[i].z = zMin
    let dx = w.pos[i] - w.prevPos[i]; let slip = hypot(dx.x, dx.y)
    if slip > 1e-12 and w.params.floorMuS > 0.0:
      if slip <= w.params.floorMuS * pen:
        w.pos[i].x = w.prevPos[i].x; w.pos[i].y = w.prevPos[i].y
      else:
        let sc = max(0.0, 1.0 - (w.params.floorMuD * pen / slip))
        w.pos[i].x = w.prevPos[i].x + dx.x * sc; w.pos[i].y = w.prevPos[i].y + dx.y * sc

# substep & step

proc substep(w: SutureWorld, h, invH2: float64, frameClash: var bool) =
  let nSeg = max(0, w.numNodes - 1)
  let dampLin = exp(-w.params.sutureDamping * h)
  let dampAng = exp(-w.params.sutureAngDamping * h)
  let maxDisp = 1.5 * w.params.sutureRadius

  for i in 0 ..< w.numNodes:
    w.prevPos[i] = w.pos[i]
    if w.invMass[i] <= 0.0: continue
    w.vel[i] = (w.vel[i] + (w.params.gravity + w.extForce[i] * w.invMass[i]) * h) * dampLin
    var dp = w.vel[i] * h; let d = norm(dp)
    if d > maxDisp: dp *= (maxDisp / d)
    w.pos[i] += dp

  for i in 0 ..< nSeg:
    w.segPrevQuat[i] = w.segQuat[i]; w.segOmega[i] *= dampAng
    w.segQuat[i] = qApplyWorldDtheta(w.segQuat[i], w.segOmega[i] * h)

  if w.needle.enabled:
    w.needle.prevPos = w.needle.pos; w.needle.prevQuat = w.needle.quat
    if w.needle.invMass > 0.0:
      w.needle.vel = (w.needle.vel + w.params.gravity * h) * dampLin
      w.needle.omega *= dampAng
      w.needle.pos += w.needle.vel * h
      w.needle.quat = qApplyWorldDtheta(w.needle.quat, w.needle.omega * h)

  let tisDamp = exp(-w.params.tissueDamping * h)
  for i in 0 ..< w.fem.pos.len:
    w.fem.prevPos[i] = w.fem.pos[i]
    if w.fem.invMass[i] <= 0.0: continue
    w.fem.vel[i] = (w.fem.vel[i] + w.params.gravity * h) * tisDamp
    w.fem.pos[i] += w.fem.vel[i] * h

  if w.phys.enabled and w.fem.pos.len > 0:
    # Subtle in-vivo breathing excursion on sutured tissue bed
    w.phys.updatePhysiologyStep(w.simTime, axisScale = vec3(0.15, -0.20, -0.35))
    w.fem.applyRespToFemAnchors(w.phys)

  w.buildSutureSelfContacts()
  w.cylLamN.setLen(nSeg); w.cylLamT.setLen(nSeg)
  if nSeg > 0:
    zeroMem(addr w.cylLamN[0], nSeg * sizeof(float64))
    zeroMem(addr w.cylLamT[0], nSeg * sizeof(Vec3))
    for a in 0..1:
      w.drvLamN[a].setLen(nSeg); w.drvLamT[a].setLen(nSeg)
      w.drvJawLamN[a].setLen(nSeg); w.drvJawLamT[a].setLen(nSeg)
      zeroMem(addr w.drvLamN[a][0], nSeg * sizeof(float64))
      zeroMem(addr w.drvLamT[a][0], nSeg * sizeof(Vec3))
      zeroMem(addr w.drvJawLamN[a][0], nSeg * sizeof(float64))
      zeroMem(addr w.drvJawLamT[a][0], nSeg * sizeof(Vec3))

  for anc in w.anchors.mitems:
    if anc.active: anc.prevS = anc.s
  var subTipLamN = 0.0
  var geoms: array[2, JawGeometry]
  var subRep: array[2, ContactReport]
  var subGraspF: array[2, Vec3]

  if w.driversEnabled:
    for a in 0..1:
      template d: NeedleDriver = w.drivers[a]
      let effJaw = d.arm.trueJaw
      let cmdJawDelayed = if d.arm.params.rcmEnabled: d.arm.qCmd[6] else: d.arm.cartCmdJaw
      let prof = profileNeedleDriver(d.jawLength, d.shaftLength)
      if effJaw > 0.45 and cmdJawDelayed > 0.45:
        if d.graspKind != gkNone: (d.graspKind = gkNone; d.graspIdx = -1)
        d.tissueGrasp.releasePinchGrasp(effJaw)
        d.tissueGrasp.wasOpenBeforeClose = true
      elif effJaw < 0.25 and d.graspKind == gkNone:
        w.attemptDriverGrasp(a)
      if d.graspKind == gkTissue and d.tissueGrasp.active:
        d.tissueGrasp.beginSubstepPinchGrasp(effJaw, prof)
        d.jawAngle = d.tissueGrasp.actualJawAngle
        d.tissueGrasp.collectGraspedVerts(d.graspExclVerts)
      else:
        d.jawAngle = effJaw
        d.graspExclVerts.setLen(0)
      geoms[a] = d.driverGeom()

  for iter in 0 ..< w.params.solverIters:
    if w.driversEnabled: w.solveDriverGrasps(invH2, geoms, subRep, subGraspF)
    if w.needle.enabled and w.pinSwage and w.numNodes > 0: w.solveSwagePin()
    w.solveCosseratRod(invH2, (iter and 1) == 1)
    if w.fem.tets.len > 0: w.fem.solveNeoHookean(invH2)
    if w.anchors.len > 0: w.solvePiercingAnchors(invH2)
    if w.needle.enabled and w.fem.surfTris.len > 0: w.solveNeedleTissueSurface(invH2, subTipLamN)
    w.solveSutureSelfContacts()
    if w.cylinder.active:
      w.projectSutureAgainstCapsule(
        w.cylinder.p0, w.cylinder.p1, w.cylinder.p0, w.cylinder.p1,
        w.cylinder.radius, w.cylinder.muS, w.cylinder.muD, -1, w.cylLamN, w.cylLamT,
      )
    if w.driversEnabled:
      for a in 0..1:
        let d = w.drivers[a]
        let excl = if d.graspKind == gkSuture: d.graspIdx else: -1
        if d.arm.wristBendRad < 0.10:
          # Straight/nearly straight wrist: single seamless barrel capsule (zero seam during knot draw-through)
          w.projectSutureAgainstCapsule(
            d.shaftBackWorld(), d.tipWorld(), d.prevShaftBackWorld(), d.prevTipWorld(),
            d.shaftRadius, w.params.toolMuS, w.params.toolMuD, excl, w.drvLamN[a], w.drvLamT[a],
          )
        else:
          # Articulated EndoWrist: trocar cannula shaft + non-overlapping distal jaw barrel
          let jStart = d.pos + qAxisZ(d.quat) * d.shaftRadius
          let pJStart = d.prevPos + qAxisZ(d.prevQuat) * d.shaftRadius
          w.projectSutureAgainstCapsule(
            d.shaftBackWorld(), d.pos, d.prevShaftBackWorld(), d.prevPos,
            d.shaftRadius, w.params.toolMuS, w.params.toolMuD, excl, w.drvLamN[a], w.drvLamT[a],
          )
          w.projectSutureAgainstCapsule(
            jStart, d.tipWorld(), pJStart, d.prevTipWorld(),
            d.shaftRadius, w.params.toolMuS, w.params.toolMuD, excl, w.drvJawLamN[a], w.drvJawLamT[a],
          )
        if iter == w.params.solverIters - 1 and w.fem.surfTris.len > 0:
          solveJawFemContact(w.fem, geoms[a], invH2, d.graspExclVerts, subRep[a])
      if iter == w.params.solverIters - 1:
        let preClash0 = w.drivers[0].pos
        let preClash1 = w.drivers[1].pos
        let clashPen = solveToolToolContact(geoms[0], geoms[1], w.drivers[0].pos, w.drivers[1].pos, subRep[0], subRep[1])
        if clashPen > 0.0:
          if clashPen > 0.0003: frameClash = true
          w.drivers[0].arm.applyClashShift(w.drivers[0].pos - preClash0)
          w.drivers[1].arm.applyClashShift(w.drivers[1].pos - preClash1)
          for a in 0..1:
            geoms[a] = w.drivers[a].driverGeom()
    w.solveSutureTissueAndFloor(iter == w.params.solverIters - 1)
    if iter == w.params.solverIters - 1 and w.fem.surfTris.len > 0:
      # Real two-way mesh-vs-mesh wound lip contact at 960 Hz substep cadence
      solveOrganOrganContact(w.fem, 0'i32, 1'i32, pad = 0.00025, muS = 0.18, muD = 0.14)
      solveOrganOrganContact(w.fem, 1'i32, 0'i32, pad = 0.00025, muS = 0.18, muD = 0.14)

  if w.driversEnabled:
    for a in 0..1:
      template d: NeedleDriver = w.drivers[a]
      if d.graspKind == gkTissue and d.tissueGrasp.active:
        d.tissueGrasp.finalizeSubstepPinchGrasp(
          w.fem, geoms[a], d.arm.trueJaw, invH2, subGraspF[a],
          w.params.tissueTearForce, subRep[a], w.maxTissueStress, w.tearEvents,
        )
        d.jawAngle = d.tissueGrasp.actualJawAngle
        if not d.tissueGrasp.active: (d.graspKind = gkNone; d.graspIdx = -1)
      d.lastGeom = geoms[a]
      d.force += subRep[a].force
      d.torque += subRep[a].torque
      d.pinchForce += subRep[a].pinchForce

  if w.needle.enabled and w.fem.tets.len > 0: w.updatePiercingStateMachine(h)

  let invH = 1.0 / h
  for i in 0 ..< w.numNodes:
    w.vel[i] = if w.invMass[i] <= 0.0: Vec3Zero else: (w.pos[i] - w.prevPos[i]) * invH
  for i in 0 ..< nSeg:
    w.segOmega[i] = qAngularVel(w.segQuat[i], w.segPrevQuat[i], invH)
  if w.needle.enabled and w.needle.invMass > 0.0:
    w.needle.vel = (w.needle.pos - w.needle.prevPos) * invH
    w.needle.omega = qAngularVel(w.needle.quat, w.needle.prevQuat, invH)
  for i in 0 ..< w.fem.pos.len:
    w.fem.vel[i] = if w.fem.invMass[i] <= 0.0: Vec3Zero else: (w.fem.pos[i] - w.fem.prevPos[i]) * invH

proc stepOnce(w: SutureWorld) =
  let S = max(1, w.params.substeps)
  let h = w.params.dt / float64(S); let invH2 = 1.0 / (h * h)
  w.tipContactForce = 0.0; w.maxTissueStress = 0.0
  for a in 0..1:
    w.drivers[a].force = Vec3Zero; w.drivers[a].torque = Vec3Zero; w.drivers[a].pinchForce = 0.0
  for anc in w.anchors.mitems: (anc.lateralForce = 0.0; anc.axialForce = 0.0)

  if w.driversEnabled:
    for a in 0..1:
      template d: NeedleDriver = w.drivers[a]
      d.arm.beginFrameDvrk(d.targetPos, d.targetQuat, d.cmdJawAngle)

  var frameClash = false
  for sub in 0 ..< S:
    let f = float64(sub + 1) / float64(S)
    if w.driversEnabled:
      for a in 0..1:
        template d: NeedleDriver = w.drivers[a]
        d.prevPos = d.pos; d.prevQuat = d.quat; d.prevJawAngle = d.jawAngle
        d.arm.stepDvrkSubstep(h, f)
        d.pos = d.arm.truePos; d.quat = d.arm.trueQuat
    w.substep(h, invH2, frameClash)
  if frameClash: inc w.toolCollisions

  let invS = 1.0 / float64(S)
  if w.driversEnabled:
    for a in 0..1:
      template d: NeedleDriver = w.drivers[a]
      d.force *= invS; d.torque *= invS; d.pinchForce *= invS
      d.arm.feedbackDvrkWrench(d.force, d.torque, w.params.dt)
  w.simTime += w.params.dt

# Python exports via nimpy

defineHandlePool(SutureWorld, worlds, freeHandles)

proc create_world(): int {.exportpy.} =
  allocHandle(SutureWorld(
    params: defaultParams(), needle: defaultNeedle(),
    cylinder: RigidCylinder(radius: 0.005, muS: 0.35, muD: 0.30),
    lastTipTet: [-1, -1], drivers: [defaultDriver(0), defaultDriver(1)],
    optics: defaultOpticsParams(),
    appearance: defaultAppearanceParams(),
    phys: defaultPhysiologyParams(),
  ))

proc destroy_world(h: int) {.exportpy.} = releaseHandle(h)
proc clear_world(h: int) {.exportpy.} = worlds[h].clearAll()

proc set_optics_config(h: int, enabled: bool, rngSeed: int, cfg: openArray[float64]) {.exportpy.} =
  let w = worlds[h]
  w.optics.applyOpticsConfig(enabled, rngSeed, cfg)
  w.fb.opticsScratch.resetOpticsRuntime()

proc set_appearance_config(h: int, mode: int, rngSeed: int, cfg: openArray[float64]) {.exportpy.} =
  worlds[h].appearance.applyAppearanceConfig(mode, rngSeed, cfg)

proc set_physiology_config(h: int, enabled: bool, rngSeed: int, cfg: openArray[float64]) {.exportpy.} =
  worlds[h].phys.applyPhysiologyConfig(enabled, rngSeed, cfg)

proc get_physiology_state(h: int): array[PhysiologyStateLen, float64] {.exportpy.} =
  let w = worlds[h]
  packPhysiologyState(w.phys, w.simTime)

proc set_arm_config(
  h, arm: int, rcmEnabled: bool, latencySteps, rngSeed: int, cfg: openArray[float64],
) {.exportpy.} =
  let w = worlds[h]
  if arm < 0 or arm > 1: return
  w.drivers[arm].arm.applyDvrkConfig(rcmEnabled, latencySteps, rngSeed, cfg)
  w.armConfigured[arm] = true

proc get_arm_state(h, arm: int): array[DvrkStateLen, float64] {.exportpy.} =
  packDvrkState(worlds[h].drivers[arm].arm)

proc set_params(
  h: int, dt: float64, substeps, solverIters: int,
  gx, gy, gz, sutureRadius, sutureMass, bendStiff, twistStiff, muS, muD,
  tissueE, tissueNu, punctureForce, tissueTearForce, floorZ: float64
) {.exportpy.} =
  template p: SimParams = worlds[h].params
  p.dt = dt; p.substeps = substeps; p.solverIters = solverIters; p.gravity = vec3(gx, gy, gz)
  p.sutureRadius = sutureRadius; p.sutureTotalMass = sutureMass
  p.sutureBendStiffness = bendStiff; p.sutureTwistStiffness = twistStiff
  p.sutureMuS = muS; p.sutureMuD = muD
  p.tissueYoungModulus = tissueE; p.tissuePoisson = tissueNu
  p.punctureForce = punctureForce; p.tissueTearForce = tissueTearForce; p.floorZ = floorZ

proc init_suture(h: int, ptsFlat: openArray[float64]) {.exportpy.} = worlds[h].initSutureImpl(ptsFlat)

proc set_suture_pinned(h, idx: int, pinned: bool) {.exportpy.} =
  let w = worlds[h]
  if idx < 0 or idx >= w.numNodes: return
  w.invMass[idx] = if pinned: 0.0 else: w.origInvMass[idx]
  if pinned: w.vel[idx] = Vec3Zero

proc set_suture_pos(h, idx: int, x, y, z: float64) {.exportpy.} =
  let w = worlds[h]
  if idx < 0 or idx >= w.numNodes: return
  let p = vec3(x, y, z)
  w.pos[idx] = p; w.prevPos[idx] = p; w.vel[idx] = Vec3Zero

proc set_suture_ext_force(h, idx: int, fx, fy, fz: float64) {.exportpy.} =
  let w = worlds[h]
  if idx >= 0 and idx < w.numNodes: w.extForce[idx] = vec3(fx, fy, fz)

proc set_cylinder(h: int, x0, y0, z0, x1, y1, z1, r, muS, muD: float64) {.exportpy.} =
  worlds[h].cylinder = RigidCylinder(p0: vec3(x0, y0, z0), p1: vec3(x1, y1, z1), radius: r, muS: muS, muD: muD, active: true)

proc init_needle(h: int, px, py, pz, qx, qy, qz, qw, radius, angle, mass: float64, swage: bool) {.exportpy.} =
  let w = worlds[h]
  let p = vec3(px, py, pz); let q = qNorm(Quat(x: qx, y: qy, z: qz, w: qw))
  let iXy = mass * radius * radius * 0.5; let iZ = mass * radius * radius
  w.needle = CurvedNeedle(
    enabled: true, pos: p, prevPos: p, quat: q, prevQuat: q,
    arcRadius: radius, arcAngle: angle, wireRadius: 0.0004, numSamples: 16,
    invMass: if mass > 0.0: 1.0 / mass else: 0.0,
    invInertiaBody: if mass > 0.0: vec3(1.0 / iXy, 1.0 / iXy, 1.0 / iZ) else: Vec3Zero,
  )
  w.pinSwage = swage

proc init_wound_tissue(h: int, lipW, lenY, heightZ, cleftHalf: float64, nx, ny, nz: int) {.exportpy.} =
  worlds[h].initWoundTissueImpl(lipW, lenY, heightZ, cleftHalf, nx, ny, nz)

proc set_driver(h, arm: int, px, py, pz, qx, qy, qz, qw, jawOpen: float64) {.exportpy.} =
  let w = worlds[h]
  if arm < 0 or arm > 1: return
  w.driversEnabled = true
  template d: NeedleDriver = w.drivers[arm]
  d.targetPos = vec3(px, py, pz)
  d.targetQuat = qNorm(Quat(x: qx, y: qy, z: qz, w: qw))
  d.cmdJawAngle = clamp(jawOpen, 0.0, 1.0)
  let immediate =
    d.arm.params.latencySteps == 0 and d.arm.params.jawBacklash <= 1e-6 and d.arm.params.servoTauS <= 1e-6
  if immediate:
    d.arm.snapJaw(d.cmdJawAngle)
    if d.cmdJawAngle > 0.45:
      if d.graspKind != gkNone: (d.graspKind = gkNone; d.graspIdx = -1)
      d.tissueGrasp.releasePinchGrasp(d.cmdJawAngle)
      d.tissueGrasp.wasOpenBeforeClose = true
    if d.cmdJawAngle < 0.25 and d.graspKind == gkNone:
      let savedPos = d.pos; let savedQuat = d.quat
      d.pos = d.targetPos; d.quat = d.targetQuat
      w.attemptDriverGrasp(arm)
      d.pos = savedPos; d.quat = savedQuat

proc set_driver_instant(h, arm: int, px, py, pz, qx, qy, qz, qw, jawOpen: float64) {.exportpy.} =
  let w = worlds[h]
  if arm < 0 or arm > 1: return
  w.driversEnabled = true
  template d: NeedleDriver = w.drivers[arm]
  let p = vec3(px, py, pz); let q = qNorm(Quat(x: qx, y: qy, z: qz, w: qw))
  let j = clamp(jawOpen, 0.0, 1.0)
  if not w.armConfigured[arm]:
    let zAx = qAxisZ(q)
    d.arm.params.rcmPos = p - zAx * 0.095
    d.arm.params.portAxis = zAx
    d.arm.updatePortBasis()
  d.arm.resetDvrkInstant(p, q, j)
  d.pos = d.arm.truePos; d.prevPos = d.arm.truePos; d.targetPos = d.arm.truePos
  d.quat = d.arm.trueQuat; d.prevQuat = d.arm.trueQuat; d.targetQuat = d.arm.trueQuat
  d.cmdJawAngle = d.arm.trueJaw; d.jawAngle = d.arm.trueJaw; d.prevJawAngle = d.arm.trueJaw
  d.tissueGrasp.resetPinchGrasp(d.arm.trueJaw)
  d.lastGeom = d.driverGeom()

proc attach_driver_needle(h, arm: int, sFrac: float64) {.exportpy.} =
  let w = worlds[h]
  if not w.needle.enabled or arm < 0 or arm > 1: return
  w.driversEnabled = true
  template d: NeedleDriver = w.drivers[arm]
  d.arm.resetDvrkInstant(d.pos, d.quat, 0.0)
  d.cmdJawAngle = 0.0; d.jawAngle = 0.0; d.prevJawAngle = 0.0; d.graspKind = gkNeedle
  d.graspS = clamp(sFrac, 0.0, 1.0) * w.needle.length()
  d.graspLocalPos = vec3(0.0, 0.0, d.jawLength)
  d.graspRelQuat = qNorm(qMul(qConj(d.quat), w.needle.quat))

proc step(h, nSteps: int) {.exportpy.} =
  let w = worlds[h]
  for _ in 0 ..< nSteps: w.stepOnce()

proc get_suture_pos(h: int): seq[float64] {.exportpy.} = packVec3s(worlds[h].pos)
proc get_suture_vel(h: int): seq[float64] {.exportpy.} = packVec3s(worlds[h].vel)

proc get_suture_quats(h: int): seq[float64] {.exportpy.} =
  let w = worlds[h]
  result = newSeqUninit[float64](w.segQuat.len * 4)
  for i, q in w.segQuat:
    result[4 * i + 0] = q.x; result[4 * i + 1] = q.y; result[4 * i + 2] = q.z; result[4 * i + 3] = q.w

proc get_needle_pose(h: int): array[7, float64] {.exportpy.} =
  template n: CurvedNeedle = worlds[h].needle
  [n.pos.x, n.pos.y, n.pos.z, n.quat.x, n.quat.y, n.quat.z, n.quat.w]

proc get_needle_arc_points(h, nSamples: int): seq[float64] {.exportpy.} =
  let w = worlds[h]
  result = newSeq[float64](nSamples * 3)
  if not w.needle.enabled: return
  let ln = w.needle.length(); let denom = float64(max(1, nSamples - 1))
  for i in 0 ..< nSamples:
    let p = w.needle.worldPoint(ln * (float64(i) / denom))
    result[3 * i + 0] = p.x; result[3 * i + 1] = p.y; result[3 * i + 2] = p.z

proc get_tissue_mesh(h: int): (seq[float64], seq[int32], seq[int32]) {.exportpy.} =
  let w = worlds[h]
  var tris = newSeqUninit[int32](w.fem.surfTris.len * 3)
  for i, tr in w.fem.surfTris:
    tris[3 * i + 0] = tr.idx[0]; tris[3 * i + 1] = tr.idx[1]; tris[3 * i + 2] = tr.idx[2]
  (packVec3s(w.fem.pos), tris, w.fem.groupId)

proc get_anchors(h: int): seq[float64] {.exportpy.} =
  let w = worlds[h]
  result = newSeqUninit[float64](w.anchors.len * 7)
  for i, a in w.anchors:
    var p = Vec3Zero
    if a.tetId >= 0 and a.tetId < w.fem.tets.len:
      let t = w.fem.tets[a.tetId]
      p = w.fem.pos[t.idx[0]] * a.w[0] + w.fem.pos[t.idx[1]] * a.w[1] +
          w.fem.pos[t.idx[2]] * a.w[2] + w.fem.pos[t.idx[3]] * a.w[3]
    result[7 * i + 0] = p.x; result[7 * i + 1] = p.y; result[7 * i + 2] = p.z
    result[7 * i + 3] = a.s; result[7 * i + 4] = a.lateralForce; result[7 * i + 5] = a.axialForce
    result[7 * i + 6] = if a.active: 1.0 else: 0.0

proc get_driver_state(h, arm: int): array[16, float64] {.exportpy.} =
  template d: NeedleDriver = worlds[h].drivers[arm]
  let tip = d.tipWorld()
  [
    d.pos.x, d.pos.y, d.pos.z, d.quat.x, d.quat.y, d.quat.z, d.quat.w,
    tip.x, tip.y, tip.z, d.force.x, d.force.y, d.force.z, d.torque.x, d.torque.y, d.torque.z,
  ]

proc get_jaw_state(h, arm: int): (array[16, float64], array[3, int32]) {.exportpy.} =
  template d: NeedleDriver = worlds[h].drivers[arm]
  packJawState(d.lastGeom, d.tissueGrasp, d.pinchForce)

proc get_telemetry(h: int): array[11, float64] {.exportpy.} =
  let w = worlds[h]
  [
    w.simTime, w.tipContactForce, w.maxTissueStress,
    float64(w.punctureEvents), float64(w.exitEvents),
    float64(w.tearEvents), float64(w.tunnelWarnings),
    float64(ord(w.drivers[0].graspKind)), float64(ord(w.drivers[1].graspKind)),
    w.drivers[0].pinchForce + w.drivers[1].pinchForce,
    float64(w.toolCollisions),
  ]

# Native Z-buffered endoscopic rendering

proc renderSutureFrame(w: SutureWorld, cam: CamParams, showAnchors, showGrid: bool, warpDepthSeg = false) =
  w.fb.ensureSize(cam.width, cam.height)
  let ap = w.appearance
  w.fb.clearBackdrop(rgb(20, 24, 34), vignetteScale = 0.56'f32, cavityTexture = false)

  # 1. Z-buffered textured silicone surgical benchtop floor grid
  if showGrid:
    w.fb.drawFloorGrid(cam, w.params.floorZ, halfExtent = 0.045, step = 0.010)

  # 2. Optional test rigid brushed-steel cylinder (Capstan benchmark)
  if w.cylinder.active:
    let cylMat = makeMetalMat(rgb(138, 150, 170), specPow = 46.0'f32, specGain = 0.62'f32, texKind = tkBrushedMetal, bumpAmp = 0.10'f32, warmEnv = false)
    w.fb.drawCapsule(cam, w.cylinder.p0, w.cylinder.p1, w.cylinder.radius, cylMat, SegBackground, minPixelRadius = 1.0)

  # 3. Deformable FEM dermal wound tissue lips (skin pores -> moist fibrous subcutaneous wound edge)
  if w.fem.surfTris.len > 0:
    let lipMats = [
      ap.styleTissueMat(
        makeTissueMat(
          rgb(220, 134, 122), specPow = 20.0'f32, specGain = 0.28'f32, fresnel = 0.16'f32,
          texAmp = 0.20'f32, texFreq = 310.0'f32, texKind = tkSkinLip, bumpAmp = 0.22'f32, sss = 0.42'f32, warmEnv = false,
        ),
        clinicalBase = ap.drSkinTone, slot = 0,
      ),
      ap.styleTissueMat(
        makeTissueMat(
          rgb(214, 126, 118), specPow = 20.0'f32, specGain = 0.28'f32, fresnel = 0.16'f32,
          texAmp = 0.20'f32, texFreq = 310.0'f32, texKind = tkSkinLip, bumpAmp = 0.22'f32, sss = 0.42'f32, warmEnv = false,
        ),
        clinicalBase = lerpRgb(ap.drSkinTone, rgb(196, 122, 112), 0.15'f32), slot = 1,
      ),
    ]
    let woundMat = ap.styleTissueMat(
      makeTissueMat(
        rgb(176, 54, 62), specPow = 32.0'f32, specGain = 0.42'f32, fresnel = 0.22'f32,
        texAmp = 0.24'f32, texFreq = 330.0'f32, texKind = tkSkinLip, bumpAmp = 0.28'f32, sss = 0.48'f32, warmEnv = false,
      ),
      clinicalBase = rgb(162, 58, 64), slot = 2, applyInflam = true,
    )
    let lipSegs = [SegOrgan0, SegOrgan1]
    w.fb.drawFemMesh(cam, w.fem, lipMats, lipSegs, innerWoundHighlight = true, woundMat = woundMat)

  # 4. Active piercing anchors (stress-colored in textbook mode; muted suture dimples in clinical mode)
  if showAnchors:
    for anc in w.anchors:
      if not anc.active or anc.tetId < 0 or anc.tetId >= w.fem.tets.len: continue
      let t = w.fem.tets[anc.tetId]
      let p = w.fem.pos[t.idx[0]] * anc.w[0] + w.fem.pos[t.idx[1]] * anc.w[1] +
              w.fem.pos[t.idx[2]] * anc.w[2] + w.fem.pos[t.idx[3]] * anc.w[3]
      let aCol =
        if ap.clinicalTools: ap.drSutureCol
        else:
          let ts = float32(clamp(anc.lateralForce / max(w.params.tissueTearForce, 0.5), 0.0, 1.0))
          rgb(255.0'f32, 220.0'f32 * (1.0'f32 - ts) + 40.0'f32 * ts, 60.0'f32 * (1.0'f32 - ts))
      let aMat = makeMetalMat(aCol, specPow = 36.0'f32, specGain = 0.50'f32, texKind = tkNone, bumpAmp = 0.0'f32, warmEnv = false)
      w.fb.drawSphere(cam, p, 0.00085, aMat, SegSuture, minPixelRadius = 1.4)

  # 5. Polished surgical-steel curved needle
  if w.needle.enabled:
    let ln = w.needle.length()
    const nNdl = 20
    let tipMat = makeMetalMat(rgb(244, 250, 255), specPow = 74.0'f32, specGain = 0.86'f32, texKind = tkBrushedMetal, bumpAmp = 0.05'f32, warmEnv = false)
    let bodyMat = makeMetalMat(rgb(202, 212, 226), specPow = 66.0'f32, specGain = 0.78'f32, texKind = tkBrushedMetal, bumpAmp = 0.07'f32, warmEnv = false)
    var prevN = w.needle.worldPoint(0.0)
    var arcN = 0.0
    for k in 1 .. nNdl:
      let curN = w.needle.worldPoint(ln * (float64(k) / float64(nNdl)))
      let m = if k <= 3: tipMat else: bodyMat
      w.fb.drawCapsule(cam, prevN, curN, max(w.needle.wireRadius, 0.00048), m, SegBagOrNeedle, minPixelRadius = 0.85, uOffset = arcN)
      arcN += norm(curN - prevN)
      prevN = curN

  # 6. Braided Cosserat suture thread (uniform clinical suture in clinical/randomized mode; rainbow gradient in textbook mode)
  if w.numNodes >= 2:
    let nSeg = w.numNodes - 1
    proc sutColor(idx: int): Rgb =
      if ap.sutureUniform:
        return ap.drSutureCol
      let frac = float32(idx) / float32(max(1, nSeg))
      if frac < 0.72'f32:
        let uc = frac / 0.72'f32
        rgb(45.0'f32 + 65.0'f32 * uc, 215.0'f32 - 95.0'f32 * uc, 255.0'f32 - 20.0'f32 * uc)
      else:
        let uc = (frac - 0.72'f32) / 0.28'f32
        rgb(110.0'f32 + 140.0'f32 * uc, 120.0'f32 + 75.0'f32 * uc, 235.0'f32 - 185.0'f32 * uc)
    var arcS = 0.0
    for k in 0 ..< nSeg:
      let m0 = makeTissueMat(sutColor(k), specPow = 36.0'f32, specGain = 0.48'f32, fresnel = 0.20'f32, texAmp = 0.24'f32, texKind = tkBraidedSuture, bumpAmp = 0.26'f32, sss = 0.12'f32, warmEnv = false)
      let m1 = makeTissueMat(sutColor(k + 1), specPow = 36.0'f32, specGain = 0.48'f32, fresnel = 0.20'f32, texAmp = 0.24'f32, texKind = tkBraidedSuture, bumpAmp = 0.26'f32, sss = 0.12'f32, warmEnv = false)
      let segLen = norm(w.pos[k + 1] - w.pos[k])
      w.fb.drawCapsule(cam, w.pos[k], w.pos[k + 1], w.params.sutureRadius, m0, m1, SegSuture, minPixelRadius = 0.85, uOffset = arcS)
      arcS += segLen

  # 7. Articulated 3-capsule bimanual needle drivers (NO neon collars or green grasp-highlight cheat in clinical mode!)
  if w.driversEnabled:
    for a in 0..1:
      template d: NeedleDriver = w.drivers[a]
      let tbCollar = if a == 0: rgb(80, 175, 255) else: rgb(255, 130, 95)
      let tbJaw = if d.graspKind != gkNone: rgb(110, 245, 165) else: rgb(195, 206, 220)
      let (collarCol, jawCol) = ap.styleToolColors(tbCollar, tbJaw, a)
      let segId = if a == 0: SegToolLeft else: SegToolRight
      w.fb.drawInstrument(cam, d.lastGeom, collarCol, jawCol, segId, warmEnv = false)

  w.fb.applyOptics(cam, w.optics, warmCavity = false, warpDepthSeg = warpDepthSeg)

proc render_camera(
  h: int, ex, ey, ez, tx, ty, tz, ux, uy, uz, fovDeg: float64,
  width, height: int, showAnchors, showGrid, includeDepthSeg: bool,
): (seq[byte], seq[byte], seq[byte]) {.exportpy.} =
  let w = worlds[h]
  let cam = makeCam(vec3(ex, ey, ez), vec3(tx, ty, tz), vec3(ux, uy, uz), fovDeg, width, height)
  w.renderSutureFrame(cam, showAnchors, showGrid, warpDepthSeg = includeDepthSeg)
  if includeDepthSeg:
    (w.fb.rgb, w.fb.packDepthBytes(), w.fb.seg)
  else:
    (w.fb.rgb, @[], @[])

proc render_cameras(
  h: int, camSpecs: openArray[float64], width, height: int, showAnchors, showGrid, includeDepthSeg: bool,
): (seq[byte], seq[byte], seq[byte]) {.exportpy.} =
  let w = worlds[h]
  let nCams = camSpecs.len div 10
  var outRgb, outDepth, outSeg: seq[byte]
  for k in 0 ..< nCams:
    let cam = parseCamSpec(camSpecs, k * 10, width, height)
    w.renderSutureFrame(cam, showAnchors, showGrid, warpDepthSeg = includeDepthSeg)
    w.fb.appendFrame(includeDepthSeg, outRgb, outDepth, outSeg)
  (outRgb, outDepth, outSeg)
