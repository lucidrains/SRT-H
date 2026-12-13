## XPBD Laparoscopic Appendectomy physics core.
## Deformable Neo-Hookean FEM cecum, inflamed vermiform appendix, and mesoappendix bed,
## articulated 3-capsule surgical instruments with multi-station barycentric jaw pinch
## grasping (serrated Coulomb slip & compliant jaw aperture), rigid-deformable / vessel /
## organ-organ / tool-tool contact, bipolar electrocautery thermal coagulation between
## insulated jaws, pretied Roeder-knot Endoloop constriction, enteric/arterial leaks,
## and laparoscopic Endobag containment & drawstring extraction.
## Imported from Python via `nimporter_plus` + `nimpy`.

import std/[math, sequtils]
import nimpy
import ./[math3d, fem, contact, render]

type
  ToolMode = enum
    tmDissector = 0, tmCautery = 1, tmEndoloop = 2, tmScissors = 3

  VesselId = enum
    vIleocolicArtery = 0, vAppendicealBase = 1, vAppendicealArtery = 2

  OrganId = enum
    orgCecum = 0, orgAppendix = 1, orgMesoBed = 2

  FiberKind = enum
    fkMesoWindow = 0, fkMesoLeaf = 1

  EndpointKind = enum
    epTissue = 0, epVessel = 1

  DropletKind = enum
    dkBlood = 0, dkEnteric = 1, dkSmoke = 2

  Vessel = object
    radius, stretchCompliance, bendCompliance: float64
    pos, prevPos, vel: seq[Vec3]
    invMass, restLen: seq[float64]
    segCut, nodeLooped, nodeCoagulated: seq[bool]
    nodeTemp, nodeCoag: seq[float64]
    appAttachVerts: seq[int32]
    appAttachOffsets: seq[Vec3]
    proxLeaking, distLeaking, cleanlyDivided: bool
    cutSegIdx: int

  Endoloop = object
    vesselId: VesselId
    nodeIdx: int
    axis: Vec3
    tightness: float64 # 0.0 (open lasso) -> 1.0 (cinched Roeder knot)

  AdhesionFiber = object
    kind: FiberKind
    aKind, bKind: EndpointKind
    aVessel, bVessel: VesselId
    aIdx, bIdx: int
    restLen, compliance, maxStretch: float64
    intact: bool

  FluidDroplet = object
    kind: DropletKind
    pos, vel: Vec3
    age: float64

  Endobag = object
    mouthPos, restMouthPos, prevMouthPos: Vec3
    axis: Vec3 # unit vector pointing from mouth into pouch interior
    openRadius, depth: float64
    closure: float64 # 0.0 open -> 1.0 cinched shut
    inBagFrac: float64
    appendixInBag, closed: bool

  Instrument = object
    pos, prevPos, targetPos: Vec3
    quat, prevQuat, targetQuat: Quat
    cmdJawAngle, prevCmdJawAngle, jawAngle, prevJawAngle: float64
    jawLength, shaftLength: float64
    toolMode: ToolMode
    squeezeFrames: int
    toolFired, wasOpenBeforeClose, graspingBag, cauteryActive: bool
    grasp: PinchGrasp
    graspExclVerts: seq[int32]
    lastGeom: JawGeometry
    bagGraspOffset: Vec3
    force, torque: Vec3
    pinchForce: float64

  AppendParams = object
    dt: float64
    substeps, solverIters: int
    gravity: Vec3
    damping, cecumYoung, appYoung, mesoYoung, poisson, tissueDensity: float64
    appTearForce, minLoopSpacing: float64

  AppendSim = ref object
    params: AppendParams
    simTime: float64
    fem: FemMesh
    appRestCom, appTipRest, appBaseRest: Vec3
    cecumVertIndices, appVertIndices, appBaseVerts, appTipVerts: seq[int32]
    vessels: array[VesselId, Vessel]
    loops: seq[Endoloop]
    fibers: seq[AdhesionFiber]
    droplets: seq[FluidDroplet]
    bag: Endobag
    inst: array[2, Instrument]
    cecumInjured, ileocolicInjured: bool
    cecumThermalTicks: int
    tissueTears, thermalInjuries, toolCollisions, dissectSpreadBreaks: int
    bloodLossMl, entericLeakMl, maxAppStress, peakArteryTemp, cecumPeakStress: float64
    rngState: uint32
    fb: FrameBuffer

const
  BodyTempC = 37.0

func defaultParams(): AppendParams =
  AppendParams(
    dt: 1.0 / 60.0, substeps: 12, solverIters: 2,
    gravity: vec3(0.0, 0.0, -1.5), damping: 0.992,
    cecumYoung: 5200.0, appYoung: 4200.0, mesoYoung: 4800.0,
    poisson: 0.42, tissueDensity: 1040.0,
    appTearForce: 4.8, minLoopSpacing: 0.0032,
  )

func toolProfile(arm: int, mode: ToolMode, jawLen, shaftLen: float64): JawProfile =
  if arm == 0:
    return profileGrasper(jawLen, shaftLen)
  case mode
  of tmDissector: profileDissector(jawLen, shaftLen)
  of tmCautery: profileCautery(jawLen, shaftLen)
  of tmEndoloop: profileEndoloop(jawLen, shaftLen)
  of tmScissors: profileScissors(jawLen, shaftLen)

func defaultInstrument(arm: int): Instrument =
  let p = vec3(0.0, 0.0, 0.05)
  let prof = toolProfile(arm, tmDissector, 0.013, 0.085)
  var inst = Instrument(
    pos: p, prevPos: p, targetPos: p,
    quat: QuatId, prevQuat: QuatId, targetQuat: QuatId,
    cmdJawAngle: 1.0, prevCmdJawAngle: 1.0, jawAngle: 1.0, prevJawAngle: 1.0,
    jawLength: 0.013, shaftLength: 0.085,
    wasOpenBeforeClose: true,
    lastGeom: buildJawGeometry(p, p, QuatId, QuatId, 1.0, 1.0, prof),
  )
  inst.grasp.resetPinchGrasp(1.0)
  inst

func defaultVessel(): Vessel =
  Vessel(radius: 0.0016, stretchCompliance: 1.5e-5, bendCompliance: 4.5e-5, cutSegIdx: -1)

func defaultBag(): Endobag =
  let m = vec3(0.024, -0.003, 0.050)
  Endobag(
    mouthPos: m, restMouthPos: m, prevMouthPos: m,
    axis: normalized(vec3(0.76, 0.14, 0.63)),
    openRadius: 0.0125, depth: 0.032,
  )

{.push inline.}
func tipWorld(d: Instrument): Vec3 = d.pos + qRot(d.quat, vec3(0.0, 0.0, d.jawLength))
func shaftBackWorld(d: Instrument): Vec3 = d.pos + qRot(d.quat, vec3(0.0, 0.0, -d.shaftLength))

func bagTabPos(b: Endobag): Vec3 =
  b.mouthPos + vec3(-0.007, -0.006, 0.002)

func bagInteriorCenter(b: Endobag): Vec3 =
  b.mouthPos + b.axis * (b.depth * 0.50)

func bagBasis(b: Endobag): (Vec3, Vec3, Vec3) =
  let ax = normalized(b.axis)
  let refV = if abs(ax.y) < 0.9: vec3(0.0, 1.0, 0.0) else: vec3(1.0, 0.0, 0.0)
  let u = normalized(cross(ax, refV))
  let v = cross(ax, u)
  (ax, u, v)

func fiberPos(s: AppendSim, kind: EndpointKind, vid: VesselId, idx: int): Vec3 =
  if kind == epTissue: s.fem.pos[idx] else: s.vessels[vid].pos[idx]

func fiberInvMass(s: AppendSim, kind: EndpointKind, vid: VesselId, idx: int): float64 =
  if kind == epTissue: s.fem.invMass[idx] else: s.vessels[vid].invMass[idx]

proc rand01(s: AppendSim): float64 =
  s.rngState = s.rngState * 1664525'u32 + 1013904223'u32
  float64(s.rngState and 0x00FFFFFF'u32) / 16777216.0
{.pop.}

proc resetState(s: AppendSim) =
  s.simTime = 0.0
  s.fem.clear()
  s.cecumVertIndices.setLen(0)
  s.appVertIndices.setLen(0)
  s.appBaseVerts.setLen(0)
  s.appTipVerts.setLen(0)
  for v in VesselId: s.vessels[v] = defaultVessel()
  s.loops.setLen(0); s.fibers.setLen(0); s.droplets.setLen(0)
  s.bag = defaultBag()
  for a in 0..1: s.inst[a] = defaultInstrument(a)
  s.cecumInjured = false; s.ileocolicInjured = false
  s.cecumThermalTicks = 0
  s.tissueTears = 0; s.thermalInjuries = 0
  s.toolCollisions = 0; s.dissectSpreadBreaks = 0
  s.bloodLossMl = 0.0; s.entericLeakMl = 0.0
  s.maxAppStress = 0.0; s.peakArteryTemp = BodyTempC; s.cecumPeakStress = 0.0
  s.rngState = 2026'u32

# anatomy generation

proc initAnatomyImpl(s: AppendSim, offX, offY, offZ, baseZJit, arteryZJit, appScale, bagXJit, bagZJit: float64) =
  s.resetState()
  let off = vec3(offX, offY, offZ)

  # 1. Cecum (rounded deformable bowel pouch on medial/left side, dorsal & rim anchored)
  let cecBase = s.fem.addKuhnGrid(
    int32(orgCecum), 4, 2, 3,
    s.params.cecumYoung, s.params.poisson, s.params.tissueDensity, 1e-6,
    proc(fx, fy, fz: float64): Vec3 =
      let uy = (fy - 0.5) * 2.0
      let uz = (fz - 0.5) * 2.0
      let haustra = 0.0016 * sin(fz * 3.0 * PI) * (1.0 - fy)
      let dome = 0.0035 * sin(fx * PI * 0.85) * sin(fz * PI)
      vec3(
        -0.048 + fx * 0.030 + dome * (1.0 - 0.3 * abs(uy)),
        0.003 + fy * 0.020 - haustra - 0.002 * sin(fx * PI) * (1.0 - fy),
        0.011 + fz * 0.034 + 0.0015 * uz * fx,
      ) + off,
    proc(ix, iy, iz, nx, ny, nz: int): bool =
      iy == ny or ix == 0 or iz == 0 or iz == nz,
  )
  for v in cecBase ..< s.fem.pos.len:
    s.cecumVertIndices.add(int32(v))

  # 2. Retroperitoneal fatty mesoappendix bed (posterior peritoneal reflection behind/below appendix)
  let mesoBase = s.fem.addKuhnGrid(
    int32(orgMesoBed), 5, 1, 3,
    s.params.mesoYoung, s.params.poisson, s.params.tissueDensity, 1e-6,
    proc(fx, fy, fz: float64): Vec3 =
      vec3(
        -0.014 + fx * 0.058,
        0.013 + fy * 0.014 - 0.002 * sin(fx * PI) * (1.0 - fy),
        0.006 + fz * 0.032,
      ) + off,
    proc(ix, iy, iz, nx, ny, nz: int): bool =
      iy == ny or iz == 0 or iz == nz or ix == 0 or ix == nx,
  )

  # 3. Inflamed vermiform appendix body (free Neo-Hookean FEM finger-like organ)
  const (apNx, apNy, apNz) = (6, 2, 2)
  let appBase = s.fem.addKuhnGrid(
    int32(orgAppendix), apNx, apNy, apNz,
    s.params.appYoung, s.params.poisson, s.params.tissueDensity, 1e-6,
    proc(fx, fy, fz: float64): Vec3 =
      let uy = (fy - 0.5) * 2.0
      let uz = (fz - 0.5) * 2.0
      let rad = (0.0036 + 0.0020 * sin(pow(fx, 1.15) * PI * 0.88)) * appScale
      let arcZ = 0.0285 + 0.0035 * sin(fx * PI * 0.78) + 0.0015 * fx
      vec3(
        (0.011 + fx * 0.029) * appScale,
        0.0015 + uy * rad * (1.0 - 0.16 * uz * uz),
        arcZ + uz * rad * (1.0 - 0.16 * uy * uy),
      ) + off,
    proc(ix, iy, iz, nx, ny, nz: int): bool = false,
  )

  var comSum, baseSum, tipSum = Vec3Zero
  for v in appBase ..< s.fem.pos.len:
    s.appVertIndices.add(int32(v))
    comSum += s.fem.pos[v]
  s.appRestCom = comSum / max(1.0, float64(s.appVertIndices.len))

  for k in 0 ..< (apNy + 1) * (apNz + 1):
    let vB = appBase + k
    s.appBaseVerts.add(int32(vB))
    baseSum += s.fem.pos[vB]
    let vT = appBase + (apNx * (apNy + 1)) * (apNz + 1) + k
    s.appTipVerts.add(int32(vT))
    tipSum += s.fem.pos[vT]
  s.appBaseRest = baseSum / max(1.0, float64(s.appBaseVerts.len))
  s.appTipRest = tipSum / max(1.0, float64(s.appTipVerts.len))
  s.fem.extractSurface()

  # 4. Tubular structures: protected Ileocolic Artery, Appendiceal Base, Appendiceal Artery
  proc buildVessel(vid: VesselId, radius: float64, pts: seq[Vec3], totalMass: float64, pinEnd: bool) =
    var vs = defaultVessel()
    let n = pts.len
    vs.radius = radius; vs.pos = pts; vs.prevPos = pts
    vs.vel = newSeq[Vec3](n)
    vs.invMass = newSeqWith(n, float64(max(1, n)) / totalMass)
    vs.invMass[0] = 0.0
    if pinEnd: vs.invMass[^1] = 0.0
    vs.restLen = newSeq[float64](n - 1)
    for i in 0 ..< n - 1: vs.restLen[i] = max(1e-4, norm(pts[i + 1] - pts[i]))
    vs.segCut = newSeq[bool](n - 1)
    vs.nodeLooped = newSeq[bool](n)
    vs.nodeCoagulated = newSeq[bool](n)
    vs.nodeTemp = newSeqWith(n, BodyTempC)
    vs.nodeCoag = newSeq[float64](n)
    s.vessels[vid] = vs

  block: # Protected Ileocolic Artery (parent trunk medial/dorsal to cecal junction)
    var pts = newSeq[Vec3](16)
    for i in 0..15:
      let f = float64(i) / 15.0
      pts[i] = vec3(-0.0175 + 0.0012 * sin(f * PI), 0.0055, 0.004 + f * 0.041) + off
    buildVessel(vIleocolicArtery, 0.0020, pts, 0.0040, true)

  block: # Appendiceal Base lumen (cecum -> proximal appendix)
    let p0 = vec3(-0.0175, 0.0025, 0.0285 + baseZJit) + off
    let p1 = vec3(0.0110 * appScale, 0.0018, 0.0285 + baseZJit * 0.5) + off
    var pts = newSeq[Vec3](16)
    for i in 0..15:
      let f = float64(i) / 15.0
      pts[i] = p0 * (1.0 - f) + p1 * f + vec3(0.0, 0.0, 0.0008 * sin(f * PI))
    buildVessel(vAppendicealBase, 0.0024, pts, 0.0028, false)
    for v in s.appBaseVerts:
      s.vessels[vAppendicealBase].appAttachVerts.add(v)
      s.vessels[vAppendicealBase].appAttachOffsets.add(s.fem.pos[v] - pts[^1])

  block: # Appendiceal Artery (inferior branch inside mesoappendix)
    let p0 = vec3(-0.0168, 0.0038, 0.0155 + arteryZJit) + off
    let p1 = vec3(0.0135 * appScale, 0.0024, 0.0210 + arteryZJit * 0.5) + off
    var pts = newSeq[Vec3](16)
    for i in 0..15:
      let f = float64(i) / 15.0
      pts[i] = p0 * (1.0 - f) + p1 * f - vec3(0.0, 0.0, 0.0012 * sin(f * PI))
    buildVessel(vAppendicealArtery, 0.00135, pts, 0.0016, false)
    for v in s.appBaseVerts:
      if s.fem.pos[v].z <= s.appBaseRest.z + 0.0015:
        s.vessels[vAppendicealArtery].appAttachVerts.add(v)
        s.vessels[vAppendicealArtery].appAttachOffsets.add(s.fem.pos[v] - pts[^1])

  # 5a. Mesoappendix window fascia (10 fibers bridging appendiceal base <-> appendiceal artery)
  for idx in 3..12:
    s.fibers.add(AdhesionFiber(
      kind: fkMesoWindow, aKind: epVessel, bKind: epVessel,
      aVessel: vAppendicealBase, bVessel: vAppendicealArtery, aIdx: idx, bIdx: idx,
      restLen: norm(s.vessels[vAppendicealBase].pos[idx] - s.vessels[vAppendicealArtery].pos[idx]),
      compliance: 3.5e-4, maxStretch: 2.9, intact: true,
    ))

  # 5b. Mesoappendix leaf attachments (appendix posterior/inferior border <-> retroperitoneal mesoappendix bed)
  var mesoVisceral: seq[int]
  for v in mesoBase ..< appBase:
    if s.fem.invMass[v] > 0.0:
      mesoVisceral.add(v)

  for ix in 1..apNx:
    for iz in 0..1:
      let appV = appBase + (ix * (apNy + 1) + apNy) * (apNz + 1) + iz
      var bestMv = -1; var bestD2 = 1e9
      for mv in mesoVisceral:
        let d2 = norm2(s.fem.pos[appV] - s.fem.pos[mv])
        if d2 < bestD2: (bestD2 = d2; bestMv = mv)
      if bestMv >= 0 and bestD2 < 0.022 * 0.022:
        s.fibers.add(AdhesionFiber(
          kind: fkMesoLeaf, aKind: epTissue, bKind: epTissue,
          aIdx: appV, bIdx: bestMv, restLen: sqrt(bestD2),
          compliance: 2.0e-4, maxStretch: 3.8, intact: true,
        ))

  # 6. Laparoscopic Endobag positioned in upper-right quadrant ready for specimen insertion
  let bagM = vec3(0.024 + bagXJit, -0.003, 0.050 + bagZJit) + off
  s.bag = Endobag(
    mouthPos: bagM, restMouthPos: bagM, prevMouthPos: bagM,
    axis: normalized(vec3(0.76, 0.14, 0.63)),
    openRadius: 0.0125, depth: 0.032,
  )

# helpers for surgical completion state

func arteryProxCoagFrac(s: AppendSim): float64 =
  var m = 0.0
  for i in 3..7: m = max(m, s.vessels[vAppendicealArtery].nodeCoag[i])
  m

func arteryDistCoagFrac(s: AppendSim): float64 =
  var m = 0.0
  for i in 10..13: m = max(m, s.vessels[vAppendicealArtery].nodeCoag[i])
  m

func appendixDetached(s: AppendSim): bool =
  if s.vessels[vAppendicealBase].cutSegIdx < 0 or s.vessels[vAppendicealArtery].cutSegIdx < 0:
    return false
  for f in s.fibers:
    if f.kind == fkMesoLeaf and f.intact: return false
  true

# lumen occlusion & geometric surgical tool interactions

proc recomputeVesselLeaks(s: AppendSim, vid: VesselId) =
  template vs: Vessel = s.vessels[vid]
  if vs.cutSegIdx < 0:
    vs.proxLeaking = false; vs.distLeaking = false; vs.cleanlyDivided = false
    return
  let seg = vs.cutSegIdx
  var proxOccl, distOccl = 0
  for i in countdown(seg, 0):
    let ok =
      if vid == vAppendicealBase: vs.nodeLooped[i]
      elif vid == vAppendicealArtery: (vs.nodeCoagulated[i] or vs.nodeLooped[i])
      else: vs.nodeLooped[i]
    if ok: inc proxOccl
    if i > 0 and vs.segCut[i - 1]: break
  for j in (seg + 1) ..< vs.pos.len:
    let ok =
      if vid == vAppendicealBase: vs.nodeLooped[j]
      elif vid == vAppendicealArtery: (vs.nodeCoagulated[j] or vs.nodeLooped[j])
      else: vs.nodeLooped[j]
    if ok: inc distOccl
    if j < vs.pos.len - 1 and vs.segCut[j]: break

  vs.proxLeaking = proxOccl == 0
  vs.distLeaking = distOccl == 0
  if vid == vAppendicealBase:
    vs.cleanlyDivided = proxOccl >= 2 and distOccl >= 1 and not vs.proxLeaking and not vs.distLeaking
  elif vid == vAppendicealArtery:
    vs.cleanlyDivided = proxOccl >= 1 and distOccl >= 1 and not vs.proxLeaking and not vs.distLeaking
  else:
    vs.cleanlyDivided = false

proc emitSmoke(s: AppendSim, p: Vec3) =
  if s.droplets.len < 280 and s.rand01() < 0.45:
    let jit = vec3((s.rand01() - 0.5) * 0.015, (s.rand01() - 0.5) * 0.015, 0.025 + s.rand01() * 0.020)
    s.droplets.add(FluidDroplet(kind: dkSmoke, pos: p, vel: jit))

proc findEnclosedVessel(
  s: AppendSim, g: JawGeometry, minComp: float64, skipAlreadyCut: bool,
): tuple[found: bool, vid: VesselId, segIdx, nodeIdx: int, worldPt: Vec3] =
  var bestScore = 1e9
  for vid in VesselId:
    if skipAlreadyCut and vid != vIleocolicArtery and s.vessels[vid].cutSegIdx >= 0: continue
    template vs: Vessel = s.vessels[vid]
    for i in 1 ..< vs.segCut.len - 1:
      if vs.segCut[i]: continue
      let enc = segmentJawEnclosure(g, vs.pos[i], vs.pos[i + 1], vs.radius, macroDir = vesselSmoothTangent(vs.pos, vs.segCut, i))
      if not enc.enclosed or enc.compression < minComp: continue
      if vid != vIleocolicArtery and not enc.aligned: continue
      let dz = enc.zLoc - 0.0080
      let score = enc.xLoc * enc.xLoc + enc.yLoc * enc.yLoc + 0.08 * dz * dz
      if score < bestScore:
        bestScore = score
        result = (true, vid, i, (if enc.uSeg < 0.5: i else: i + 1), enc.worldPt)

proc executeRightToolAction(s: AppendSim, g1: JawGeometry, cecumStress: float64, rep1: var ContactReport, frameDt: float64) =
  template d: Instrument = s.inst[1]
  let tip = d.tipWorld()
  let closingNow = d.cmdJawAngle < 0.35
  let spreadingNow = g1.halfAng > g1.prevHalfAng + 0.0008 or (d.cmdJawAngle > d.prevCmdJawAngle + 0.08)
  let movingNow = norm(d.pos - d.prevPos) > 1e-4
  d.cauteryActive = false

  case d.toolMode
  of tmDissector:
    # drawstring grasp & endobag cinching via jaw-aperture capture of the drawstring tab
    if closingNow and s.bag.appendixInBag:
      if not d.graspingBag and d.wasOpenBeforeClose:
        let tab = s.bag.bagTabPos()
        let (inMouth, _, _, _) = pointInJawAperture(g1, tab, 0.0024, padX = 0.0024, padY = 0.0024, padZ = 0.0022)
        if inMouth or norm(tip - tab) < 0.0045:
          d.graspingBag = true
          d.bagGraspOffset = s.bag.mouthPos - tip
      if d.graspingBag:
        s.bag.closure = min(1.0, s.bag.closure + 0.16)
        if s.bag.closure >= 0.85: s.bag.closed = true
        applyActionWrench(rep1, g1, tip, g1.eFwd * (-0.85), 0.95)
    elif d.cmdJawAngle > 0.50:
      d.graspingBag = false

    # blunt dissection: closed insertion is atraumatic; spreading jaws inside fascia or active pinch/sweep divides fibers
    if not d.graspingBag:
      for f in s.fibers.mitems:
        if not f.intact: continue
        let pa = s.fiberPos(f.aKind, f.aVessel, f.aIdx)
        let pb = s.fiberPos(f.bKind, f.bVessel, f.bIdx)
        let refAng = if spreadingNow: max(g1.jawAngle, 0.70) else: g1.jawAngle
        let enc = segmentJawEnclosure(g1, pa, pb, 0.0006, openRefAngle = refAng)
        let (touched, hitPt) = jawTouchesSegment(g1, pa, pb, 0.0006, pad = 0.0018)

        if spreadingNow and (enc.enclosed or touched):
          f.intact = false
          inc s.dissectSpreadBreaks
          applyActionWrench(rep1, g1, (if touched: hitPt else: enc.worldPt), g1.eFwd * (-0.55), 0.55)
        elif ((closingNow and d.wasOpenBeforeClose and d.squeezeFrames <= 3) or (f.kind == fkMesoWindow and movingNow and g1.jawAngle > 0.35)) and (enc.enclosed or touched):
          if f.kind == fkMesoLeaf and not (closingNow and d.wasOpenBeforeClose and d.squeezeFrames <= 3): continue
          f.intact = false
          applyActionWrench(rep1, g1, (if touched: hitPt else: enc.worldPt), normalized(d.prevPos - d.pos, -g1.eFwd) * 0.45, 0.45)

  of tmCautery:
    d.graspingBag = false
    if not closingNow: return
    d.cauteryActive = true

    # thermal check against protected cecum wall via jaw contact + 2.5 mm lateral spread
    var hitCecum = cecumStress > 0.08
    if not hitCecum:
      for tri in s.fem.surfTris:
        if tri.groupId != int32(orgCecum): continue
        let a = s.fem.pos[tri.idx[0]]; let b = s.fem.pos[tri.idx[1]]; let c = s.fem.pos[tri.idx[2]]
        if not segTriAabbOverlap(g1.uBase, g1.uTip, a, b, c, 0.0040) and
           not segTriAabbOverlap(g1.lBase, g1.lTip, a, b, c, 0.0040):
          continue
        var su: float64; var cs, ct: Vec3; var bw: array[3, float64]
        closestPointsSegTriangle(g1.uBase, g1.uTip, a, b, c, su, cs, ct, bw)
        if norm2(cs - ct) < 0.0036 * 0.0036: (hitCecum = true; break)
        closestPointsSegTriangle(g1.lBase, g1.lTip, a, b, c, su, cs, ct, bw)
        if norm2(cs - ct) < 0.0036 * 0.0036: (hitCecum = true; break)
    if hitCecum:
      inc s.cecumThermalTicks
      s.emitSmoke(tip)
      if s.cecumThermalTicks >= 2 and not s.cecumInjured:
        s.cecumInjured = true
        inc s.thermalInjuries

    # bipolar RF energy: only heats vessels clamped between the closed electrodes
    var heatedAny = false
    var heatPt = tip
    for vid in VesselId:
      template vs: Vessel = s.vessels[vid]
      var changed = false
      for i in 1 ..< vs.pos.len - 2:
        if vs.segCut[i]: continue
        let enc = segmentJawEnclosure(g1, vs.pos[i], vs.pos[i + 1], vs.radius, macroDir = vesselSmoothTangent(vs.pos, vs.segCut, i))
        if not enc.enclosed: continue
        if vid == vAppendicealArtery and (not enc.aligned or enc.compression < 0.25): continue
        let heatScale = 0.45 + 0.75 * enc.compression
        for k in [i, i + 1]:
          if k <= 0 or k >= vs.pos.len - 1: continue
          let dNode = norm(vs.pos[k] - enc.worldPt)
          let falloff = clamp(1.0 - 0.35 * dNode / 0.004, 0.35, 1.0) * heatScale
          vs.nodeTemp[k] = min(115.0, vs.nodeTemp[k] + 720.0 * falloff * frameDt)
          vs.nodeCoag[k] = min(1.0, vs.nodeCoag[k] + 17.5 * falloff * frameDt)
          if vs.nodeCoag[k] >= 0.85:
            vs.nodeCoagulated[k] = true
            changed = true
          if vid == vAppendicealArtery:
            s.peakArteryTemp = max(s.peakArteryTemp, vs.nodeTemp[k])
          elif vid == vIleocolicArtery:
            s.ileocolicInjured = true
            inc s.thermalInjuries
          elif vid == vAppendicealBase and k <= 2:
            s.cecumInjured = true
            inc s.thermalInjuries
        heatedAny = true
        heatPt = enc.worldPt
      if changed:
        s.recomputeVesselLeaks(vid)
    if heatedAny:
      applyActionWrench(rep1, g1, heatPt, g1.eFwd * (-1.1), 1.4)
      s.emitSmoke(heatPt)

  of tmEndoloop:
    d.graspingBag = false
    if not (closingNow and d.squeezeFrames >= 3 and not d.toolFired and d.wasOpenBeforeClose): return

    # any jaw-blade closure directly onto protected ileocolic artery injures it
    template ileoProt: Vessel = s.vessels[vIleocolicArtery]
    for i in 1 ..< ileoProt.pos.len - 2:
      let (touched, hitPt) = jawTouchesSegment(g1, ileoProt.pos[i], ileoProt.pos[i + 1], ileoProt.radius, pad = 0.0008)
      if touched:
        s.ileocolicInjured = true
        d.toolFired = true
        applyActionWrench(rep1, g1, hitPt, g1.eFwd * (-1.4), 1.8)
        return

    let hit = s.findEnclosedVessel(g1, minComp = 0.25, skipAlreadyCut = false)
    if not hit.found: return

    if hit.vid == vIleocolicArtery: s.ileocolicInjured = true
    if hit.vid == vAppendicealBase and hit.nodeIdx <= 1: s.cecumInjured = true
    for lp in s.loops:
      if lp.vesselId == hit.vid and norm(s.vessels[hit.vid].pos[lp.nodeIdx] - s.vessels[hit.vid].pos[hit.nodeIdx]) < s.params.minLoopSpacing:
        return
    s.loops.add(Endoloop(vesselId: hit.vid, nodeIdx: hit.nodeIdx, axis: g1.eOpen, tightness: 0.25))
    s.vessels[hit.vid].nodeLooped[hit.nodeIdx] = true
    d.toolFired = true
    applyActionWrench(rep1, g1, hit.worldPt, g1.eFwd * (-1.6), 2.0)
    s.recomputeVesselLeaks(hit.vid)

  of tmScissors:
    d.graspingBag = false
    if not closingNow: return

    # shearing mesoappendix fibers crossing or touching closing scissor blades
    for f in s.fibers.mitems:
      if not f.intact: continue
      let pa = s.fiberPos(f.aKind, f.aVessel, f.aIdx)
      let pb = s.fiberPos(f.bKind, f.bVessel, f.bIdx)
      let enc = segmentJawEnclosure(g1, pa, pb, 0.0006, openRefAngle = 0.40)
      let (touched, hitPt) = jawTouchesSegment(g1, pa, pb, 0.0006, pad = 0.0022)
      if enc.enclosed or touched:
        f.intact = false
        applyActionWrench(rep1, g1, (if touched: hitPt else: enc.worldPt), g1.eFwd * (-0.65), 0.75)

    # mechanical perforation of protected cecum wall via blade contact while closing
    if d.squeezeFrames >= 3 and cecumStress > 0.20:
      s.cecumInjured = true
      s.entericLeakMl += 0.25
      if s.droplets.len < 280:
        s.droplets.add(FluidDroplet(kind: dkEnteric, pos: tip, vel: vec3(0.02, -0.03, 0.03)))

    # geometric vessel division: blades must straddle vessel from open and shear through lumen
    if not (d.squeezeFrames >= 3 and not d.toolFired and d.wasOpenBeforeClose): return
    let hit = s.findEnclosedVessel(g1, minComp = 0.35, skipAlreadyCut = true)
    if not hit.found: return

    template vs: Vessel = s.vessels[hit.vid]
    vs.segCut[hit.segIdx] = true
    vs.cutSegIdx = hit.segIdx
    d.toolFired = true
    applyActionWrench(rep1, g1, hit.worldPt, g1.eFwd * (-1.4), 1.8)
    if hit.vid == vIleocolicArtery: s.ileocolicInjured = true
    if hit.vid == vAppendicealBase and hit.segIdx <= 1: s.cecumInjured = true
    let dir = vs.pos[hit.segIdx + 1] - vs.pos[hit.segIdx]
    let dn = norm(dir)
    if dn > 1e-6:
      let u = dir / dn
      for k in [hit.segIdx - 1, hit.segIdx]:
        if k >= 0 and k < vs.pos.len and vs.invMass[k] > 0.0:
          let sc = if k == hit.segIdx: 1.0 else: 0.65
          vs.pos[k] -= u * (0.0022 * sc)
          vs.vel[k] -= u * (0.16 * sc)
      for k in [hit.segIdx + 1, hit.segIdx + 2]:
        if k >= 0 and k < vs.pos.len and vs.invMass[k] > 0.0:
          let sc = if k == hit.segIdx + 1: 1.0 else: 0.65
          vs.pos[k] += u * (0.0022 * sc)
          vs.vel[k] += u * (0.16 * sc)
    s.recomputeVesselLeaks(hit.vid)

# XPBD constraint solvers

proc solveVessels(s: AppendSim, invH2: float64) =
  for vid in VesselId:
    template vs: Vessel = s.vessels[vid]
    let n = vs.pos.len
    for i in 0 ..< n - 1:
      if vs.segCut[i]: continue
      let (w0, w1) = (vs.invMass[i], vs.invMass[i + 1])
      if w0 + w1 <= 0.0: continue
      let d = vs.pos[i + 1] - vs.pos[i]; let ln = norm(d)
      if ln < 1e-9: continue
      let dl = -(ln - vs.restLen[i]) / (w0 + w1 + vs.stretchCompliance * invH2)
      let dir = d / ln
      vs.pos[i] -= (w0 * dl) * dir
      vs.pos[i + 1] += (w1 * dl) * dir

    for i in 1 ..< n - 1:
      if vs.segCut[i - 1] or vs.segCut[i]: continue
      let (w0, w2) = (vs.invMass[i - 1], vs.invMass[i + 1])
      if w0 + w2 <= 0.0: continue
      let restB = vs.restLen[i - 1] + vs.restLen[i]
      let d = vs.pos[i + 1] - vs.pos[i - 1]; let ln = norm(d)
      if ln < 1e-9 or ln >= restB: continue
      let dl = -(ln - restB) / (w0 + w2 + vs.bendCompliance * invH2)
      let dir = d / ln
      vs.pos[i - 1] -= (w0 * dl) * dir
      vs.pos[i + 1] += (w2 * dl) * dir

    if vs.appAttachVerts.len > 0:
      let endI = n - 1; let wV = vs.invMass[endI]; let alpha = 2.0e-5 * invH2
      for k, av in vs.appAttachVerts:
        let wA = s.fem.invMass[av]
        if wV + wA <= 0.0: continue
        let diff = (s.fem.pos[av] - vs.pos[endI]) - vs.appAttachOffsets[k]
        let dist = norm(diff)
        if dist < 1e-9: continue
        let dl = -dist / (wV + wA + alpha)
        let dir = diff / dist
        s.fem.pos[av] += (wA * dl) * dir
        vs.pos[endI] -= (wV * dl) * dir

proc solveAdhesionFibers(s: AppendSim, invH2: float64) =
  for f in s.fibers.mitems:
    if not f.intact: continue
    let pa = s.fiberPos(f.aKind, f.aVessel, f.aIdx)
    let pb = s.fiberPos(f.bKind, f.bVessel, f.bIdx)
    let wa = s.fiberInvMass(f.aKind, f.aVessel, f.aIdx)
    let wb = s.fiberInvMass(f.bKind, f.bVessel, f.bIdx)
    if wa + wb <= 0.0: continue
    let d = pb - pa; let ln = norm(d)
    if ln <= f.restLen: continue
    if ln > f.restLen * f.maxStretch:
      f.intact = false
      if f.kind == fkMesoLeaf: inc s.tissueTears
      continue
    let dl = -(ln - f.restLen) / (wa + wb + f.compliance * invH2)
    let dir = d / ln
    if f.aKind == epTissue: s.fem.pos[f.aIdx] -= (wa * dl) * dir
    else: s.vessels[f.aVessel].pos[f.aIdx] -= (wa * dl) * dir
    if f.bKind == epTissue: s.fem.pos[f.bIdx] += (wb * dl) * dir
    else: s.vessels[f.bVessel].pos[f.bIdx] += (wb * dl) * dir

proc solveEndobag(s: AppendSim) =
  if s.inst[1].graspingBag:
    let targetMouth = s.inst[1].tipWorld() + s.inst[1].bagGraspOffset
    let delta = targetMouth - s.bag.mouthPos
    s.bag.mouthPos = targetMouth
    if s.bag.appendixInBag:
      for v in s.appVertIndices:
        s.fem.pos[v] += delta * 0.96
        s.fem.prevPos[v] += delta * 0.96

  let (ax, _, _) = s.bag.bagBasis()
  let rWall = s.bag.openRadius * 1.05
  let detached = s.appendixDetached()

  var inCount = 0
  for v in s.appVertIndices:
    let rel = s.fem.pos[v] - s.bag.mouthPos
    let along = dot(rel, ax)
    let radVec = rel - ax * along
    let rad = norm(radVec)
    if along >= -0.005 and along <= s.bag.depth + 0.005 and rad <= rWall + 0.003:
      inc inCount

  s.bag.inBagFrac = float64(inCount) / max(1.0, float64(s.appVertIndices.len))
  if detached and s.bag.inBagFrac >= 0.72:
    s.bag.appendixInBag = true
  elif not s.bag.closed and s.bag.inBagFrac < 0.35:
    s.bag.appendixInBag = false

  if detached and (s.bag.appendixInBag or inCount > 0):
    for v in s.appVertIndices:
      if s.fem.invMass[v] <= 0.0: continue
      let rel = s.fem.pos[v] - s.bag.mouthPos
      let along = dot(rel, ax)
      let radVec = rel - ax * along
      let rad = norm(radVec)
      let insideZone = s.bag.appendixInBag or (along >= -0.003 and rad <= rWall + 0.002)
      if not insideZone: continue

      var newAlong = along
      if newAlong > s.bag.depth - 0.002:
        newAlong = s.bag.depth - 0.002
      if s.bag.appendixInBag and (s.bag.closure > 0.15 or not s.inst[0].grasp.active):
        if newAlong < 0.002:
          newAlong = 0.002

      var newRadVec = radVec
      let maxR = if s.bag.closure > 0.5: rWall * 0.85 else: rWall
      if rad > maxR and rad > 1e-9:
        newRadVec = radVec * (maxR / rad)

      let targetP = s.bag.mouthPos + ax * newAlong + newRadVec
      let blend = if s.bag.closed: 0.85 else: 0.45
      s.fem.pos[v] = s.fem.pos[v] * (1.0 - blend) + targetP * blend

proc updateThermalAndLoops(s: AppendSim, h: float64) =
  for vid in VesselId:
    template vs: Vessel = s.vessels[vid]
    for i in 0 ..< vs.nodeTemp.len:
      if vs.nodeTemp[i] > BodyTempC:
        vs.nodeTemp[i] = max(BodyTempC, vs.nodeTemp[i] - 12.0 * h)
  for lp in s.loops.mitems:
    if lp.tightness < 1.0:
      lp.tightness = min(1.0, lp.tightness + 8.5 * h)

proc updateFluidLeaks(s: AppendSim, h: float64) =
  for vid in VesselId:
    template vs: Vessel = s.vessels[vid]
    if vs.cutSegIdx < 0: continue
    let kind = if vid == vAppendicealBase: dkEnteric else: dkBlood
    let pulse = if kind == dkBlood: 1.0 + 0.45 * sin(2.0 * PI * 1.25 * s.simTime) else: 0.65

    proc emit(nodeIdx, dirSign: int, rateMlS: float64) =
      let dvol = rateMlS * pulse * h
      if kind == dkBlood: s.bloodLossMl += dvol else: s.entericLeakMl += dvol
      if s.droplets.len < 280 and s.rand01() < (if kind == dkBlood: 0.36 else: 0.24):
        let p = s.vessels[vid].pos[nodeIdx]
        var tang = vec3(float64(dirSign), 0.0, 0.2)
        if dirSign > 0 and nodeIdx > 0: tang = p - s.vessels[vid].pos[nodeIdx - 1]
        elif dirSign < 0 and nodeIdx + 1 < s.vessels[vid].pos.len: tang = p - s.vessels[vid].pos[nodeIdx + 1]
        let tn = norm(tang)
        if tn > 1e-6: tang = tang / tn
        let speed = (if kind == dkBlood: 0.14 else: 0.05) * pulse
        let spray =
          if kind == dkBlood: vec3(0.025 * float64(dirSign), -0.032, 0.060)
          else: vec3(0.015 * float64(dirSign), -0.018, 0.022)
        let jit = vec3((s.rand01() - 0.5) * 0.042, (s.rand01() - 0.5) * 0.042, (s.rand01() - 0.35) * 0.038)
        s.droplets.add(FluidDroplet(kind: kind, pos: p, vel: tang * speed + spray + jit))

    let proxRate = if vid == vIleocolicArtery: 7.5 elif kind == dkBlood: 4.2 else: 1.9
    let distRate = if vid == vIleocolicArtery: 3.0 elif kind == dkBlood: 1.2 else: 1.3
    if vs.proxLeaking: emit(vs.cutSegIdx, 1, proxRate)
    if vs.distLeaking: emit(vs.cutSegIdx + 1, -1, distRate)

  for dr in s.droplets.mitems:
    if dr.kind == dkSmoke:
      dr.vel += vec3(0.0, 0.0, 0.08) * h
      dr.vel *= 0.985
      dr.pos += dr.vel * h
    else:
      dr.vel += s.params.gravity * h
      dr.pos += dr.vel * h
      if dr.pos.z < 0.002: (dr.pos.z = 0.002; dr.vel *= 0.3)
    dr.age += h
  s.droplets.keepItIf((it.kind == dkSmoke and it.age <= 0.75) or (it.kind != dkSmoke and it.age <= 2.0))

proc stepImpl(s: AppendSim, nFrames: int) =
  let h = s.params.dt / float64(s.params.substeps)
  let invH = 1.0 / h; let invH2 = invH * invH
  let invSub = 1.0 / float64(s.params.substeps)
  let emptyExcl: array[0, int32] = []

  for _ in 0 ..< nFrames:
    for a in 0..1:
      s.inst[a].force = Vec3Zero; s.inst[a].torque = Vec3Zero; s.inst[a].pinchForce = 0.0
    s.maxAppStress = 0.0
    let p0 = [s.inst[0].pos, s.inst[1].pos]
    let q0 = [s.inst[0].quat, s.inst[1].quat]
    let j0 = [s.inst[0].prevCmdJawAngle, s.inst[1].prevCmdJawAngle]
    var frameClash = false
    var frameRightCecumStress = 0.0

    for sub in 0 ..< s.params.substeps:
      let frac = float64(sub + 1) / float64(s.params.substeps)
      var geoms: array[2, JawGeometry]
      var subRep: array[2, ContactReport]

      for a in 0..1:
        template d: Instrument = s.inst[a]
        d.prevPos = d.pos; d.prevQuat = d.quat; d.prevJawAngle = d.jawAngle
        d.pos = p0[a] * (1.0 - frac) + d.targetPos * frac
        d.quat = qNlerp(q0[a], d.targetQuat, frac)
        let cmdNow = j0[a] * (1.0 - frac) + d.cmdJawAngle * frac
        let prof = toolProfile(a, d.toolMode, d.jawLength, d.shaftLength)

        if a == 0:
          let gProbe = buildJawGeometry(d.pos, d.prevPos, d.quat, d.prevQuat, d.jawAngle, d.prevJawAngle, prof)
          discard d.grasp.acquirePinchGrasp(s.fem, gProbe, cmdNow, preferredOrganId = int32(orgAppendix))
          d.grasp.beginSubstepPinchGrasp(cmdNow, prof)
          d.jawAngle = d.grasp.actualJawAngle
          d.grasp.collectGraspedVerts(d.graspExclVerts)
        else:
          d.jawAngle = clamp(cmdNow, 0.0, 1.0)
          d.graspExclVerts.setLen(0)

        geoms[a] = buildJawGeometry(d.pos, d.prevPos, d.quat, d.prevQuat, d.jawAngle, d.prevJawAngle, prof)

      s.bag.prevMouthPos = s.bag.mouthPos

      for v in 0 ..< s.fem.pos.len:
        s.fem.prevPos[v] = s.fem.pos[v]
        if s.fem.invMass[v] <= 0.0: continue
        let gScale = if s.bag.appendixInBag and s.fem.groupId[v] == int32(orgAppendix): 0.15 else: 1.0
        s.fem.vel[v] += s.params.gravity * (h * gScale)
        s.fem.pos[v] += s.fem.vel[v] * h
        if s.fem.pos[v].z < 0.002: s.fem.pos[v].z = 0.002

      for vid in VesselId:
        template vs: Vessel = s.vessels[vid]
        for i in 0 ..< vs.pos.len:
          vs.prevPos[i] = vs.pos[i]
          if vs.invMass[i] <= 0.0: continue
          vs.vel[i] += s.params.gravity * h
          vs.pos[i] += vs.vel[i] * h
          if vs.pos[i].z < 0.002: vs.pos[i].z = 0.002

      var subGraspF = Vec3Zero
      for iter in 0 ..< s.params.solverIters:
        s.fem.solveNeoHookean(invH2)
        s.solveVessels(invH2)
        s.solveAdhesionFibers(invH2)
        s.inst[0].grasp.solvePinchGrasp(s.fem, geoms[0], invH2, subRep[0], subGraspF)

        if iter == s.params.solverIters - 1:
          # Organ-organ & vessel-organ deformable contact (720 Hz substep cadence)
          solveOrganOrganContact(s.fem, int32(orgAppendix), int32(orgCecum), pad = 0.0004)
          solveOrganOrganContact(s.fem, int32(orgAppendix), int32(orgMesoBed), pad = 0.0004)
          for vid in VesselId:
            template vs: Vessel = s.vessels[vid]
            solveVesselOrganContact(vs.pos, vs.prevPos, vs.invMass, vs.radius, s.fem, int32(orgMesoBed))

          # Articulated 3-capsule tool <-> FEM & tool <-> vessel frictional contact (both arms!)
          solveJawFemContact(s.fem, geoms[0], invH2, s.inst[0].graspExclVerts, subRep[0])
          solveJawFemContact(s.fem, geoms[1], invH2, emptyExcl, subRep[1])
          for vid in VesselId:
            template vs: Vessel = s.vessels[vid]
            solveJawVesselContact(vs.pos, vs.prevPos, vs.invMass, vs.segCut, vs.radius, geoms[0], invH2, ord(vid), subRep[0])
            solveJawVesselContact(vs.pos, vs.prevPos, vs.invMass, vs.segCut, vs.radius, geoms[1], invH2, ord(vid), subRep[1])

          # tool-tool metallic collision
          let clashPen = solveToolToolContact(geoms[0], geoms[1], s.inst[0].pos, s.inst[1].pos, subRep[0], subRep[1])
          if clashPen > 0.0003:
            frameClash = true
            for a in 0..1:
              let prof = toolProfile(a, s.inst[a].toolMode, s.inst[a].jawLength, s.inst[a].shaftLength)
              geoms[a] = buildJawGeometry(s.inst[a].pos, s.inst[a].prevPos, s.inst[a].quat, s.inst[a].prevQuat, s.inst[a].jawAngle, s.inst[a].prevJawAngle, prof)

        s.solveEndobag()

      let cmdNow0 = j0[0] * (1.0 - frac) + s.inst[0].cmdJawAngle * frac
      s.inst[0].grasp.finalizeSubstepPinchGrasp(
        s.fem, geoms[0], cmdNow0, invH2, subGraspF, s.params.appTearForce,
        subRep[0], s.maxAppStress, s.tissueTears,
      )
      s.inst[0].jawAngle = s.inst[0].grasp.actualJawAngle
      frameRightCecumStress = max(frameRightCecumStress, subRep[1].organStress[ord(orgCecum)])

      for a in 0..1:
        s.inst[a].lastGeom = geoms[a]
        s.inst[a].force += subRep[a].force * invSub
        s.inst[a].torque += subRep[a].torque * invSub
        s.inst[a].pinchForce = max(s.inst[a].pinchForce, subRep[a].pinchForce)
        s.cecumPeakStress = max(s.cecumPeakStress, subRep[a].organStress[ord(orgCecum)])
        s.maxAppStress = max(s.maxAppStress, subRep[a].organStress[ord(orgAppendix)])
        if subRep[a].vesselStress[ord(vIleocolicArtery)] > 4.5:
          s.ileocolicInjured = true

      let velScale = invH * s.params.damping
      for v in 0 ..< s.fem.pos.len:
        s.fem.vel[v] = if s.fem.invMass[v] <= 0.0: Vec3Zero else: (s.fem.pos[v] - s.fem.prevPos[v]) * velScale
      for vid in VesselId:
        template vs: Vessel = s.vessels[vid]
        for i in 0 ..< vs.pos.len:
          vs.vel[i] = if vs.invMass[i] <= 0.0: Vec3Zero else: (vs.pos[i] - vs.prevPos[i]) * velScale

      s.simTime += h
      s.updateThermalAndLoops(h)
      s.updateFluidLeaks(h)

    # geometric right-hand tool actions run once per frame after velocity update (preserves cut recoil & full impulsive wrench)
    var actRep: ContactReport
    s.executeRightToolAction(s.inst[1].lastGeom, frameRightCecumStress, actRep, s.params.dt)
    s.inst[1].force += actRep.force
    s.inst[1].torque += actRep.torque
    s.inst[1].pinchForce = max(s.inst[1].pinchForce, actRep.pinchForce)

    if frameClash: inc s.toolCollisions
    for a in 0..1:
      s.inst[a].prevCmdJawAngle = s.inst[a].cmdJawAngle

func appCurrentCom(s: AppendSim): Vec3 =
  if s.appVertIndices.len == 0: return Vec3Zero
  for v in s.appVertIndices: result += s.fem.pos[v]
  result = result / float64(s.appVertIndices.len)

func appCurrentTip(s: AppendSim): Vec3 =
  if s.appTipVerts.len == 0: return Vec3Zero
  for v in s.appTipVerts: result += s.fem.pos[v]
  result = result / float64(s.appTipVerts.len)

# Python exports via nimpy

defineHandlePool(AppendSim, sims, freeHandles)

proc create_sim(): int {.exportpy.} =
  allocHandle(AppendSim(params: defaultParams(), bag: defaultBag(), rngState: 2026'u32))

proc destroy_sim(h: int) {.exportpy.} = releaseHandle(h)

proc set_params(h: int, dt: float64, substeps, solverIters: int, gx, gy, gz, appTearForce: float64) {.exportpy.} =
  template p: AppendParams = sims[h].params
  p.dt = dt; p.substeps = substeps; p.solverIters = solverIters
  p.gravity = vec3(gx, gy, gz); p.appTearForce = appTearForce

proc init_anatomy(h: int, offX, offY, offZ, baseZJit, arteryZJit, appScale, bagXJit, bagZJit: float64) {.exportpy.} =
  sims[h].initAnatomyImpl(offX, offY, offZ, baseZJit, arteryZJit, appScale, bagXJit, bagZJit)

proc set_instrument_instant(h, arm: int, px, py, pz, qx, qy, qz, qw, jaw: float64, toolMode: int) {.exportpy.} =
  template d: Instrument = sims[h].inst[arm]
  let p = vec3(px, py, pz); let q = qNorm(Quat(x: qx, y: qy, z: qz, w: qw))
  let j = clamp(jaw, 0.0, 1.0)
  d.pos = p; d.prevPos = p; d.targetPos = p
  d.quat = q; d.prevQuat = q; d.targetQuat = q
  d.cmdJawAngle = j; d.prevCmdJawAngle = j; d.jawAngle = j; d.prevJawAngle = j
  d.toolMode = ToolMode(clamp(toolMode, 0, 3))
  d.toolFired = false; d.squeezeFrames = 0
  d.wasOpenBeforeClose = j > 0.45
  d.graspingBag = false; d.cauteryActive = false
  d.grasp.resetPinchGrasp(j)
  d.graspExclVerts.setLen(0)
  let prof = toolProfile(arm, d.toolMode, d.jawLength, d.shaftLength)
  d.lastGeom = buildJawGeometry(p, p, q, q, j, j, prof)

proc set_instrument_target(h, arm: int, px, py, pz, qx, qy, qz, qw, jaw: float64, toolMode: int) {.exportpy.} =
  let s = sims[h]
  template d: Instrument = s.inst[arm]
  d.targetPos = vec3(px, py, pz)
  d.targetQuat = qNorm(Quat(x: qx, y: qy, z: qz, w: qw))
  d.cmdJawAngle = clamp(jaw, 0.0, 1.0)
  if arm == 1:
    let tm = ToolMode(clamp(toolMode, 0, 3))
    if d.toolMode != tm:
      d.toolMode = tm; d.toolFired = false; d.squeezeFrames = 0
      d.graspingBag = false; d.cauteryActive = false
      d.wasOpenBeforeClose = d.cmdJawAngle > 0.45
    if d.cmdJawAngle > 0.50:
      d.toolFired = false; d.squeezeFrames = 0; d.graspingBag = false
      d.wasOpenBeforeClose = true
    elif d.cmdJawAngle < 0.35:
      inc d.squeezeFrames
    else:
      d.squeezeFrames = 0

proc step(h, nFrames: int) {.exportpy.} = sims[h].stepImpl(nFrames)

proc get_tissue_mesh(h: int): (seq[float64], seq[int32], seq[int32], seq[int32]) {.exportpy.} =
  let s = sims[h]
  var tris = newSeqUninit[int32](s.fem.surfTris.len * 3)
  var tOrg = newSeqUninit[int32](s.fem.surfTris.len)
  for i, tr in s.fem.surfTris:
    tris[3 * i + 0] = tr.idx[0]; tris[3 * i + 1] = tr.idx[1]; tris[3 * i + 2] = tr.idx[2]
    tOrg[i] = tr.groupId
  (packVec3s(s.fem.pos), s.fem.groupId, tris, tOrg)

proc get_vessel(h, vid: int): (seq[float64], seq[int32], seq[int32], seq[float64], seq[float64], float64) {.exportpy.} =
  template vs: Vessel = sims[h].vessels[VesselId(vid)]
  var segCut = newSeqUninit[int32](vs.segCut.len)
  for i, c in vs.segCut: segCut[i] = ord(c).int32
  var looped = newSeqUninit[int32](vs.nodeLooped.len)
  for i, c in vs.nodeLooped: looped[i] = ord(c).int32
  (packVec3s(vs.pos), segCut, looped, vs.nodeCoag, vs.nodeTemp, vs.radius)

proc get_loops(h: int): (seq[float64], seq[float64], seq[float64], seq[int32], seq[int32]) {.exportpy.} =
  let s = sims[h]; let nl = s.loops.len
  var pos = newSeqUninit[float64](nl * 3)
  var axis = newSeqUninit[float64](nl * 3)
  var tight = newSeqUninit[float64](nl)
  var vid = newSeqUninit[int32](nl)
  var nidx = newSeqUninit[int32](nl)
  for i, lp in s.loops:
    let p = s.vessels[lp.vesselId].pos[lp.nodeIdx]
    pos[3 * i + 0] = p.x; pos[3 * i + 1] = p.y; pos[3 * i + 2] = p.z
    axis[3 * i + 0] = lp.axis.x; axis[3 * i + 1] = lp.axis.y; axis[3 * i + 2] = lp.axis.z
    tight[i] = lp.tightness
    vid[i] = ord(lp.vesselId).int32; nidx[i] = lp.nodeIdx.int32
  (pos, axis, tight, vid, nidx)

proc get_fibers(h: int): (seq[float64], seq[int32], seq[int32]) {.exportpy.} =
  let s = sims[h]; let nf = s.fibers.len
  var ab = newSeqUninit[float64](nf * 6)
  var kind = newSeqUninit[int32](nf)
  var intact = newSeqUninit[int32](nf)
  for i, f in s.fibers:
    let pa = s.fiberPos(f.aKind, f.aVessel, f.aIdx)
    let pb = s.fiberPos(f.bKind, f.bVessel, f.bIdx)
    ab[6 * i + 0] = pa.x; ab[6 * i + 1] = pa.y; ab[6 * i + 2] = pa.z
    ab[6 * i + 3] = pb.x; ab[6 * i + 4] = pb.y; ab[6 * i + 5] = pb.z
    kind[i] = ord(f.kind).int32; intact[i] = ord(f.intact).int32
  (ab, kind, intact)

proc get_droplets(h: int): (seq[float64], seq[int32]) {.exportpy.} =
  let s = sims[h]; let nd = s.droplets.len
  var pos = newSeqUninit[float64](nd * 3)
  var kind = newSeqUninit[int32](nd)
  for i, dr in s.droplets:
    pos[3 * i + 0] = dr.pos.x; pos[3 * i + 1] = dr.pos.y; pos[3 * i + 2] = dr.pos.z
    kind[i] = ord(dr.kind).int32
  (pos, kind)

proc get_endobag(h: int): (array[15, float64], array[2, int32]) {.exportpy.} =
  let b = sims[h].bag
  let tab = b.bagTabPos()
  let intr = b.bagInteriorCenter()
  ([
    b.mouthPos.x, b.mouthPos.y, b.mouthPos.z,
    b.axis.x, b.axis.y, b.axis.z,
    tab.x, tab.y, tab.z,
    intr.x, intr.y, intr.z,
    b.openRadius, b.depth, b.closure,
  ], [ord(b.appendixInBag).int32, ord(b.closed).int32])

proc get_instrument(h, arm: int): (array[20, float64], array[4, int32]) {.exportpy.} =
  template d: Instrument = sims[h].inst[arm]
  let tip = d.tipWorld(); let back = d.shaftBackWorld()
  let hasAppGrasp = d.grasp.active and d.grasp.organId == int32(orgAppendix)
  ([
    d.pos.x, d.pos.y, d.pos.z, d.quat.x, d.quat.y, d.quat.z, d.quat.w,
    tip.x, tip.y, tip.z, back.x, back.y, back.z,
    d.force.x, d.force.y, d.force.z, d.torque.x, d.torque.y, d.torque.z, d.jawAngle,
  ], [ord(d.toolMode).int32, ord(hasAppGrasp).int32, ord(d.graspingBag).int32, ord(d.cauteryActive).int32])

proc get_jaw_state(h, arm: int): (array[16, float64], array[3, int32]) {.exportpy.} =
  template d: Instrument = sims[h].inst[arm]
  packJawState(d.lastGeom, d.grasp, d.pinchForce)

proc get_appendix_pose(h: int): array[9, float64] {.exportpy.} =
  let s = sims[h]
  let c = s.appCurrentCom()
  let tp = s.appCurrentTip()
  var bs = Vec3Zero
  if s.appBaseVerts.len > 0:
    for v in s.appBaseVerts: bs += s.fem.pos[v]
    bs = bs / float64(s.appBaseVerts.len)
  [c.x, c.y, c.z, tp.x, tp.y, tp.z, bs.x, bs.y, bs.z]

proc get_telemetry(h: int): (array[14, float64], array[23, int32]) {.exportpy.} =
  let s = sims[h]
  var winIntact, winTotal, leafIntact, leafTotal, baseLoops: int32
  for f in s.fibers:
    if f.kind == fkMesoWindow: (inc winTotal; if f.intact: inc winIntact)
    else: (inc leafTotal; if f.intact: inc leafIntact)
  for lp in s.loops:
    if lp.vesselId == vAppendicealBase: inc baseLoops

  let com = s.appCurrentCom()
  let retr = (
    max(0.0, com.z - s.appRestCom.z) +
    max(0.0, s.appRestCom.y - com.y) +
    0.5 * max(0.0, com.x - s.appRestCom.x)
  ) * 1000.0
  let bagExtr =
    if s.bag.appendixInBag and s.bag.closed:
      norm(s.bag.mouthPos - s.bag.restMouthPos) * 1000.0
    else: 0.0
  let proxCoag = s.arteryProxCoagFrac()
  let distCoag = s.arteryDistCoagFrac()
  let artClean = ord(s.vessels[vAppendicealArtery].cleanlyDivided).int32
  let baseClean = ord(s.vessels[vAppendicealBase].cleanlyDivided).int32
  let cecInj = ord(s.cecumInjured).int32
  let ileoInj = ord(s.ileocolicInjured).int32
  let leftAppGrasp = ord(s.inst[0].grasp.active and s.inst[0].grasp.organId == int32(orgAppendix)).int32
  let complete = ord(
    artClean == 1 and baseClean == 1 and winIntact <= 1 and leafIntact == 0 and
    cecInj == 0 and ileoInj == 0 and s.bloodLossMl < 1e-6 and s.entericLeakMl < 1e-6 and
    s.bag.appendixInBag and s.bag.closed and bagExtr >= 10.0
  ).int32
  (
    [
      s.simTime, s.bloodLossMl, s.entericLeakMl, s.maxAppStress,
      retr, bagExtr, proxCoag, distCoag, s.bag.inBagFrac, s.bag.closure, s.peakArteryTemp,
      s.cecumPeakStress, s.inst[0].grasp.slipDistMm, norm(s.inst[1].force),
    ],
    [
      winIntact, winTotal, leafIntact, leafTotal,
      baseLoops,
      ord(proxCoag >= 0.85).int32,
      ord(distCoag >= 0.85).int32,
      ord(s.vessels[vAppendicealArtery].cutSegIdx >= 0).int32,
      ord(s.vessels[vAppendicealBase].cutSegIdx >= 0).int32,
      artClean, baseClean, cecInj, ileoInj,
      s.tissueTears.int32, s.thermalInjuries.int32,
      leftAppGrasp,
      ord(s.inst[1].graspingBag).int32,
      ord(s.bag.appendixInBag).int32,
      ord(s.bag.closed).int32,
      complete,
      s.inst[0].grasp.slipEvents.int32,
      s.toolCollisions.int32,
      s.dissectSpreadBreaks.int32,
    ],
  )

# Native Z-buffered endoscopic rendering

proc renderAppendFrame(s: AppendSim, cam: CamParams) =
  s.fb.ensureSize(cam.width, cam.height)
  s.fb.clearBackdrop(rgb(54, 24, 30), vignetteScale = 0.68'f32, cavityTexture = true)

  # 1. Deformable FEM organs (cecum = 0, inflamed appendix = 1, adipose mesoappendix bed = 2)
  let cecBase = if s.cecumInjured: rgb(156, 72, 78) else: rgb(196, 120, 126)
  let organMats = [
    makeTissueMat(
      cecBase, specPow = 26.0'f32, specGain = 0.36'f32, fresnel = 0.18'f32,
      texAmp = 0.20'f32, texFreq = 220.0'f32, texKind = tkBowel, bumpAmp = 0.26'f32, sss = 0.48'f32,
    ),
    makeTissueMat(
      rgb(218, 70, 76), specPow = 38.0'f32, specGain = 0.50'f32, fresnel = 0.24'f32,
      texAmp = 0.24'f32, texFreq = 270.0'f32, texKind = tkAppendix, bumpAmp = 0.30'f32, sss = 0.46'f32,
    ),
    makeTissueMat(
      rgb(212, 178, 102), specPow = 26.0'f32, specGain = 0.36'f32, fresnel = 0.16'f32,
      texAmp = 0.24'f32, texFreq = 250.0'f32, texKind = tkFat, bumpAmp = 0.34'f32, sss = 0.36'f32,
    ),
  ]
  let organSegs = [SegOrgan0, SegOrgan1, SegOrgan2]
  s.fb.drawFemMesh(cam, s.fem, organMats, organSegs)

  # 2. Connective fibers (mesoappendix window & leaf)
  let winMat = makeTissueMat(rgb(240, 208, 214), specPow = 14.0'f32, specGain = 0.18'f32, fresnel = 0.12'f32, texAmp = 0.0'f32, texKind = tkNone, bumpAmp = 0.0'f32, sss = 0.40'f32)
  let leafMat = makeTissueMat(rgb(246, 228, 220), specPow = 16.0'f32, specGain = 0.22'f32, fresnel = 0.14'f32, texAmp = 0.0'f32, texKind = tkNone, bumpAmp = 0.0'f32, sss = 0.40'f32)
  for f in s.fibers:
    if not f.intact: continue
    let pa = s.fiberPos(f.aKind, f.aVessel, f.aIdx)
    let pb = s.fiberPos(f.bKind, f.bVessel, f.bIdx)
    if f.kind == fkMesoWindow:
      s.fb.drawCapsule(cam, pa, pb, 0.00055, winMat, SegFiber, minPixelRadius = 0.65)
    else:
      s.fb.drawCapsule(cam, pa, pb, 0.00058, leafMat, SegFiber, minPixelRadius = 0.80)

  # 3. Tubular vessels (Ileocolic Artery, Appendiceal Base, thermally-blanching/charring Appendiceal Artery)
  let ileoMat = makeTissueMat(rgb(198, 34, 46), specPow = 34.0'f32, specGain = 0.44'f32, fresnel = 0.22'f32, texAmp = 0.16'f32, texFreq = 280.0'f32, texKind = tkVessel, bumpAmp = 0.18'f32, sss = 0.46'f32)
  let baseMat = makeTissueMat(rgb(222, 132, 124), specPow = 28.0'f32, specGain = 0.38'f32, fresnel = 0.20'f32, texAmp = 0.18'f32, texFreq = 260.0'f32, texKind = tkVessel, bumpAmp = 0.20'f32, sss = 0.44'f32)
  let vesselSegs = [SegVessel0, SegVessel1, SegVessel2]
  for vid in VesselId:
    template vs: Vessel = s.vessels[vid]
    let vSeg = vesselSegs[ord(vid)]
    var arcS = 0.0
    for i in 0 ..< max(0, vs.pos.len - 1):
      let segLen = norm(vs.pos[i + 1] - vs.pos[i])
      if not vs.segCut[i]:
        let pinch =
          if vs.nodeLooped[i] or vs.nodeLooped[i + 1]: 0.50
          elif vid == vAppendicealArtery and (vs.nodeCoag[i] > 0.8 or vs.nodeCoag[i + 1] > 0.8): 0.72
          else: 1.0
        if vid == vIleocolicArtery:
          s.fb.drawCapsule(cam, vs.pos[i], vs.pos[i + 1], vs.radius * pinch, ileoMat, vSeg, minPixelRadius = 0.9, uOffset = arcS)
        elif vid == vAppendicealBase:
          s.fb.drawCapsule(cam, vs.pos[i], vs.pos[i + 1], vs.radius * pinch, baseMat, vSeg, minPixelRadius = 0.9, uOffset = arcS)
        else:
          proc artMat(k: int): Material =
            let coag = float32(vs.nodeCoag[k])
            var c =
              if vs.nodeCoagulated[k]: rgb(244, 242, 230)
              else: lerpRgb(rgb(234, 44, 54), rgb(242, 118, 92), min(1.0'f32, coag / 0.85'f32))
            var em = 0.0'f32
            if vs.nodeTemp[k] > 65.0:
              let hot = float32(min(1.0, (vs.nodeTemp[k] - 65.0) / 35.0))
              c = lerpRgb(c, rgb(255, 214, 108), 0.55'f32 * hot)
              em = 0.48'f32 * hot
            result = makeTissueMat(
              c, specPow = 32.0'f32, specGain = 0.42'f32, fresnel = 0.22'f32,
              texAmp = 0.18'f32, texFreq = 300.0'f32, texKind = tkVessel, bumpAmp = 0.20'f32, sss = 0.44'f32, texParam = coag,
            )
            result.emissive = em
          s.fb.drawCapsule(cam, vs.pos[i], vs.pos[i + 1], vs.radius * pinch, artMat(i), artMat(i + 1), vSeg, minPixelRadius = 0.9, uOffset = arcS)
      arcS += segLen

  # 4. Pretied braided Roeder-knot Endoloops
  let loopOkMat = makeTissueMat(rgb(192, 82, 255), specPow = 38.0'f32, specGain = 0.52'f32, fresnel = 0.24'f32, texAmp = 0.20'f32, texKind = tkBraidedSuture, bumpAmp = 0.22'f32, sss = 0.10'f32)
  let loopBadMat = makeTissueMat(rgb(255, 110, 90), specPow = 36.0'f32, specGain = 0.48'f32, fresnel = 0.22'f32, texAmp = 0.20'f32, texKind = tkBraidedSuture, bumpAmp = 0.22'f32, sss = 0.10'f32)
  let unfiredLassoMat = makeMetalMat(rgb(196, 212, 234), specPow = 42.0'f32, specGain = 0.50'f32, texKind = tkBrushedMetal, bumpAmp = 0.06'f32, warmEnv = true)
  for lp in s.loops:
    template vs: Vessel = s.vessels[lp.vesselId]
    let nidx = lp.nodeIdx
    let pC = vs.pos[nidx]
    let ax = normalized(vs.pos[min(vs.pos.len - 1, nidx + 1)] - vs.pos[max(0, nidx - 1)], vec3(1.0, 0.0, 0.0))
    let refV = if abs(ax.y) < 0.9: vec3(0.0, 1.0, 0.0) else: vec3(1.0, 0.0, 0.0)
    let uB = normalized(cross(ax, refV))
    let vB = cross(ax, uB)
    let rad = 0.0052 * (1.0 - 0.50 * lp.tightness)
    let lMat = if lp.vesselId == vIleocolicArtery: loopBadMat else: loopOkMat
    const nSeg = 12
    var prevP = pC + uB * rad
    var arcL = 0.0
    for k in 1 .. nSeg:
      let th = 2.0 * PI * float64(k) / float64(nSeg)
      let curP = pC + (uB * cos(th) + vB * sin(th)) * rad
      s.fb.drawCapsule(cam, prevP, curP, 0.00078, lMat, SegFastener, minPixelRadius = 1.0, uOffset = arcL)
      arcL += norm(curP - prevP)
      prevP = curP
    let tail0 = pC + uB * rad
    let tail1 = tail0 + uB * 0.0052 + vec3(0.0, -0.0022, -0.0022)
    s.fb.drawCapsule(cam, tail0, tail1, 0.00068, lMat, SegFastener, minPixelRadius = 0.9)

  # 5. Opaque Endobag metallic wire rim & drawstring pull-tab
  let (axB, uBag, vBag) = s.bag.bagBasis()
  let mPos = s.bag.mouthPos; let depth = s.bag.depth
  let rMouth = s.bag.openRadius * (1.0 - 0.78 * s.bag.closure)
  let rBody = s.bag.openRadius * 1.04
  let rimCol =
    if s.bag.closed: rgb(88, 244, 184)
    elif s.bag.appendixInBag: rgb(124, 224, 255)
    else: rgb(164, 206, 232)
  let rimMat = makeMetalMat(rimCol, specPow = 48.0'f32, specGain = 0.62'f32, texKind = tkBrushedMetal, bumpAmp = 0.08'f32, warmEnv = true)
  const nBag = 16
  var rimPts, midPts, botPts: array[nBag + 1, Vec3]
  for k in 0 .. nBag:
    let th = 2.0 * PI * float64(k) / float64(nBag)
    let dir = uBag * cos(th) + vBag * sin(th)
    rimPts[k] = mPos + dir * rMouth
    midPts[k] = mPos + axB * (0.55 * depth) + dir * rBody
    botPts[k] = mPos + axB * depth + dir * (0.48 * rBody)
  for k in 0 ..< nBag:
    s.fb.drawCapsule(cam, rimPts[k], rimPts[k + 1], 0.00068, rimMat, SegBagOrNeedle, minPixelRadius = 0.85)
  let tabPos = s.bag.bagTabPos()
  let tabMat = makeMetalMat(rgb(76, 242, 174), specPow = 36.0'f32, specGain = 0.50'f32, texKind = tkMatteCollar, bumpAmp = 0.10'f32, warmEnv = true)
  s.fb.drawCapsule(cam, mPos, tabPos, 0.00055, tabMat, SegBagOrNeedle, minPixelRadius = 0.75)
  s.fb.drawSphere(cam, tabPos, 0.0020, tabMat, SegBagOrNeedle, minPixelRadius = 1.4)

  # 6. Opaque droplets (blood & enteric; wispy smoke drawn alpha-blended after opaque pass)
  let bloodMat = makeTissueMat(rgb(228, 20, 30), specPow = 54.0'f32, specGain = 0.72'f32, fresnel = 0.28'f32, texAmp = 0.0'f32, texKind = tkNone, bumpAmp = 0.0'f32, sss = 0.45'f32)
  let entMat = makeTissueMat(rgb(184, 162, 42), specPow = 40.0'f32, specGain = 0.52'f32, fresnel = 0.22'f32, texAmp = 0.0'f32, texKind = tkNone, bumpAmp = 0.0'f32, sss = 0.36'f32)
  for dr in s.droplets:
    if dr.kind == dkBlood:
      s.fb.drawSphere(cam, dr.pos, 0.0011, bloodMat, SegBlood, minPixelRadius = 1.0)
    elif dr.kind == dkEnteric:
      s.fb.drawSphere(cam, dr.pos, 0.0011, entMat, SegBileEnteric, minPixelRadius = 1.0)

  # 7. Articulated 3-capsule bimanual instruments
  for a in 0..1:
    template d: Instrument = s.inst[a]
    var (collarCol, jawCol) =
      if a == 0: (rgb(56, 148, 245), rgb(202, 218, 236))
      else:
        case d.toolMode
        of tmDissector: (rgb(242, 178, 48), rgb(224, 208, 178))
        of tmCautery: (rgb(255, 134, 28), rgb(242, 214, 140))
        of tmEndoloop: (rgb(178, 108, 252), rgb(218, 198, 246))
        of tmScissors: (rgb(238, 68, 138), rgb(236, 238, 246))
    var jawEm = 0.0'f32
    if a == 1 and d.toolMode == tmCautery and d.cauteryActive:
      jawCol = rgb(255, 226, 92)
      jawEm = 0.58'f32
    let segId = if a == 0: SegToolLeft else: SegToolRight
    s.fb.drawInstrument(cam, d.lastGeom, collarCol, jawCol, segId, jawEmissive = jawEm, warmEnv = true)

    if a == 1 and d.toolMode == tmEndoloop and d.jawAngle > 0.35:
      let zDir = d.lastGeom.eFwd
      let yDir = d.lastGeom.eOpen
      let lCent = d.tipWorld() + zDir * 0.0038
      const nL = 12
      var prevL = lCent + zDir * 0.0046
      var arcL = 0.0
      for k in 1 .. nL:
        let th = 2.0 * PI * float64(k) / float64(nL)
        let curL = lCent + (zDir * cos(th) + yDir * sin(th)) * 0.0046
        s.fb.drawCapsule(cam, prevL, curL, 0.00044, unfiredLassoMat, SegFastener, minPixelRadius = 0.65, uOffset = arcL)
        arcL += norm(curL - prevL)
        prevL = curL

  # 8. Translucent pass (Z-tested against opaque geometry): crinkled Endobag pouch, RF glow, wispy cautery smoke
  let pouchCol = if s.bag.closed: rgb(82, 226, 176) else: rgb(96, 192, 228)
  for k in 0 ..< nBag:
    s.fb.drawAlphaTriangle(cam, rimPts[k], rimPts[k + 1], midPts[k + 1], pouchCol, 0.16'f32, SegBagOrNeedle)
    s.fb.drawAlphaTriangle(cam, rimPts[k], midPts[k + 1], midPts[k], pouchCol, 0.16'f32, SegBagOrNeedle)
    s.fb.drawAlphaTriangle(cam, midPts[k], midPts[k + 1], botPts[k + 1], pouchCol, 0.18'f32, SegBagOrNeedle)
    s.fb.drawAlphaTriangle(cam, midPts[k], botPts[k + 1], botPts[k], pouchCol, 0.18'f32, SegBagOrNeedle)

  if s.inst[1].toolMode == tmCautery and s.inst[1].cauteryActive:
    let tip = s.inst[1].tipWorld()
    s.fb.drawAlphaSphere(cam, tip, 0.0038, rgb(255, 206, 72), 0.76'f32, SegToolRight, writeSegThresh = 2.0'f32, wispy = false)

  for dr in s.droplets:
    if dr.kind == dkSmoke:
      let fade = float32(clamp(1.0 - dr.age / 0.75, 0.0, 1.0))
      let rad = 0.0020 + 0.0034 * dr.age
      s.fb.drawAlphaSphere(cam, dr.pos, rad, rgb(222, 226, 236), 0.62'f32 * fade, SegSmoke, writeSegThresh = 0.22'f32, wispy = true)

proc render_camera(
  h: int, ex, ey, ez, tx, ty, tz, ux, uy, uz, fovDeg: float64,
  width, height: int, includeDepthSeg: bool,
): (seq[byte], seq[byte], seq[byte]) {.exportpy.} =
  let s = sims[h]
  let cam = makeCam(vec3(ex, ey, ez), vec3(tx, ty, tz), vec3(ux, uy, uz), fovDeg, width, height)
  s.renderAppendFrame(cam)
  if includeDepthSeg:
    (s.fb.rgb, s.fb.packDepthBytes(), s.fb.seg)
  else:
    (s.fb.rgb, @[], @[])

proc render_cameras(
  h: int, camSpecs: openArray[float64], width, height: int, includeDepthSeg: bool,
): (seq[byte], seq[byte], seq[byte]) {.exportpy.} =
  let s = sims[h]
  let nCams = camSpecs.len div 10
  var outRgb, outDepth, outSeg: seq[byte]
  for k in 0 ..< nCams:
    let cam = parseCamSpec(camSpecs, k * 10, width, height)
    s.renderAppendFrame(cam)
    s.fb.appendFrame(includeDepthSeg, outRgb, outDepth, outSeg)
  (outRgb, outDepth, outSeg)
