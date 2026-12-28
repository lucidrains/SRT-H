## XPBD Laparoscopic Cholecystectomy (Gallbladder Removal) physics core.
## Features articulated 3-capsule surgical instruments, multi-station barycentric jaw
## pinch grasping with serrated Coulomb stick-slip & compliant jaw aperture,
## rigid-deformable / vessel / organ-organ / tool-tool frictional contact,
## and geometric jaw-enclosure clipping, dissection, and scissor shearing.
## Imported from Python via `nimporter_plus` + `nimpy`.

import std/[math, sequtils]
import nimpy
import ./[math3d, fem, contact, dvrk, optics, cavity, fascia, fluid, render, appearance, physiology]

type
  ToolMode = enum
    tmDissector = 0, tmClipApplier = 1, tmScissors = 2, tmHookCautery = 3, tmSuctionIrrigator = 4

  VesselId = enum
    vCbd = 0, vCysticDuct = 1, vCysticArtery = 2

  OrganId = enum
    orgLiver = 0, orgGallbladder = 1

  FiberKind = enum
    fkCalot = 0, fkLiverBed = 1

  EndpointKind = enum
    epTissue = 0, epVessel = 1

  DropletKind = enum
    dkBlood = 0, dkBile = 1, dkSmoke = 2, dkSaline = 3

  Vessel = object
    radius, stretchCompliance, bendCompliance: float64
    pos, prevPos, restPos, vel: seq[Vec3]
    invMass, restLen, restBendLen: seq[float64]
    preserveCurve: bool
    segCut, nodeClipped: seq[bool]
    gbAttachVerts: seq[int32]
    gbAttachOffsets: seq[Vec3]
    proxLeaking, distLeaking, cleanlyDivided: bool
    cutSegIdx: int

  TitaniumClip = object
    vesselId: VesselId
    nodeIdx: int
    axis: Vec3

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

  Instrument = object
    pos, prevPos, targetPos: Vec3
    quat, prevQuat, targetQuat: Quat
    cmdJawAngle, prevCmdJawAngle, jawAngle, prevJawAngle: float64
    jawLength, shaftLength: float64
    toolMode: ToolMode
    squeezeFrames: int
    toolFired, wasOpenBeforeClose: bool
    grasp: PinchGrasp
    graspExclVerts: seq[int32]
    lastGeom: JawGeometry
    arm: DvrkArm
    effJawAngle, prevEffJawAngle: float64
    force, torque: Vec3
    pinchForce: float64

  CholeParams = object
    dt: float64
    substeps, solverIters: int
    gravity: Vec3
    damping, liverYoung, gbYoung, poisson, tissueDensity: float64
    gbTearForce, minClipSpacing: float64

  CholeSim = ref object
    params: CholeParams
    simTime: float64
    fem: FemMesh
    gbRestCom, gbNeckRest: Vec3
    gbVertIndices, gbNeckVerts: seq[int32]
    vessels: array[VesselId, Vessel]
    clips: seq[TitaniumClip]
    fibers: seq[AdhesionFiber]
    fascia: FasciaWeb
    fluid: FluidBasin
    bleeders: array[MaxBleeders, TissueBleeder]
    nBleeders: int
    droplets: seq[FluidDroplet]
    inst: array[2, Instrument]
    armConfigured: array[2, bool]
    cbdInjured, cauteryActive: bool
    suctionStrength, irrigateStrength, lensSplatter: float64
    tissueTears, toolCollisions, dissectSpreadBreaks, thermalInjuries, hemostasisCount, lensWashCount: int
    bloodLossMl, bileLeakMl, maxGbStress, liverPeakStress, smokeLevel, peakTissueTemp: float64
    rngState: uint32
    anatomyVariant: int32 # 0=classic, 1=low_parallel_duct, 2=caterpillar_artery
    optics: OpticsParams
    appearance: AppearanceParams
    phys: PhysiologyParams
    cavityOff: Vec3
    surround: StaticVisMesh
    fb: FrameBuffer

func defaultParams(): CholeParams =
  CholeParams(
    dt: 1.0 / 60.0, substeps: 12, solverIters: 2,
    gravity: vec3(0.0, 0.0, -2.5), damping: 0.992,
    liverYoung: 6500.0, gbYoung: 3800.0, poisson: 0.42, tissueDensity: 1040.0,
    gbTearForce: 4.5, minClipSpacing: 0.0032,
  )

func toolProfile(arm: int, mode: ToolMode, jawLen, shaftLen: float64): JawProfile =
  if arm == 0:
    return profileGrasper(jawLen, shaftLen)
  case mode
  of tmDissector: profileDissector(jawLen, shaftLen)
  of tmClipApplier: profileClipApplier(jawLen, shaftLen)
  of tmScissors: profileScissors(jawLen, shaftLen)
  of tmHookCautery: profileHookCautery(jawLen, shaftLen)
  of tmSuctionIrrigator: profileSuctionIrrigator(jawLen, shaftLen)

func defaultCholeArm(arm: int): DvrkArm =
  if arm == 0:
    initDvrkArm(vec3(0.095, -0.095, 0.075), vec3(-0.60, 0.72, -0.35), rcmEnabled = true, rngSeed = 1337'u32)
  else:
    initDvrkArm(vec3(-0.020, -0.105, -0.015), vec3(0.10, 0.94, 0.32), rcmEnabled = true, rngSeed = 2337'u32)

func defaultInstrument(arm: int): Instrument =
  let p = vec3(0.0, 0.0, 0.05)
  let prof = toolProfile(arm, tmDissector, 0.013, 0.085)
  var inst = Instrument(
    pos: p, prevPos: p, targetPos: p,
    quat: QuatId, prevQuat: QuatId, targetQuat: QuatId,
    cmdJawAngle: 1.0, prevCmdJawAngle: 1.0, jawAngle: 1.0, prevJawAngle: 1.0,
    effJawAngle: 1.0, prevEffJawAngle: 1.0,
    jawLength: 0.013, shaftLength: 0.085,
    wasOpenBeforeClose: true,
    arm: defaultCholeArm(arm),
    lastGeom: buildJawGeometry(p, p, QuatId, QuatId, 1.0, 1.0, prof),
  )
  inst.arm.resetDvrkInstant(p, QuatId, 1.0)
  inst.grasp.resetPinchGrasp(1.0)
  inst

func defaultVessel(): Vessel =
  Vessel(radius: 0.0016, stretchCompliance: 1.5e-5, bendCompliance: 4.5e-5, cutSegIdx: -1)

{.push inline.}
func tipWorld(d: Instrument): Vec3 = d.pos + qRot(d.quat, vec3(0.0, 0.0, d.jawLength))
func shaftBackWorld(d: Instrument): Vec3 = d.pos - d.arm.shaftDir * d.shaftLength

func fiberPos(s: CholeSim, kind: EndpointKind, vid: VesselId, idx: int): Vec3 =
  if kind == epTissue: s.fem.pos[idx] else: s.vessels[vid].pos[idx]

func fiberInvMass(s: CholeSim, kind: EndpointKind, vid: VesselId, idx: int): float64 =
  if kind == epTissue: s.fem.invMass[idx] else: s.vessels[vid].invMass[idx]

proc rand01(s: CholeSim): float64 =
  s.rngState = s.rngState * 1664525'u32 + 1013904223'u32
  float64(s.rngState and 0x00FFFFFF'u32) / 16777216.0
{.pop.}

func cubicBezier(p0, p1, p2, p3: Vec3, t: float64): Vec3 =
  let u = 1.0 - t
  p0 * (u * u * u) + p1 * (3.0 * u * u * t) + p2 * (3.0 * u * t * t) + p3 * (t * t * t)

proc resetState(s: CholeSim) =
  s.simTime = 0.0
  s.fem.clear()
  s.gbVertIndices.setLen(0); s.gbNeckVerts.setLen(0)
  for v in VesselId: s.vessels[v] = defaultVessel()
  s.clips.setLen(0); s.fibers.setLen(0); s.fascia.clear(); s.fluid.clear(); s.droplets.setLen(0)
  s.nBleeders = 0
  for i in 0 ..< MaxBleeders: s.bleeders[i] = TissueBleeder()
  for a in 0..1:
    let savedParams = s.inst[a].arm.params
    let savedSeed = s.inst[a].arm.rngState
    let keepCfg = s.armConfigured[a]
    s.inst[a] = defaultInstrument(a)
    if keepCfg:
      s.inst[a].arm.params = savedParams
      s.inst[a].arm.rngState = savedSeed
      s.inst[a].arm.updatePortBasis()
  s.cbdInjured = false; s.cauteryActive = false
  s.suctionStrength = 0.0; s.irrigateStrength = 0.0; s.lensSplatter = 0.0
  s.tissueTears = 0; s.toolCollisions = 0; s.dissectSpreadBreaks = 0
  s.thermalInjuries = 0; s.hemostasisCount = 0; s.lensWashCount = 0
  s.bloodLossMl = 0.0; s.bileLeakMl = 0.0; s.smokeLevel = 0.0; s.peakTissueTemp = float64(FemBodyTempC)
  s.maxGbStress = 0.0; s.liverPeakStress = 0.0
  s.rngState = 1337'u32
  s.anatomyVariant = 0'i32
  s.cavityOff = Vec3Zero
  s.surround.clear()
  s.fb.opticsScratch.resetOpticsRuntime()
  s.phys.resetPhysiologyRuntime()

# anatomy generation

proc initAnatomyImpl(s: CholeSim, offX, offY, offZ, ductZJit, arteryZJit, gbScale: float64, anatomyVariant: int = 0) =
  s.resetState()
  let variant = int32(clamp(anatomyVariant, 0, 2))
  s.anatomyVariant = variant
  let off = vec3(offX, offY, offZ)

  # 1. Liver bed (visceral face iy==0 deformable, dorsal & rim anchored)
  discard s.fem.addKuhnGrid(
    int32(orgLiver), 5, 2, 3,
    s.params.liverYoung, s.params.poisson, s.params.tissueDensity, 1e-6,
    proc(fx, fy, fz: float64): Vec3 =
      let dome = 0.004 * sin(fx * PI) * sin(fz * PI)
      vec3(
        -0.042 + fx * 0.088,
        0.013 + fy * 0.020 - 0.003 * sin(fx * PI) * (1.0 - fy),
        0.006 + fz * 0.038 + dome * (1.0 - fy),
      ) + off,
    proc(ix, iy, iz, nx, ny, nz: int): bool =
      iy == ny or ix == 0 or ix == nx or iz == 0 or iz == nz,
    fractureStretch = 5.5,
  )

  # 2. Pear-shaped deformable gallbladder (entirely free, suspended by fibers & vessels)
  const (gbNx, gbNy, gbNz) = (5, 2, 2)
  let gbXShift = if variant == 1'i32: 0.0012 else: 0.0
  let gbZShift = if variant == 1'i32: 0.0020 else: 0.0
  let gbBase = s.fem.addKuhnGrid(
    int32(orgGallbladder), gbNx, gbNy, gbNz,
    s.params.gbYoung, s.params.poisson, s.params.tissueDensity, 1e-6,
    proc(fx, fy, fz: float64): Vec3 =
      let pouch = if variant == 1'i32: 0.14 * exp(-((fx - 0.22) * (fx - 0.22)) / 0.032) else: 0.0
      let prof = 0.42 + 0.65 * sin(pow(fx, 0.72) * PI * 0.88) + pouch
      let uy = (fy - 0.5) * 2.0
      let uz = (fz - 0.5) * 2.0
      vec3(
        (0.008 + gbXShift + fx * 0.033) * gbScale,
        0.002 + uy * (0.0080 * prof * gbScale) * (1.0 - 0.14 * uz * uz),
        0.026 + gbZShift + 0.003 * fx + uz * (0.0095 * prof * gbScale) * (1.0 - 0.14 * uy * uy),
      ) + off,
    proc(ix, iy, iz, nx, ny, nz: int): bool = false,
    fractureStretch = 5.5,
  )

  var comSum, neckSum = Vec3Zero
  for v in gbBase ..< s.fem.pos.len:
    s.gbVertIndices.add(int32(v))
    comSum += s.fem.pos[v]
  s.gbRestCom = comSum / max(1.0, float64(s.gbVertIndices.len))

  for k in 0 ..< (gbNy + 1) * (gbNz + 1):
    let v = gbBase + k
    s.gbNeckVerts.add(int32(v))
    neckSum += s.fem.pos[v]
  s.gbNeckRest = neckSum / max(1.0, float64(s.gbNeckVerts.len))
  s.fem.extractSurface()
  s.fem.buildVisualSkin()
  s.cavityOff = off
  s.fluid.initCholeBasin(off)
  s.surround.buildCholeSurroundingAnatomy(off)

  # 3. Tubular vessels: CBD, Cystic Duct, Cystic Artery
  proc buildVessel(vid: VesselId, radius: float64, pts: seq[Vec3], totalMass: float64, pinEnd: bool, preserveCurve = false) =
    var vs = defaultVessel()
    let n = pts.len
    vs.radius = radius; vs.pos = pts; vs.prevPos = pts; vs.restPos = pts
    vs.vel = newSeq[Vec3](n)
    vs.invMass = newSeqWith(n, float64(max(1, n)) / totalMass)
    vs.invMass[0] = 0.0
    if pinEnd: vs.invMass[^1] = 0.0
    vs.restLen = newSeq[float64](n - 1)
    for i in 0 ..< n - 1: vs.restLen[i] = max(1e-4, norm(pts[i + 1] - pts[i]))
    vs.restBendLen = newSeq[float64](n)
    vs.preserveCurve = preserveCurve
    if preserveCurve:
      vs.bendCompliance = 1.8e-5
    for i in 1 ..< n - 1:
      vs.restBendLen[i] =
        if preserveCurve: max(1e-4, norm(pts[i + 1] - pts[i - 1]))
        else: vs.restLen[i - 1] + vs.restLen[i]
    vs.segCut = newSeq[bool](n - 1)
    vs.nodeClipped = newSeq[bool](n)
    s.vessels[vid] = vs

  block: # CBD
    var pts = newSeq[Vec3](16)
    for i in 0..15:
      let f = float64(i) / 15.0
      pts[i] = vec3(-0.025 + 0.002 * sin(f * PI), 0.002, 0.004 + f * 0.042) + off
    buildVessel(vCbd, 0.0022, pts, 0.004, true)

  block: # Cystic Duct (classic horizontal / low parallel insertion / superior-posterior under Moynihan's hump)
    var pts = newSeq[Vec3](16)
    if variant == 1'i32:
      # Low / parallel spiral cystic duct insertion running steeply beside lower CBD (~15-20% incidence)
      let c0 = vec3(-0.0235, 0.0015, 0.0085 + ductZJit) + off
      let c1 = vec3(-0.0155, 0.0002, 0.0082 + ductZJit) + off
      let c2 = vec3(-0.0040, 0.0005, 0.0132 + ductZJit * 0.7) + off
      let c3 = vec3(0.0092 * gbScale, 0.0018, 0.0242 + ductZJit * 0.5) + off
      for i in 0..15:
        pts[i] = cubicBezier(c0, c1, c2, c3, float64(i) / 15.0)
      buildVessel(vCysticDuct, 0.0016, pts, 0.0020, false, preserveCurve = true)
    elif variant == 2'i32:
      # High posterior cystic duct bridged anteriorly/inferiorly by Moynihan's caterpillar artery
      let p0 = vec3(-0.0240, 0.0045, 0.0255 + ductZJit) + off
      let p1 = vec3(0.0085 * gbScale, 0.0038, 0.0285 + ductZJit * 0.5) + off
      for i in 0..15:
        let f = float64(i) / 15.0
        pts[i] = p0 * (1.0 - f) + p1 * f + vec3(0.0, 0.0, 0.0022 * sin(f * PI))
      buildVessel(vCysticDuct, 0.0016, pts, 0.0020, false, preserveCurve = true)
    else:
      let p0 = vec3(-0.024, 0.002, 0.0185 + ductZJit) + off
      let p1 = vec3(0.008 * gbScale, 0.002, 0.0215 + ductZJit * 0.5) + off
      for i in 0..15:
        let f = float64(i) / 15.0
        pts[i] = p0 * (1.0 - f) + p1 * f - vec3(0.0, 0.0, 0.0012 * sin(f * PI))
      buildVessel(vCysticDuct, 0.0016, pts, 0.0020, false)
    for v in s.gbNeckVerts:
      let attachOk =
        if variant == 2'i32: s.fem.pos[v].z >= s.gbNeckRest.z - 0.002
        else: s.fem.pos[v].z <= s.gbNeckRest.z + 0.002
      if attachOk:
        s.vessels[vCysticDuct].gbAttachVerts.add(v)
        s.vessels[vCysticDuct].gbAttachOffsets.add(s.fem.pos[v] - pts[^1])

  block: # Cystic Artery (classic superior / high superior / anterior-inferior Moynihan's caterpillar hump)
    var pts = newSeq[Vec3](16)
    if variant == 1'i32:
      let p0 = vec3(-0.0240, 0.0030, 0.0345 + arteryZJit) + off
      let p1 = vec3(0.0098 * gbScale, 0.0020, 0.0325 + arteryZJit * 0.5) + off
      for i in 0..15:
        let f = float64(i) / 15.0
        pts[i] = p0 * (1.0 - f) + p1 * f + vec3(0.0, 0.0, 0.0016 * sin(f * PI))
      buildVessel(vCysticArtery, 0.00125, pts, 0.0016, false)
    elif variant == 2'i32:
      # Moynihan's hump ("caterpillar turn"): tortuous arterial loop emerging from hepatic pedicle & plunging below cystic duct
      let a0 = vec3(-0.0260, 0.0024, 0.0315 + arteryZJit) + off
      let a1 = vec3(-0.0145, -0.0032, 0.0100 + arteryZJit) + off
      let a2 = vec3(-0.0005, -0.0028, 0.0098 + arteryZJit * 0.7) + off
      let a3 = vec3(0.0095 * gbScale, 0.0010, 0.0225 + arteryZJit * 0.5) + off
      for i in 0..15:
        pts[i] = cubicBezier(a0, a1, a2, a3, float64(i) / 15.0)
      buildVessel(vCysticArtery, 0.00142, pts, 0.0018, false, preserveCurve = true)
    else:
      let p0 = vec3(-0.024, 0.003, 0.0310 + arteryZJit) + off
      let p1 = vec3(0.009 * gbScale, 0.002, 0.0305 + arteryZJit * 0.5) + off
      for i in 0..15:
        let f = float64(i) / 15.0
        pts[i] = p0 * (1.0 - f) + p1 * f + vec3(0.0, 0.0, 0.0012 * sin(f * PI))
      buildVessel(vCysticArtery, 0.00125, pts, 0.0016, false)
    for v in s.gbNeckVerts:
      let attachOk =
        if variant == 2'i32: s.fem.pos[v].z <= s.gbNeckRest.z + 0.002
        else: s.fem.pos[v].z >= s.gbNeckRest.z - 0.002
      if attachOk:
        s.vessels[vCysticArtery].gbAttachVerts.add(v)
        s.vessels[vCysticArtery].gbAttachOffsets.add(s.fem.pos[v] - pts[^1])

  # 4a. Calot's triangle hepatocystic fascia (10 elastic cobweb strands + spiderweb bays bridging duct <-> artery)
  var prevCalot = -1'i32
  for idx in 3..12:
    let pa = s.vessels[vCysticDuct].pos[idx]
    let pb = s.vessels[vCysticArtery].pos[idx]
    let rl = norm(pa - pb)
    s.fibers.add(AdhesionFiber(
      kind: fkCalot, aKind: epVessel, bKind: epVessel,
      aVessel: vCysticDuct, bVessel: vCysticArtery, aIdx: idx, bIdx: idx,
      restLen: rl, compliance: 3.5e-4, maxStretch: 2.8, intact: true,
    ))
    let sid = s.fascia.addStrand(
      0'i32, pa, pb, rl, 3.5e-4, 2.8,
      uCoord = float32(idx - 3) / 9.0'f32,
      billowDir = vec3(0.0, -1.0, 0.0),
    )
    if prevCalot >= 0'i32:
      s.fascia.connectBay(prevCalot, sid, preTension = 0.90)
    prevCalot = sid

  # 4b. Liver-bed cystic-plate serosal "angel-hair" cobweb attachments
  var liverVisceral: seq[int]
  for v in 0 ..< gbBase:
    if s.fem.invMass[v] > 0.0: liverVisceral.add(v)

  var bedStrands: seq[int32]
  for ix in 1..gbNx:
    for iz in 0..gbNz:
      let gbV = gbBase + (ix * (gbNy + 1) + gbNy) * (gbNz + 1) + iz
      var bestLv = -1; var bestD2 = 1e9
      for lv in liverVisceral:
        let d2 = norm2(s.fem.pos[gbV] - s.fem.pos[lv])
        if d2 < bestD2: (bestD2 = d2; bestLv = lv)
      if bestLv >= 0 and bestD2 < 0.018 * 0.018:
        let pa = s.fem.pos[gbV]; let pb = s.fem.pos[bestLv]
        let rl = sqrt(bestD2)
        s.fibers.add(AdhesionFiber(
          kind: fkLiverBed, aKind: epTissue, bKind: epTissue,
          aIdx: gbV, bIdx: bestLv, restLen: rl,
          compliance: 2.0e-4, maxStretch: 3.6, intact: true,
        ))
        let sid = s.fascia.addStrand(
          1'i32, pa, pb, rl, 2.0e-4, 3.6,
          uCoord = float32(bedStrands.len) * 0.25'f32,
          billowDir = vec3(0.0, -0.5, 0.85),
        )
        bedStrands.add(sid)
  s.fascia.buildSerosalBays(bedStrands, maxNeighborDist = 0.0165)

# surgical tool interactions & graph-reachability lumen occlusion

proc recomputeVesselLeaks(s: CholeSim, vid: VesselId) =
  if vid == vCbd: return
  template vs: Vessel = s.vessels[vid]
  let wasLeaking = vs.proxLeaking or vs.distLeaking
  if vs.cutSegIdx < 0:
    vs.proxLeaking = false; vs.distLeaking = false; vs.cleanlyDivided = false
    return
  let seg = vs.cutSegIdx
  var proxC, distC = 0
  for i in countdown(seg, 0):
    if vs.nodeClipped[i]: inc proxC
    if i > 0 and vs.segCut[i - 1]: break
  for j in (seg + 1) ..< vs.pos.len:
    if vs.nodeClipped[j]: inc distC
    if j < vs.pos.len - 1 and vs.segCut[j]: break
  vs.proxLeaking = proxC == 0
  vs.distLeaking = distC == 0
  vs.cleanlyDivided = proxC >= 2 and distC >= 1 and not vs.proxLeaking and not vs.distLeaking
  if wasLeaking and (not vs.proxLeaking) and (not vs.distLeaking):
    inc s.hemostasisCount

proc spawnTissueBleeder(s: CholeSim, femVert, organId: int32, rateMlS: float64, pulsatile = true, isBile = false) =
  if femVert < 0'i32 or int(femVert) >= s.fem.pos.len: return
  let p = s.fem.pos[femVert]
  for i in 0 ..< s.nBleeders:
    if s.bleeders[i].active and norm2(s.fem.pos[s.bleeders[i].femVert] - p) < 0.004 * 0.004:
      s.bleeders[i].rateMlS = max(s.bleeders[i].rateMlS, rateMlS)
      s.bleeders[i].coagProgress = min(s.bleeders[i].coagProgress, 0.25)
      return
  var slot = -1
  for i in 0 ..< s.nBleeders:
    if not s.bleeders[i].active: (slot = i; break)
  if slot < 0:
    if s.nBleeders >= MaxBleeders: return
    slot = s.nBleeders
    inc s.nBleeders
  s.bleeders[slot] = TissueBleeder(
    active: true, femVert: femVert, organId: organId,
    rateMlS: rateMlS, coagProgress: 0.0, pulsatile: pulsatile, isBile: isBile,
  )

proc nearestVisceralFemVert(s: CholeSim, organId: int32, target: Vec3): int32 =
  var best = -1'i32
  var bestD2 = 1e9
  for v in 0 ..< s.fem.pos.len:
    if s.fem.groupId[v] != organId: continue
    if organId == int32(orgLiver) and s.fem.invMass[v] <= 0.0: continue
    let d2 = norm2(s.fem.pos[v] - target)
    if d2 < bestD2: (bestD2 = d2; best = int32(v))
  best

proc findEnclosedVessel(
  s: CholeSim, g: JawGeometry, minComp: float64, skipAlreadyCut: bool,
): tuple[found: bool, vid: VesselId, segIdx, nodeIdx: int, worldPt: Vec3] =
  var bestScore = 1e9
  for vid in VesselId:
    if skipAlreadyCut and vid != vCbd and s.vessels[vid].cutSegIdx >= 0: continue
    template vs: Vessel = s.vessels[vid]
    for i in 1 ..< vs.segCut.len - 1:
      if vs.segCut[i]: continue
      let enc = segmentJawEnclosure(g, vs.pos[i], vs.pos[i + 1], vs.radius, macroDir = vesselSmoothTangent(vs.pos, vs.segCut, i))
      if not enc.enclosed or enc.compression < minComp: continue
      if vid != vCbd and not enc.aligned: continue
      let dz = enc.zLoc - 0.0080
      let score = enc.xLoc * enc.xLoc + enc.yLoc * enc.yLoc + 0.08 * dz * dz
      if score < bestScore:
        bestScore = score
        result = (true, vid, i, (if enc.uSeg < 0.5: i else: i + 1), enc.worldPt)

proc emitSmoke(s: CholeSim, p: Vec3, boost = 0.14) =
  s.smokeLevel = min(1.0, s.smokeLevel + boost)
  if s.droplets.len >= 260: return
  let v = vec3((s.rand01() - 0.5) * 0.025, -0.018 - 0.012 * s.rand01(), 0.032 + 0.024 * s.rand01())
  s.droplets.add(FluidDroplet(kind: dkSmoke, pos: p, vel: v))

proc executeRightToolAction(s: CholeSim, g1: JawGeometry, rep1: var ContactReport) =
  template d: Instrument = s.inst[1]
  let closingNow = d.effJawAngle < 0.35
  let spreadingNow = g1.halfAng > g1.prevHalfAng + 0.0008 or (d.effJawAngle > d.prevEffJawAngle + 0.08)
  let movingNow = norm(d.pos - d.prevPos) > 1e-4
  s.cauteryActive = false
  s.suctionStrength = 0.0
  s.irrigateStrength = 0.0

  case d.toolMode
  of tmDissector:
    # blunt dissection: closed insertion tents the elastic cobweb; spreading jaws or active pinch/sweep tears it open
    for fi in 0 ..< s.fibers.len:
      template f: AdhesionFiber = s.fibers[fi]
      if not f.intact: continue
      let pa = s.fiberPos(f.aKind, f.aVessel, f.aIdx)
      let pb = s.fiberPos(f.bKind, f.bVessel, f.bIdx)
      let refAng = if spreadingNow: max(g1.jawAngle, 0.70) else: g1.jawAngle
      let enc = segmentJawEnclosure(g1, pa, pb, 0.0006, openRefAngle = refAng)
      let (touched, hitPt) = jawTouchesSegment(g1, pa, pb, 0.0006, pad = 0.0018)
      let (webHit, webPt) = if fi < s.fascia.strands.len: jawHitsStrand(g1, s.fascia.strands[fi], refAng, pad = 0.0018) else: (false, Vec3Zero)
      let anyHit = enc.enclosed or touched or webHit
      let actPt = if touched: hitPt elif webHit: webPt else: enc.worldPt

      if spreadingNow and anyHit:
        f.intact = false
        s.fascia.ruptureStrand(fi)
        inc s.dissectSpreadBreaks
        applyActionWrench(rep1, g1, actPt, g1.eFwd * (-0.55), 0.55)
      elif ((closingNow and d.wasOpenBeforeClose and d.squeezeFrames <= 3) or (f.kind == fkCalot and movingNow and g1.jawAngle > 0.35)) and anyHit:
        if f.kind == fkLiverBed and not (closingNow and d.wasOpenBeforeClose and d.squeezeFrames <= 3): continue
        f.intact = false
        s.fascia.ruptureStrand(fi)
        applyActionWrench(rep1, g1, actPt, normalized(d.prevPos - d.pos, -g1.eFwd) * 0.45, 0.45)

  of tmClipApplier:
    if not (closingNow and d.squeezeFrames >= 3 and not d.toolFired and d.wasOpenBeforeClose): return

    let hit = s.findEnclosedVessel(g1, minComp = 0.30, skipAlreadyCut = false)
    if not hit.found:
      # accidental oblique jaw clamp on protected common bile duct
      template cbd: Vessel = s.vessels[vCbd]
      for i in 1 ..< cbd.pos.len - 2:
        let (touched, hitPt) = jawTouchesSegment(g1, cbd.pos[i], cbd.pos[i + 1], cbd.radius, pad = 0.0008)
        if touched:
          s.cbdInjured = true
          d.toolFired = true
          applyActionWrench(rep1, g1, hitPt, g1.eFwd * (-1.4), 1.8)
          return
      return

    if hit.vid == vCbd: s.cbdInjured = true
    for c in s.clips:
      if c.vesselId == hit.vid and norm(s.vessels[hit.vid].pos[c.nodeIdx] - s.vessels[hit.vid].pos[hit.nodeIdx]) < s.params.minClipSpacing:
        return
    s.clips.add(TitaniumClip(vesselId: hit.vid, nodeIdx: hit.nodeIdx, axis: g1.eOpen))
    s.vessels[hit.vid].nodeClipped[hit.nodeIdx] = true
    d.toolFired = true
    applyActionWrench(rep1, g1, hit.worldPt, g1.eFwd * (-1.8), 2.4)
    s.recomputeVesselLeaks(hit.vid)

  of tmScissors:
    if not closingNow: return
    # shearing adhesion/serosal cobweb fascia crossing or touching closing blades
    for fi in 0 ..< s.fibers.len:
      template f: AdhesionFiber = s.fibers[fi]
      if not f.intact: continue
      let pa = s.fiberPos(f.aKind, f.aVessel, f.aIdx)
      let pb = s.fiberPos(f.bKind, f.bVessel, f.bIdx)
      let enc = segmentJawEnclosure(g1, pa, pb, 0.0006, openRefAngle = 0.40)
      let (touched, hitPt) = jawTouchesSegment(g1, pa, pb, 0.0006, pad = 0.0022)
      let (webHit, webPt) = if fi < s.fascia.strands.len: jawHitsStrand(g1, s.fascia.strands[fi], 0.40, pad = 0.0022) else: (false, Vec3Zero)
      if enc.enclosed or touched or webHit:
        f.intact = false
        s.fascia.ruptureStrand(fi)
        let actPt = if touched: hitPt elif webHit: webPt else: enc.worldPt
        applyActionWrench(rep1, g1, actPt, g1.eFwd * (-0.65), 0.75)

    # geometric vessel division: blades must straddle vessel from open and shear through lumen
    if not (d.squeezeFrames >= 3 and not d.toolFired and d.wasOpenBeforeClose): return
    let hit = s.findEnclosedVessel(g1, minComp = 0.35, skipAlreadyCut = true)
    if not hit.found: return

    template vs: Vessel = s.vessels[hit.vid]
    vs.segCut[hit.segIdx] = true
    vs.cutSegIdx = hit.segIdx
    d.toolFired = true
    applyActionWrench(rep1, g1, hit.worldPt, g1.eFwd * (-1.4), 1.8)
    if hit.vid == vCbd: s.cbdInjured = true
    let dir = vs.pos[hit.segIdx + 1] - vs.pos[hit.segIdx]
    let dn = norm(dir)
    if dn > 1e-6:
      let u = dir / dn
      if vs.invMass[hit.segIdx] > 0.0: vs.vel[hit.segIdx] -= u * 0.025
      if vs.invMass[hit.segIdx + 1] > 0.0: vs.vel[hit.segIdx + 1] += u * 0.025
    s.recomputeVesselLeaks(hit.vid)

  of tmHookCautery:
    if d.effJawAngle >= 0.38: return
    s.cauteryActive = true
    # Continuous electrosurgical power: jaw=0.0 -> 720 C/s cut/ablate; jaw~0.20 -> ~240 C/s soft-coag hemostasis!
    let pFrac = clamp((0.38 - d.effJawAngle) / 0.38, 0.0, 1.0)
    let powerCPerS = 140.0 + 580.0 * pFrac * pFrac
    let (tip, hookPt) = (d.tipWorld(), d.tipWorld() + normalized(g1.eOpen + g1.eHinge * 0.85) * 0.0038)
    for fi in 0 ..< s.fibers.len:
      template f: AdhesionFiber = s.fibers[fi]
      if not f.intact: continue
      let (pa, pb) = (s.fiberPos(f.aKind, f.aVessel, f.aIdx), s.fiberPos(f.bKind, f.bVessel, f.bIdx))
      let (touched, hitPt) = jawTouchesSegment(g1, pa, pb, 0.0006, pad = 0.0024)
      let (webHit, webPt) = if fi < s.fascia.strands.len: jawHitsStrand(g1, s.fascia.strands[fi], 0.45, pad = 0.0024) else: (false, Vec3Zero)
      if touched or webHit or pointSegDist2(hookPt, pa, pb) < 0.0036 * 0.0036:
        f.intact = false; s.fascia.ruptureStrand(fi)
        let actPt = if touched: hitPt elif webHit: webPt else: hookPt
        applyActionWrench(rep1, g1, actPt, g1.eFwd * (-0.50), 0.55); s.emitSmoke(actPt, 0.09)
    let (heated, pkT) = s.fem.applyFemHeat(tip, hookPt, radius = 0.0085, powerCPerS = powerCPerS, dt = s.params.dt)
    if heated:
      s.peakTissueTemp = max(s.peakTissueTemp, float64(pkT))
      s.emitSmoke(tip, 0.06 + 0.08 * pFrac); applyActionWrench(rep1, g1, tip, g1.eFwd * (-0.35), 0.40)
    template cbd: Vessel = s.vessels[vCbd]
    let cbdR2 = (cbd.radius + 0.0034) * (cbd.radius + 0.0034)
    for i in 1 ..< cbd.pos.len - 2:
      if pointSegDist2(tip, cbd.pos[i], cbd.pos[i + 1]) < cbdR2 or pointSegDist2(hookPt, cbd.pos[i], cbd.pos[i + 1]) < cbdR2:
        if not s.cbdInjured: inc s.thermalInjuries
        s.cbdInjured = true; s.emitSmoke(tip, 0.18); break

  of tmSuctionIrrigator:
    let tip = d.tipWorld()
    if d.effJawAngle < 0.35:
      # Trumpet-valve SUCTION: aspirates pooled blood/bile/saline, evacuates cautery smoke, rinses wet tip stain
      let sStr = clamp((0.35 - d.effJawAngle) / 0.35, 0.0, 1.0)
      s.suctionStrength = sStr
      let asp = s.fluid.aspirateAt(tip, maxRateMlS = 18.0 * sStr, dt = s.params.dt, radiusM = 0.017, zClearanceM = 0.014)
      if asp.totalMl > 1e-5:
        applyActionWrench(rep1, g1, tip, g1.eFwd * (-0.28 * sStr), 0.25 * sStr)
      # Active surgical smoke evacuation through fenestrated suction ports
      s.smokeLevel = max(0.0, s.smokeLevel - 2.6 * sStr * s.params.dt)
      for dr in s.droplets.mitems:
        if dr.kind == dkSmoke:
          let toTip = tip - dr.pos
          let dist = norm(toTip)
          if dist < 0.007:
            dr.age = 9.9
          elif dist < 0.028:
            dr.vel += (toTip / max(dist, 1e-5)) * (0.35 * sStr)
      washFemStain(s.fem, tip, radius = 0.012, amount = float32(0.45 * sStr * s.params.dt))
    elif d.effJawAngle > 0.72:
      # Trumpet-valve SALINE IRRIGATION: sterile 0.9% NaCl lavage dilutes crimson blood, washes stains & scope lens
      let iStr = clamp((d.effJawAngle - 0.72) / 0.28, 0.0, 1.0)
      s.irrigateStrength = iStr
      let jetPt = tip + g1.eFwd * 0.011
      let dSal = 11.0 * iStr * s.params.dt
      s.fluid.addFluidVolume(jetPt, dSal, fsSaline, spreadRadiusM = 0.0085, radialKick = 1.4e-6 * iStr)
      s.fluid.irrigatedSalineMl += dSal
      washFemStain(s.fem, jetPt, radius = 0.018, amount = float32(1.55 * iStr * s.params.dt))
      applyActionWrench(rep1, g1, tip, g1.eFwd * (-0.22 * iStr), 0.18 * iStr)
      # Sparkling sterile saline lavage droplets
      for _ in 0..1:
        if s.droplets.len < 260:
          let jit = vec3((s.rand01() - 0.5) * 0.035, (s.rand01() - 0.5) * 0.035, (s.rand01() - 0.5) * 0.030)
          s.droplets.add(FluidDroplet(kind: dkSaline, pos: tip + g1.eFwd * 0.002, vel: g1.eFwd * (0.14 * iStr) + jit))
      # Scope lens saline wash: fast wash when cannula retracted/angled toward laparoscope, gentle rinse otherwise
      if s.lensSplatter > 0.0:
        let prevSpl = s.lensSplatter
        let towardScope = tip.y < (s.cavityOff.y - 0.010) or g1.eFwd.y < -0.15
        let washRate = if towardScope: 2.6 else: 0.45
        s.lensSplatter = max(0.0, s.lensSplatter - washRate * iStr * s.params.dt)
        if prevSpl > 0.01 and s.lensSplatter <= 0.01:
          inc s.lensWashCount

# XPBD constraint solvers

proc solveVessels(s: CholeSim, invH2: float64) =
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
      let restB = vs.restBendLen[i]
      let d = vs.pos[i + 1] - vs.pos[i - 1]; let ln = norm(d)
      if ln < 1e-9 or (not vs.preserveCurve and ln >= restB): continue
      let dl = -(ln - restB) / (w0 + w2 + vs.bendCompliance * invH2)
      let dir = d / ln
      vs.pos[i - 1] -= (w0 * dl) * dir
      vs.pos[i + 1] += (w2 * dl) * dir

    if vs.gbAttachVerts.len > 0:
      let endI = n - 1; let wV = vs.invMass[endI]; let alpha = 2.0e-5 * invH2
      for k, gv in vs.gbAttachVerts:
        let wG = s.fem.invMass[gv]
        if wV + wG <= 0.0: continue
        let diff = (s.fem.pos[gv] - vs.pos[endI]) - vs.gbAttachOffsets[k]
        let dist = norm(diff)
        if dist < 1e-9: continue
        let dl = -dist / (wV + wG + alpha)
        let dir = diff / dist
        s.fem.pos[gv] += (wG * dl) * dir
        vs.pos[endI] -= (wV * dl) * dir

proc solveAdhesionFibers(s: CholeSim, invH2, h: float64) =
  ## Fung/HGO nonlinear J-curve viscoelastic fascia solver + live 3-node elastic cobweb mesh.
  for fi in 0 ..< s.fibers.len:
    template f: AdhesionFiber = s.fibers[fi]
    let pa = s.fiberPos(f.aKind, f.aVessel, f.aIdx)
    let pb = s.fiberPos(f.bKind, f.bVessel, f.bIdx)
    if not f.intact:
      if fi < s.fascia.strands.len:
        s.fascia.strands[fi].pa = pa
        s.fascia.strands[fi].pb = pb
      continue
    let wa = s.fiberInvMass(f.aKind, f.aVessel, f.aIdx)
    let wb = s.fiberInvMass(f.bKind, f.bVessel, f.bIdx)
    let (ruptured, corrA, corrB) = s.fascia.strands[fi].nonlinearJCurveStep(pa, pb, wa, wb, invH2, h)
    if ruptured:
      f.intact = false
      s.fascia.ruptureStrand(fi)
      if f.kind == fkLiverBed: inc s.tissueTears
      continue
    if wa > 0.0:
      if f.aKind == epTissue: s.fem.pos[f.aIdx] += corrA
      else: s.vessels[f.aVessel].pos[f.aIdx] += corrA
    if wb > 0.0:
      if f.bKind == epTissue: s.fem.pos[f.bIdx] += corrB
      else: s.vessels[f.bVessel].pos[f.bIdx] += corrB
  s.fascia.solveInteriorWeb(invH2)

proc updateFluidLeaks(s: CholeSim, h: float64) =
  let artPulse =
    if s.phys.enabled: 0.55 + 1.15 * s.phys.evalArteryPulse(s.simTime, 0.015)
    else: 1.0 + 0.45 * sin(2.0 * PI * 1.25 * s.simTime)

  for vid in [vCysticDuct, vCysticArtery]:
    template vs: Vessel = s.vessels[vid]
    if vs.cutSegIdx < 0: continue
    let kind = if vid == vCysticArtery: dkBlood else: dkBile
    let species = if vid == vCysticArtery: fsBlood else: fsBile
    let pulse = if kind == dkBlood: artPulse else: 0.7

    proc emit(nodeIdx, dirSign: int, rateMlS: float64) =
      let dvol = rateMlS * pulse * h
      if kind == dkBlood: s.bloodLossMl += dvol else: s.bileLeakMl += dvol
      let p = s.vessels[vid].pos[nodeIdx]
      # Pool leaked blood/bile into the 2.5D shallow-water subhepatic fossa basin
      s.fluid.addFluidVolume(p, dvol, species, spreadRadiusM = 0.0052, radialKick = 0.35e-6 * pulse)
      if kind == dkBlood and rateMlS >= 3.0:
        # High-pressure proximal arterial jet sprays fine crimson droplets toward the laparoscope lens
        s.lensSplatter = min(1.0, s.lensSplatter + 0.14 * pulse * h)
      if s.droplets.len < 260 and s.rand01() < (if kind == dkBlood: 0.35 else: 0.22):
        var tang = vec3(float64(dirSign), 0.0, 0.2)
        if dirSign > 0 and nodeIdx > 0: tang = p - s.vessels[vid].pos[nodeIdx - 1]
        elif dirSign < 0 and nodeIdx + 1 < s.vessels[vid].pos.len: tang = p - s.vessels[vid].pos[nodeIdx + 1]
        let tn = norm(tang)
        if tn > 1e-6: tang = tang / tn
        let speed = (if kind == dkBlood: 0.15 else: 0.055) * pulse
        let spray =
          if kind == dkBlood: vec3(0.025 * float64(dirSign), -0.035, 0.065)
          else: vec3(0.015 * float64(dirSign), -0.02, 0.025)
        let jit = vec3((s.rand01() - 0.5) * 0.045, (s.rand01() - 0.5) * 0.045, (s.rand01() - 0.35) * 0.04)
        s.droplets.add(FluidDroplet(kind: kind, pos: p, vel: tang * speed + spray + jit))
        depositFemStain(s.fem, p, 0.014, 0.14'f32, isBile = (kind == dkBile))

    if vs.proxLeaking: emit(vs.cutSegIdx, 1, if kind == dkBlood: 4.5 else: 1.8)
    if vs.distLeaking: emit(vs.cutSegIdx + 1, -1, if kind == dkBlood: 1.2 else: 1.4)

  # Active parenchymal liver-bed / gallbladder tissue bleeders (pulsatile + thermally coagulable!)
  for bi in 0 ..< s.nBleeders:
    template bl: TissueBleeder = s.bleeders[bi]
    if not bl.active: continue
    let effRate = bl.rateMlS * clamp(1.0 - bl.coagProgress, 0.0, 1.0)
    if effRate <= 1e-5:
      bl.active = false
      continue
    let pulse = if bl.pulsatile: artPulse else: 0.85
    let dvol = effRate * pulse * h
    let p = s.fem.pos[bl.femVert]
    if bl.isBile:
      s.bileLeakMl += dvol
      s.fluid.addFluidVolume(p + vec3(0.0, -0.008, 0.0), dvol, fsBile, spreadRadiusM = 0.0055, radialKick = 0.20e-6)
    else:
      s.bloodLossMl += dvol
      s.fluid.addFluidVolume(p + vec3(0.0, -0.008, 0.0), dvol, fsBlood, spreadRadiusM = 0.0058, radialKick = 0.30e-6 * pulse)
    if s.droplets.len < 260 and s.rand01() < clamp(0.18 + 0.10 * effRate, 0.10, 0.42):
      let dk = if bl.isBile: dkBile else: dkBlood
      let jet = vec3((s.rand01() - 0.5) * 0.045, -0.055 - 0.035 * pulse, 0.030 + 0.040 * pulse)
      s.droplets.add(FluidDroplet(kind: dk, pos: p + vec3(0.0, -0.0018, 0.0), vel: jet))
      depositFemStain(s.fem, p, 0.011, 0.08'f32, isBile = bl.isBile)

  for dr in s.droplets.mitems:
    if dr.kind == dkSmoke:
      dr.vel = (dr.vel + vec3(0.0, -0.015, 0.065) * h) * 0.992
      dr.pos += dr.vel * h
      dr.age += h * 1.4
    elif dr.kind == dkSaline:
      dr.vel += s.params.gravity * h
      dr.pos += dr.vel * h
      dr.age += h * 3.8
      if dr.pos.z < 0.008: dr.age = 2.5
    else:
      dr.vel += s.params.gravity * h
      dr.pos += dr.vel * h
      dr.age += h
      if dr.age < 0.45 and s.rand01() < 0.04:
        depositFemStain(s.fem, dr.pos, 0.010, 0.07'f32, isBile = (dr.kind == dkBile))
      if dr.pos.z < 0.002: (dr.pos.z = 0.002; dr.vel *= 0.3)
  s.droplets.keepItIf(it.age <= 2.0)

proc stepImpl(s: CholeSim, nFrames: int) =
  let h = s.params.dt / float64(s.params.substeps)
  let invH = 1.0 / h; let invH2 = invH * invH
  let invSub = 1.0 / float64(s.params.substeps)
  let emptyExcl: array[0, int32] = []

  for _ in 0 ..< nFrames:
    let prevBroken = s.fem.brokenTets
    let prevTips = [s.inst[0].tipWorld(), s.inst[1].tipWorld()]
    for a in 0..1:
      template d: Instrument = s.inst[a]
      d.force = Vec3Zero; d.torque = Vec3Zero; d.pinchForce = 0.0
      d.prevEffJawAngle = d.effJawAngle
      d.arm.beginFrameDvrk(d.targetPos, d.targetQuat, d.cmdJawAngle)
    s.maxGbStress = 0.0
    var frameClash = false

    for sub in 0 ..< s.params.substeps:
      let frac = float64(sub + 1) / float64(s.params.substeps)
      var geoms: array[2, JawGeometry]
      var subRep: array[2, ContactReport]

      for a in 0..1:
        template d: Instrument = s.inst[a]
        d.prevPos = d.pos; d.prevQuat = d.quat; d.prevJawAngle = d.jawAngle
        d.arm.stepDvrkSubstep(h, frac)
        d.pos = d.arm.truePos
        d.quat = d.arm.trueQuat
        let cmdNow = d.arm.trueJaw
        let prof = toolProfile(a, d.toolMode, d.jawLength, d.shaftLength)

        if a == 0:
          let gProbe = buildJawGeometry(d.pos, d.prevPos, d.quat, d.prevQuat, d.jawAngle, d.prevJawAngle, prof, shaftDir = d.arm.shaftDir, prevShaftDir = d.arm.prevShaftDir)
          discard d.grasp.acquirePinchGrasp(s.fem, gProbe, cmdNow, preferredOrganId = int32(orgGallbladder))
          d.grasp.beginSubstepPinchGrasp(cmdNow, prof)
          d.jawAngle = d.grasp.actualJawAngle
          d.grasp.collectGraspedVerts(d.graspExclVerts)
        else:
          d.jawAngle = clamp(cmdNow, 0.0, 1.0)
          d.graspExclVerts.setLen(0)

        geoms[a] = buildJawGeometry(d.pos, d.prevPos, d.quat, d.prevQuat, d.jawAngle, d.prevJawAngle, prof, shaftDir = d.arm.shaftDir, prevShaftDir = d.arm.prevShaftDir)

      for v in 0 ..< s.fem.pos.len:
        s.fem.prevPos[v] = s.fem.pos[v]
        if s.fem.invMass[v] <= 0.0: continue
        s.fem.vel[v] += s.params.gravity * h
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

      if s.phys.enabled:
        s.phys.updatePhysiologyStep(s.simTime + h, axisScale = vec3(0.35, -0.55, -1.0))
        s.fem.applyRespToFemAnchors(s.phys)
        for vid in VesselId:
          template vs: Vessel = s.vessels[vid]
          applyRespToVesselAnchors(vs.pos, vs.restPos, vs.invMass, s.phys)
        # Intact cystic artery systolic pulsation (strictly arterial — ducts/CBD never pulsate!)
        block:
          template art: Vessel = s.vessels[vCysticArtery]
          var perfUpTo = art.pos.len - 1
          for i in 1 ..< art.pos.len:
            if art.segCut[i - 1] or art.nodeClipped[i - 1]:
              perfUpTo = i - 1
              break
          applyArteryPulsation(art.pos, art.invMass, s.phys, s.simTime + h, h, perfUpTo)

      s.fascia.predictNodes(s.params.gravity, h)

      var subGraspF = Vec3Zero
      for iter in 0 ..< s.params.solverIters:
        s.fem.solveNeoHookean(invH2, allowFracture = (s.simTime > 0.08 and iter == s.params.solverIters - 1))
        s.solveVessels(invH2)
        s.solveAdhesionFibers(invH2, h)

        # High-fidelity bilateral jaw pinch grasp on left arm
        s.inst[0].grasp.solvePinchGrasp(s.fem, geoms[0], invH2, subRep[0], subGraspF)

        if iter == s.params.solverIters - 1:
          # Organ-organ & vessel-organ deformable contact (720 Hz substep cadence)
          solveOrganOrganContact(s.fem, int32(orgGallbladder), int32(orgLiver), pad = 0.0004)
          for vid in VesselId:
            template vs: Vessel = s.vessels[vid]
            solveVesselOrganContact(vs.pos, vs.prevPos, vs.invMass, vs.radius, s.fem, int32(orgLiver))

          # Articulated 3-capsule tool <-> FEM, tool <-> vessel & tool <-> elastic cobweb fascia contact
          solveJawFemContact(s.fem, geoms[0], invH2, s.inst[0].graspExclVerts, subRep[0])
          solveJawFemContact(s.fem, geoms[1], invH2, emptyExcl, subRep[1])
          for vid in VesselId:
            template vs: Vessel = s.vessels[vid]
            solveJawVesselContact(vs.pos, vs.prevPos, vs.invMass, vs.segCut, vs.radius, geoms[0], invH2, ord(vid), subRep[0])
            solveJawVesselContact(vs.pos, vs.prevPos, vs.invMass, vs.segCut, vs.radius, geoms[1], invH2, ord(vid), subRep[1])
          s.fascia.solveToolContact(geoms[0], subRep[0])
          s.fascia.solveToolContact(geoms[1], subRep[1])

          # tool-tool metallic capsule collision
          let preClash0 = s.inst[0].pos
          let preClash1 = s.inst[1].pos
          let clashPen = solveToolToolContact(geoms[0], geoms[1], s.inst[0].pos, s.inst[1].pos, subRep[0], subRep[1])
          if clashPen > 0.0:
            if clashPen > 0.0003: frameClash = true
            s.inst[0].arm.applyClashShift(s.inst[0].pos - preClash0)
            s.inst[1].arm.applyClashShift(s.inst[1].pos - preClash1)
            for a in 0..1:
              let prof = toolProfile(a, s.inst[a].toolMode, s.inst[a].jawLength, s.inst[a].shaftLength)
              geoms[a] = buildJawGeometry(s.inst[a].pos, s.inst[a].prevPos, s.inst[a].quat, s.inst[a].prevQuat, s.inst[a].jawAngle, s.inst[a].prevJawAngle, prof, shaftDir = s.inst[a].arm.shaftDir, prevShaftDir = s.inst[a].arm.prevShaftDir)

      # finalize coulomb jaw slip, tip pull-out, and serosal tear
      let cmdNow0 = s.inst[0].arm.trueJaw
      s.inst[0].grasp.finalizeSubstepPinchGrasp(
        s.fem, geoms[0], cmdNow0, invH2, subGraspF, s.params.gbTearForce,
        subRep[0], s.maxGbStress, s.tissueTears,
      )
      s.inst[0].jawAngle = s.inst[0].grasp.actualJawAngle

      # accumulate bilateral wrenches & contact telemetry
      for a in 0..1:
        s.inst[a].lastGeom = geoms[a]
        s.inst[a].force += subRep[a].force * invSub
        s.inst[a].torque += subRep[a].torque * invSub
        s.inst[a].pinchForce = max(s.inst[a].pinchForce, subRep[a].pinchForce)
        s.liverPeakStress = max(s.liverPeakStress, subRep[a].organStress[ord(orgLiver)])
        s.maxGbStress = max(s.maxGbStress, subRep[a].organStress[ord(orgGallbladder)])
        # blunt crush or closing clip-applier/scissors onto protected common bile duct injures it
        if subRep[a].vesselStress[ord(vCbd)] > 4.5 or
           (a == 1 and s.inst[1].toolMode in {tmClipApplier, tmScissors} and s.inst[1].arm.trueJaw < 0.35 and subRep[1].vesselStress[ord(vCbd)] > 0.10):
          s.cbdInjured = true

      let velScale = invH * s.params.damping
      for v in 0 ..< s.fem.pos.len:
        s.fem.vel[v] = if s.fem.invMass[v] <= 0.0: Vec3Zero else: (s.fem.pos[v] - s.fem.prevPos[v]) * velScale
      for vid in VesselId:
        template vs: Vessel = s.vessels[vid]
        for i in 0 ..< vs.pos.len:
          vs.vel[i] = if vs.invMass[i] <= 0.0: Vec3Zero else: (vs.pos[i] - vs.prevPos[i]) * velScale
      s.fascia.finalizeNodes(invH)

      s.simTime += h
      s.updateFluidLeaks(h)

    # update physical jaw squeeze latch from cable-actuated jaw angle before tool actions
    for a in 0..1:
      s.inst[a].effJawAngle = s.inst[a].arm.trueJaw
    block:
      template dr: Instrument = s.inst[1]
      if dr.effJawAngle > 0.50:
        dr.toolFired = false; dr.squeezeFrames = 0
        dr.wasOpenBeforeClose = true
      elif dr.effJawAngle < 0.35:
        inc dr.squeezeFrames
      else:
        dr.squeezeFrames = 0

    # geometric right-hand tool actions run once per frame after velocity update (preserves cut recoil & full impulsive wrench)
    var actRep: ContactReport
    s.executeRightToolAction(s.inst[1].lastGeom, actRep)
    s.inst[1].force += actRep.force; s.inst[1].torque += actRep.torque
    s.inst[1].pinchForce = max(s.inst[1].pinchForce, actRep.pinchForce)

    # volumetric bioheat diffusion, Arrhenius damage, tet ablation/fracture & thermal hemostasis!
    let (pkT, abMask) = s.fem.stepFemThermal(
      s.params.dt, ablateGroupMask = (1'u32 shl uint32(orgLiver)) or (1'u32 shl uint32(orgGallbladder)),
    )
    s.peakTissueTemp = max(s.peakTissueTemp, float64(pkT))
    let tipNow = s.inst[1].tipWorld()
    # Thermal coagulation hemostasis window (62-112 C seals active parenchymal bleeders without ablation!)
    for bi in 0 ..< s.nBleeders:
      template bl: TissueBleeder = s.bleeders[bi]
      if not bl.active or bl.isBile: continue
      let tC = float64(s.fem.temp[bl.femVert])
      if tC >= 60.0:
        let rate = clamp((tC - 56.0) / 26.0, 0.15, 2.6) * 2.2
        bl.coagProgress = min(1.0, bl.coagProgress + rate * s.params.dt)
        if bl.coagProgress >= 1.0:
          bl.active = false
          inc s.hemostasisCount
    for (gid, isBile, dVol, dk) in [(orgGallbladder, true, 0.35, dkBile), (orgLiver, false, 0.25, dkBlood)]:
      if (abMask and (1'u32 shl uint32(gid))) != 0'u32:
        if isBile: s.bileLeakMl += dVol else: s.bloodLossMl += dVol
        s.fluid.addFluidVolume(tipNow, dVol, (if isBile: fsBile else: fsBlood), spreadRadiusM = 0.006)
        inc s.thermalInjuries
        depositFemStain(s.fem, tipNow, 0.012, 0.28'f32, isBile = isBile)
        for _ in 0..3:
          if s.droplets.len < 260:
            s.droplets.add(FluidDroplet(kind: dk, pos: tipNow, vel: vec3((s.rand01() - 0.5) * 0.05, -0.03, 0.03)))
        if not isBile:
          let lv = s.nearestVisceralFemVert(int32(orgLiver), tipNow)
          if lv >= 0'i32: s.spawnTissueBleeder(lv, int32(orgLiver), rateMlS = 1.6, pulsatile = true, isBile = false)
    if s.fem.brokenTets > prevBroken and abMask == 0'u32: s.tissueTears += int(s.fem.brokenTets - prevBroken)
    s.fem.refreshTopologyIfDirty()
    # Advance 2.5D shallow-water fluid pool + tool ripples (zero-cost skip when dry!)
    s.fluid.baseOffset = s.cavityOff + s.phys.curRespDisp
    if s.fluid.active:
      for a in 0..1:
        s.fluid.stirWithTool(s.inst[a].tipWorld(), prevTips[a], s.params.dt)
      s.fluid.stepShallowWater(s.params.dt, s.params.gravity, nSubsteps = 4)
    s.smokeLevel = max(0.0, s.smokeLevel - 0.55 * s.params.dt)

    if frameClash: inc s.toolCollisions
    for a in 0..1:
      s.inst[a].arm.feedbackDvrkWrench(s.inst[a].force, s.inst[a].torque, s.params.dt)
      s.inst[a].prevCmdJawAngle = s.inst[a].cmdJawAngle

func gbCurrentCom(s: CholeSim): Vec3 =
  if s.gbVertIndices.len == 0: return Vec3Zero
  for v in s.gbVertIndices: result += s.fem.pos[v]
  result = result / float64(s.gbVertIndices.len)

# Python exports via nimpy

defineHandlePool(CholeSim, sims, freeHandles)

proc create_sim(): int {.exportpy.} =
  let sim = CholeSim(
    params: defaultParams(), rngState: 1337'u32,
    optics: defaultOpticsParams(),
    appearance: defaultAppearanceParams(),
    phys: defaultPhysiologyParams(),
  )
  for a in 0..1: sim.inst[a] = defaultInstrument(a)
  allocHandle(sim)

proc destroy_sim(h: int) {.exportpy.} = releaseHandle(h)

proc set_optics_config(h: int, enabled: bool, rngSeed: int, cfg: openArray[float64]) {.exportpy.} =
  let s = sims[h]
  s.optics.applyOpticsConfig(enabled, rngSeed, cfg)
  s.fb.opticsScratch.resetOpticsRuntime()

proc set_appearance_config(h: int, mode: int, rngSeed: int, cfg: openArray[float64]) {.exportpy.} =
  sims[h].appearance.applyAppearanceConfig(mode, rngSeed, cfg)

proc set_physiology_config(h: int, enabled: bool, rngSeed: int, cfg: openArray[float64]) {.exportpy.} =
  sims[h].phys.applyPhysiologyConfig(enabled, rngSeed, cfg)

proc get_physiology_state(h: int): array[PhysiologyStateLen, float64] {.exportpy.} =
  let s = sims[h]
  packPhysiologyState(s.phys, s.simTime)

proc set_arm_config(
  h, arm: int, rcmEnabled: bool, latencySteps, rngSeed: int, cfg: openArray[float64],
) {.exportpy.} =
  let s = sims[h]
  if arm < 0 or arm > 1: return
  s.inst[arm].arm.applyDvrkConfig(rcmEnabled, latencySteps, rngSeed, cfg)
  s.armConfigured[arm] = true

proc get_arm_state(h, arm: int): array[DvrkStateLen, float64] {.exportpy.} =
  packDvrkState(sims[h].inst[arm].arm)

proc set_params(h: int, dt: float64, substeps, solverIters: int, gx, gy, gz, gbTearForce: float64) {.exportpy.} =
  template p: CholeParams = sims[h].params
  p.dt = dt; p.substeps = substeps; p.solverIters = solverIters
  p.gravity = vec3(gx, gy, gz); p.gbTearForce = gbTearForce

proc init_anatomy(h: int, offX, offY, offZ, ductZJit, arteryZJit, gbScale: float64, anatomyVariant: int = 0) {.exportpy.} =
  sims[h].initAnatomyImpl(offX, offY, offZ, ductZJit, arteryZJit, gbScale, anatomyVariant)

proc set_instrument_instant(h, arm: int, px, py, pz, qx, qy, qz, qw, jaw: float64, toolMode: int) {.exportpy.} =
  template d: Instrument = sims[h].inst[arm]
  let p = vec3(px, py, pz); let q = qNorm(Quat(x: qx, y: qy, z: qz, w: qw))
  let j = clamp(jaw, 0.0, 1.0)
  d.arm.resetDvrkInstant(p, q, j)
  d.pos = d.arm.truePos; d.prevPos = d.arm.truePos; d.targetPos = d.arm.truePos
  d.quat = d.arm.trueQuat; d.prevQuat = d.arm.trueQuat; d.targetQuat = d.arm.trueQuat
  d.cmdJawAngle = d.arm.trueJaw; d.prevCmdJawAngle = d.arm.trueJaw
  d.jawAngle = d.arm.trueJaw; d.prevJawAngle = d.arm.trueJaw
  d.effJawAngle = d.arm.trueJaw; d.prevEffJawAngle = d.arm.trueJaw
  d.toolMode = ToolMode(clamp(toolMode, 0, 4))
  d.toolFired = false; d.squeezeFrames = 0
  d.wasOpenBeforeClose = d.arm.trueJaw > 0.45
  d.grasp.resetPinchGrasp(d.arm.trueJaw)
  d.graspExclVerts.setLen(0)
  let prof = toolProfile(arm, d.toolMode, d.jawLength, d.shaftLength)
  d.lastGeom = buildJawGeometry(d.pos, d.pos, d.quat, d.quat, d.jawAngle, d.jawAngle, prof, shaftDir = d.arm.shaftDir, prevShaftDir = d.arm.shaftDir)

proc set_instrument_target(h, arm: int, px, py, pz, qx, qy, qz, qw, jaw: float64, toolMode: int) {.exportpy.} =
  let s = sims[h]
  template d: Instrument = s.inst[arm]
  d.targetPos = vec3(px, py, pz)
  d.targetQuat = qNorm(Quat(x: qx, y: qy, z: qz, w: qw))
  d.cmdJawAngle = clamp(jaw, 0.0, 1.0)
  if arm == 1:
    let tm = ToolMode(clamp(toolMode, 0, 4))
    if d.toolMode != tm:
      d.toolMode = tm; d.toolFired = false; d.squeezeFrames = 0
      d.wasOpenBeforeClose = d.cmdJawAngle > 0.45
      d.arm.snapJaw(d.cmdJawAngle)
      d.effJawAngle = d.cmdJawAngle; d.prevEffJawAngle = d.cmdJawAngle
      d.jawAngle = d.cmdJawAngle; d.prevJawAngle = d.cmdJawAngle

proc step(h, nFrames: int) {.exportpy.} = sims[h].stepImpl(nFrames)

proc get_tissue_mesh(h: int): (seq[float64], seq[int32], seq[int32], seq[int32]) {.exportpy.} =
  let s = sims[h]
  var tris = newSeqUninit[int32](s.fem.surfTris.len * 3)
  var tOrg = newSeqUninit[int32](s.fem.surfTris.len)
  for i, tr in s.fem.surfTris:
    tris[3 * i + 0] = tr.idx[0]; tris[3 * i + 1] = tr.idx[1]; tris[3 * i + 2] = tr.idx[2]
    tOrg[i] = tr.groupId
  (packVec3s(s.fem.pos), s.fem.groupId, tris, tOrg)

proc get_vessel(h, vid: int): (seq[float64], seq[int32], seq[int32], float64) {.exportpy.} =
  template vs: Vessel = sims[h].vessels[VesselId(vid)]
  var segCut = newSeqUninit[int32](vs.segCut.len)
  for i, c in vs.segCut: segCut[i] = ord(c).int32
  var clipped = newSeqUninit[int32](vs.nodeClipped.len)
  for i, c in vs.nodeClipped: clipped[i] = ord(c).int32
  (packVec3s(vs.pos), segCut, clipped, vs.radius)

proc get_clips(h: int): (seq[float64], seq[float64], seq[int32], seq[int32]) {.exportpy.} =
  let s = sims[h]; let nc = s.clips.len
  var pos = newSeqUninit[float64](nc * 3)
  var axis = newSeqUninit[float64](nc * 3)
  var vid = newSeqUninit[int32](nc)
  var nidx = newSeqUninit[int32](nc)
  for i, c in s.clips:
    let p = s.vessels[c.vesselId].pos[c.nodeIdx]
    pos[3 * i + 0] = p.x; pos[3 * i + 1] = p.y; pos[3 * i + 2] = p.z
    axis[3 * i + 0] = c.axis.x; axis[3 * i + 1] = c.axis.y; axis[3 * i + 2] = c.axis.z
    vid[i] = ord(c.vesselId).int32; nidx[i] = c.nodeIdx.int32
  (pos, axis, vid, nidx)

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

proc get_instrument(h, arm: int): (array[20, float64], int32, int32) {.exportpy.} =
  template d: Instrument = sims[h].inst[arm]
  let tip = d.tipWorld(); let back = d.shaftBackWorld()
  let hasGrasp = d.grasp.active and d.grasp.organId == int32(orgGallbladder)
  ([
    d.pos.x, d.pos.y, d.pos.z, d.quat.x, d.quat.y, d.quat.z, d.quat.w,
    tip.x, tip.y, tip.z, back.x, back.y, back.z,
    d.force.x, d.force.y, d.force.z, d.torque.x, d.torque.y, d.torque.z, d.jawAngle,
  ], ord(d.toolMode).int32, ord(hasGrasp).int32)

proc get_jaw_state(h, arm: int): (array[16, float64], array[3, int32]) {.exportpy.} =
  template d: Instrument = sims[h].inst[arm]
  packJawState(d.lastGeom, d.grasp, d.pinchForce)

proc get_gb_com(h: int): array[6, float64] {.exportpy.} =
  let s = sims[h]; let c = s.gbCurrentCom()
  var nk = Vec3Zero
  if s.gbNeckVerts.len > 0:
    for v in s.gbNeckVerts: nk += s.fem.pos[v]
    nk = nk / float64(s.gbNeckVerts.len)
  [c.x, c.y, c.z, nk.x, nk.y, nk.z]

proc inject_complication(
  h, kind: int, rateMlS, initialPoolMl, splatter: float64,
  tx, ty, tz: float64, useCustomPos: bool,
) {.exportpy.} =
  ## Injects a realistic intraoperative surgical complication (for recovery benchmarks & corrective HLP training):
  ##   kind=0: pulsatile liver-bed parenchymal arteriole bleed (coagulable via L-hook 62-105 C window)
  ##   kind=1: active cystic-artery ooze / unclipped hemorrhage + arterial splatter
  ##   kind=2: gallbladder bile spill / biloma pool
  ##   kind=3: laparoscope blood splatter (cleared via saline irrigation lens-wash)
  let s = sims[h]
  let rate = if rateMlS > 0.0: rateMlS else: 2.6
  case kind
  of 0:
    let tgt = if useCustomPos: vec3(tx, ty, tz) else: vec3(-0.002, 0.014, 0.022) + s.cavityOff
    let lv = s.nearestVisceralFemVert(int32(orgLiver), tgt)
    if lv >= 0'i32:
      s.spawnTissueBleeder(lv, int32(orgLiver), rateMlS = rate, pulsatile = true, isBile = false)
      depositFemStain(s.fem, s.fem.pos[lv], 0.013, 0.35'f32, isBile = false)
    if initialPoolMl > 0.0:
      s.fluid.addFluidVolume(vec3(-0.004, 0.003, 0.012) + s.cavityOff, initialPoolMl, fsBlood, spreadRadiusM = 0.016)
      s.bloodLossMl += initialPoolMl
      s.fluid.stepShallowWater(s.params.dt, s.params.gravity, nSubsteps = 4)
  of 1:
    template art: Vessel = s.vessels[vCysticArtery]
    let cutI = clamp(art.segCut.len div 2, 2, art.segCut.len - 3)
    art.segCut[cutI] = true
    art.cutSegIdx = cutI
    s.recomputeVesselLeaks(vCysticArtery)
    if initialPoolMl > 0.0:
      s.fluid.addFluidVolume(art.pos[cutI], initialPoolMl, fsBlood, spreadRadiusM = 0.015)
      s.bloodLossMl += initialPoolMl
      s.fluid.stepShallowWater(s.params.dt, s.params.gravity, nSubsteps = 4)
  of 2:
    let p = if useCustomPos: vec3(tx, ty, tz) else: s.gbCurrentCom()
    let vol = if initialPoolMl > 0.0: initialPoolMl else: 3.5
    s.fluid.addFluidVolume(p + vec3(-0.010, 0.0, 0.0), vol, fsBile, spreadRadiusM = 0.015)
    s.bileLeakMl += vol
    depositFemStain(s.fem, p, 0.015, 0.35'f32, isBile = true)
    s.fluid.stepShallowWater(s.params.dt, s.params.gravity, nSubsteps = 4)
  of 3:
    s.lensSplatter = clamp(s.lensSplatter + (if splatter > 0.0: splatter else: 0.85), 0.0, 1.0)
  else: discard
  if kind != 3 and splatter > 0.0:
    s.lensSplatter = clamp(s.lensSplatter + splatter, 0.0, 1.0)

proc add_fluid_pool(h: int, wx, wy, wz, volMl: float64, species: int) {.exportpy.} =
  let s = sims[h]
  let sp = FluidSpecies(clamp(species, 0, 2))
  s.fluid.addFluidVolume(vec3(wx, wy, wz), volMl, sp, spreadRadiusM = 0.015)
  s.fluid.stepShallowWater(s.params.dt, s.params.gravity, nSubsteps = 4)

proc get_fluid_state(h: int): array[12, float64] {.exportpy.} =
  ## Packs deepest pool point + primary active bleeder position/coag state for reactive teachers & probes.
  let s = sims[h]
  let dp = s.fluid.sampleDeepestPoolPoint()
  var bFound = 0.0; var bx, by, bz, bCoag, bIsVessel = 0.0
  for i in 0 ..< s.nBleeders:
    if s.bleeders[i].active:
      let p = s.fem.pos[s.bleeders[i].femVert]
      bFound = 1.0; bx = p.x; by = p.y; bz = p.z
      bCoag = s.bleeders[i].coagProgress; bIsVessel = 0.0
      break
  if bFound < 0.5:
    for vid in [vCysticArtery, vCysticDuct]:
      template vs: Vessel = s.vessels[vid]
      if vs.cutSegIdx >= 0 and (vs.proxLeaking or vs.distLeaking):
        let idx = if vs.proxLeaking: max(1, vs.cutSegIdx - 1) else: min(vs.pos.len - 2, vs.cutSegIdx + 2)
        let p = vs.pos[idx]
        bFound = 1.0; bx = p.x; by = p.y; bz = p.z
        bCoag = 0.0; bIsVessel = float64(ord(vid))
        break
  [
    (if dp.found: 1.0 else: 0.0), dp.pos.x, dp.pos.y, dp.pos.z, dp.depthM * 1000.0,
    bFound, bx, by, bz, bCoag, bIsVessel, s.lensSplatter,
  ]

proc get_telemetry(h: int): (array[20, float64], array[26, int32]) {.exportpy.} =
  let s = sims[h]
  var calotIntact, calotTotal, bedIntact, bedTotal, ductClips, arteryClips, activeBleeders: int32
  var activeBleedRate = 0.0
  for f in s.fibers:
    if f.kind == fkCalot: (inc calotTotal; if f.intact: inc calotIntact)
    else: (inc bedTotal; if f.intact: inc bedIntact)
  for c in s.clips:
    if c.vesselId == vCysticDuct: inc ductClips
    elif c.vesselId == vCysticArtery: inc arteryClips
  for i in 0 ..< s.nBleeders:
    if s.bleeders[i].active:
      inc activeBleeders
      activeBleedRate += s.bleeders[i].rateMlS * clamp(1.0 - s.bleeders[i].coagProgress, 0.0, 1.0)
  for vid in [vCysticDuct, vCysticArtery]:
    template vs: Vessel = s.vessels[vid]
    if vs.proxLeaking:
      inc activeBleeders
      activeBleedRate += (if vid == vCysticArtery: 4.5 else: 1.8)
    if vs.distLeaking:
      inc activeBleeders
      activeBleedRate += (if vid == vCysticArtery: 1.2 else: 1.4)

  let com = s.gbCurrentCom()
  let retr = norm(com - s.gbRestCom) * 1000.0
  let extr = max(0.0, com.z - s.gbRestCom.z) * 1000.0 + max(0.0, com.x - s.gbRestCom.x) * 1000.0
  let ductClean = ord(s.vessels[vCysticDuct].cleanlyDivided).int32
  let artClean = ord(s.vessels[vCysticArtery].cleanlyDivided).int32
  let cbdInj = ord(s.cbdInjured).int32
  let leftGbGrasp = ord(s.inst[0].grasp.active and s.inst[0].grasp.organId == int32(orgGallbladder)).int32
  let cleanFinish = s.bloodLossMl < 1e-6 and s.bileLeakMl < 1e-6
  let recoveredFinish =
    activeBleeders == 0'i32 and
    s.fluid.bloodPoolMl < 0.65 and s.fluid.bilePoolMl < 0.45 and
    s.lensSplatter < 0.15 and
    s.bloodLossMl < 25.0 and s.bileLeakMl < 5.0
  let complete = ord(
    ductClean == 1 and artClean == 1 and bedIntact == 0 and cbdInj == 0 and s.thermalInjuries == 0 and
    (cleanFinish or recoveredFinish) and extr >= 14.0
  ).int32
  (
    [
      s.simTime, s.bloodLossMl, s.bileLeakMl, s.maxGbStress, retr, extr,
      s.liverPeakStress, s.inst[0].grasp.slipDistMm, norm(s.inst[1].force),
      s.peakTissueTemp, s.smokeLevel,
      s.fluid.totalVolMl, s.fluid.bloodPoolMl, s.fluid.bilePoolMl, s.fluid.salinePoolMl,
      s.fluid.maxDepthMm, s.fluid.aspiratedBloodMl, s.fluid.irrigatedSalineMl,
      s.lensSplatter, activeBleedRate,
    ],
    [
      calotIntact, calotTotal, bedIntact, bedTotal,
      ductClips, arteryClips,
      ord(s.vessels[vCysticDuct].cutSegIdx >= 0).int32,
      ord(s.vessels[vCysticArtery].cutSegIdx >= 0).int32,
      ductClean, artClean, cbdInj, s.tissueTears.int32,
      leftGbGrasp, ord(s.inst[1].toolMode).int32,
      ord(calotIntact <= 1 and retr >= 3.0).int32, complete,
      s.inst[0].grasp.slipEvents.int32, s.toolCollisions.int32, s.dissectSpreadBreaks.int32,
      s.anatomyVariant, s.fem.brokenTets, s.fem.thermalAblatedTets, s.thermalInjuries.int32,
      activeBleeders, s.hemostasisCount.int32, s.lensWashCount.int32,
    ],
  )

# Native Z-buffered endoscopic rendering

proc renderCholeFrame(s: CholeSim, cam: CamParams, warpDepthSeg = false, refreshSkin = true) =
  s.fb.ensureSize(cam.width, cam.height)
  s.fb.clearEmpty()
  let ap = s.appearance

  # 1. Deformable FEM organs FIRST (early-Z prevents double-shading overdraw on surrounding viscera!)
  let liverMat = ap.styleTissueMat(
    makeTissueMat(
      rgb(144, 46, 50), specPow = 24.0'f32, specGain = 0.34'f32, fresnel = 0.18'f32,
      texAmp = 0.22'f32, texFreq = 210.0'f32, texKind = tkLiver, bumpAmp = 0.28'f32, sss = 0.44'f32,
    ),
    clinicalBase = rgb(124, 44, 48), slot = 0, applySteatosis = true,
  )
  let gbMat = ap.styleTissueMat(
    makeTissueMat(
      rgb(70, 152, 92), specPow = 36.0'f32, specGain = 0.48'f32, fresnel = 0.24'f32,
      texAmp = 0.22'f32, texFreq = 240.0'f32, texKind = tkGallbladder, bumpAmp = 0.30'f32, sss = 0.38'f32,
    ),
    clinicalBase = rgb(174, 152, 138), slot = 1, applyInflam = true,
  )
  let organMats = [liverMat, gbMat]
  let organSegs = [SegOrgan0, SegOrgan1]
  s.fb.drawFemMesh(cam, s.fem, organMats, organSegs, refreshSkin = refreshSkin)

  # 1b. Seamless surrounding viscera (curved hepatic lobes, falciform fold, duodenum, omentum)
  let surroundMats = [
    liverMat,
    ap.styleTissueMat(
      makeTissueMat(
        rgb(186, 114, 120), specPow = 26.0'f32, specGain = 0.34'f32, fresnel = 0.18'f32,
        texAmp = 0.20'f32, texFreq = 210.0'f32, texKind = tkBowel, bumpAmp = 0.26'f32, sss = 0.44'f32,
      ),
      clinicalBase = rgb(178, 120, 118), slot = 2,
    ),
    ap.styleTissueMat(
      makeTissueMat(
        rgb(212, 174, 96), specPow = 26.0'f32, specGain = 0.36'f32, fresnel = 0.16'f32,
        texAmp = 0.24'f32, texFreq = 240.0'f32, texKind = tkFat, bumpAmp = 0.32'f32, sss = 0.36'f32,
      ),
      clinicalBase = ap.drFatCol, slot = 3,
    ),
    ap.styleTissueMat(
      makeTissueMat(
        rgb(228, 212, 198), specPow = 32.0'f32, specGain = 0.40'f32, fresnel = 0.18'f32,
        texAmp = 0.14'f32, texFreq = 240.0'f32, texKind = tkLigament, bumpAmp = 0.20'f32, sss = 0.28'f32,
      ),
      clinicalBase = rgb(216, 198, 184), slot = 3,
    ),
  ]
  s.fb.drawStaticVisMesh(cam, s.surround, surroundMats, SegBackground, offset = s.phys.curRespDisp)

  # 2. Tubular vessels (CBD, Cystic Duct, Cystic Artery) with live intact arterial systolic pulsation!
  let vesselMats = [
    ap.styleTissueMat(
      makeTissueMat(rgb(188, 156, 62), specPow = 28.0'f32, specGain = 0.38'f32, fresnel = 0.20'f32, texAmp = 0.18'f32, texFreq = 260.0'f32, texKind = tkVessel, bumpAmp = 0.18'f32, sss = 0.34'f32),
      clinicalBase = rgb(186, 148, 130), slot = 0, isVessel = true,
    ),
    ap.styleTissueMat(
      makeTissueMat(rgb(142, 206, 76), specPow = 30.0'f32, specGain = 0.40'f32, fresnel = 0.22'f32, texAmp = 0.18'f32, texFreq = 280.0'f32, texKind = tkVessel, bumpAmp = 0.18'f32, sss = 0.36'f32),
      clinicalBase = rgb(194, 154, 140), slot = 1, isVessel = true,
    ),
    ap.styleTissueMat(
      makeTissueMat(rgb(222, 42, 52), specPow = 36.0'f32, specGain = 0.46'f32, fresnel = 0.24'f32, texAmp = 0.16'f32, texFreq = 300.0'f32, texKind = tkVessel, bumpAmp = 0.16'f32, sss = 0.46'f32),
      clinicalBase = rgb(182, 86, 86), slot = 2, isVessel = true,
    ),
  ]
  let vesselSegs = [SegVessel0, SegVessel1, SegVessel2]
  for vid in VesselId:
    template vs: Vessel = s.vessels[vid]
    let baseMat = vesselMats[ord(vid)]
    let vSeg = vesselSegs[ord(vid)]
    let isArtery = vid == vCysticArtery
    var perfused = isArtery
    var arcS = 0.0
    for i in 0 ..< max(0, vs.pos.len - 1):
      let segLen = norm(vs.pos[i + 1] - vs.pos[i])
      if isArtery and i > 0 and (vs.segCut[i - 1] or vs.nodeClipped[i - 1]):
        perfused = false
      if not vs.segCut[i]:
        let clippedSeg = vs.nodeClipped[i] or vs.nodeClipped[i + 1]
        let pinch = if clippedSeg: 0.55 else: 1.0
        let (radScale, blush) =
          if isArtery and perfused and not clippedSeg:
            s.phys.arteryRenderPulse(s.simTime, arcS, true)
          else:
            (1.0, 0.0'f32)
        let vMat = stylePulsingArteryMat(baseMat, blush)
        s.fb.drawCapsule(cam, vs.pos[i], vs.pos[i + 1], vs.radius * pinch * radScale, vMat, vSeg, minPixelRadius = 0.9, uOffset = arcS)
      arcS += segLen

  # 4. Sleek metallic titanium surgical clips
  let clipOkMat = makeMetalMat(
    if ap.clinicalTools: rgb(196, 202, 210) else: rgb(218, 228, 244),
    specPow = 72.0'f32, specGain = 0.88'f32, texKind = tkBrushedMetal, bumpAmp = 0.06'f32, warmEnv = true,
  )
  let clipBadMat =
    if ap.clinicalTools: clipOkMat
    else: makeMetalMat(rgb(255, 110, 90), specPow = 44.0'f32, specGain = 0.60'f32, texKind = tkBrushedMetal, bumpAmp = 0.06'f32, warmEnv = true)
  for c in s.clips:
    let p = s.vessels[c.vesselId].pos[c.nodeIdx]
    let ax = normalized(c.axis, vec3(0.0, 1.0, 0.0))
    let cMat = if c.vesselId == vCbd: clipBadMat else: clipOkMat
    s.fb.drawCapsule(cam, p - ax * 0.0029, p + ax * 0.0029, 0.00085, cMat, SegFastener, minPixelRadius = 1.0)

  # 4b. Opaque dissectible hepatocystic fat & visceral peritoneal sheath + Calot's lymph node of Lund
  # Drawn BEFORE instruments so approaching tools visibly penetrate into the fat veil while burying
  # cystic duct & artery behind opaque visceral adipose until bluntly dissected!
  if ap.drFatOpacity > 0.01'f32:
    s.fb.drawDissectibleFatVeil(
      cam, s.fascia,
      fatCol = ap.drFatCol, peritCol = ap.drPeritCol, nodeCol = ap.drNodeCol,
      opacity = ap.drFatOpacity, thicknessM = ap.drFatThick,
      lundNodeRadM = ap.drNodeRad, anteriorDir = vec3(0.0, -1.0, 0.0),
      segId = SegFiber,
    )

  # 5. Wet glossy fluid droplets (blood, bile & sterile saline lavage)
  let bloodMat = makeTissueMat(rgb(228, 20, 30), specPow = 54.0'f32, specGain = 0.72'f32, fresnel = 0.28'f32, texAmp = 0.0'f32, texKind = tkNone, bumpAmp = 0.0'f32, sss = 0.45'f32)
  let bileMat = makeTissueMat(rgb(198, 218, 40), specPow = 44.0'f32, specGain = 0.58'f32, fresnel = 0.24'f32, texAmp = 0.0'f32, texKind = tkNone, bumpAmp = 0.0'f32, sss = 0.38'f32)
  let salineMat = makeTissueMat(rgb(206, 238, 252), specPow = 76.0'f32, specGain = 0.88'f32, fresnel = 0.34'f32, texAmp = 0.0'f32, texKind = tkNone, bumpAmp = 0.0'f32, sss = 0.15'f32)
  for dr in s.droplets:
    if dr.kind == dkBlood:
      s.fb.drawSphere(cam, dr.pos, 0.0011, bloodMat, SegBlood, minPixelRadius = 1.0)
    elif dr.kind == dkBile:
      s.fb.drawSphere(cam, dr.pos, 0.0011, bileMat, SegBileEnteric, minPixelRadius = 1.0)
    elif dr.kind == dkSaline:
      s.fb.drawSphere(cam, dr.pos, 0.00085, salineMat, SegSmoke, minPixelRadius = 0.75)
  # Active pulsatile tissue bleeders show glistening crimson oozing foci on the parenchymal surface
  for bi in 0 ..< s.nBleeders:
    template bl: TissueBleeder = s.bleeders[bi]
    if not bl.active: continue
    let p = s.fem.pos[bl.femVert] + vec3(0.0, -0.0012, 0.0)
    let rBl = 0.0014 * (0.45 + 0.55 * (1.0 - bl.coagProgress))
    s.fb.drawSphere(cam, p, rBl, (if bl.isBile: bileMat else: bloodMat), (if bl.isBile: SegBileEnteric else: SegBlood), minPixelRadius = 1.1)

  # 6. Articulated 3-capsule bimanual instruments (brushed steel + serrated jaws + L-hook + suction-irrigator)
  for a in 0..1:
    template d: Instrument = s.inst[a]
    let (tbCollar, tbJaw, tVar) =
      if a == 0: (rgb(56, 148, 245), rgb(202, 218, 236), 0)
      else:
        case d.toolMode
        of tmDissector: (rgb(242, 178, 48), rgb(224, 208, 178), 1)
        of tmClipApplier: (rgb(44, 212, 236), rgb(210, 236, 248), 2)
        of tmScissors: (rgb(238, 68, 138), rgb(236, 238, 246), 3)
        of tmHookCautery: (rgb(255, 148, 32), rgb(228, 214, 186), 2)
        of tmSuctionIrrigator: (rgb(34, 198, 168), rgb(212, 224, 236), 1)
    let (collarCol, jawCol) = ap.styleToolColors(tbCollar, tbJaw, tVar)
    let segId = if a == 0: SegToolLeft else: SegToolRight
    if a == 1 and d.toolMode == tmHookCautery:
      s.fb.drawDiathermyHook(cam, d.lastGeom, collarCol, jawCol, segId, energized = s.cauteryActive, warmEnv = true)
    elif a == 1 and d.toolMode == tmSuctionIrrigator:
      s.fb.drawSuctionIrrigator(
        cam, d.lastGeom, collarCol, segId,
        suctionStrength = float32(s.suctionStrength),
        irrigateStrength = float32(s.irrigateStrength),
        warmEnv = true,
      )
    else:
      s.fb.drawInstrument(cam, d.lastGeom, collarCol, jawCol, segId, warmEnv = true)
    if a == 1 and d.toolMode == tmClipApplier and d.jawAngle > 0.35:
      s.fb.drawCapsule(cam, d.lastGeom.uTip, d.lastGeom.lTip, 0.00055, clipOkMat, SegFastener, minPixelRadius = 0.8)

  s.fb.fillPeritonealCavity(cam, vec3(0.0, -0.024, 0.032) + s.cavityOff + s.phys.curRespDisp)
  # 2.5D Beer-Lambert shallow-water blood/bile/saline pool (Z-tested against opaque organs, vessels & tools!)
  if s.fluid.active:
    s.fb.drawFluidBasin(cam, s.fluid, simTime = s.simTime)
  # Translucent AAA cobweb areolar fascia & cystic-plate "angel-hair" serosa (Z-tested against all opaque geometry!)
  s.fb.drawFasciaWeb(
    cam, s.fascia,
    windowCol = if ap.isClinical(): ap.drPeritCol else: rgb(246, 230, 226),
    serosalCol = if ap.isClinical(): lerpRgb(ap.drPeritCol, ap.drFatCol, 0.35'f32) else: rgb(240, 218, 204),
    isFattyWindow = ap.isClinical(),
    segId = SegFiber,
  )
  for dr in s.droplets:
    if dr.kind == dkSmoke:
      let a = float32(clamp(0.42 * (1.0 - dr.age * 0.5), 0.04, 0.42))
      s.fb.drawAlphaSphere(cam, dr.pos, 0.0028 + 0.0035 * dr.age, rgb(212, 218, 226), a, SegSmoke)
  s.fb.applyOptics(
    cam, s.optics,
    smokeHazeBoost = float32(clamp(s.smokeLevel * 0.38, 0.0, 0.36)),
    warmCavity = true, warpDepthSeg = warpDepthSeg,
    dynSplatter = float32(s.lensSplatter),
  )

proc render_camera(
  h: int, ex, ey, ez, tx, ty, tz, ux, uy, uz, fovDeg: float64,
  width, height: int, includeDepthSeg: bool,
): (seq[byte], seq[byte], seq[byte]) {.exportpy.} =
  let s = sims[h]
  let cam = makeCam(vec3(ex, ey, ez), vec3(tx, ty, tz), vec3(ux, uy, uz), fovDeg, width, height)
  s.renderCholeFrame(cam, warpDepthSeg = includeDepthSeg)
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
    s.renderCholeFrame(cam, warpDepthSeg = includeDepthSeg, refreshSkin = (k == 0))
    s.fb.appendFrame(includeDepthSeg, outRgb, outDepth, outSeg)
  (outRgb, outDepth, outSeg)
