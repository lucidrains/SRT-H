## XPBD Laparoscopic Ventral / Incisional Hernia Repair (IPOM-Plus) physics & rendering core.
## Features:
## - Deformable two-hemifascia Neo-Hookean FEM anterior abdominal wall with a real physically open
##   midline oval ventral/incisional fascial hernia defect that cinches shut under XPBD suture tension
## - Adherent deformable small bowel loop (jejunum/ileum) & greater omentum tethered by 8 tearable
##   adhesions with zero-enterotomy detection (bowel perforation -> yellow-green enteric fluid leak)
## - Bilateral rectus-sheath Superior/Inferior Epigastric vessels (tacking/laceration -> arterial bleed)
## - 3 intracorporeal primary midline fascial closure stitches ("Plus") placed with a curved surgical
##   needle driver, physically approximating the left & right fascial edges across the midline
## - Deformable XPBD Composite Anti-Adhesive Barrier Mesh (ClothMesh) staged folded laterally,
##   bimanually unfurled over the closed defect, and secured with a 6-tack Double Crown (2 inner + 4 outer)
## - 4 switchable right-hand surgical tools: Maryland Dissector, Cold Scissors, Needle Driver, Helical Tacker
## Imported from Python via `nimporter_plus` + `nimpy`.

import std/[math, sequtils]
import nimpy
import ./[math3d, fem, contact, cloth, dvrk, optics, cavity, fluid, render, appearance, physiology]

type
  ToolMode = enum
    tmDissector = 0, tmScissors = 1, tmNeedleDriver = 2, tmTacker = 3, tmSuctionIrrigator = 4

  VesselId = enum
    vLeftEpigastric = 0, vRightEpigastric = 1

  OrganId = enum
    orgWall = 0, orgBowel = 1, orgOmentum = 2

  Vessel = object
    radius, stretchCompliance, bendCompliance: float64
    pos, prevPos, restPos, vel: seq[Vec3]
    invMass, restLen: seq[float64]
    bleeding: bool
    bleedNodeIdx: int

  AdhesionFiber = object
    viscVert, wallVert: int32
    kind: int32 # 0 = bowel-to-wall, 1 = omentum-to-wall
    restLen, compliance, maxStretch: float64
    intact: bool

  FascialStitch = object
    leftVert, rightVert: int32
    initGap, restLen, targetLen, compliance: float64
    leftBitten, rightBitten, placed: bool

  HelicalTack = object
    vertIdx: int32
    pos, normal: Vec3
    isUnsafe: bool
    landmark: int32 # 0=other, 1=InnerL, 2=InnerR, 3=OuterSupL, 4=OuterSupR, 5=OuterInfL, 6=OuterInfR

  FluidDroplet = object
    pos, vel: Vec3
    age: float64
    isEnteric, isSaline: bool

  Instrument = object
    pos, prevPos, targetPos: Vec3
    quat, prevQuat, targetQuat: Quat
    cmdJawAngle, prevCmdJawAngle, jawAngle, prevJawAngle: float64
    jawLength, shaftLength: float64
    toolMode: ToolMode
    squeezeFrames: int
    toolFired, wasOpenBeforeClose, tackerFiring: bool
    femGrasp: PinchGrasp
    clothGrasp: ClothGrasp
    femExclVerts: seq[int32]
    clothExclVerts: seq[int32]
    lastGeom: JawGeometry
    arm: DvrkArm
    effJawAngle, prevEffJawAngle: float64
    force, torque: Vec3
    pinchForce: float64

  VentralParams = object
    dt: float64
    substeps, solverIters: int
    gravity: Vec3
    damping, wallYoung, bowelYoung, omentumYoung, poisson, tissueDensity: float64
    bowelTearForce, minTackSpacing: float64

  VentralSim = ref object
    params: VentralParams
    simTime: float64
    off: Vec3
    defectCenter: Vec3
    defectRx, defectRz: float64
    fem: FemMesh
    leftLipVerts, rightLipVerts: seq[int32]
    bowelVerts, omentumVerts: seq[int32]
    bowelRestCom: Vec3
    mesh: ClothMesh
    externalCloth: bool
    meshTouched, meshBimanualUnfurled: bool
    vessels: array[VesselId, Vessel]
    adhesions: seq[AdhesionFiber]
    stitches: seq[FascialStitch]
    tacks: seq[HelicalTack]
    droplets: seq[FluidDroplet]
    inst: array[2, Instrument]
    armConfigured: array[2, bool]
    bowelInjured, epigastricInjured: bool
    bowelLeakVert: int32
    bowelEverReduced: bool
    tackInnerL, tackInnerR: bool
    tackOuterSupL, tackOuterSupR, tackOuterInfL, tackOuterInfR: bool
    tissueTears, toolCollisions: int
    bloodLossMl, entericLeakMl, maxBowelStress: float64
    rngState: uint32
    optics: OpticsParams
    appearance: AppearanceParams
    phys: PhysiologyParams
    surround: StaticVisMesh
    fluid: FluidBasin
    bleeders: array[MaxBleeders, TissueBleeder]
    nBleeders: int
    suctionStrength, irrigateStrength, lensSplatter: float64
    hemostasisCount, lensWashCount: int
    fb: FrameBuffer

func defaultParams(): VentralParams =
  VentralParams(
    dt: 1.0 / 60.0, substeps: 12, solverIters: 2,
    gravity: vec3(0.0, -0.75, -1.60),
    damping: 0.990,
    wallYoung: 7200.0, bowelYoung: 3400.0, omentumYoung: 2400.0,
    poisson: 0.42, tissueDensity: 1040.0,
    bowelTearForce: 6.2, minTackSpacing: 0.0060,
  )

func toolProfile(arm: int, mode: ToolMode, jawLen, shaftLen: float64): JawProfile =
  if arm == 0:
    return profileGrasper(jawLen, shaftLen)
  case mode
  of tmDissector: profileGrasper(jawLen, shaftLen)
  of tmScissors: profileScissors(jawLen, shaftLen)
  of tmNeedleDriver: profileNeedleDriver(0.0115, shaftLen)
  of tmTacker: profileTacker(0.011, shaftLen)
  of tmSuctionIrrigator: profileSuctionIrrigator(jawLen, shaftLen)

func defaultVentralArm(arm: int): DvrkArm =
  if arm == 0:
    initDvrkArm(vec3(-0.056, -0.110, 0.007), vec3(0.32, 0.92, 0.22), rcmEnabled = true, rngSeed = 8192'u32)
  else:
    initDvrkArm(vec3(0.051, -0.114, 0.015), vec3(-0.28, 0.94, 0.18), rcmEnabled = true, rngSeed = 9192'u32)

func defaultInstrument(arm: int): Instrument =
  let p = vec3(0.0, -0.02, 0.04)
  let prof = toolProfile(arm, tmDissector, 0.013, 0.085)
  var inst = Instrument(
    pos: p, prevPos: p, targetPos: p,
    quat: QuatId, prevQuat: QuatId, targetQuat: QuatId,
    cmdJawAngle: 1.0, prevCmdJawAngle: 1.0, jawAngle: 1.0, prevJawAngle: 1.0,
    effJawAngle: 1.0, prevEffJawAngle: 1.0,
    jawLength: 0.013, shaftLength: 0.085,
    wasOpenBeforeClose: true,
    arm: defaultVentralArm(arm),
    lastGeom: buildJawGeometry(p, p, QuatId, QuatId, 1.0, 1.0, prof),
  )
  inst.arm.resetDvrkInstant(p, QuatId, 1.0)
  inst.femGrasp.resetPinchGrasp(1.0)
  inst.clothGrasp.resetClothGrasp(1.0)
  inst

func defaultVessel(): Vessel =
  Vessel(radius: 0.00145, stretchCompliance: 2.0e-5, bendCompliance: 5.0e-5, bleedNodeIdx: -1)

{.push inline.}
func tipWorld(d: Instrument): Vec3 =
  let jl =
    case d.toolMode
    of tmTacker: 0.011
    of tmNeedleDriver: 0.0115
    else: d.jawLength
  d.pos + qRot(d.quat, vec3(0.0, 0.0, jl))

func needleTipWorld(d: Instrument): Vec3 =
  ## Curved 3/8-circle needle held transversely in the needle driver jaws; returns sharp piercing tip.
  let hold = d.pos + qRot(d.quat, vec3(0.0, 0.0, 0.0110))
  hold + qRot(d.quat, vec3(-0.0032, 0.0052, 0.0036))

func shaftBackWorld(d: Instrument): Vec3 =
  d.pos - d.arm.shaftDir * d.shaftLength

proc rand01(s: VentralSim): float64 =
  s.rngState = s.rngState * 1664525'u32 + 1013904223'u32
  float64(s.rngState and 0x00FFFFFF'u32) / 16777216.0
{.pop.}

proc resetState(s: VentralSim) =
  s.simTime = 0.0
  s.off = Vec3Zero
  s.defectCenter = vec3(0.0, 0.0170, 0.032)
  s.defectRx = 0.0105
  s.defectRz = 0.0135
  s.fem.clear()
  s.leftLipVerts.setLen(0)
  s.rightLipVerts.setLen(0)
  s.bowelVerts.setLen(0)
  s.omentumVerts.setLen(0)
  s.mesh.clear()
  s.meshTouched = false
  s.meshBimanualUnfurled = false
  for v in VesselId: s.vessels[v] = defaultVessel()
  s.adhesions.setLen(0)
  s.stitches.setLen(0)
  s.tacks.setLen(0)
  s.droplets.setLen(0)
  for a in 0..1:
    let savedParams = s.inst[a].arm.params
    let savedSeed = s.inst[a].arm.rngState
    let keepCfg = s.armConfigured[a]
    s.inst[a] = defaultInstrument(a)
    if keepCfg:
      s.inst[a].arm.params = savedParams
      s.inst[a].arm.rngState = savedSeed
      s.inst[a].arm.updatePortBasis()
  s.bowelInjured = false
  s.epigastricInjured = false
  s.bowelLeakVert = -1'i32
  s.bowelEverReduced = false
  s.tackInnerL = false
  s.tackInnerR = false
  s.tackOuterSupL = false
  s.tackOuterSupR = false
  s.tackOuterInfL = false
  s.tackOuterInfR = false
  s.tissueTears = 0
  s.toolCollisions = 0
  s.bloodLossMl = 0.0
  s.entericLeakMl = 0.0
  s.maxBowelStress = 0.0
  s.rngState = 8192'u32
  s.surround.clear()
  s.fluid.clear()
  s.nBleeders = 0
  for i in 0 ..< MaxBleeders: s.bleeders[i] = TissueBleeder()
  s.suctionStrength = 0.0; s.irrigateStrength = 0.0
  s.lensSplatter = 0.0
  s.hemostasisCount = 0; s.lensWashCount = 0
  s.fb.opticsScratch.resetOpticsRuntime()
  s.phys.resetPhysiologyRuntime()

# anatomy generation

proc initAnatomyImpl(s: VentralSim, offX, offY, offZ, defXJit, defZJit, defScale: float64) =
  s.resetState()
  let off = vec3(offX, offY, offZ)
  s.off = off
  let defC = vec3(defXJit, 0.0170, 0.032 + defZJit) + off
  let rx = 0.0102 * defScale
  let rz = 0.0132 * defScale
  s.defectCenter = defC
  s.defectRx = rx
  s.defectRz = rz

  # 1. Two-hemifascia deformable anterior abdominal wall forming a genuine open midline oval defect
  #    Left hemifascia: x in [-0.048, defC.x - notch(z)]; Right hemifascia: x in [defC.x + notch(z), +0.048].
  #    Outer & superior/inferior borders are fixed; medial defect edges (iz in 1..5, ix==edge) are FREE so
  #    intracorporeal primary fascial stitches physically cinch the left and right lips together!
  const (wNx, wNy, wNz) = (4, 1, 6)
  let wallZ0 = 0.004 + off.z
  let wallZLen = 0.056

  proc defectHalfGap(z: float64): float64 =
    let uz = (z - defC.z) / max(rz, 1e-4)
    if abs(uz) >= 1.0: return 0.0005
    rx * sqrt(max(0.0, 1.0 - uz * uz))

  # Left hemifascia slab (ix == wNx is the medial midline / left defect edge!)
  let leftWallBase = s.fem.addKuhnGrid(
    int32(orgWall), wNx, wNy, wNz,
    s.params.wallYoung, s.params.poisson, s.params.tissueDensity, 1e-6,
    proc(fx, fy, fz: float64): Vec3 =
      let z = wallZ0 + fz * wallZLen
      let xMin = -0.048 + off.x
      let xEdge = defC.x - defectHalfGap(z)
      let x = xMin + fx * (xEdge - xMin)
      let ux = (x - off.x) / 0.048
      let arch = 0.0028 * ux * ux
      let rimLift = if fx > 0.85 and abs(z - defC.z) < rz * 1.15: -0.0014 * (1.0 - fy) else: 0.0
      let y = 0.0170 + off.y + fy * 0.011 + arch + rimLift
      vec3(x, y, z),
    proc(ix, iy, iz, nx, ny, nz: int): bool =
      let z = wallZ0 + (float64(iz) / float64(nz)) * wallZLen
      let inDefectZ = abs(z - defC.z) < rz * 1.08
      if ix == 0 or iz == 0 or iz == nz: return true
      if iy == ny and (ix <= nx - 2 or not inDefectZ): return true
      false,
  )

  # Right hemifascia slab (ix == 0 is the medial midline / right defect edge!)
  let rightWallBase = s.fem.addKuhnGrid(
    int32(orgWall), wNx, wNy, wNz,
    s.params.wallYoung, s.params.poisson, s.params.tissueDensity, 1e-6,
    proc(fx, fy, fz: float64): Vec3 =
      let z = wallZ0 + fz * wallZLen
      let xEdge = defC.x + defectHalfGap(z)
      let xMax = 0.048 + off.x
      let x = xEdge + fx * (xMax - xEdge)
      let ux = (x - off.x) / 0.048
      let arch = 0.0028 * ux * ux
      let rimLift = if fx < 0.15 and abs(z - defC.z) < rz * 1.15: -0.0014 * (1.0 - fy) else: 0.0
      let y = 0.0170 + off.y + fy * 0.011 + arch + rimLift
      vec3(x, y, z),
    proc(ix, iy, iz, nx, ny, nz: int): bool =
      let z = wallZ0 + (float64(iz) / float64(nz)) * wallZLen
      let inDefectZ = abs(z - defC.z) < rz * 1.08
      if ix == nx or iz == 0 or iz == nz: return true
      if iy == ny and (ix >= 2 or not inDefectZ): return true
      false,
  )
  let wallEnd = s.fem.pos.len

  # Record paired left/right defect lip vertices along the 3 stitch stations (iz = 2, 3, 4 -> inferior, central, superior)
  let
    ny1 = wNy + 1
    nz1 = wNz + 1
  for iz in [2, 3, 4]:
    let lv = int32(leftWallBase + (wNx * ny1 + 0) * nz1 + iz)
    let rv = int32(rightWallBase + (0 * ny1 + 0) * nz1 + iz)
    s.leftLipVerts.add(lv)
    s.rightLipVerts.add(rv)
    let gap = norm(s.fem.pos[rv] - s.fem.pos[lv])
    s.stitches.add(FascialStitch(
      leftVert: lv, rightVert: rv,
      initGap: gap, restLen: gap, targetLen: 0.0026, compliance: 4.0e-5,
    ))

  # 2. Adherent Small Bowel Loop (jejunum/ileum arching anteriorly up to the midline hernia defect!)
  const (bNx, bNy, bNz) = (6, 2, 2)
  let bowelBase = s.fem.addKuhnGrid(
    int32(orgBowel), bNx, bNy, bNz,
    s.params.bowelYoung, s.params.poisson, s.params.tissueDensity, 1e-6,
    proc(fx, fy, fz: float64): Vec3 =
      let ux = (fx - 0.5) * 2.0 # -1..1
      let uy = (fy - 0.5) * 2.0
      let uz = (fz - 0.5) * 2.0
      let arch = cos(ux * 0.48 * PI)
      let cx = defC.x + ux * 0.024
      let cy = 0.0025 + off.y + arch * 0.0098
      let cz = defC.z - 0.0115 + arch * 0.0075
      let rad = 0.0046 * (0.86 + 0.14 * arch)
      vec3(cx, cy + uy * rad, cz + uz * rad),
    proc(ix, iy, iz, nx, ny, nz: int): bool =
      # Mesenteric root softly anchors only far lateral posterior corners so loop retracts cleanly once lysed
      (ix == 0 or ix == nx) and iy == 0 and iz == 0,
  )
  var bCom = Vec3Zero
  for v in bowelBase ..< s.fem.pos.len:
    s.bowelVerts.add(int32(v))
    bCom += s.fem.pos[v]
  s.bowelRestCom = bCom / max(1.0, float64(s.bowelVerts.len))

  # 3. Greater Omentum Adipose Apron tucked along the superior-left defect margin
  const (oNx, oNy, oNz) = (3, 1, 2)
  let omentBase = s.fem.addKuhnGrid(
    int32(orgOmentum), oNx, oNy, oNz,
    s.params.omentumYoung, s.params.poisson, s.params.tissueDensity, 1e-6,
    proc(fx, fy, fz: float64): Vec3 =
      let ux = (fx - 0.5) * 2.0
      let uy = (fy - 0.5) * 2.0
      let uz = (fz - 0.5) * 2.0
      vec3(
        defC.x - 0.008 + ux * 0.009,
        0.0088 + off.y + uy * 0.0028,
        defC.z + 0.0055 + uz * 0.0048,
      ),
    proc(ix, iy, iz, nx, ny, nz: int): bool = false,
  )
  for v in omentBase ..< s.fem.pos.len:
    s.omentumVerts.add(int32(v))

  s.fem.extractSurface()
  s.fem.buildVisualSkin()
  s.surround.buildHerniaSurroundingAnatomy(off, isVentral = true)
  s.fluid.initVentralBasin(off)

  # 4. Bilateral Rectus-Sheath Superior/Inferior Epigastric Vessels (vertical red bundles at x = +-0.021)
  proc buildVessel(vid: VesselId, xBase: float64) =
    var vs = defaultVessel()
    const n = 12
    vs.pos = newSeq[Vec3](n)
    for i in 0 ..< n:
      let f = float64(i) / float64(n - 1)
      let sway = (if vid == vLeftEpigastric: -0.0008 else: 0.0008) * sin(f * PI)
      vs.pos[i] = vec3(xBase + sway, 0.0158 + 0.0005 * sin(f * PI), 0.006 + f * 0.052) + off
    vs.prevPos = vs.pos
    vs.restPos = vs.pos
    vs.vel = newSeq[Vec3](n)
    vs.invMass = newSeqWith(n, float64(n) / 0.0026)
    vs.invMass[0] = 0.0
    vs.invMass[^1] = 0.0
    vs.restLen = newSeq[float64](n - 1)
    for i in 0 ..< n - 1: vs.restLen[i] = max(1e-4, norm(vs.pos[i + 1] - vs.pos[i]))
    s.vessels[vid] = vs

  buildVessel(vLeftEpigastric, -0.0200)
  buildVessel(vRightEpigastric, 0.0200)

  # 5. Vascularized Bowel (5) & Omental (3) Adhesions tethering viscera to anterior abdominal wall defect rim
  var wallFrontVerts: seq[int32]
  for v in 0 ..< wallEnd:
    if s.fem.pos[v].y < 0.0205 + off.y:
      wallFrontVerts.add(int32(v))

  proc nearestWallVert(p: Vec3): int32 =
    var
      best = -1'i32
      bestD2 = 1e9
    for wv in wallFrontVerts:
      let d2 = norm2(p - s.fem.pos[wv])
      if d2 < bestD2:
        bestD2 = d2
        best = wv
    best

  # 5 bowel-to-wall adhesions along the anterior-superior apex of the bowel loop (iy=2, iz=2)
  for ix in [1, 2, 3, 4, 5]:
    let bv = int32(bowelBase + (ix * (bNy + 1) + bNy) * (bNz + 1) + bNz)
    let wv = nearestWallVert(s.fem.pos[bv])
    if wv >= 0:
      let d = max(0.0020, norm(s.fem.pos[bv] - s.fem.pos[wv]))
      s.adhesions.add(AdhesionFiber(
        viscVert: bv, wallVert: wv, kind: 0'i32,
        restLen: d, compliance: 2.0e-4, maxStretch: 3.4, intact: true,
      ))

  # 3 omentum-to-wall adhesions along anterior omentum edge
  for ix in [0, 1, 3]:
    let ov = int32(omentBase + (ix * (oNy + 1) + oNy) * (oNz + 1) + oNz)
    let wv = nearestWallVert(s.fem.pos[ov])
    if wv >= 0:
      let d = max(0.0020, norm(s.fem.pos[ov] - s.fem.pos[wv]))
      s.adhesions.add(AdhesionFiber(
        viscVert: ov, wallVert: wv, kind: 1'i32,
        restLen: d, compliance: 2.2e-4, maxStretch: 3.6, intact: true,
      ))

  # 6. Composite Anti-Adhesive Barrier Mesh (10x7 under NeDO / 8x6 XPBD, 68mm x 46mm covering midline defect + wide overlap,
  #    staged folded laterally on the right shelf in a cavity-side 3D V-fold until fascia is closed!)
  let (mNx, mNy) = if s.externalCloth: (10, 7) else: (8, 6)
  s.mesh.initClothGrid(
    mNx, mNy,
    totalMass = 0.0036, stretchCompliance = 2.5e-5, shearCompliance = 4.5e-5, bendCompliance = 4.5e-3,
    thickness = 0.00055,
    restPosFn = proc(fu, fv: float64): Vec3 =
      vec3(
        -0.034 + fu * 0.068 + off.x,
        0.0124 + off.y,
        0.010 + fv * 0.044 + off.z,
      ),
    initPosFn = proc(fu, fv: float64): Vec3 =
      # Isometric cavity-side V-fold staged cleanly on right lateral shelf (x in [0.028, 0.046], y <= 0.001)
      let (xFold, yFold) =
        if fu <= 0.5:
          let t = fu * 2.0
          (0.028 + t * 0.009, 0.001 - t * 0.032)
        else:
          let t = (fu - 0.5) * 2.0
          (0.037 + t * 0.009, -0.031 + t * 0.032)
      vec3(
        xFold + off.x,
        yFold + off.y,
        0.010 + fv * 0.044 + off.z,
      ),
    fixedFn = proc(iu, iv, nx, ny: int): bool = false,
  )

# anatomical geometry & metrics helpers

func bowelCurrentCom(s: VentralSim): Vec3 =
  if s.bowelVerts.len == 0: return Vec3Zero
  for v in s.bowelVerts: result += s.fem.pos[v]
  result = result / float64(s.bowelVerts.len)

func clothColMid(c: ClothMesh, iuCol: int): Vec3 =
  let stride = c.nx + 1
  for iv in 0..c.ny:
    result += c.pos[iv * stride + iuCol]
  result = result / float64(c.ny + 1)

func currentDefectGapMm(s: VentralSim): float64 =
  if s.stitches.len == 0: return 0.0
  var sumGap = 0.0
  for st in s.stitches:
    sumGap += norm(s.fem.pos[st.rightVert] - s.fem.pos[st.leftVert])
  (sumGap / float64(s.stitches.len)) * 1000.0

func defectClosureFrac(s: VentralSim): float64 =
  if s.stitches.len == 0: return 0.0
  var
    initSum = 0.0
    curSum = 0.0
  for st in s.stitches:
    initSum += st.initGap
    curSum += norm(s.fem.pos[st.rightVert] - s.fem.pos[st.leftVert])
  clamp((initSum - curSum) / max(1e-4, initSum - 0.0045 * float64(s.stitches.len)), 0.0, 1.0)

func bowelReducedNow(s: VentralSim): bool =
  for f in s.adhesions:
    if f.intact: return false
  let
    com = s.bowelCurrentCom()
    dWall = (0.0170 + s.off.y) - com.y
    dropZ = s.bowelRestCom.z - com.z
  dWall >= 0.0160 or (dWall >= 0.0125 and dropZ >= 0.0045)

func meshSpreadFrac(s: VentralSim): float64 =
  if s.mesh.pos.len == 0: return 0.0
  var
    minX = 1e9
    maxX = -1e9
    minZ = 1e9
    maxZ = -1e9
  for p in s.mesh.pos:
    minX = min(minX, p.x)
    maxX = max(maxX, p.x)
    minZ = min(minZ, p.z)
    maxZ = max(maxZ, p.z)
  let
    fx = clamp((maxX - minX) / 0.060, 0.0, 1.0)
    fz = clamp((maxZ - minZ) / 0.038, 0.0, 1.0)
  0.5 * (fx + fz)

func pointInTriXZ(px, pz: float64, a, b, c: Vec3): (bool, float64) =
  let
    v0x = c.x - a.x
    v0z = c.z - a.z
    v1x = b.x - a.x
    v1z = b.z - a.z
    v2x = px - a.x
    v2z = pz - a.z
    d00 = v0x * v0x + v0z * v0z
    d01 = v0x * v1x + v0z * v1z
    d02 = v0x * v2x + v0z * v2z
    d11 = v1x * v1x + v1z * v1z
    d12 = v1x * v2x + v1z * v2z
    denom = d00 * d11 - d01 * d01
  if abs(denom) < 1e-14: return (false, 0.0)
  let
    inv = 1.0 / denom
    u = (d11 * d02 - d01 * d12) * inv
    v = (d00 * d12 - d01 * d02) * inv
  if u >= -0.02 and v >= -0.02 and (u + v) <= 1.02:
    let w = 1.0 - u - v
    return (true, a.y * w + b.y * v + c.y * u)
  (false, 0.0)

func defectCoverageFrac(s: VentralSim): float64 =
  ## Samples a 5x5 oval grid over the midline defect + wide overlap (+8 mm) to verify flat composite mesh coverage.
  let
    rxS = s.defectRx + 0.0080
    rzS = s.defectRz + 0.0060
  var
    total = 0
    covered = 0
  for ix in -2..2:
    for iz in -2..2:
      let ux = float64(ix) * 0.45
      let uz = float64(iz) * 0.45
      if ux * ux + uz * uz > 1.05: continue
      inc total
      let qx = s.defectCenter.x + ux * rxS
      let qz = s.defectCenter.z + uz * rzS
      for tr in s.mesh.tris:
        let (hit, yHit) = pointInTriXZ(qx, qz, s.mesh.pos[tr[0]], s.mesh.pos[tr[1]], s.mesh.pos[tr[2]])
        if hit and yHit >= 0.0030 + s.off.y and yHit <= 0.024 + s.off.y:
          inc covered
          break
  float64(covered) / max(1.0, float64(total))

func distToVessel(vs: Vessel, p: Vec3): (float64, int) =
  var
    bestD2 = 1e9
    bestIdx = 0
  for i in 0 ..< max(0, vs.pos.len - 1):
    let d2 = pointSegDist2(p, vs.pos[i], vs.pos[i + 1])
    if d2 < bestD2:
      bestD2 = d2
      bestIdx = i
  (sqrt(bestD2), bestIdx)

func distToBowel(s: VentralSim, p: Vec3): (float64, int32) =
  var
    bestD2 = 1e9
    bestV = -1'i32
  for v in s.bowelVerts:
    let d2 = norm2(s.fem.pos[v] - p)
    if d2 < bestD2:
      bestD2 = d2
      bestV = v
  (sqrt(bestD2), bestV)

# surgical tool actions (cold scissors adhesiolysis, curved-needle fascial closure, double-crown helical tacker)

proc checkTackSafety(s: VentralSim, impactPt: Vec3): bool =
  ## Checks bilateral rectus-sheath Epigastric vessels & underlying small bowel perforation.
  var unsafe = false
  for vid in VesselId:
    let (dV, idxV) = distToVessel(s.vessels[vid], impactPt)
    if dV <= s.vessels[vid].radius + 0.0028:
      s.epigastricInjured = true
      s.vessels[vid].bleeding = true
      s.vessels[vid].bleedNodeIdx = clamp(idxV, 1, s.vessels[vid].pos.len - 2)
      unsafe = true
  let (dB, bv) = s.distToBowel(impactPt)
  if dB <= 0.0042:
    s.bowelInjured = true
    if s.bowelLeakVert < 0: s.bowelLeakVert = bv
    unsafe = true
  unsafe

proc spawnTissueBleeder(s: VentralSim, femVert, organId: int32, rateMlS = 2.4, pulsatile = true, isBile = false) =
  if femVert < 0'i32 or femVert >= int32(s.fem.pos.len): return
  for i in 0 ..< s.nBleeders:
    if s.bleeders[i].active and s.bleeders[i].femVert == femVert:
      s.bleeders[i].rateMlS = max(s.bleeders[i].rateMlS, rateMlS)
      s.bleeders[i].coagProgress = min(s.bleeders[i].coagProgress, 0.25)
      return
  for i in 0 ..< s.nBleeders:
    if not s.bleeders[i].active:
      s.bleeders[i] = TissueBleeder(active: true, femVert: femVert, organId: organId, rateMlS: rateMlS, coagProgress: 0.0, pulsatile: pulsatile, isBile: isBile)
      return
  if s.nBleeders < MaxBleeders:
    s.bleeders[s.nBleeders] = TissueBleeder(active: true, femVert: femVert, organId: organId, rateMlS: rateMlS, coagProgress: 0.0, pulsatile: pulsatile, isBile: isBile)
    inc s.nBleeders

proc nearestVisceralFemVert(s: VentralSim, organId: int32, target: Vec3): int32 =
  var bestV = -1'i32; var bestD2 = 1e9
  for v in 0 ..< s.fem.pos.len:
    if s.fem.groupId[v] == organId and s.fem.invMass[v] > 0.0:
      let d2 = norm2(s.fem.pos[v] - target)
      if d2 < bestD2: (bestD2 = d2; bestV = int32(v))
  if bestV < 0'i32:
    for v in 0 ..< s.fem.pos.len:
      if s.fem.groupId[v] == organId:
        let d2 = norm2(s.fem.pos[v] - target)
        if d2 < bestD2: (bestD2 = d2; bestV = int32(v))
  bestV

proc applyTamponadeHemostasis(s: VentralSim, g1: JawGeometry, tip: Vec3, rep1: var ContactReport, frameDt: float64) =
  ## Direct atraumatic compression/tamponade seals adhesiolysis-bed ooze without risking thermal bowel injury.
  for bi in 0 ..< s.nBleeders:
    template bl: TissueBleeder = s.bleeders[bi]
    if not bl.active or bl.isBile: continue
    let pBl = s.fem.pos[bl.femVert]
    if norm(tip - pBl) < 0.0095:
      bl.coagProgress = min(1.0, bl.coagProgress + 2.3 * frameDt)
      applyActionWrench(rep1, g1, pBl, g1.eFwd * (-0.35), 0.35)
      if bl.coagProgress >= 1.0:
        bl.active = false
        inc s.hemostasisCount

proc executeRightToolAction(s: VentralSim, g1: JawGeometry, rep1: var ContactReport, frameDt: float64) =
  template d: Instrument = s.inst[1]
  let closingNow = d.effJawAngle < 0.38
  d.tackerFiring = false
  s.suctionStrength = 0.0
  s.irrigateStrength = 0.0

  case d.toolMode
  of tmDissector:
    if closingNow and not d.clothGrasp.active:
      s.applyTamponadeHemostasis(g1, d.tipWorld(), rep1, frameDt)

  of tmScissors:
    if not closingNow: return
    # Cold sharp adhesiolysis of bowel & omental adhesions
    for f in s.adhesions.mitems:
      if not f.intact: continue
      let pa = s.fem.pos[f.viscVert]
      let pb = s.fem.pos[f.wallVert]
      let enc = segmentJawEnclosure(g1, pa, pb, 0.0008, openRefAngle = 0.42)
      let (touched, hitPt) = jawTouchesSegment(g1, pa, pb, 0.0008, pad = 0.0025)
      if enc.enclosed or touched:
        f.intact = false
        applyActionWrench(rep1, g1, (if touched: hitPt else: enc.worldPt), g1.eFwd * (-0.55), 0.65)

    # Zero-enterotomy safety guard: scissor blades cutting directly into bowel serosa causes perforation!
    if d.squeezeFrames >= 2:
      let tip = d.tipWorld()
      let (dB, bv) = s.distToBowel(tip)
      if dB <= 0.0026:
        s.bowelInjured = true
        if s.bowelLeakVert < 0: s.bowelLeakVert = bv
        applyActionWrench(rep1, g1, tip, g1.eFwd * (-1.1), 1.4)

      for vid in VesselId:
        let (dV, idxV) = distToVessel(s.vessels[vid], tip)
        if dV <= s.vessels[vid].radius + 0.0009:
          s.epigastricInjured = true
          s.vessels[vid].bleeding = true
          s.vessels[vid].bleedNodeIdx = clamp(idxV, 1, s.vessels[vid].pos.len - 2)
          applyActionWrench(rep1, g1, tip, g1.eFwd * (-1.2), 1.5)

  of tmNeedleDriver:
    # Curved surgical needle held in closed needle driver jaws places 3 trans-fascial midline closure stitches!
    if d.effJawAngle > 0.55: return
    let nTip = d.needleTipWorld()
    let dTip = d.tipWorld()
    # Guard against accidental bowel needle puncture if bowel was not safely reduced
    let (dB, bv) = s.distToBowel(nTip)
    if dB <= 0.0024:
      s.bowelInjured = true
      if s.bowelLeakVert < 0: s.bowelLeakVert = bv
      applyActionWrench(rep1, g1, nTip, g1.eFwd * (-0.8), 0.9)
      return

    for st in s.stitches.mitems:
      if st.placed: continue
      let pL = s.fem.pos[st.leftVert]
      let pR = s.fem.pos[st.rightVert]
      if min(norm(nTip - pL), norm(dTip - pL)) <= 0.0052:
        st.leftBitten = true
        applyActionWrench(rep1, g1, pL, g1.eFwd * (-0.45), 0.55)
      if min(norm(nTip - pR), norm(dTip - pR)) <= 0.0052:
        st.rightBitten = true
        applyActionWrench(rep1, g1, pR, g1.eFwd * (-0.45), 0.55)
      if st.leftBitten and st.rightBitten:
        st.placed = true

  of tmTacker:
    if not closingNow: return
    if d.squeezeFrames >= 2 and d.squeezeFrames <= 5 and not d.toolFired:
      d.tackerFiring = true
    if not (d.squeezeFrames >= 3 and not d.toolFired and d.wasOpenBeforeClose): return

    let tip = d.tipWorld()
    if tip.y < 0.0040 + s.off.y or g1.eFwd.y < 0.35: return

    for tk in s.tacks:
      if norm(tk.pos - tip) < s.params.minTackSpacing:
        d.toolFired = true
        return

    # Exact triangle-contact hit check on composite mesh
    var
      bestD2 = 1e9
      bestVert = -1'i32
      hitPt = tip
    for tr in s.mesh.tris:
      var bw: array[3, float64]
      let
        cp = closestPointTriangleBary(tip, s.mesh.pos[tr[0]], s.mesh.pos[tr[1]], s.mesh.pos[tr[2]], bw)
        d2 = norm2(cp - tip)
      if d2 < bestD2:
        bestD2 = d2
        hitPt = cp
        bestVert = if bw[0] >= bw[1] and bw[0] >= bw[2]: tr[0] elif bw[1] >= bw[2]: tr[1] else: tr[2]

    let
      meshHit = bestVert >= 0 and bestD2 <= 0.0092 * 0.0092
      impactPt = if meshHit: hitPt else: tip
      isUnsafe = s.checkTackSafety(impactPt)

    var lm = 0'i32
    if meshHit:
      let wallFrontN = vec3(0.0, -1.0, 0.0)
      discard s.mesh.pinClothToFemSurface(s.fem, bestVert, int32(orgWall), normalOffset = 0.0022, preferNormal = wallFrontN)
      # Pin 1 adjacent vertex within 5.8 mm to anchor mesh plane against pivoting
      var
        nbVert = -1'i32
        nbD2 = 0.0058 * 0.0058
      for i in 0 ..< s.mesh.pos.len:
        if int32(i) == bestVert or s.mesh.invMass[i] == 0.0: continue
        let d2 = norm2(s.mesh.pos[i] - impactPt)
        if d2 < nbD2:
          nbD2 = d2
          nbVert = int32(i)
      if nbVert >= 0:
        discard s.mesh.pinClothToFemSurface(s.fem, nbVert, int32(orgWall), normalOffset = 0.0022, preferNormal = wallFrontN)

      if not isUnsafe:
        let
          rx = impactPt.x - s.off.x
          rz = impactPt.z - s.off.z
        # Inner Crown (medial to bilateral epigastric vessels at |x| = 0.020)
        if rx >= -0.0175 and rx <= -0.0035 and rz >= 0.022 and rz <= 0.043:
          s.tackInnerL = true
          lm = 1
        elif rx >= 0.0035 and rx <= 0.0175 and rz >= 0.022 and rz <= 0.043:
          s.tackInnerR = true
          lm = 2
        # Outer Crown (4 circumferential corners lateral to epigastric vessels!)
        elif rx <= -0.0245 and rz >= 0.036:
          s.tackOuterSupL = true
          lm = 3
        elif rx >= 0.0245 and rz >= 0.036:
          s.tackOuterSupR = true
          lm = 4
        elif rx <= -0.0245 and rz <= 0.027:
          s.tackOuterInfL = true
          lm = 5
        elif rx >= 0.0245 and rz <= 0.027:
          s.tackOuterInfR = true
          lm = 6

    s.tacks.add(HelicalTack(
      vertIdx: bestVert, pos: impactPt, normal: vec3(0.0, -1.0, 0.0),
      isUnsafe: isUnsafe, landmark: lm,
    ))
    d.toolFired = true
    d.tackerFiring = true
    applyActionWrench(rep1, g1, impactPt, g1.eFwd * (-2.0), 2.4)

  of tmSuctionIrrigator:
    let tip = d.tipWorld()
    if d.effJawAngle <= 0.72:
      s.applyTamponadeHemostasis(g1, tip, rep1, frameDt)
    if d.effJawAngle < 0.35:
      let sStr = clamp((0.35 - d.effJawAngle) / 0.35, 0.0, 1.0)
      s.suctionStrength = sStr
      let asp = s.fluid.aspirateAt(tip, maxRateMlS = 18.0 * sStr, dt = frameDt, radiusM = 0.017, zClearanceM = 0.014)
      if asp.totalMl > 1e-5:
        applyActionWrench(rep1, g1, tip, g1.eFwd * (-0.28 * sStr), 0.25 * sStr)
      washFemStain(s.fem, tip, radius = 0.012, amount = float32(0.45 * sStr * frameDt))
      washClothStain(s.mesh, tip, radius = 0.014, amount = float32(0.45 * sStr * frameDt))
    elif d.effJawAngle > 0.72:
      let iStr = clamp((d.effJawAngle - 0.72) / 0.28, 0.0, 1.0)
      s.irrigateStrength = iStr
      let jetPt = tip + g1.eFwd * 0.011
      let dSal = 11.0 * iStr * frameDt
      s.fluid.addFluidVolume(jetPt, dSal, fsSaline, spreadRadiusM = 0.0085, radialKick = 1.4e-6 * iStr)
      s.fluid.irrigatedSalineMl += dSal
      washFemStain(s.fem, jetPt, radius = 0.018, amount = float32(1.55 * iStr * frameDt))
      washClothStain(s.mesh, jetPt, radius = 0.020, amount = float32(1.55 * iStr * frameDt))
      applyActionWrench(rep1, g1, tip, g1.eFwd * (-0.22 * iStr), 0.18 * iStr)
      for _ in 0..1:
        if s.droplets.len < 240:
          let jit = vec3((s.rand01() - 0.5) * 0.035, (s.rand01() - 0.5) * 0.035, (s.rand01() - 0.5) * 0.030)
          s.droplets.add(FluidDroplet(pos: tip + g1.eFwd * 0.002, vel: g1.eFwd * (0.14 * iStr) + jit, isEnteric: false, isSaline: true))
      if s.lensSplatter > 0.0:
        let prevSpl = s.lensSplatter
        let towardScope = tip.y < (s.off.y - 0.010) or g1.eFwd.y < -0.15
        let washRate = if towardScope: 2.6 else: 0.45
        s.lensSplatter = max(0.0, s.lensSplatter - washRate * iStr * frameDt)
        if prevSpl > 0.01 and s.lensSplatter <= 0.01:
          inc s.lensWashCount

# XPBD solvers

proc solveVessels(s: VentralSim, invH2: float64) =
  for vid in VesselId:
    template vs: Vessel = s.vessels[vid]
    let n = vs.pos.len
    for i in 0 ..< n - 1:
      let (w0, w1) = (vs.invMass[i], vs.invMass[i + 1])
      if w0 + w1 <= 0.0: continue
      let
        d = vs.pos[i + 1] - vs.pos[i]
        ln = norm(d)
      if ln < 1e-9: continue
      let
        dl = -(ln - vs.restLen[i]) / (w0 + w1 + vs.stretchCompliance * invH2)
        dir = d / ln
      vs.pos[i] -= (w0 * dl) * dir
      vs.pos[i + 1] += (w1 * dl) * dir

proc solveAdhesions(s: VentralSim, invH2: float64) =
  for f in s.adhesions.mitems:
    if not f.intact: continue
    let
      pa = s.fem.pos[f.viscVert]
      pb = s.fem.pos[f.wallVert]
      wa = s.fem.invMass[f.viscVert]
      wb = s.fem.invMass[f.wallVert]
    if wa + wb <= 0.0: continue
    let
      d = pb - pa
      ln = norm(d)
    if ln <= f.restLen: continue
    if ln > f.restLen * f.maxStretch:
      f.intact = false
      inc s.tissueTears
      if f.kind == 0:
        # Avulsion tear on small bowel serosa causes enterotomy!
        s.bowelInjured = true
        if s.bowelLeakVert < 0: s.bowelLeakVert = f.viscVert
      continue
    let
      dl = -(ln - f.restLen) / (wa + wb + f.compliance * invH2)
      dir = d / ln
    s.fem.pos[f.viscVert] -= (wa * dl) * dir
    s.fem.pos[f.wallVert] += (wb * dl) * dir

proc solveFascialStitches(s: VentralSim, h, invH2: float64) =
  for st in s.stitches.mitems:
    if not st.placed: continue
    if st.restLen > st.targetLen:
      st.restLen = max(st.targetLen, st.restLen - 0.048 * h)
    let
      pa = s.fem.pos[st.leftVert]
      pb = s.fem.pos[st.rightVert]
      wa = s.fem.invMass[st.leftVert]
      wb = s.fem.invMass[st.rightVert]
    if wa + wb <= 0.0: continue
    let
      d = pb - pa
      ln = norm(d)
    if ln <= st.restLen or ln < 1e-9: continue
    let dl = -(ln - st.restLen) / (wa + wb + st.compliance * invH2)
    let dir = d / ln
    s.fem.pos[st.leftVert] -= (wa * dl) * dir
    s.fem.pos[st.rightVert] += (wb * dl) * dir

proc updateFluidLeaks(s: VentralSim, h: float64) =
  let pulse =
    if s.phys.enabled: 0.55 + 1.15 * s.phys.evalArteryPulse(s.simTime, 0.015)
    else: 1.0 + 0.45 * sin(2.0 * PI * 1.3 * s.simTime)
  for vid in VesselId:
    template vs: Vessel = s.vessels[vid]
    if not vs.bleeding or vs.bleedNodeIdx < 0: continue
    let dvol = 4.2 * pulse * h
    s.bloodLossMl += dvol
    let p = vs.pos[vs.bleedNodeIdx]
    s.fluid.addFluidVolume(p + vec3(0.0, -0.008, 0.0), dvol, fsBlood, spreadRadiusM = 0.0060, radialKick = 0.35e-6 * pulse)
    s.lensSplatter = min(1.0, s.lensSplatter + 0.12 * pulse * h)
    if s.droplets.len < 240 and s.rand01() < 0.38:
      let dir = normalized(vec3((s.rand01() - 0.5) * 0.5, -1.0, 0.15 + (s.rand01() - 0.4) * 0.5))
      s.droplets.add(FluidDroplet(pos: p, vel: dir * (0.11 * pulse), isEnteric: false, isSaline: false))
      depositFemStain(s.fem, p, 0.015, 0.14'f32)
      depositClothStain(s.mesh, p, 0.014, 0.12'f32)

  if s.bowelInjured and s.bowelLeakVert >= 0:
    let dvol = 3.6 * h
    s.entericLeakMl += dvol
    let p = s.fem.pos[s.bowelLeakVert]
    s.fluid.addFluidVolume(p + vec3(0.0, -0.006, 0.0), dvol, fsBile, spreadRadiusM = 0.0060, radialKick = 0.20e-6)
    if s.droplets.len < 240 and s.rand01() < 0.40:
      let dir = normalized(vec3((s.rand01() - 0.5) * 0.7, -0.75, -0.3 + (s.rand01() - 0.5) * 0.5))
      s.droplets.add(FluidDroplet(pos: p, vel: dir * 0.085, isEnteric: true, isSaline: false))
      depositFemStain(s.fem, p, 0.014, 0.14'f32, isBile = true)

  for bi in 0 ..< s.nBleeders:
    template bl: TissueBleeder = s.bleeders[bi]
    if not bl.active: continue
    let effRate = bl.rateMlS * clamp(1.0 - bl.coagProgress, 0.0, 1.0)
    if effRate <= 1e-5:
      bl.active = false
      continue
    let bPulse = if bl.pulsatile: pulse else: 0.85
    let dvol = effRate * bPulse * h
    let p = s.fem.pos[bl.femVert]
    if bl.isBile:
      s.entericLeakMl += dvol
      s.fluid.addFluidVolume(p + vec3(0.0, -0.008, 0.0), dvol, fsBile, spreadRadiusM = 0.0055, radialKick = 0.20e-6)
    else:
      s.bloodLossMl += dvol
      s.fluid.addFluidVolume(p + vec3(0.0, -0.010, 0.0), dvol, fsBlood, spreadRadiusM = 0.0058, radialKick = 0.30e-6 * bPulse)
    if s.droplets.len < 240 and s.rand01() < clamp(0.18 + 0.10 * effRate, 0.10, 0.42):
      let jet = vec3((s.rand01() - 0.5) * 0.045, -0.055 - 0.035 * bPulse, 0.015 + 0.030 * bPulse)
      s.droplets.add(FluidDroplet(pos: p + vec3(0.0, -0.0018, 0.0), vel: jet, isEnteric: bl.isBile, isSaline: false))
      depositFemStain(s.fem, p, 0.011, 0.08'f32, isBile = bl.isBile)
      if not bl.isBile:
        depositClothStain(s.mesh, p, 0.011, 0.06'f32)

  for dr in s.droplets.mitems:
    dr.vel += s.params.gravity * h
    dr.pos += dr.vel * h
    if dr.isSaline:
      dr.age += h * 3.8
      if dr.pos.z < 0.006: dr.age = 2.5
    else:
      if dr.age < 0.45 and s.rand01() < 0.04:
        depositFemStain(s.fem, dr.pos, 0.010, 0.07'f32, isBile = dr.isEnteric)
        if not dr.isEnteric:
          depositClothStain(s.mesh, dr.pos, 0.010, 0.06'f32)
      if dr.pos.z < 0.002:
        dr.pos.z = 0.002
        dr.vel *= 0.25
      if dr.pos.y < -0.036:
        dr.pos.y = -0.036
        dr.vel *= 0.25
      dr.age += h
  s.droplets.keepItIf(it.age <= 2.2)

proc acquireArmGrasp(s: VentralSim, arm: int, gProbe: JawGeometry, cmdNow: float64) =
  template d: Instrument = s.inst[arm]
  if cmdNow > 0.45:
    d.femGrasp.releasePinchGrasp(cmdNow)
    d.femGrasp.wasOpenBeforeClose = true
    d.femGrasp.closedEmptyFrames = 0
    d.clothGrasp.releaseClothGrasp(cmdNow)
    d.clothGrasp.wasOpenBeforeClose = true
    d.clothGrasp.closedEmptyFrames = 0
    return

  if d.femGrasp.active or d.clothGrasp.active: return
  if cmdNow >= 0.34 or (not d.femGrasp.wasOpenBeforeClose and not d.clothGrasp.wasOpenBeforeClose): return
  if arm == 1 and d.toolMode != tmDissector: return

  let probe = gProbe.clevis + gProbe.eFwd * (0.58 * gProbe.profile.jawLength)
  var
    dMesh = 1e9
    dBowel = 1e9
  for i in 0 ..< s.mesh.pos.len:
    dMesh = min(dMesh, norm2(s.mesh.pos[i] - probe))
  if arm == 0:
    for v in s.bowelVerts:
      dBowel = min(dBowel, norm2(s.fem.pos[v] - probe))

  var placedStitches = 0
  for st in s.stitches:
    if st.placed: inc placedStitches
  let meshAllow = (placedStitches >= 3) or s.meshTouched
  let otherArm = 1 - arm

  if meshAllow and (arm == 1 or dMesh <= dBowel * 1.15):
    if d.clothGrasp.acquireClothGrasp(s.mesh, 0'i32, gProbe, cmdNow, probePad = 0.0038, excludeVerts = s.inst[otherArm].clothExclVerts):
      s.meshTouched = true
      return
  if arm == 0:
    if d.femGrasp.acquirePinchGrasp(s.fem, gProbe, cmdNow, preferredOrganId = int32(orgBowel)):
      return
    if meshAllow and d.clothGrasp.acquireClothGrasp(s.mesh, 0'i32, gProbe, cmdNow, probePad = 0.0038, excludeVerts = s.inst[otherArm].clothExclVerts):
      s.meshTouched = true

proc stepImpl(s: VentralSim, nFrames: int) =
  let
    h = s.params.dt / float64(s.params.substeps)
    invH = 1.0 / h
    invH2 = invH * invH
    invSub = 1.0 / float64(s.params.substeps)

  for _ in 0 ..< nFrames:
    let prevTips = [s.inst[0].tipWorld(), s.inst[1].tipWorld()]
    for a in 0 .. 1:
      template d: Instrument = s.inst[a]
      d.force = Vec3Zero
      d.torque = Vec3Zero
      d.pinchForce = 0.0
      d.prevEffJawAngle = d.effJawAngle
      d.arm.beginFrameDvrk(d.targetPos, d.targetQuat, d.cmdJawAngle)
    s.maxBowelStress = 0.0
    var frameClash = false

    for sub in 0 ..< s.params.substeps:
      let frac = float64(sub + 1) / float64(s.params.substeps)
      var geoms: array[2, JawGeometry]
      var subRep: array[2, ContactReport]

      for a in 0 .. 1:
        template d: Instrument = s.inst[a]
        d.prevPos = d.pos
        d.prevQuat = d.quat
        d.prevJawAngle = d.jawAngle
        d.arm.stepDvrkSubstep(h, frac)
        d.pos = d.arm.truePos
        d.quat = d.arm.trueQuat
        let cmdNow = d.arm.trueJaw
        let prof = toolProfile(a, d.toolMode, d.jawLength, d.shaftLength)
        let gProbe = buildJawGeometry(d.pos, d.prevPos, d.quat, d.prevQuat, d.jawAngle, d.prevJawAngle, prof, shaftDir = d.arm.shaftDir, prevShaftDir = d.arm.prevShaftDir)
        s.acquireArmGrasp(a, gProbe, cmdNow)

        if d.femGrasp.active:
          d.femGrasp.beginSubstepPinchGrasp(cmdNow, prof)
          d.jawAngle = d.femGrasp.actualJawAngle
          d.femGrasp.collectGraspedVerts(d.femExclVerts)
          d.clothExclVerts.setLen(0)
        elif d.clothGrasp.active:
          d.clothGrasp.beginSubstepClothGrasp(cmdNow, prof)
          d.jawAngle = d.clothGrasp.actualJawAngle
          d.femExclVerts.setLen(0)
          d.clothGrasp.collectClothGraspedVerts(0'i32, d.clothExclVerts)
        else:
          d.jawAngle = clamp(cmdNow, 0.0, 1.0)
          d.femExclVerts.setLen(0)
          d.clothExclVerts.setLen(0)

        geoms[a] = buildJawGeometry(d.pos, d.prevPos, d.quat, d.prevQuat, d.jawAngle, d.prevJawAngle, prof, shaftDir = d.arm.shaftDir, prevShaftDir = d.arm.prevShaftDir)

      # 1. Predict FEM organs (wall, bowel, omentum) & composite mesh
      let gBowel = s.params.gravity * (if s.bowelEverReduced: 1.4 else: 0.35)
      for i in 0 ..< s.fem.pos.len:
        s.fem.prevPos[i] = s.fem.pos[i]
        if s.fem.invMass[i] > 0.0:
          let org = s.fem.groupId[i]
          if org == int32(orgBowel) or org == int32(orgOmentum):
            s.fem.vel[i] += gBowel * h
          s.fem.pos[i] += s.fem.vel[i] * h
          if org == int32(orgBowel) or org == int32(orgOmentum):
            if s.fem.pos[i].y < -0.020 + s.off.y: s.fem.pos[i].y = -0.020 + s.off.y
            if s.fem.pos[i].z < 0.004 + s.off.z: s.fem.pos[i].z = 0.004 + s.off.z
            if s.fem.pos[i].y > 0.0145 + s.off.y: s.fem.pos[i].y = 0.0145 + s.off.y

      if s.inst[0].clothGrasp.active and s.inst[1].clothGrasp.active:
        s.meshBimanualUnfurled = true

      if not s.externalCloth:
        if s.meshTouched:
          s.mesh.predictCloth(s.params.gravity, h, floorZ = 0.005, gravityScale = 0.06)
          let yWallNear = (if s.meshBimanualUnfurled: 0.0055 else: 0.0125) + s.off.y
          for vi in 0 ..< s.mesh.pos.len:
            if s.mesh.pos[vi].y >= yWallNear:
              s.mesh.vel[vi] *= 0.68
              if s.mesh.pos[vi].y < 0.0136 + s.off.y:
                s.mesh.pos[vi].y += (0.0136 + s.off.y - s.mesh.pos[vi].y) * 0.14
            if s.mesh.pos[vi].y > 0.0156 + s.off.y:
              s.mesh.pos[vi].y = 0.0156 + s.off.y
        else:
          for i in 0 ..< s.mesh.pos.len:
            s.mesh.prevPos[i] = s.mesh.pos[i]

      for vid in VesselId:
        template vs: Vessel = s.vessels[vid]
        for i in 0 ..< vs.pos.len:
          vs.prevPos[i] = vs.pos[i]
          if vs.invMass[i] > 0.0: vs.pos[i] += vs.vel[i] * h

      if s.phys.enabled:
        s.phys.updatePhysiologyStep(s.simTime + h, axisScale = vec3(0.20, -0.80, -0.35))
        s.fem.applyRespToFemAnchors(s.phys)
        for vid in VesselId:
          template vs: Vessel = s.vessels[vid]
          applyRespToVesselAnchors(vs.pos, vs.restPos, vs.invMass, s.phys)
          applyArteryPulsation(vs.pos, vs.invMass, s.phys, s.simTime + h, h, vs.pos.len - 1, pulseAxisHint = vec3(0.0, -1.0, 0.0))

      var subFemF: array[2, Vec3]
      var subClothF: array[2, Vec3]

      # 2. XPBD Constraint Solvers
      for iter in 0 ..< s.params.solverIters:
        s.fem.solveNeoHookean(invH2)
        s.solveAdhesions(invH2)
        s.solveFascialStitches(h, invH2)
        s.solveVessels(invH2)
        if not s.externalCloth and s.meshTouched:
          s.mesh.solveClothConstraints(s.fem, invH2, s.tissueTears)

        for a in 0..1:
          if s.inst[a].femGrasp.active:
            s.inst[a].femGrasp.solvePinchGrasp(s.fem, geoms[a], invH2, subRep[a], subFemF[a])
          elif s.inst[a].clothGrasp.active and not s.externalCloth:
            s.inst[a].clothGrasp.solveClothGrasp(s.mesh, geoms[a], invH2, subRep[a], subClothF[a])

        if iter == s.params.solverIters - 1:
          solveOrganOrganContact(s.fem, int32(orgBowel), int32(orgWall), pad = 0.0005)
          solveOrganOrganContact(s.fem, int32(orgOmentum), int32(orgWall), pad = 0.0005)
          if not s.externalCloth and s.meshTouched:
            solveClothFemContact(s.mesh, s.fem, int32(orgWall), pad = 0.0010, muS = 0.42, muD = 0.30)

          for a in 0..1:
            solveJawFemContact(s.fem, geoms[a], invH2, s.inst[a].femExclVerts, subRep[a])
            if not s.externalCloth and s.meshTouched:
              solveJawClothContact(s.mesh, geoms[a], invH2, s.inst[a].clothExclVerts, subRep[a])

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

      # Finalize pinch & cloth grasps
      for a in 0..1:
        let cmdNowA = s.inst[a].arm.trueJaw
        if s.inst[a].femGrasp.active:
          let beforeTears = s.tissueTears
          s.inst[a].femGrasp.finalizeSubstepPinchGrasp(
            s.fem, geoms[a], cmdNowA, invH2, subFemF[a], s.params.bowelTearForce,
            subRep[a], s.maxBowelStress, s.tissueTears,
          )
          if s.tissueTears > beforeTears and s.inst[a].femGrasp.organId == int32(orgBowel):
            s.bowelInjured = true
            if s.bowelLeakVert < 0 and s.bowelVerts.len > 0:
              s.bowelLeakVert = s.bowelVerts[s.bowelVerts.len div 2]
          s.inst[a].jawAngle = s.inst[a].femGrasp.actualJawAngle
        elif s.inst[a].clothGrasp.active:
          if not s.externalCloth:
            var dummyStress = 0.0
            s.inst[a].clothGrasp.finalizeSubstepClothGrasp(
              s.mesh, geoms[a], cmdNowA, invH2, subClothF[a], 9.0,
              subRep[a], dummyStress, s.tissueTears,
            )
          s.inst[a].jawAngle = s.inst[a].clothGrasp.actualJawAngle

      if sub == s.params.substeps - 1:
        for a in 0..1:
          s.inst[a].effJawAngle = s.inst[a].arm.trueJaw
        block:
          template dr: Instrument = s.inst[1]
          if dr.effJawAngle > 0.50:
            dr.toolFired = false
            dr.squeezeFrames = 0
            dr.tackerFiring = false
            dr.wasOpenBeforeClose = true
          elif dr.effJawAngle < 0.38:
            inc dr.squeezeFrames
          else:
            dr.squeezeFrames = 0
        s.executeRightToolAction(geoms[1], subRep[1], s.params.dt)

      # 4. Velocity updates & fluid leaks
      let velScale = invH * s.params.damping
      for v in 0 ..< s.fem.pos.len:
        s.fem.vel[v] = if s.fem.invMass[v] <= 0.0: Vec3Zero else: (s.fem.pos[v] - s.fem.prevPos[v]) * velScale
      if not s.externalCloth and s.meshTouched:
        s.mesh.updateClothVelocities(invH, 0.94)
      for vid in VesselId:
        template vs: Vessel = s.vessels[vid]
        for i in 0 ..< vs.pos.len:
          vs.vel[i] = if vs.invMass[i] <= 0.0: Vec3Zero else: (vs.pos[i] - vs.prevPos[i]) * velScale
      for tk in s.tacks.mitems:
        if tk.vertIdx >= 0 and tk.vertIdx < s.mesh.pos.len:
          tk.pos = s.mesh.pos[tk.vertIdx]
      s.updateFluidLeaks(h)

      if not s.bowelEverReduced and s.bowelReducedNow():
        s.bowelEverReduced = true

      for a in 0..1:
        s.inst[a].lastGeom = geoms[a]
        s.inst[a].force += subRep[a].force * invSub
        s.inst[a].torque += subRep[a].torque * invSub
        s.inst[a].pinchForce = max(s.inst[a].pinchForce, subRep[a].pinchForce)

      s.simTime += h

    # Advance 2.5D shallow-water inferior peritoneal gutter fluid pool (zero-cost skip when dry!)
    s.fluid.baseOffset = s.off + s.phys.curRespDisp
    if s.fluid.active:
      for a in 0..1:
        s.fluid.stirWithTool(s.inst[a].tipWorld(), prevTips[a], s.params.dt)
      let fluidG = vec3(s.params.gravity.x, s.params.gravity.y * 0.20, s.params.gravity.z)
      s.fluid.stepShallowWater(s.params.dt, fluidG, nSubsteps = 4)

    if frameClash: inc s.toolCollisions
    for a in 0..1:
      if not s.externalCloth:
        s.inst[a].arm.feedbackDvrkWrench(s.inst[a].force, s.inst[a].torque, s.params.dt)
      s.inst[a].prevCmdJawAngle = s.inst[a].cmdJawAngle

# Python exports via nimpy

defineHandlePool(VentralSim, sims, freeHandles)

proc create_sim(): int {.exportpy.} =
  let sim = VentralSim(
    params: defaultParams(), rngState: 8192'u32,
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

proc packVec3At(buf: var seq[float64], offset: int, v: Vec3) {.inline.} =
  buf[offset + 0] = v.x
  buf[offset + 1] = v.y
  buf[offset + 2] = v.z

proc set_params(h: int, dt: float64, substeps, solverIters: int, gx, gy, gz, bowelTearForce: float64) {.exportpy.} =
  template p: VentralParams = sims[h].params
  p.dt = dt
  p.substeps = substeps
  p.solverIters = solverIters
  p.gravity = vec3(gx, gy, gz)
  p.bowelTearForce = bowelTearForce

proc init_anatomy(h: int, offX, offY, offZ, defXJit, defZJit, defScale: float64) {.exportpy.} =
  sims[h].initAnatomyImpl(offX, offY, offZ, defXJit, defZJit, defScale)

proc set_instrument_instant(h, arm: int, px, py, pz, qx, qy, qz, qw, jaw: float64, toolMode: int) {.exportpy.} =
  template d: Instrument = sims[h].inst[arm]
  let
    p = vec3(px, py, pz)
    q = qNorm(Quat(x: qx, y: qy, z: qz, w: qw))
    j = clamp(jaw, 0.0, 1.0)
  d.arm.resetDvrkInstant(p, q, j)
  d.pos = d.arm.truePos
  d.prevPos = d.arm.truePos
  d.targetPos = d.arm.truePos
  d.quat = d.arm.trueQuat
  d.prevQuat = d.arm.trueQuat
  d.targetQuat = d.arm.trueQuat
  d.cmdJawAngle = d.arm.trueJaw
  d.prevCmdJawAngle = d.arm.trueJaw
  d.jawAngle = d.arm.trueJaw
  d.prevJawAngle = d.arm.trueJaw
  d.effJawAngle = d.arm.trueJaw
  d.prevEffJawAngle = d.arm.trueJaw
  d.toolMode = ToolMode(clamp(toolMode, 0, 4))
  d.toolFired = false
  d.squeezeFrames = 0
  d.tackerFiring = false
  d.wasOpenBeforeClose = d.arm.trueJaw > 0.45
  d.femGrasp.resetPinchGrasp(d.arm.trueJaw)
  d.clothGrasp.resetClothGrasp(d.arm.trueJaw)
  d.femExclVerts.setLen(0)
  d.clothExclVerts.setLen(0)
  let prof = toolProfile(arm, d.toolMode, d.jawLength, d.shaftLength)
  d.lastGeom = buildJawGeometry(d.pos, d.pos, d.quat, d.quat, d.jawAngle, d.jawAngle, prof, shaftDir = d.arm.shaftDir, prevShaftDir = d.arm.shaftDir)

proc set_instrument_target(h, arm: int, px, py, pz, qx, qy, qz, qw, jaw: float64, toolMode: int) {.exportpy.} =
  template d: Instrument = sims[h].inst[arm]
  d.targetPos = vec3(px, py, pz)
  d.targetQuat = qNorm(Quat(x: qx, y: qy, z: qz, w: qw))
  d.cmdJawAngle = clamp(jaw, 0.0, 1.0)
  if arm == 1:
    let tm = ToolMode(clamp(toolMode, 0, 4))
    if d.toolMode != tm:
      d.toolMode = tm
      d.toolFired = false
      d.squeezeFrames = 0
      d.tackerFiring = false
      d.wasOpenBeforeClose = d.cmdJawAngle > 0.45
      d.arm.snapJaw(d.cmdJawAngle)
      d.effJawAngle = d.cmdJawAngle
      d.prevEffJawAngle = d.cmdJawAngle
      d.jawAngle = d.cmdJawAngle
      d.prevJawAngle = d.cmdJawAngle
      if tm != tmDissector:
        d.clothGrasp.releaseClothGrasp(d.cmdJawAngle)

proc step(h, nFrames: int) {.exportpy.} = sims[h].stepImpl(nFrames)

proc get_tissue_mesh(h: int): (seq[float64], seq[int32], seq[int32], seq[int32]) {.exportpy.} =
  let s = sims[h]
  var
    tris = newSeqUninit[int32](s.fem.surfTris.len * 3)
    tOrg = newSeqUninit[int32](s.fem.surfTris.len)
  for i, tr in s.fem.surfTris:
    tris[3 * i + 0] = tr.idx[0]
    tris[3 * i + 1] = tr.idx[1]
    tris[3 * i + 2] = tr.idx[2]
    tOrg[i] = tr.groupId
  (packVec3s(s.fem.pos), s.fem.groupId, tris, tOrg)

proc get_cloth_mesh(h: int): (seq[float64], seq[int32], int32, int32) {.exportpy.} =
  let s = sims[h]
  var tris = newSeqUninit[int32](s.mesh.tris.len * 3)
  for i, tr in s.mesh.tris:
    tris[3 * i + 0] = tr[0]
    tris[3 * i + 1] = tr[1]
    tris[3 * i + 2] = tr[2]
  (packVec3s(s.mesh.pos), tris, s.mesh.nx.int32, s.mesh.ny.int32)

proc set_external_cloth(h: int, enabled: bool) {.exportpy.} =
  sims[h].externalCloth = enabled

proc get_cloth_topology(h: int): (seq[float64], seq[float64], seq[int32], seq[float64], int32, int32) {.exportpy.} =
  let s = sims[h]
  var tris = newSeqUninit[int32](s.mesh.tris.len * 3)
  for i, tr in s.mesh.tris:
    tris[3 * i + 0] = tr[0]
    tris[3 * i + 1] = tr[1]
    tris[3 * i + 2] = tr[2]
  (packVec3s(s.mesh.restPos), packVec3s(s.mesh.pos), tris, s.mesh.invMass, s.mesh.nx.int32, s.mesh.ny.int32)

proc get_cloth_sync_state(h: int): (bool, seq[int32], seq[float64], seq[int32], seq[float64], array[2, int32]) {.exportpy.} =
  let s = sims[h]
  template cm: ClothMesh = s.mesh
  let active = s.meshTouched
  let resp = if s.phys.enabled: s.phys.curRespDisp else: Vec3Zero
  let wallY = 0.0164 + s.off.y + resp.y
  let floorZ = 0.0040 + s.off.z
  let backY = -0.032 + s.off.y

  var pinVerts: seq[int32]
  var pinTargets: seq[float64]
  var pinSources: seq[int32]

  template addPin(vi: int32, pt: Vec3, src: int32) =
    pinVerts.add(vi)
    pinTargets.add(pt.x)
    pinTargets.add(min(pt.y, wallY - 0.0005))
    pinTargets.add(max(pt.z, floorZ + 0.0005))
    pinSources.add(src)

  for vi in 0 ..< cm.pos.len:
    if cm.invMass[vi] <= 0.0:
      addPin(int32(vi), cm.restPos[vi] + resp, 0'i32)

  for pin in cm.pins:
    if not pin.active: continue
    let pTgt =
      if pin.triIdx >= 0 and pin.triIdx < s.fem.surfTris.len:
        let tr = s.fem.surfTris[pin.triIdx]
        let (a, b, cp) = (s.fem.pos[tr.idx[0]], s.fem.pos[tr.idx[1]], s.fem.pos[tr.idx[2]])
        let nOut = normalized(cross(b - a, cp - a), vec3(0.0, -1.0, 0.0))
        a * pin.bw[0] + b * pin.bw[1] + cp * pin.bw[2] + nOut * pin.normalOffset
      else:
        pin.worldAnchor
    addPin(pin.vertIdx, pTgt, 2'i32)

  var graspMask: array[2, int32]
  for a in 0..1:
    template cg: ClothGrasp = s.inst[a].clothGrasp
    if cg.active:
      graspMask[a] = 1'i32
      let g = s.inst[a].lastGeom
      for anc in cg.anchors:
        if not anc.active: continue
        let halfGap = max(0.00020, jawClearHalfGap(g, anc.zLoc))
        let pTgt = g.clevis + g.eHinge * anc.xLoc + g.eOpen * clamp(anc.yLoc, -halfGap, halfGap) + g.eFwd * anc.zLoc
        addPin(anc.vertIdx, pTgt, int32(3 + a))

  # Colliders: [wallY, floorZ, backY, 4*jawCaps(28), 2*clevis(6)] = 37 floats
  var cols = newSeq[float64](37)
  cols[0] = wallY
  cols[1] = floorZ
  cols[2] = backY
  for a in 0..1:
    let g = s.inst[a].lastGeom
    let baseIdx = 3 + a * 14
    # Blunt helical tacker barrel presses flat onto mesh/wall rather than plowing cloth sideways
    let shift = if a == 1 and s.inst[1].toolMode == tmTacker: g.eFwd * (-0.0060) else: Vec3Zero
    packVec3At(cols, baseIdx + 0, g.uBase + shift)
    packVec3At(cols, baseIdx + 3, g.uTip + shift)
    cols[baseIdx + 6] = g.profile.jawRadius + cm.thickness
    packVec3At(cols, baseIdx + 7, g.lBase + shift)
    packVec3At(cols, baseIdx + 10, g.lTip + shift)
    cols[baseIdx + 13] = g.profile.jawRadius + cm.thickness
    packVec3At(cols, 31 + a * 3, g.clevis)

  (active, pinVerts, pinTargets, pinSources, cols, graspMask)

proc set_cloth_external_state(
  h: int,
  posFlat, velFlat: openArray[float64],
  arm0Force, arm0Torque, arm1Force, arm1Torque: openArray[float64],
) {.exportpy.} =
  let s = sims[h]
  template cm: ClothMesh = s.mesh
  let nv = cm.pos.len
  if posFlat.len == nv * 3:
    for i in 0 ..< nv:
      let p = vec3(posFlat[3 * i], posFlat[3 * i + 1], posFlat[3 * i + 2])
      cm.prevPos[i] = cm.pos[i]
      cm.pos[i] = p
  if velFlat.len == nv * 3:
    for i in 0 ..< nv:
      cm.vel[i] = vec3(velFlat[3 * i], velFlat[3 * i + 1], velFlat[3 * i + 2])

  for tk in s.tacks.mitems:
    if tk.vertIdx >= 0 and tk.vertIdx < nv:
      tk.pos = cm.pos[tk.vertIdx]

  if arm0Force.len == 3 and arm0Torque.len == 3:
    let f0 = vec3(arm0Force[0], arm0Force[1], arm0Force[2])
    let t0 = vec3(arm0Torque[0], arm0Torque[1], arm0Torque[2])
    s.inst[0].force += f0
    s.inst[0].torque += t0
    if s.inst[0].clothGrasp.active:
      s.inst[0].clothGrasp.shearForce = norm(f0)
      s.inst[0].pinchForce = max(s.inst[0].pinchForce, s.inst[0].clothGrasp.clampForce)
  if arm1Force.len == 3 and arm1Torque.len == 3:
    let f1 = vec3(arm1Force[0], arm1Force[1], arm1Force[2])
    let t1 = vec3(arm1Torque[0], arm1Torque[1], arm1Torque[2])
    s.inst[1].force += f1
    s.inst[1].torque += t1
    if s.inst[1].clothGrasp.active:
      s.inst[1].clothGrasp.shearForce = norm(f1)
      s.inst[1].pinchForce = max(s.inst[1].pinchForce, s.inst[1].clothGrasp.clampForce)

proc finalize_external_cloth_frame(h: int) {.exportpy.} =
  let s = sims[h]
  for a in 0..1:
    s.inst[a].arm.feedbackDvrkWrench(s.inst[a].force, s.inst[a].torque, s.params.dt)

proc get_vessel(h, vid: int): (seq[float64], float64, int32) {.exportpy.} =
  template vs: Vessel = sims[h].vessels[VesselId(clamp(vid, 0, 1))]
  (packVec3s(vs.pos), vs.radius, ord(vs.bleeding).int32)

proc get_fibers(h: int): (seq[float64], seq[int32], seq[int32]) {.exportpy.} =
  let
    s = sims[h]
    nf = s.adhesions.len
  var
    ab = newSeqUninit[float64](nf * 6)
    kind = newSeqUninit[int32](nf)
    intact = newSeqUninit[int32](nf)
  for i, f in s.adhesions:
    packVec3At(ab, 6 * i, s.fem.pos[f.viscVert])
    packVec3At(ab, 6 * i + 3, s.fem.pos[f.wallVert])
    kind[i] = f.kind
    intact[i] = ord(f.intact).int32
  (ab, kind, intact)

proc get_stitches(h: int): (seq[float64], seq[int32]) {.exportpy.} =
  ## Returns 3x2x3 (left/right lip positions) and 3x3 flags (leftBitten, rightBitten, placed).
  let
    s = sims[h]
    ns = s.stitches.len
  var
    ab = newSeqUninit[float64](ns * 6)
    flags = newSeqUninit[int32](ns * 3)
  for i, st in s.stitches:
    packVec3At(ab, 6 * i, s.fem.pos[st.leftVert])
    packVec3At(ab, 6 * i + 3, s.fem.pos[st.rightVert])
    flags[3 * i + 0] = ord(st.leftBitten).int32
    flags[3 * i + 1] = ord(st.rightBitten).int32
    flags[3 * i + 2] = ord(st.placed).int32
  (ab, flags)

proc get_tacks(h: int): (seq[float64], seq[int32], seq[int32]) {.exportpy.} =
  let
    s = sims[h]
    nt = s.tacks.len
  var
    pos = newSeqUninit[float64](nt * 3)
    unsafe = newSeqUninit[int32](nt)
    lm = newSeqUninit[int32](nt)
  for i, tk in s.tacks:
    packVec3At(pos, 3 * i, tk.pos)
    unsafe[i] = ord(tk.isUnsafe).int32
    lm[i] = tk.landmark
  (pos, unsafe, lm)

proc get_droplets(h: int): (seq[float64], seq[int32]) {.exportpy.} =
  let
    s = sims[h]
    nd = s.droplets.len
  var
    pos = newSeqUninit[float64](nd * 3)
    kind = newSeqUninit[int32](nd)
  for i, dr in s.droplets:
    packVec3At(pos, 3 * i, dr.pos)
    kind[i] = ord(dr.isEnteric).int32
  (pos, kind)

proc get_landmarks(h: int): array[21, float64] {.exportpy.} =
  ## defectCenter, bowelCom, meshMedial, meshLateral, stitch0Mid, stitch1Mid, stitch2Mid
  let
    s = sims[h]
    bc = s.bowelCurrentCom()
    mMed = clothColMid(s.mesh, 0)
    mLat = clothColMid(s.mesh, s.mesh.nx)
  var sm: array[3, Vec3]
  for i in 0 ..< min(3, s.stitches.len):
    sm[i] = (s.fem.pos[s.stitches[i].leftVert] + s.fem.pos[s.stitches[i].rightVert]) * 0.5
  [
    s.defectCenter.x, s.defectCenter.y, s.defectCenter.z,
    bc.x, bc.y, bc.z,
    mMed.x, mMed.y, mMed.z,
    mLat.x, mLat.y, mLat.z,
    sm[0].x, sm[0].y, sm[0].z,
    sm[1].x, sm[1].y, sm[1].z,
    sm[2].x, sm[2].y, sm[2].z,
  ]

proc get_instrument(h, arm: int): (array[20, float64], array[4, int32]) {.exportpy.} =
  template d: Instrument = sims[h].inst[arm]
  let
    tip = d.tipWorld()
    back = d.shaftBackWorld()
  let graspTarget =
    if d.femGrasp.active: 1'i32 # bowel / omentum
    elif d.clothGrasp.active: 2'i32 # composite mesh
    else: 0'i32
  ([
    d.pos.x, d.pos.y, d.pos.z, d.quat.x, d.quat.y, d.quat.z, d.quat.w,
    tip.x, tip.y, tip.z, back.x, back.y, back.z,
    d.force.x, d.force.y, d.force.z, d.torque.x, d.torque.y, d.torque.z, d.jawAngle,
  ], [ord(d.toolMode).int32, graspTarget, ord(d.tackerFiring).int32, ord(d.femGrasp.active or d.clothGrasp.active).int32])

proc get_jaw_state(h, arm: int): (array[16, float64], array[3, int32]) {.exportpy.} =
  template d: Instrument = sims[h].inst[arm]
  if d.clothGrasp.active:
    var nAnc = 0'i32
    for anc in d.clothGrasp.anchors:
      if anc.active: inc nAnc
    let g = d.lastGeom
    return ([
      g.uBase.x, g.uBase.y, g.uBase.z, g.uTip.x, g.uTip.y, g.uTip.z,
      g.lBase.x, g.lBase.y, g.lBase.z, g.lTip.x, g.lTip.y, g.lTip.z,
      d.pinchForce, d.clothGrasp.clampForce, d.clothGrasp.shearForce, d.clothGrasp.slipDistMm,
    ], [nAnc, d.clothGrasp.slipEvents.int32, 10'i32])
  packJawState(d.lastGeom, d.femGrasp, d.pinchForce)

proc inject_complication(
  h, kind: int, rateMlS, initialPoolMl, splatter: float64,
  tx, ty, tz: float64, useCustomPos: bool,
) {.exportpy.} =
  ## Injects a realistic intraoperative IPOM-Plus complication:
  ##   kind=0: active adhesiolysis wall-bed ooze (controllable via atraumatic tip tamponade + suction-irrigation)
  ##   kind=1: right rectus epigastric arterial bleed + splatter
  ##   kind=2: enteric spill / contamination pool
  ##   kind=3: laparoscope lens blood splatter (cleared via saline irrigation lens-wash)
  let s = sims[h]
  let rate = if rateMlS > 0.0: rateMlS else: 2.4
  let fluidG = vec3(s.params.gravity.x, s.params.gravity.y * 0.20, s.params.gravity.z)
  case kind
  of 0:
    let tgt = if useCustomPos: vec3(tx, ty, tz) else: vec3(0.011, 0.016, 0.040) + s.off
    let wv = s.nearestVisceralFemVert(int32(orgWall), tgt)
    if wv >= 0'i32:
      s.spawnTissueBleeder(wv, int32(orgWall), rateMlS = rate, pulsatile = true, isBile = false)
      depositFemStain(s.fem, s.fem.pos[wv], 0.014, 0.35'f32)
    if initialPoolMl > 0.0:
      s.fluid.addFluidVolume(vec3(0.000, -0.004, 0.010) + s.off, initialPoolMl, fsBlood, spreadRadiusM = 0.016)
      s.bloodLossMl += initialPoolMl
      s.fluid.stepShallowWater(s.params.dt, fluidG, nSubsteps = 4)
  of 1:
    s.epigastricInjured = true
    s.vessels[vRightEpigastric].bleeding = true
    s.vessels[vRightEpigastric].bleedNodeIdx = 6
    if initialPoolMl > 0.0:
      s.fluid.addFluidVolume(vec3(0.000, -0.004, 0.010) + s.off, initialPoolMl, fsBlood, spreadRadiusM = 0.015)
      s.bloodLossMl += initialPoolMl
      s.fluid.stepShallowWater(s.params.dt, fluidG, nSubsteps = 4)
  of 2:
    let p = if useCustomPos: vec3(tx, ty, tz) else: vec3(0.000, -0.004, 0.010) + s.off
    let vol = if initialPoolMl > 0.0: initialPoolMl else: 3.5
    s.fluid.addFluidVolume(p, vol, fsBile, spreadRadiusM = 0.015)
    s.entericLeakMl += vol
    depositFemStain(s.fem, p, 0.015, 0.35'f32, isBile = true)
    s.fluid.stepShallowWater(s.params.dt, fluidG, nSubsteps = 4)
  of 3:
    s.lensSplatter = clamp(s.lensSplatter + (if splatter > 0.0: splatter else: 0.85), 0.0, 1.0)
  else: discard
  if kind != 3 and splatter > 0.0:
    s.lensSplatter = clamp(s.lensSplatter + splatter, 0.0, 1.0)

proc add_fluid_pool(h: int, wx, wy, wz, volMl: float64, species: int) {.exportpy.} =
  let s = sims[h]
  let sp = FluidSpecies(clamp(species, 0, 2))
  let fluidG = vec3(s.params.gravity.x, s.params.gravity.y * 0.20, s.params.gravity.z)
  s.fluid.addFluidVolume(vec3(wx, wy, wz), volMl, sp, spreadRadiusM = 0.015)
  s.fluid.stepShallowWater(s.params.dt, fluidG, nSubsteps = 4)

proc get_fluid_state(h: int): array[12, float64] {.exportpy.} =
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
    for vid in VesselId:
      template vs: Vessel = s.vessels[vid]
      if vs.bleeding and vs.bleedNodeIdx >= 0:
        let p = vs.pos[vs.bleedNodeIdx]
        bFound = 1.0; bx = p.x; by = p.y; bz = p.z
        bCoag = 0.0; bIsVessel = float64(ord(vid) + 1)
        break
  [
    (if dp.found: 1.0 else: 0.0), dp.pos.x, dp.pos.y, dp.pos.z, dp.depthM * 1000.0,
    bFound, bx, by, bz, bCoag, bIsVessel, s.lensSplatter,
  ]

proc get_telemetry(h: int): (array[19, float64], array[27, int32]) {.exportpy.} =
  let s = sims[h]
  var adhIntact, adhTotal, stitchesPlaced, safeTacks, unsafeTacks, activeBleeders: int32
  var activeBleedRate = 0.0
  for f in s.adhesions:
    inc adhTotal
    if f.intact: inc adhIntact
  for st in s.stitches:
    if st.placed: inc stitchesPlaced
  for tk in s.tacks:
    if tk.isUnsafe: inc unsafeTacks
    else: inc safeTacks
  for i in 0 ..< s.nBleeders:
    if s.bleeders[i].active:
      inc activeBleeders
      activeBleedRate += s.bleeders[i].rateMlS * clamp(1.0 - s.bleeders[i].coagProgress, 0.0, 1.0)
  for vid in VesselId:
    if s.vessels[vid].bleeding:
      inc activeBleeders
      activeBleedRate += 4.2
  if s.bowelInjured and s.bowelLeakVert >= 0:
    inc activeBleeders
    activeBleedRate += 3.6

  let bowelCom = s.bowelCurrentCom()
  let bowelRetrMm = max(0.0, s.bowelRestCom.y - bowelCom.y) * 1000.0
  let gapMm = s.currentDefectGapMm()
  let closeF = s.defectClosureFrac()
  let spread = s.meshSpreadFrac()
  let cov = s.defectCoverageFrac()
  let bowelRed = s.bowelEverReduced or s.bowelReducedNow()
  let fasciaClosed = stitchesPlaced >= 3 and closeF >= 0.62
  let meshPos = spread >= 0.78 and cov >= 0.84
  let innerCount = ord(s.tackInnerL).int32 + ord(s.tackInnerR).int32
  let outerCount = ord(s.tackOuterSupL).int32 + ord(s.tackOuterSupR).int32 + ord(s.tackOuterInfL).int32 + ord(s.tackOuterInfR).int32
  let allDoubleCrown = innerCount == 2 and outerCount == 4
  let noInjury = (not s.bowelInjured) and (not s.epigastricInjured)
  let cleanFinish = s.bloodLossMl < 1e-6 and s.entericLeakMl < 1e-6
  let recoveredFinish =
    activeBleeders == 0'i32 and
    s.fluid.bloodPoolMl < 0.65 and s.fluid.bilePoolMl < 0.45 and
    s.lensSplatter < 0.15 and
    s.bloodLossMl < 25.0 and s.entericLeakMl < 5.0
  let complete = ord(
    adhIntact == 0 and bowelRed and fasciaClosed and meshPos and allDoubleCrown and
    noInjury and (cleanFinish or recoveredFinish) and unsafeTacks == 0
  ).int32

  let leftTarget =
    if s.inst[0].femGrasp.active: 1'i32
    elif s.inst[0].clothGrasp.active: 2'i32
    else: 0'i32
  let rightTarget =
    if s.inst[1].clothGrasp.active: 2'i32
    else: 0'i32

  (
    [
      s.simTime, s.bloodLossMl, s.entericLeakMl, s.maxBowelStress,
      bowelRetrMm, gapMm, closeF, spread, cov, norm(s.inst[1].force),
      s.fluid.totalVolMl, s.fluid.bloodPoolMl, s.fluid.bilePoolMl, s.fluid.salinePoolMl,
      s.fluid.maxDepthMm, s.fluid.aspiratedBloodMl, s.fluid.irrigatedSalineMl,
      s.lensSplatter, activeBleedRate,
    ],
    [
      adhIntact, adhTotal, ord(bowelRed).int32,
      stitchesPlaced, ord(fasciaClosed).int32, ord(meshPos).int32,
      innerCount, outerCount, safeTacks, unsafeTacks,
      ord(s.tackInnerL).int32, ord(s.tackInnerR).int32,
      ord(s.tackOuterSupL).int32, ord(s.tackOuterSupR).int32,
      ord(s.tackOuterInfL).int32, ord(s.tackOuterInfR).int32,
      ord(s.bowelInjured).int32, ord(s.epigastricInjured).int32,
      s.tissueTears.int32, leftTarget, rightTarget,
      complete, s.toolCollisions.int32, ord(allDoubleCrown).int32,
      activeBleeders, s.hemostasisCount.int32, s.lensWashCount.int32,
    ],
  )

# Native Z-buffered endoscopic rendering

proc renderVentralFrame(s: VentralSim, cam: CamParams, warpDepthSeg = false) =
  s.fb.ensureSize(cam.width, cam.height)
  s.fb.clearEmpty()
  let ap = s.appearance
  let resp = s.phys.curRespDisp

  # 1. Deformable FEM organs FIRST (early-Z avoids overdraw on surrounding anterior wall arch)
  let wallMat = ap.styleTissueMat(
    makeTissueMat(
      rgb(184, 92, 98), specPow = 24.0'f32, specGain = 0.32'f32, fresnel = 0.16'f32,
      texAmp = 0.22'f32, texFreq = 220.0'f32, texKind = tkMuscleWall, bumpAmp = 0.28'f32, sss = 0.44'f32,
    ),
    clinicalBase = rgb(174, 102, 104), slot = 0, applyInflam = true,
  )
  let bowelMat = ap.styleTissueMat(
    makeTissueMat(
      rgb(218, 134, 132), specPow = 32.0'f32, specGain = 0.44'f32, fresnel = 0.22'f32,
      texAmp = 0.26'f32, texFreq = 240.0'f32, texKind = tkBowel, bumpAmp = 0.34'f32, sss = 0.44'f32,
    ),
    clinicalBase = rgb(192, 132, 130), slot = 1,
  )
  let omentMat = ap.styleTissueMat(
    makeTissueMat(
      rgb(232, 186, 94), specPow = 26.0'f32, specGain = 0.38'f32, fresnel = 0.18'f32,
      texAmp = 0.24'f32, texFreq = 260.0'f32, texKind = tkFat, bumpAmp = 0.32'f32, sss = 0.38'f32,
    ),
    clinicalBase = ap.drFatCol, slot = 2,
  )
  let organMats = [wallMat, bowelMat, omentMat]
  s.fb.drawFemMesh(cam, s.fem, organMats, [SegOrgan0, SegOrgan1, SegOrgan2])

  # Dark recessed hernia sac backdrop behind the open midline fascial gap
  let sacBgMat = makeTissueMat(rgb(64, 22, 28), specPow = 12.0'f32, specGain = 0.14'f32, fresnel = 0.06'f32, texAmp = 0.0'f32, texKind = tkNone, bumpAmp = 0.0'f32, sss = 0.15'f32)
  s.fb.drawSphere(cam, s.defectCenter + resp + vec3(0.0, 0.0115, 0.0), s.defectRz * 0.85, sacBgMat, SegOrgan0, minPixelRadius = 1.0)

  # 1b. Continuous curved anterior abdominal wall arch & inferior omental/bowel floor
  s.fb.drawStaticVisMesh(cam, s.surround, [wallMat, omentMat, bowelMat], SegBackground, offset = resp)

  # Pearlescent white-ivory fibrotic fascial rim tracing the live deformable left & right defect lips
  let rimMat = ap.styleTissueMat(
    makeTissueMat(rgb(230, 218, 212), specPow = 34.0'f32, specGain = 0.44'f32, fresnel = 0.20'f32, texAmp = 0.14'f32, texKind = tkLigament, bumpAmp = 0.16'f32, sss = 0.28'f32),
    clinicalBase = rgb(212, 196, 186), slot = 3,
  )
  for side in 0..1:
    let verts = if side == 0: s.leftLipVerts else: s.rightLipVerts
    for i in 0 ..< max(0, verts.len - 1):
      let pa = s.fem.pos[verts[i]] + vec3(0.0, -0.0008, 0.0)
      let pb = s.fem.pos[verts[i + 1]] + vec3(0.0, -0.0008, 0.0)
      s.fb.drawCapsule(cam, pa, pb, 0.00095, rimMat, SegOrgan0, minPixelRadius = 0.85)

  # 2. Bilateral Rectus-Sheath Epigastric Vessels (pulsatile arterial trunks at x = +-0.0215)
  let baseVMat = ap.styleTissueMat(
    makeTissueMat(rgb(218, 32, 46), specPow = 38.0'f32, specGain = 0.50'f32, fresnel = 0.22'f32, texAmp = 0.16'f32, texFreq = 280.0'f32, texKind = tkVessel, bumpAmp = 0.18'f32, sss = 0.46'f32),
    clinicalBase = rgb(174, 78, 84), slot = 0, isVessel = true,
  )
  for vid in VesselId:
    template vs: Vessel = s.vessels[vid]
    var arcS = 0.0
    for i in 0 ..< max(0, vs.pos.len - 1):
      let segLen = norm(vs.pos[i + 1] - vs.pos[i])
      let (radScale, blush) = s.phys.arteryRenderPulse(s.simTime, arcS, true)
      let vMat = stylePulsingArteryMat(baseVMat, blush)
      s.fb.drawCapsule(cam, vs.pos[i], vs.pos[i + 1], vs.radius * radScale, vMat, SegVessel1, minPixelRadius = 0.9, uOffset = arcS)
      arcS += segLen

  # 3. Vascularized Bowel & Omental Adhesion Fibers
  let adhMat = makeTissueMat(rgb(246, 226, 214), specPow = 18.0'f32, specGain = 0.24'f32, fresnel = 0.14'f32, texAmp = 0.0'f32, texKind = tkNone, bumpAmp = 0.0'f32, sss = 0.40'f32)
  for f in s.adhesions:
    if f.intact:
      s.fb.drawCapsule(cam, s.fem.pos[f.viscVert], s.fem.pos[f.wallVert], 0.00062, adhMat, SegFiber, minPixelRadius = 0.75)

  # 4. Primary Midline Fascial Closure Stitches (PDS monofilament loops + bite knots)
  let sutCol = if ap.isClinical(): rgb(78, 92, 148) else: rgb(64, 118, 248)
  let sutMat = makeTissueMat(sutCol, specPow = 42.0'f32, specGain = 0.56'f32, fresnel = 0.24'f32, texAmp = 0.22'f32, texFreq = 420.0'f32, texKind = tkBraidedSuture, bumpAmp = 0.22'f32, sss = 0.14'f32)
  for st in s.stitches:
    let pL = s.fem.pos[st.leftVert] + vec3(0.0, -0.0010, 0.0)
    let pR = s.fem.pos[st.rightVert] + vec3(0.0, -0.0010, 0.0)
    if st.placed:
      let mid = (pL + pR) * 0.5 + vec3(0.0, -0.0014, 0.0)
      s.fb.drawCapsule(cam, pL, mid, 0.00068, sutMat, SegSuture, minPixelRadius = 0.85)
      s.fb.drawCapsule(cam, mid, pR, 0.00068, sutMat, SegSuture, minPixelRadius = 0.85)
      s.fb.drawSphere(cam, mid, 0.00105, sutMat, SegSuture, minPixelRadius = 1.0)
    else:
      if st.leftBitten:
        s.fb.drawSphere(cam, pL, 0.00090, sutMat, SegSuture, minPixelRadius = 0.9)
      if st.rightBitten:
        s.fb.drawSphere(cam, pR, 0.00090, sutMat, SegSuture, minPixelRadius = 0.9)

  # 5. Fill remaining background cavity pixels before porous composite mesh
  s.fb.fillPeritonealCavity(cam, vec3(0.0, -0.024, 0.032) + s.off + resp)
  # Composite Anti-Adhesive Barrier Surgical Mesh
  let meshMat = makeTissueMat(
    if ap.isClinical(): rgb(216, 226, 232) else: rgb(220, 246, 248),
    specPow = 50.0'f32, specGain = 0.64'f32, fresnel = 0.26'f32,
    texAmp = 0.18'f32, texFreq = 320.0'f32, texKind = tkSurgicalMesh, bumpAmp = 0.0'f32, sss = 0.10'f32,
  )
  s.fb.drawClothMesh(
    cam, s.mesh, meshMat, SegMesh,
    isPorousMesh = true, poresU = 14.0'f32, poresV = 10.0'f32,
    stripeCol = ap.styleStripeColor(rgb(16, 168, 196)),
  )

  # 6. Double-Crown Helical Tacks
  for tk in s.tacks:
    s.fb.drawHelicalTack(cam, tk.pos, tk.normal, isUnsafe = tk.isUnsafe, warmEnv = true, clinicalMetal = ap.clinicalTools)

  # 7. Fluid Droplets (Crimson arterial bleed + Yellow-green enteric + Saline lavage) & Active Bleeders
  let bloodMat = makeTissueMat(rgb(228, 20, 30), specPow = 54.0'f32, specGain = 0.72'f32, fresnel = 0.28'f32, texAmp = 0.0'f32, texKind = tkNone, bumpAmp = 0.0'f32, sss = 0.45'f32)
  let entMat = makeTissueMat(rgb(154, 178, 34), specPow = 48.0'f32, specGain = 0.62'f32, fresnel = 0.24'f32, texAmp = 0.0'f32, texKind = tkNone, bumpAmp = 0.0'f32, sss = 0.40'f32)
  let salineMat = makeTissueMat(rgb(206, 238, 252), specPow = 76.0'f32, specGain = 0.88'f32, fresnel = 0.34'f32, texAmp = 0.0'f32, texKind = tkNone, bumpAmp = 0.0'f32, sss = 0.15'f32)
  for dr in s.droplets:
    if dr.isSaline:
      s.fb.drawSphere(cam, dr.pos, 0.00085, salineMat, SegSmoke, minPixelRadius = 0.75)
    elif dr.isEnteric:
      s.fb.drawSphere(cam, dr.pos, 0.00120, entMat, SegBileEnteric, minPixelRadius = 1.0)
    else:
      s.fb.drawSphere(cam, dr.pos, 0.00115, bloodMat, SegBlood, minPixelRadius = 1.0)
  for bi in 0 ..< s.nBleeders:
    template bl: TissueBleeder = s.bleeders[bi]
    if not bl.active: continue
    let p = s.fem.pos[bl.femVert] + vec3(0.0, -0.0014, 0.0)
    let rBl = 0.0014 * (0.45 + 0.55 * (1.0 - bl.coagProgress))
    s.fb.drawSphere(cam, p, rBl, (if bl.isBile: entMat else: bloodMat), (if bl.isBile: SegBileEnteric else: SegBlood), minPixelRadius = 1.1)

  # 8. Articulated Bimanual Instruments (+ curved needle + trumpet-valve suction-irrigator!)
  for a in 0..1:
    template d: Instrument = s.inst[a]
    let segId = if a == 0: SegToolLeft else: SegToolRight
    if a == 1 and d.toolMode == tmTacker:
      let (tCol, _) = ap.styleToolColors(rgb(32, 198, 214), rgb(206, 232, 244), 2)
      s.fb.drawHelicalTacker(cam, d.lastGeom, tCol, segId, firing = d.tackerFiring, warmEnv = true, clinicalMetal = ap.clinicalTools)
    elif a == 1 and d.toolMode == tmSuctionIrrigator:
      let (sCol, _) = ap.styleToolColors(rgb(34, 198, 168), rgb(212, 224, 236), 1)
      s.fb.drawSuctionIrrigator(
        cam, d.lastGeom, sCol, segId,
        suctionStrength = float32(s.suctionStrength),
        irrigateStrength = float32(s.irrigateStrength),
        warmEnv = true,
      )
    else:
      let (tbCollar, tbJaw, tVar) =
        if a == 0: (rgb(56, 148, 245), rgb(202, 218, 236), 0)
        else:
          case d.toolMode
          of tmDissector: (rgb(242, 178, 48), rgb(224, 208, 178), 1)
          of tmScissors: (rgb(238, 68, 138), rgb(236, 238, 246), 3)
          of tmNeedleDriver: (rgb(138, 92, 246), rgb(228, 232, 244), 4)
          of tmTacker: (rgb(32, 198, 214), rgb(206, 232, 244), 2)
          of tmSuctionIrrigator: (rgb(34, 198, 168), rgb(212, 224, 236), 1)
      let (collarCol, jawCol) = ap.styleToolColors(tbCollar, tbJaw, tVar)
      s.fb.drawInstrument(cam, d.lastGeom, collarCol, jawCol, segId, warmEnv = true)

      if a == 1 and d.toolMode == tmNeedleDriver:
        # Render curved 3/8-circle surgical suture needle held in needle driver + trailing PDS suture tail
        let needleMat = makeTissueMat(rgb(232, 238, 248), specPow = 82.0'f32, specGain = 0.92'f32, fresnel = 0.34'f32, texAmp = 0.10'f32, texKind = tkBrushedMetal, bumpAmp = 0.0'f32, sss = 0.0'f32)
        let hold = d.pos + qRot(d.quat, vec3(0.0, 0.0, 0.0110))
        let nPts = [
          hold + qRot(d.quat, vec3(0.0046, 0.0010, 0.0010)),
          hold + qRot(d.quat, vec3(0.0024, 0.0038, 0.0024)),
          hold + qRot(d.quat, vec3(-0.0005, 0.0054, 0.0034)),
          hold + qRot(d.quat, vec3(-0.0032, 0.0052, 0.0036)),
        ]
        for k in 0..2:
          s.fb.drawCapsule(cam, nPts[k], nPts[k + 1], 0.00048, needleMat, SegBagOrNeedle, minPixelRadius = 0.85)
        let tailEnd = hold + qRot(d.quat, vec3(0.0110, -0.0045, -0.0040))
        s.fb.drawCapsule(cam, nPts[0], tailEnd, 0.00040, sutMat, SegSuture, minPixelRadius = 0.70)

  # 9. Volumetric 2.5D Beer-Lambert peritoneal fluid pool + dynamic lens blood splatter
  if s.fluid.active:
    s.fb.drawFluidBasin(cam, s.fluid, simTime = s.simTime)

  s.fb.applyOptics(cam, s.optics, warmCavity = true, warpDepthSeg = warpDepthSeg, dynSplatter = float32(s.lensSplatter))

proc render_camera(
  h: int, ex, ey, ez, tx, ty, tz, ux, uy, uz, fovDeg: float64,
  width, height: int, includeDepthSeg: bool,
): (seq[byte], seq[byte], seq[byte]) {.exportpy.} =
  let s = sims[h]
  let cam = makeCam(vec3(ex, ey, ez), vec3(tx, ty, tz), vec3(ux, uy, uz), fovDeg, width, height)
  s.renderVentralFrame(cam, warpDepthSeg = includeDepthSeg)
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
    s.renderVentralFrame(cam, warpDepthSeg = includeDepthSeg)
    s.fb.appendFrame(includeDepthSeg, outRgb, outDepth, outSeg)
  (outRgb, outDepth, outSeg)
