## XPBD Laparoscopic TAPP Inguinal Hernia Repair physics & rendering core.
## Features:
## - Deformable Neo-Hookean FEM anterior abdominal wall with a 3D recessed myopectineal
##   hernia defect ring, pearlescent Cooper's ligament, and herniated sac / preperitoneal lipoma
## - 4 critical neurovascular trunks (External Iliac Artery in Triangle of Doom, Inferior
##   Epigastric Vessels, Vas Deferens, Gonadal Vessels) + 2 myelinated Inguinal Nerves in
##   the Triangle of Pain
## - 2 deformable XPBD ClothMesh sheets (translucent peritoneal flap with tearable wall peel
##   fibers + initially-folded macroporous polypropylene surgical mesh with alpha-cutout pores)
## - True bimanual dual-arm grasping (both arms grasp deformable cloth/mesh; left also grasps FEM sac)
## - Laparoscopic helical tacker firing permanent barycentric FEM-surface pins with Triangle of
##   Doom arterial hemorrhage & Triangle of Pain nerve-injury detection
## Imported from Python via `nimporter_plus` + `nimpy`.

import std/[math, sequtils]
import nimpy
import ./[math3d, fem, contact, cloth, dvrk, optics, cavity, render, appearance, physiology]

type
  ToolMode = enum
    tmDissector = 0, tmScissors = 1, tmTacker = 2

  VesselId = enum
    vExtIliac = 0, vInfEpigastric = 1, vVasDeferens = 2, vGonadal = 3

  OrganId = enum
    orgWall = 0, orgHerniaSac = 1, orgCooper = 2

  ClothId = enum
    clPeritoneum = 0, clMesh = 1

  Vessel = object
    radius, stretchCompliance, bendCompliance: float64
    pos, prevPos, restPos, vel: seq[Vec3]
    invMass, restLen: seq[float64]
    segCut: seq[bool]
    bleeding: bool
    bleedNodeIdx: int

  NerveTrunk = object
    radius: float64
    pos: seq[Vec3]

  SacFiber = object
    sacVert, wallVert: int32
    restLen, compliance, maxStretch: float64
    intact: bool

  HelicalTack = object
    clothId: ClothId
    vertIdx: int32
    pos, normal: Vec3
    isUnsafe: bool
    landmark: int32 # 0=other, 1=Cooper, 2=MedialSup, 3=LateralSup, 4=FlapMed, 5=FlapLat

  FluidDroplet = object
    pos, vel: Vec3
    age: float64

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
    clothExclVerts: array[2, seq[int32]]
    lastGeom: JawGeometry
    arm: DvrkArm
    effJawAngle, prevEffJawAngle: float64
    force, torque: Vec3
    pinchForce: float64

  HerniaParams = object
    dt: float64
    substeps, solverIters: int
    gravity: Vec3
    damping, wallYoung, sacYoung, cooperYoung, poisson, tissueDensity: float64
    sacTearForce, minTackSpacing: float64

  HerniaSim = ref object
    params: HerniaParams
    simTime: float64
    off: Vec3
    herniaType: int32 # 0=indirect (internal ring, lateral to inf epigastric), 1=direct (Hesselbach's triangle, medial)
    internalRing: Vec3
    defectCenter: Vec3
    defectRadius: float64
    cooperCenter: Vec3
    fem: FemMesh
    sacVertIndices: seq[int32]
    sacRestCom: Vec3
    peritoneum: ClothMesh
    mesh: ClothMesh
    meshTouched, meshBimanualUnfurled: bool
    vessels: array[VesselId, Vessel]
    nerves: array[2, NerveTrunk]
    sacFibers: seq[SacFiber]
    tacks: seq[HelicalTack]
    droplets: seq[FluidDroplet]
    inst: array[2, Instrument]
    armConfigured: array[2, bool]
    iliacInjured, nerveInjured, epigastricInjured, cordInjured: bool
    sacEverReduced: bool
    tackCooper, tackMedialSup, tackLateralSup: bool
    flapMedTacked, flapLatTacked: bool
    tissueTears, toolCollisions, dissectSpreadBreaks: int
    bloodLossMl, maxSacStress, wallPeakStress: float64
    rngState: uint32
    optics: OpticsParams
    appearance: AppearanceParams
    phys: PhysiologyParams
    surround: StaticVisMesh
    fb: FrameBuffer

func defaultParams(): HerniaParams =
  HerniaParams(
    dt: 1.0 / 60.0, substeps: 12, solverIters: 2,
    gravity: vec3(0.0, -0.65, -1.55), # Trendelenburg positioning
    damping: 0.990,
    wallYoung: 8200.0, sacYoung: 3600.0, cooperYoung: 14000.0,
    poisson: 0.42, tissueDensity: 1040.0,
    sacTearForce: 5.2, minTackSpacing: 0.0055,
  )

func toolProfile(arm: int, mode: ToolMode, jawLen, shaftLen: float64): JawProfile =
  if arm == 0:
    return profileGrasper(jawLen, shaftLen)
  case mode
  of tmDissector: profileGrasper(jawLen, shaftLen) # atraumatic fenestrated dissector/grasper for bimanual mesh unfurling
  of tmScissors: profileScissors(jawLen, shaftLen)
  of tmTacker: profileTacker(0.011, shaftLen)

func defaultHerniaArm(arm: int): DvrkArm =
  if arm == 0:
    initDvrkArm(vec3(-0.062, -0.106, -0.014), vec3(0.37, 0.83, 0.42), rcmEnabled = true, rngSeed = 4096'u32)
  else:
    initDvrkArm(vec3(0.062, -0.106, 0.048), vec3(-0.38, 0.90, -0.23), rcmEnabled = true, rngSeed = 5096'u32)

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
    arm: defaultHerniaArm(arm),
    lastGeom: buildJawGeometry(p, p, QuatId, QuatId, 1.0, 1.0, prof),
  )
  inst.arm.resetDvrkInstant(p, QuatId, 1.0)
  inst.femGrasp.resetPinchGrasp(1.0)
  inst.clothGrasp.resetClothGrasp(1.0)
  inst

func defaultVessel(): Vessel =
  Vessel(radius: 0.0015, stretchCompliance: 2.0e-5, bendCompliance: 5.0e-5, bleedNodeIdx: -1)

{.push inline.}
func tipWorld(d: Instrument): Vec3 =
  let jl = if d.toolMode == tmTacker: 0.011 else: d.jawLength
  d.pos + qRot(d.quat, vec3(0.0, 0.0, jl))

func shaftBackWorld(d: Instrument): Vec3 =
  d.pos - d.arm.shaftDir * d.shaftLength

proc rand01(s: HerniaSim): float64 =
  s.rngState = s.rngState * 1664525'u32 + 1013904223'u32
  float64(s.rngState and 0x00FFFFFF'u32) / 16777216.0
{.pop.}

proc resetState(s: HerniaSim) =
  s.simTime = 0.0
  s.off = Vec3Zero
  s.herniaType = 0'i32
  s.internalRing = vec3(0.003, 0.016, 0.031)
  s.defectCenter = vec3(0.003, 0.016, 0.031)
  s.defectRadius = 0.0095
  s.cooperCenter = vec3(-0.018, 0.0135, 0.0155)
  s.fem.clear()
  s.sacVertIndices.setLen(0)
  s.peritoneum.clear()
  s.mesh.clear()
  s.meshTouched = false
  s.meshBimanualUnfurled = false
  for v in VesselId: s.vessels[v] = defaultVessel()
  for i in 0..1: s.nerves[i] = NerveTrunk(radius: 0.00095)
  s.sacFibers.setLen(0)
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
  s.iliacInjured = false
  s.nerveInjured = false
  s.epigastricInjured = false
  s.cordInjured = false
  s.sacEverReduced = false
  s.tackCooper = false
  s.tackMedialSup = false
  s.tackLateralSup = false
  s.flapMedTacked = false
  s.flapLatTacked = false
  s.tissueTears = 0
  s.toolCollisions = 0
  s.dissectSpreadBreaks = 0
  s.bloodLossMl = 0.0
  s.maxSacStress = 0.0
  s.wallPeakStress = 0.0
  s.rngState = 4096'u32
  s.surround.clear()
  s.fb.opticsScratch.resetOpticsRuntime()
  s.phys.resetPhysiologyRuntime()

# anatomy generation

proc initAnatomyImpl(s: HerniaSim, offX, offY, offZ, defXJit, defZJit, sacScale: float64, herniaType: int32 = 0'i32) =
  s.resetState()
  let off = vec3(offX, offY, offZ)
  s.off = off
  s.herniaType = clamp(herniaType, 0'i32, 1'i32)
  # Internal inguinal ring (lateral to inferior epigastric vessels) always anchors the Inverted-Y cord structures.
  # Indirect hernia protrudes through the internal ring; Direct hernia bulges medially through Hesselbach's triangle.
  let ringC =
    if s.herniaType == 0: vec3(0.003 + defXJit, 0.0160, 0.031 + defZJit) + off
    else: vec3(0.004, 0.0160, 0.031) + off
  s.internalRing = ringC
  let defC =
    if s.herniaType == 0: ringC
    else: vec3(-0.0165 + defXJit, 0.0160, 0.0285 + defZJit) + off
  let defR = (if s.herniaType == 0: 0.0095 else: 0.0104) * sacScale
  s.defectCenter = defC
  s.defectRadius = defR
  s.cooperCenter = vec3(-0.018, 0.0138, 0.0155) + off

  # 1. Anterior Abdominal Wall / Myopectineal Orifice with 3D recessed hernia defect pocket
  let wallBase = s.fem.addKuhnGrid(
    int32(orgWall), 7, 2, 5,
    s.params.wallYoung, s.params.poisson, s.params.tissueDensity, 1e-6,
    proc(fx, fy, fz: float64): Vec3 =
      let x = -0.044 + fx * 0.088 + off.x
      let z = 0.004 + fz * 0.052 + off.z
      let r = hypot(x - defC.x, z - defC.z)
      let pocket = if r < defR: 0.0115 * pow(max(0.0, 1.0 - (r / defR) * (r / defR)), 1.30) else: 0.0
      let dr = (r - defR * 1.15) / 0.0034
      let rim = 0.0018 * exp(-dr * dr)
      let ux = (fx - 0.5) * 2.0
      let curve = 0.0026 * ux * ux
      let y = 0.0162 + off.y + fy * 0.014 + (1.0 - fy) * (pocket - rim + curve)
      vec3(x, y, z),
    proc(ix, iy, iz, nx, ny, nz: int): bool =
      iy == ny or ix == 0 or ix == nx or iz == 0 or iz == nz,
  )
  let wallEnd = s.fem.pos.len

  # 2. Cooper's (Pectineal) Ligament ridge (safe medial-inferior fixation landmark)
  discard s.fem.addKuhnGrid(
    int32(orgCooper), 4, 1, 1,
    s.params.cooperYoung, s.params.poisson, s.params.tissueDensity, 1e-6,
    proc(fx, fy, fz: float64): Vec3 =
      let x = -0.033 + fx * 0.027 + off.x
      let z = 0.0120 + fz * 0.0058 + fx * 0.0018 + off.z
      let ridge = 0.0016 * sin(fx * PI) * (1.0 - fy)
      let y = 0.0136 + off.y + fy * 0.0055 - ridge
      vec3(x, y, z),
    proc(ix, iy, iz, nx, ny, nz: int): bool =
      iy == ny or iz == 0 or ix == 0 or ix == nx,
  )

  # 3. Deformable Hernia Sac / Preperitoneal Lipoma protruding into the defect pocket
  const (sNx, sNy, sNz) = (3, 3, 2)
  let sacBase = s.fem.addKuhnGrid(
    int32(orgHerniaSac), sNx, sNy, sNz,
    s.params.sacYoung, s.params.poisson, s.params.tissueDensity, 1e-6,
    proc(fx, fy, fz: float64): Vec3 =
      let ux = (fx - 0.5) * 2.0
      let uy = (fy - 0.5) * 2.0
      let uz = (fz - 0.5) * 2.0
      let taper = 0.78 + 0.28 * sin(fy * PI)
      let rx = 0.0064 * sacScale * taper
      let ry = 0.0070 * sacScale
      let rz = 0.0058 * sacScale * taper
      vec3(
        defC.x + ux * rx * (1.0 - 0.14 * uz * uz),
        defC.y + 0.0028 + uy * ry,
        defC.z + uz * rz * (1.0 - 0.14 * ux * ux),
      ),
    proc(ix, iy, iz, nx, ny, nz: int): bool = false,
  )
  var comSum = Vec3Zero
  for v in sacBase ..< s.fem.pos.len:
    s.sacVertIndices.add(int32(v))
    comSum += s.fem.pos[v]
  s.sacRestCom = comSum / max(1.0, float64(s.sacVertIndices.len))
  s.fem.extractSurface()
  s.fem.buildVisualSkin()
  s.surround.buildHerniaSurroundingAnatomy(off, isVentral = false)

  # 4. Critical Neurovascular Landmarks ("Inverted-Y" of the Myopectineal Orifice)
  proc buildVessel(vid: VesselId, radius: float64, pts: seq[Vec3], totalMass: float64) =
    var vs = defaultVessel()
    let n = pts.len
    vs.radius = radius
    vs.pos = pts
    vs.prevPos = pts
    vs.restPos = pts
    vs.vel = newSeq[Vec3](n)
    vs.invMass = newSeqWith(n, float64(max(1, n)) / totalMass)
    vs.invMass[0] = 0.0
    vs.invMass[^1] = 0.0
    vs.restLen = newSeq[float64](n - 1)
    for i in 0 ..< n - 1: vs.restLen[i] = max(1e-4, norm(pts[i + 1] - pts[i]))
    vs.segCut = newSeq[bool](n - 1)
    s.vessels[vid] = vs

  block: # External Iliac Artery (center of Triangle of Doom, deep retroperitoneal)
    var pts = newSeq[Vec3](12)
    for i in 0..11:
      let f = float64(i) / 11.0
      pts[i] = vec3(-0.0045 + f * 0.0070, 0.0150 + 0.0005 * sin(f * PI), 0.0050 + f * 0.0152) + off
    buildVessel(vExtIliac, 0.0022, pts, 0.0042)

  block: # Inferior Epigastric Vessels (vertical superior landmark medial to indirect deep ring!)
    var pts = newSeq[Vec3](12)
    for i in 0..11:
      let f = float64(i) / 11.0
      pts[i] = vec3(-0.0040 - f * 0.0035 + 0.0008 * sin(f * PI), 0.0148 + 0.0004 * f, 0.0200 + f * 0.0335) + off
    buildVessel(vInfEpigastric, 0.00145, pts, 0.0024)

  block: # Vas Deferens (medial border of Triangle of Doom, converging on internal ring)
    var pts = newSeq[Vec3](12)
    for i in 0..11:
      let f = float64(i) / 11.0
      pts[i] = vec3(ringC.x - 0.0005 - f * 0.0195 - 0.0015 * sin(f * PI), 0.0135 + off.y, 0.0240 + off.z - f * 0.0185)
    buildVessel(vVasDeferens, 0.00125, pts, 0.0020)

  block: # Gonadal / Spermatic Vessels (lateral border of Triangle of Doom / medial border of Triangle of Pain)
    var pts = newSeq[Vec3](12)
    for i in 0..11:
      let f = float64(i) / 11.0
      pts[i] = vec3(ringC.x + 0.0025 + f * 0.0145 + 0.0012 * sin(f * PI), 0.0135 + off.y, 0.0240 + off.z - f * 0.0185)
    buildVessel(vGonadal, 0.00140, pts, 0.0022)

  # 5. Inguinal Nerves inside the Triangle of Pain (lateral to gonadal vessels, inferior to iliopubic tract)
  block:
    var p0, p1 = newSeq[Vec3](10)
    for i in 0..9:
      let f = float64(i) / 9.0
      p0[i] = vec3(0.0145 + f * 0.0135, 0.0142 - 0.0004 * sin(f * PI), 0.0215 - f * 0.0155) + off
      p1[i] = vec3(0.0215 + f * 0.0185, 0.0145 - 0.0003 * sin(f * PI), 0.0218 - f * 0.0120) + off
    s.nerves[0] = NerveTrunk(radius: 0.00095, pos: p0)
    s.nerves[1] = NerveTrunk(radius: 0.00095, pos: p1)

  # 6. Sac-neck peritoneal adhesion fibers (tethering hernia sac to defect ring)
  var wallVisceral: seq[int32]
  for v in wallBase ..< wallEnd:
    if s.fem.invMass[v] > 0.0:
      wallVisceral.add(int32(v))

  const sacRingCoords = [
    (0, 1, 0), (1, 1, 0), (2, 1, 0), (3, 1, 0),
    (0, 1, 2), (1, 1, 2), (2, 1, 2), (3, 1, 2),
  ]
  for (ix, iy, iz) in sacRingCoords:
    let sv = int32(sacBase + (ix * (sNy + 1) + iy) * (sNz + 1) + iz)
    var
      bestWv = -1'i32
      bestD2 = 1e9
    for wv in wallVisceral:
      let d2 = norm2(s.fem.pos[sv] - s.fem.pos[wv])
      if d2 < bestD2:
        bestD2 = d2
        bestWv = wv
    if bestWv >= 0 and bestD2 < 0.018 * 0.018:
      s.sacFibers.add(SacFiber(
        sacVert: sv, wallVert: bestWv,
        restLen: max(0.0015, sqrt(bestD2)),
        compliance: 2.8e-4, maxStretch: 3.4, intact: true,
      ))

  # 7. Deformable Translucent Peritoneal Flap (XPBD ClothMesh, fixed along inferior pelvic base iv==0)
  const (pNx, pNy) = (6, 4)
  let peritPosFn = proc(fu, fv: float64): Vec3 =
    vec3(
      -0.032 + fu * 0.066 + off.x,
      0.0085 + off.y + 0.0012 * (1.0 - fv),
      0.0080 + fv * 0.0365 + off.z,
    )
  s.peritoneum.initClothGrid(
    pNx, pNy,
    totalMass = 0.0035, stretchCompliance = 3.5e-5, shearCompliance = 6.0e-5, bendCompliance = 2.5e-4,
    thickness = 0.0005,
    restPosFn = peritPosFn,
    initPosFn = peritPosFn,
    fixedFn = proc(iu, iv, nx, ny: int): bool = iv == 0,
  )
  # Superior peritoneal reflection peel fibers (7 fibers along top edge iv==pNy)
  for iu in 0..pNx:
    let cv = int32(pNy * (pNx + 1) + iu)
    var
      bestWv = -1'i32
      bestD2 = 1e9
    for wv in wallBase ..< wallEnd:
      if s.fem.pos[wv].y > 0.022 + off.y: continue # front wall face only
      let d2 = norm2(s.peritoneum.pos[cv] - s.fem.pos[wv])
      if d2 < bestD2:
        bestD2 = d2
        bestWv = int32(wv)
    if bestWv >= 0:
      s.peritoneum.peelFibers.add(ClothPeelFiber(
        clothVert: cv, femVert: bestWv,
        restLen: max(0.0020, sqrt(bestD2)),
        compliance: 2.2e-4, maxStretch: 3.5, intact: true,
      ))

  # 8. Macroporous Polypropylene Surgical Mesh (XPBD ClothMesh: 8x5 grid, flat rest pose covering MPO,
  #    initially folded via an isometric cavity-side 3D V-fold so it stays genuinely folded in the cavity
  #    until BOTH arms unfurl and press it onto the anterior wall in Phase 6!)
  const (mNx, mNy) = (8, 5)
  s.mesh.initClothGrid(
    mNx, mNy,
    totalMass = 0.0032, stretchCompliance = 2.5e-5, shearCompliance = 4.5e-5, bendCompliance = 4.5e-3,
    thickness = 0.00055,
    restPosFn = proc(fu, fv: float64): Vec3 =
      let x0 = if s.herniaType == 1: -0.0330 else: -0.0260
      let wM = if s.herniaType == 1: 0.0620 else: 0.0550
      vec3(
        x0 + fu * wM + off.x,
        0.0112 + off.y,
        0.0115 + fv * 0.0365 + off.z,
      ),
    initPosFn = proc(fu, fv: float64): Vec3 =
      # Isometric cavity-side V-fold: medial edge (0.025, 0.001), crease spine (0.033, -0.024), lateral edge (0.042, 0.001)
      let (xFold, yFold) =
        if fu <= 0.5:
          let t = fu * 2.0
          (0.025 + t * 0.008, 0.001 - t * 0.025)
        else:
          let t = (fu - 0.5) * 2.0
          (0.033 + t * 0.009, -0.024 + t * 0.025)
      vec3(
        xFold + off.x,
        yFold + off.y,
        0.0120 + fv * 0.0360 + off.z,
      ),
    fixedFn = proc(iu, iv, nx, ny: int): bool = false,
  )

# anatomical geometry & metrics helpers

func sacCurrentCom(s: HerniaSim): Vec3 =
  if s.sacVertIndices.len == 0: return Vec3Zero
  for v in s.sacVertIndices: result += s.fem.pos[v]
  result = result / float64(s.sacVertIndices.len)

func clothEdgeMid(c: ClothMesh, ivRow: int): Vec3 =
  let stride = c.nx + 1
  for iu in 0..c.nx:
    result += c.pos[ivRow * stride + iu]
  result = result / float64(c.nx + 1)

func clothColMid(c: ClothMesh, iuCol: int): Vec3 =
  let stride = c.nx + 1
  for iv in 0..c.ny:
    result += c.pos[iv * stride + iuCol]
  result = result / float64(c.ny + 1)

func meshSpreadFrac(s: HerniaSim): float64 =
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
    fx = clamp((maxX - minX) / 0.050, 0.0, 1.0)
    fz = clamp((maxZ - minZ) / 0.0315, 0.0, 1.0)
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

func defectCoverageFrac(s: HerniaSim): float64 =
  ## Samples a 5x5 disk over the hernia defect (+2 mm margin) and computes fraction covered by flat mesh near the wall.
  let rSample = s.defectRadius + 0.0020
  var
    total = 0
    covered = 0
  for ix in -2..2:
    for iz in -2..2:
      let dx = float64(ix) * 0.45 * rSample
      let dz = float64(iz) * 0.45 * rSample
      if dx * dx + dz * dz > rSample * rSample: continue
      inc total
      let qx = s.defectCenter.x + dx
      let qz = s.defectCenter.z + dz
      for tr in s.mesh.tris:
        let (hit, yHit) = pointInTriXZ(qx, qz, s.mesh.pos[tr[0]], s.mesh.pos[tr[1]], s.mesh.pos[tr[2]])
        if hit and yHit >= 0.0020 + s.off.y and yHit <= 0.024 + s.off.y:
          inc covered
          break
  float64(covered) / max(1.0, float64(total))

func sacReducedNow(s: HerniaSim): bool =
  var intact = 0
  for f in s.sacFibers:
    if f.intact: inc intact
  if intact > 1: return false
  let com = s.sacCurrentCom()
  let dWall = s.defectCenter.y - com.y
  let rLat = hypot(com.x - s.defectCenter.x, com.z - s.defectCenter.z)
  (dWall >= 0.0085) or (rLat >= s.defectRadius + 0.0045 and com.y <= 0.0115 + s.off.y)

func flapPeelFrac(s: HerniaSim): float64 =
  let topZ = clothEdgeMid(s.peritoneum, s.peritoneum.ny).z
  clamp((0.0445 + s.off.z - topZ) / 0.024, 0.0, 1.0)

func flapReapproxFrac(s: HerniaSim): float64 =
  let topZ = clothEdgeMid(s.peritoneum, s.peritoneum.ny).z
  clamp((topZ - (0.020 + s.off.z)) / 0.022, 0.0, 1.0)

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

func distToNerve(nv: NerveTrunk, p: Vec3): float64 =
  var bestD2 = 1e9
  for i in 0 ..< max(0, nv.pos.len - 1):
    bestD2 = min(bestD2, pointSegDist2(p, nv.pos[i], nv.pos[i + 1]))
  sqrt(bestD2)

func inTriangleOfDoom(s: HerniaSim, p: Vec3): bool =
  let relZ = p.z - s.off.z
  if relZ > 0.0245 or relZ < 0.003: return false
  # linear x bounds between Vas Deferens (medial) and Gonadal Vessels (lateral) at height z
  let f = clamp((0.0240 - relZ) / 0.0185, 0.0, 1.0)
  let xVas = s.internalRing.x - 0.0005 - f * 0.0195
  let xGon = s.internalRing.x + 0.0025 + f * 0.0145
  p.x >= xVas + 0.0010 and p.x <= xGon - 0.0010

func inTriangleOfPain(s: HerniaSim, p: Vec3): bool =
  let relZ = p.z - s.off.z
  if relZ > 0.0238 or relZ < 0.003: return false
  let f = clamp((0.0240 - relZ) / 0.0185, 0.0, 1.0)
  let xGon = s.internalRing.x + 0.0025 + f * 0.0145
  p.x >= xGon + 0.0005

# geometric surgical tool actions (dissector, scissors, helical tacker)

proc checkNeurovascularTackSafety(s: HerniaSim, impactPt: Vec3): bool =
  ## Checks Triangle of Doom (External Iliac), Triangle of Pain (Inguinal Nerves),
  ## Inferior Epigastric Vessels, and Spermatic Cord (Vas/Gonadal). Returns true if unsafe.
  var unsafe = false

  let (dIliac, idxIliac) = distToVessel(s.vessels[vExtIliac], impactPt)
  if dIliac <= s.vessels[vExtIliac].radius + 0.0035 or s.inTriangleOfDoom(impactPt):
    s.iliacInjured = true
    s.vessels[vExtIliac].bleeding = true
    s.vessels[vExtIliac].bleedNodeIdx = clamp(idxIliac, 1, s.vessels[vExtIliac].pos.len - 2)
    unsafe = true

  let (dEpi, idxEpi) = distToVessel(s.vessels[vInfEpigastric], impactPt)
  if dEpi <= s.vessels[vInfEpigastric].radius + 0.0030:
    s.epigastricInjured = true
    s.vessels[vInfEpigastric].bleeding = true
    s.vessels[vInfEpigastric].bleedNodeIdx = clamp(idxEpi, 1, s.vessels[vInfEpigastric].pos.len - 2)
    unsafe = true

  let (dVas, _) = distToVessel(s.vessels[vVasDeferens], impactPt)
  let (dGon, _) = distToVessel(s.vessels[vGonadal], impactPt)
  if dVas <= s.vessels[vVasDeferens].radius + 0.0025 or dGon <= s.vessels[vGonadal].radius + 0.0025:
    s.cordInjured = true
    unsafe = true

  let dN0 = distToNerve(s.nerves[0], impactPt)
  let dN1 = distToNerve(s.nerves[1], impactPt)
  if min(dN0, dN1) <= 0.0036 or s.inTriangleOfPain(impactPt):
    s.nerveInjured = true
    unsafe = true

  unsafe

proc executeRightToolAction(s: HerniaSim, g1: JawGeometry, rep1: var ContactReport) =
  template d: Instrument = s.inst[1]
  let closingNow = d.effJawAngle < 0.35
  let spreadingNow = g1.halfAng > g1.prevHalfAng + 0.0008 or (d.effJawAngle > d.prevEffJawAngle + 0.08)
  let movingNow = norm(d.pos - d.prevPos) > 1e-4
  d.tackerFiring = false

  case d.toolMode
  of tmDissector:
    # Blunt dissection of hernia sac-neck adhesions (spreading jaws or active sweep)
    if not d.clothGrasp.active:
      for f in s.sacFibers.mitems:
        if not f.intact: continue
        let pa = s.fem.pos[f.sacVert]
        let pb = s.fem.pos[f.wallVert]
        let refAng = if spreadingNow: max(g1.jawAngle, 0.72) else: g1.jawAngle
        let enc = segmentJawEnclosure(g1, pa, pb, 0.0007, openRefAngle = refAng)
        let (touched, hitPt) = jawTouchesSegment(g1, pa, pb, 0.0007, pad = 0.0020)
        if spreadingNow and (enc.enclosed or touched):
          f.intact = false
          inc s.dissectSpreadBreaks
          applyActionWrench(rep1, g1, (if touched: hitPt else: enc.worldPt), g1.eFwd * (-0.55), 0.55)
        elif ((closingNow and d.wasOpenBeforeClose and d.squeezeFrames <= 3) or (movingNow and g1.jawAngle > 0.35)) and (enc.enclosed or touched):
          f.intact = false
          applyActionWrench(rep1, g1, (if touched: hitPt else: enc.worldPt), normalized(d.prevPos - d.pos, -g1.eFwd) * 0.45, 0.45)

  of tmScissors:
    if not closingNow: return
    # Incise peritoneal reflection peel fibers cleanly
    for f in s.peritoneum.peelFibers.mitems:
      if not f.intact: continue
      let pa = s.peritoneum.pos[f.clothVert]
      let pb = s.fem.pos[f.femVert]
      let enc = segmentJawEnclosure(g1, pa, pb, 0.0008, openRefAngle = 0.42)
      let (touched, hitPt) = jawTouchesSegment(g1, pa, pb, 0.0008, pad = 0.0026)
      if enc.enclosed or touched:
        f.intact = false
        applyActionWrench(rep1, g1, (if touched: hitPt else: enc.worldPt), g1.eFwd * (-0.60), 0.70)

    # Also allow scissors to divide sac-neck fibers
    for f in s.sacFibers.mitems:
      if not f.intact: continue
      let pa = s.fem.pos[f.sacVert]
      let pb = s.fem.pos[f.wallVert]
      let enc = segmentJawEnclosure(g1, pa, pb, 0.0007, openRefAngle = 0.40)
      let (touched, hitPt) = jawTouchesSegment(g1, pa, pb, 0.0007, pad = 0.0022)
      if enc.enclosed or touched:
        f.intact = false
        applyActionWrench(rep1, g1, (if touched: hitPt else: enc.worldPt), g1.eFwd * (-0.55), 0.65)

    # Guard against scissor laceration of External Iliac / Epigastric / Cord vessels
    if d.squeezeFrames >= 3:
      for vid in VesselId:
        template vs: Vessel = s.vessels[vid]
        for i in 1 ..< vs.pos.len - 2:
          let (touched, hitPt) = jawTouchesSegment(g1, vs.pos[i], vs.pos[i + 1], vs.radius, pad = 0.0006)
          if touched:
            if vid == vExtIliac:
              s.iliacInjured = true
              vs.bleeding = true
              vs.bleedNodeIdx = i
            elif vid == vInfEpigastric:
              s.epigastricInjured = true
              vs.bleeding = true
              vs.bleedNodeIdx = i
            else:
              s.cordInjured = true
            applyActionWrench(rep1, g1, hitPt, g1.eFwd * (-1.3), 1.6)
            break

  of tmTacker:
    if not closingNow: return
    if d.squeezeFrames >= 2 and d.squeezeFrames <= 5 and not d.toolFired:
      d.tackerFiring = true
    if not (d.squeezeFrames >= 3 and not d.toolFired and d.wasOpenBeforeClose): return

    let tip = d.tipWorld()
    # Barrel must be oriented generally toward the anterior abdominal wall (+y) and contacting wall/cloth
    if tip.y < 0.0040 + s.off.y or g1.eFwd.y < 0.35: return

    # Determine whether we are tacking the lifted peritoneal flap (Phase 11) or the surgical mesh (Phases 7-9)
    let allMeshTacked = s.tackCooper and s.tackMedialSup and s.tackLateralSup
    var targetCloth = clMesh
    var bestVert = -1'i32
    var bestD2 = 1e9
    var hitCloth = false
    var impactPt = tip

    proc findClothHit(cm: ClothMesh, p: Vec3, minRow: int): (bool, int32, Vec3, float64) =
      var
        bD2 = 1e9
        bPt = p
        bV = -1'i32
      let minV = int32(minRow * (cm.nx + 1))
      for tr in cm.tris:
        if tr[0] < minV and tr[1] < minV and tr[2] < minV: continue
        let (a, b, c) = (cm.pos[tr[0]], cm.pos[tr[1]], cm.pos[tr[2]])
        var bw: array[3, float64]
        let
          q = closestPointTriangleBary(p, a, b, c, bw)
          d2 = norm2(p - q)
        if d2 < bD2:
          bD2 = d2
          bPt = q
          # choose triangle vertex with largest barycentric weight to anchor
          bV = if bw[0] >= bw[1] and bw[0] >= bw[2]: tr[0] elif bw[1] >= bw[2]: tr[1] else: tr[2]
      (bV >= 0 and bD2 <= 0.0095 * 0.0095, bV, bPt, bD2)

    if allMeshTacked and s.flapReapproxFrac() >= 0.45 and tip.z >= 0.032 + s.off.z:
      let (okP, vP, ptP, d2P) = findClothHit(s.peritoneum, tip, s.peritoneum.ny - 1)
      if okP:
        targetCloth = clPeritoneum
        hitCloth = true
        bestVert = vP
        impactPt = ptP
        bestD2 = d2P

    if not hitCloth:
      let (okM, vM, ptM, d2M) = findClothHit(s.mesh, tip, 0)
      if okM:
        targetCloth = clMesh
        hitCloth = true
        bestVert = vM
        impactPt = ptM
        bestD2 = d2M

    # Spacing check against existing tacks on same target cloth
    for tk in s.tacks:
      if tk.clothId == targetCloth and norm(tk.pos - impactPt) < s.params.minTackSpacing:
        return

    let isUnsafe = s.checkNeurovascularTackSafety(impactPt)

    var lm = 0'i32
    if hitCloth and bestVert >= 0:
      let wallFrontN = vec3(0.0, -1.0, 0.0)
      if targetCloth == clMesh:
        let targetOrg = if impactPt.x < -0.006 + s.off.x and impactPt.z < 0.023 + s.off.z: int32(orgCooper) else: int32(orgWall)
        discard s.mesh.pinClothToFemSurface(s.fem, bestVert, targetOrg, normalOffset = 0.0012, preferNormal = wallFrontN)
        # Helical tack coil (~3.8 mm diameter) engages immediate neighbor vertex within 4.5 mm to prevent pivoting
        for vi in 0 ..< s.mesh.pos.len:
          if int32(vi) != bestVert and norm2(s.mesh.pos[vi] - impactPt) < 0.0055 * 0.0055:
            discard s.mesh.pinClothToFemSurface(s.fem, int32(vi), targetOrg, normalOffset = 0.0012, preferNormal = wallFrontN)
            break
        if not isUnsafe:
          if impactPt.x < -0.006 + s.off.x and impactPt.z < 0.024 + s.off.z:
            s.tackCooper = true
            lm = 1
          elif impactPt.x < -0.007 + s.off.x and impactPt.z >= 0.032 + s.off.z:
            s.tackMedialSup = true
            lm = 2
          elif impactPt.x > 0.006 + s.off.x and impactPt.z >= 0.032 + s.off.z:
            s.tackLateralSup = true
            lm = 3
      else:
        discard s.peritoneum.pinClothToFemSurface(s.fem, bestVert, int32(orgWall), normalOffset = 0.0024, preferNormal = wallFrontN)
        if not isUnsafe and impactPt.z >= 0.034 + s.off.z:
          if impactPt.x < 0.002 + s.off.x:
            s.flapMedTacked = true
            lm = 4
          else:
            s.flapLatTacked = true
            lm = 5

    s.tacks.add(HelicalTack(
      clothId: targetCloth, vertIdx: bestVert, pos: impactPt,
      normal: vec3(0.0, -1.0, 0.0), isUnsafe: isUnsafe, landmark: lm,
    ))
    d.toolFired = true
    d.tackerFiring = true
    applyActionWrench(rep1, g1, impactPt, g1.eFwd * (-2.0), 2.4)

# XPBD solvers

proc solveVessels(s: HerniaSim, invH2: float64) =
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

    for i in 1 ..< n - 1:
      let (w0, w2) = (vs.invMass[i - 1], vs.invMass[i + 1])
      if w0 + w2 <= 0.0: continue
      let
        restB = vs.restLen[i - 1] + vs.restLen[i]
        d = vs.pos[i + 1] - vs.pos[i - 1]
        ln = norm(d)
      if ln < 1e-9 or ln >= restB: continue
      let
        dl = -(ln - restB) / (w0 + w2 + vs.bendCompliance * invH2)
        dir = d / ln
      vs.pos[i - 1] -= (w0 * dl) * dir
      vs.pos[i + 1] += (w2 * dl) * dir

proc solveSacFibers(s: HerniaSim, invH2: float64) =
  for f in s.sacFibers.mitems:
    if not f.intact: continue
    let
      pa = s.fem.pos[f.sacVert]
      pb = s.fem.pos[f.wallVert]
      wa = s.fem.invMass[f.sacVert]
      wb = s.fem.invMass[f.wallVert]
    if wa + wb <= 0.0: continue
    let
      d = pb - pa
      ln = norm(d)
    if ln <= f.restLen: continue
    if ln > f.restLen * f.maxStretch:
      f.intact = false
      inc s.tissueTears
      continue
    let dl = -(ln - f.restLen) / (wa + wb + f.compliance * invH2)
    let dir = d / ln
    s.fem.pos[f.sacVert] -= (wa * dl) * dir
    s.fem.pos[f.wallVert] += (wb * dl) * dir

proc updateFluidLeaks(s: HerniaSim, h: float64) =
  let pulse = 1.0 + 0.50 * sin(2.0 * PI * 1.3 * s.simTime)
  for vid in [vExtIliac, vInfEpigastric]:
    template vs: Vessel = s.vessels[vid]
    if not vs.bleeding or vs.bleedNodeIdx < 0: continue
    let rate = if vid == vExtIliac: 8.5 else: 3.4
    s.bloodLossMl += rate * pulse * h
    if s.droplets.len < 280 and s.rand01() < (if vid == vExtIliac: 0.48 else: 0.30):
      let p = vs.pos[vs.bleedNodeIdx]
      let spd = (if vid == vExtIliac: 0.16 else: 0.09) * pulse
      let dir = normalized(vec3((s.rand01() - 0.5) * 0.5, -1.0, 0.25 + (s.rand01() - 0.4) * 0.5))
      s.droplets.add(FluidDroplet(pos: p, vel: dir * spd))
      depositFemStain(s.fem, p, 0.015, 0.14'f32)
      depositClothStain(s.peritoneum, p, 0.014, 0.12'f32)
      depositClothStain(s.mesh, p, 0.014, 0.12'f32)

  for dr in s.droplets.mitems:
    dr.vel += s.params.gravity * h
    dr.pos += dr.vel * h
    if dr.age < 0.45 and s.rand01() < 0.04:
      depositFemStain(s.fem, dr.pos, 0.010, 0.07'f32)
      depositClothStain(s.peritoneum, dr.pos, 0.010, 0.06'f32)
      depositClothStain(s.mesh, dr.pos, 0.010, 0.06'f32)
    if dr.pos.z < 0.002:
      dr.pos.z = 0.002
      dr.vel *= 0.25
    if dr.pos.y < -0.035:
      dr.pos.y = -0.035
      dr.vel *= 0.25
    dr.age += h
  s.droplets.keepItIf(it.age <= 2.2)

proc acquireArmGrasp(s: HerniaSim, arm: int, gProbe: JawGeometry, cmdNow: float64) =
  ## Unified bimanual grasp acquisition:
  ## - Arm 0 can grasp Peritoneum (Cloth 0), Surgical Mesh (Cloth 1), or Hernia Sac (FEM)
  ## - Arm 1 (in tmDissector) can grasp Surgical Mesh (Cloth 1) or Peritoneum (Cloth 0) for bimanual unfurling
  template d: Instrument = s.inst[arm]
  if cmdNow > 0.45:
    d.femGrasp.releasePinchGrasp(cmdNow)
    d.femGrasp.wasOpenBeforeClose = true
    d.femGrasp.closedEmptyFrames = 0
    d.clothGrasp.releaseClothGrasp(cmdNow)
    d.clothGrasp.wasOpenBeforeClose = true
    d.clothGrasp.closedEmptyFrames = 0
    return

  if d.femGrasp.active or d.clothGrasp.active:
    return
  if cmdNow >= 0.34 or (not d.femGrasp.wasOpenBeforeClose and not d.clothGrasp.wasOpenBeforeClose):
    return
  if arm == 1 and d.toolMode != tmDissector:
    return

  # Probe distances from jaw mid-bite point to Peritoneum, Mesh, and Hernia Sac
  let probe = gProbe.clevis + gProbe.eFwd * (0.58 * gProbe.profile.jawLength)
  var
    dPerit = 1e9
    dMesh = 1e9
    dSac = 1e9
  for i in 0 ..< s.peritoneum.pos.len:
    if s.peritoneum.invMass[i] > 0.0:
      dPerit = min(dPerit, norm2(s.peritoneum.pos[i] - probe))
  for i in 0 ..< s.mesh.pos.len:
    dMesh = min(dMesh, norm2(s.mesh.pos[i] - probe))
  if arm == 0:
    for v in s.sacVertIndices:
      dSac = min(dSac, norm2(s.fem.pos[v] - probe))

  # Prefer closest target within aperture (keep staged mesh untouched until sac is reduced; avoid double-grasping same vertices)
  let otherArm = 1 - arm
  let meshAllow = s.sacEverReduced or s.meshTouched
  if meshAllow and dMesh <= dPerit and (arm == 1 or dMesh <= dSac * 1.15):
    if d.clothGrasp.acquireClothGrasp(s.mesh, int32(clMesh), gProbe, cmdNow, probePad = 0.0036, excludeVerts = s.inst[otherArm].clothExclVerts[1]):
      s.meshTouched = true
      return
  if dPerit <= dMesh and (arm == 1 or dPerit <= dSac * 1.15):
    if d.clothGrasp.acquireClothGrasp(s.peritoneum, int32(clPeritoneum), gProbe, cmdNow, probePad = 0.0036, excludeVerts = s.inst[otherArm].clothExclVerts[0]):
      return
  if arm == 0:
    if d.femGrasp.acquirePinchGrasp(s.fem, gProbe, cmdNow, preferredOrganId = int32(orgHerniaSac)):
      return
  # Fallback secondary cloth attempts
  if meshAllow and d.clothGrasp.acquireClothGrasp(s.mesh, int32(clMesh), gProbe, cmdNow, probePad = 0.0036, excludeVerts = s.inst[otherArm].clothExclVerts[1]):
    s.meshTouched = true
    return
  discard d.clothGrasp.acquireClothGrasp(s.peritoneum, int32(clPeritoneum), gProbe, cmdNow, probePad = 0.0036, excludeVerts = s.inst[otherArm].clothExclVerts[0])

proc stepImpl(s: HerniaSim, nFrames: int) =
  let
    h = s.params.dt / float64(s.params.substeps)
    invH = 1.0 / h
    invH2 = invH * invH
    invSub = 1.0 / float64(s.params.substeps)

  for _ in 0 ..< nFrames:
    for a in 0 .. 1:
      template d: Instrument = s.inst[a]
      d.force = Vec3Zero
      d.torque = Vec3Zero
      d.pinchForce = 0.0
      d.prevEffJawAngle = d.effJawAngle
      d.arm.beginFrameDvrk(d.targetPos, d.targetQuat, d.cmdJawAngle)
    s.maxSacStress = 0.0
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
        let
          cmdNow = d.arm.trueJaw
          prof = toolProfile(a, d.toolMode, d.jawLength, d.shaftLength)
          gProbe = buildJawGeometry(d.pos, d.prevPos, d.quat, d.prevQuat, d.jawAngle, d.prevJawAngle, prof, shaftDir = d.arm.shaftDir, prevShaftDir = d.arm.prevShaftDir)
        s.acquireArmGrasp(a, gProbe, cmdNow)

        if d.femGrasp.active:
          d.femGrasp.beginSubstepPinchGrasp(cmdNow, prof)
          d.jawAngle = d.femGrasp.actualJawAngle
          d.femGrasp.collectGraspedVerts(d.femExclVerts)
          d.clothExclVerts[0].setLen(0)
          d.clothExclVerts[1].setLen(0)
        elif d.clothGrasp.active:
          d.clothGrasp.beginSubstepClothGrasp(cmdNow, prof)
          d.jawAngle = d.clothGrasp.actualJawAngle
          d.femExclVerts.setLen(0)
          d.clothGrasp.collectClothGraspedVerts(int32(clPeritoneum), d.clothExclVerts[0])
          d.clothGrasp.collectClothGraspedVerts(int32(clMesh), d.clothExclVerts[1])
        else:
          d.jawAngle = clamp(cmdNow, 0.0, 1.0)
          d.femExclVerts.setLen(0)
          d.clothExclVerts[0].setLen(0)
          d.clothExclVerts[1].setLen(0)

        geoms[a] = buildJawGeometry(d.pos, d.prevPos, d.quat, d.prevQuat, d.jawAngle, d.prevJawAngle, prof, shaftDir = d.arm.shaftDir, prevShaftDir = d.arm.prevShaftDir)

      # Predict FEM vertices (Trendelenburg gravity; once sac is reduced & released, settles cleanly below cavity)
      let sacGrasped = s.inst[0].femGrasp.active and s.inst[0].femGrasp.organId == int32(orgHerniaSac)
      for v in 0 ..< s.fem.pos.len:
        s.fem.prevPos[v] = s.fem.pos[v]
        if s.fem.invMass[v] <= 0.0: continue
        let gScale = if s.sacEverReduced and not sacGrasped and s.fem.groupId[v] == int32(orgHerniaSac): 0.45 else: 0.70
        s.fem.vel[v] += s.params.gravity * (h * gScale)
        s.fem.pos[v] += s.fem.vel[v] * h
        if s.fem.pos[v].z < 0.0025: s.fem.pos[v].z = 0.0025
        if s.fem.pos[v].y < -0.022 + s.off.y: s.fem.pos[v].y = -0.022 + s.off.y

      # Predict vessels
      for vid in VesselId:
        template vs: Vessel = s.vessels[vid]
        for i in 0 ..< vs.pos.len:
          vs.prevPos[i] = vs.pos[i]
          if vs.invMass[i] <= 0.0: continue
          vs.pos[i] += vs.vel[i] * h

      if s.phys.enabled:
        # Anterior pelvic wall breathes primarily anterior-posterior + mild cranio-caudal
        s.phys.updatePhysiologyStep(s.simTime + h, axisScale = vec3(0.20, -0.75, -0.35))
        s.fem.applyRespToFemAnchors(s.phys)
        for vid in VesselId:
          template vs: Vessel = s.vessels[vid]
          applyRespToVesselAnchors(vs.pos, vs.restPos, vs.invMass, s.phys)
        # External iliac & inferior epigastric arteries pulsate; vas deferens, gonadal cord & nerves never pulsate!
        for vid in [vExtIliac, vInfEpigastric]:
          template art: Vessel = s.vessels[vid]
          var perfUpTo = art.pos.len - 1
          for i in 1 ..< art.pos.len:
            if art.segCut[i - 1]:
              perfUpTo = i - 1
              break
          applyArteryPulsation(art.pos, art.invMass, s.phys, s.simTime + h, h, perfUpTo, pulseAxisHint = vec3(0.0, -1.0, 0.0))

      # Predict Peritoneum & Surgical Mesh (lightweight Trendelenburg gravity; gentle staging hold on mesh before touched)
      s.peritoneum.predictCloth(s.params.gravity, h, floorZ = 0.004, gravityScale = 0.65)
      if s.inst[0].clothGrasp.active and s.inst[0].clothGrasp.clothId == int32(clMesh) and
         s.inst[1].clothGrasp.active and s.inst[1].clothGrasp.clothId == int32(clMesh):
        s.meshBimanualUnfurled = true

      if s.meshTouched:
        s.mesh.predictCloth(s.params.gravity, h, floorZ = 0.005, gravityScale = 0.10)
        # Wet-serosal & pneumoperitoneum wall conformance engages cleanly once bimanually unfurled onto wall
        let yWallNear = (if s.meshBimanualUnfurled: 0.0055 else: 0.0120) + s.off.y
        for vi in 0 ..< s.mesh.pos.len:
          if s.mesh.pos[vi].y >= yWallNear:
            s.mesh.vel[vi] *= 0.70
            if s.mesh.pos[vi].y < 0.0132 + s.off.y:
              s.mesh.pos[vi].y += (0.0132 + s.off.y - s.mesh.pos[vi].y) * 0.10
          if s.mesh.pos[vi].y > 0.0156 + s.off.y:
            s.mesh.pos[vi].y = 0.0156 + s.off.y
      else:
        for i in 0 ..< s.mesh.pos.len:
          s.mesh.prevPos[i] = s.mesh.pos[i]

      var subFemF: array[2, Vec3]
      var subClothF: array[2, Vec3]

      for iter in 0 ..< s.params.solverIters:
        s.fem.solveNeoHookean(invH2)
        s.solveVessels(invH2)
        s.solveSacFibers(invH2)
        s.peritoneum.solveClothConstraints(s.fem, invH2, s.tissueTears)
        if s.meshTouched:
          s.mesh.solveClothConstraints(s.fem, invH2, s.tissueTears)

        # Solve active FEM & Cloth grasps on BOTH arms
        for a in 0..1:
          if s.inst[a].femGrasp.active:
            s.inst[a].femGrasp.solvePinchGrasp(s.fem, geoms[a], invH2, subRep[a], subFemF[a])
          elif s.inst[a].clothGrasp.active:
            if s.inst[a].clothGrasp.clothId == int32(clPeritoneum):
              s.inst[a].clothGrasp.solveClothGrasp(s.peritoneum, geoms[a], invH2, subRep[a], subClothF[a])
            else:
              s.inst[a].clothGrasp.solveClothGrasp(s.mesh, geoms[a], invH2, subRep[a], subClothF[a])

        if iter == s.params.solverIters - 1:
          # Deformable organ-organ & cloth-wall contact
          solveOrganOrganContact(s.fem, int32(orgHerniaSac), int32(orgWall), pad = 0.0005)
          solveOrganOrganContact(s.fem, int32(orgHerniaSac), int32(orgCooper), pad = 0.0005)
          solveClothFemContact(s.peritoneum, s.fem, int32(orgWall), pad = 0.0014, muS = 0.25, muD = 0.18)
          if s.meshTouched:
            solveClothFemContact(s.mesh, s.fem, int32(orgWall), pad = 0.0010, muS = 0.42, muD = 0.30)
            solveClothFemContact(s.mesh, s.fem, int32(orgCooper), pad = 0.0010, muS = 0.45, muD = 0.32)

          # Articulated 3-capsule tool contact with FEM organs, cloths, and vessels
          for a in 0..1:
            solveJawFemContact(s.fem, geoms[a], invH2, s.inst[a].femExclVerts, subRep[a])
            solveJawClothContact(s.peritoneum, geoms[a], invH2, s.inst[a].clothExclVerts[0], subRep[a])
            if s.meshTouched:
              solveJawClothContact(s.mesh, geoms[a], invH2, s.inst[a].clothExclVerts[1], subRep[a])
            for vid in VesselId:
              template vs: Vessel = s.vessels[vid]
              solveJawVesselContact(vs.pos, vs.prevPos, vs.invMass, vs.segCut, vs.radius, geoms[a], invH2, ord(vid), subRep[a])

          # Tool-tool metallic capsule collision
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

      # Finalize pinch & cloth grasps (slip, pull-out, tear)
      for a in 0..1:
        let cmdNowA = s.inst[a].arm.trueJaw
        if s.inst[a].femGrasp.active:
          s.inst[a].femGrasp.finalizeSubstepPinchGrasp(
            s.fem, geoms[a], cmdNowA, invH2, subFemF[a], s.params.sacTearForce,
            subRep[a], s.maxSacStress, s.tissueTears,
          )
          s.inst[a].jawAngle = s.inst[a].femGrasp.actualJawAngle
        elif s.inst[a].clothGrasp.active:
          var dummyStress = 0.0
          if s.inst[a].clothGrasp.clothId == int32(clPeritoneum):
            s.inst[a].clothGrasp.finalizeSubstepClothGrasp(
              s.peritoneum, geoms[a], cmdNowA, invH2, subClothF[a], 6.5,
              subRep[a], dummyStress, s.tissueTears,
            )
          else:
            s.inst[a].clothGrasp.finalizeSubstepClothGrasp(
              s.mesh, geoms[a], cmdNowA, invH2, subClothF[a], 9.0,
              subRep[a], dummyStress, s.tissueTears,
            )
          s.inst[a].jawAngle = s.inst[a].clothGrasp.actualJawAngle

      # Accumulate bilateral wrenches & check blunt vessel crush
      for a in 0..1:
        s.inst[a].lastGeom = geoms[a]
        s.inst[a].force += subRep[a].force * invSub
        s.inst[a].torque += subRep[a].torque * invSub
        s.inst[a].pinchForce = max(s.inst[a].pinchForce, subRep[a].pinchForce)
        s.wallPeakStress = max(s.wallPeakStress, subRep[a].organStress[ord(orgWall)])
        s.maxSacStress = max(s.maxSacStress, subRep[a].organStress[ord(orgHerniaSac)])
        if subRep[a].vesselStress[ord(vExtIliac)] > 10.5:
          s.iliacInjured = true
          s.vessels[vExtIliac].bleeding = true
          s.vessels[vExtIliac].bleedNodeIdx = 5

      # Velocity updates
      let velScale = invH * s.params.damping
      for v in 0 ..< s.fem.pos.len:
        s.fem.vel[v] = if s.fem.invMass[v] <= 0.0: Vec3Zero else: (s.fem.pos[v] - s.fem.prevPos[v]) * velScale
      for vid in VesselId:
        template vs: Vessel = s.vessels[vid]
        for i in 0 ..< vs.pos.len:
          vs.vel[i] = if vs.invMass[i] <= 0.0: Vec3Zero else: (vs.pos[i] - vs.prevPos[i]) * velScale
      s.peritoneum.updateClothVelocities(invH, 0.96)
      if s.meshTouched:
        s.mesh.updateClothVelocities(invH, 0.94)

      # Keep deployed tacks tracking their pinned cloth vertices
      for tk in s.tacks.mitems:
        if tk.vertIdx >= 0:
          if tk.clothId == clMesh and tk.vertIdx < s.mesh.pos.len:
            tk.pos = s.mesh.pos[tk.vertIdx]
          elif tk.clothId == clPeritoneum and tk.vertIdx < s.peritoneum.pos.len:
            tk.pos = s.peritoneum.pos[tk.vertIdx]

      if s.sacReducedNow():
        s.sacEverReduced = true

      s.simTime += h
      s.updateFluidLeaks(h)

    for a in 0..1:
      s.inst[a].effJawAngle = s.inst[a].arm.trueJaw
    block:
      template dr: Instrument = s.inst[1]
      if dr.effJawAngle > 0.50:
        dr.toolFired = false
        dr.squeezeFrames = 0
        dr.tackerFiring = false
        dr.wasOpenBeforeClose = true
      elif dr.effJawAngle < 0.35:
        inc dr.squeezeFrames
      else:
        dr.squeezeFrames = 0

    var actRep: ContactReport
    s.executeRightToolAction(s.inst[1].lastGeom, actRep)
    s.inst[1].force += actRep.force
    s.inst[1].torque += actRep.torque
    s.inst[1].pinchForce = max(s.inst[1].pinchForce, actRep.pinchForce)

    if frameClash: inc s.toolCollisions
    for a in 0..1:
      s.inst[a].arm.feedbackDvrkWrench(s.inst[a].force, s.inst[a].torque, s.params.dt)
      s.inst[a].prevCmdJawAngle = s.inst[a].cmdJawAngle

# Python exports via nimpy

defineHandlePool(HerniaSim, sims, freeHandles)

proc create_sim(): int {.exportpy.} =
  let sim = HerniaSim(
    params: defaultParams(), rngState: 4096'u32,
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

proc set_params(h: int, dt: float64, substeps, solverIters: int, gx, gy, gz, sacTearForce: float64) {.exportpy.} =
  template p: HerniaParams = sims[h].params
  p.dt = dt
  p.substeps = substeps
  p.solverIters = solverIters
  p.gravity = vec3(gx, gy, gz)
  p.sacTearForce = sacTearForce

proc init_anatomy(h: int, offX, offY, offZ, defXJit, defZJit, sacScale: float64, herniaType: int = 0) {.exportpy.} =
  sims[h].initAnatomyImpl(offX, offY, offZ, defXJit, defZJit, sacScale, int32(herniaType))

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
  d.toolMode = ToolMode(clamp(toolMode, 0, 2))
  d.toolFired = false
  d.squeezeFrames = 0
  d.tackerFiring = false
  d.wasOpenBeforeClose = d.arm.trueJaw > 0.45
  d.femGrasp.resetPinchGrasp(d.arm.trueJaw)
  d.clothGrasp.resetClothGrasp(d.arm.trueJaw)
  d.femExclVerts.setLen(0)
  d.clothExclVerts[0].setLen(0)
  d.clothExclVerts[1].setLen(0)
  let prof = toolProfile(arm, d.toolMode, d.jawLength, d.shaftLength)
  d.lastGeom = buildJawGeometry(d.pos, d.pos, d.quat, d.quat, d.jawAngle, d.jawAngle, prof, shaftDir = d.arm.shaftDir, prevShaftDir = d.arm.shaftDir)

proc set_instrument_target(h, arm: int, px, py, pz, qx, qy, qz, qw, jaw: float64, toolMode: int) {.exportpy.} =
  let s = sims[h]
  template d: Instrument = s.inst[arm]
  d.targetPos = vec3(px, py, pz)
  d.targetQuat = qNorm(Quat(x: qx, y: qy, z: qz, w: qw))
  d.cmdJawAngle = clamp(jaw, 0.0, 1.0)
  if arm == 1:
    let tm = ToolMode(clamp(toolMode, 0, 2))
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

proc packClothMesh(cm: ClothMesh): (seq[float64], seq[int32], int32, int32) =
  var tris = newSeqUninit[int32](cm.tris.len * 3)
  for i, tr in cm.tris:
    tris[3 * i + 0] = tr[0]
    tris[3 * i + 1] = tr[1]
    tris[3 * i + 2] = tr[2]
  (packVec3s(cm.pos), tris, cm.nx.int32, cm.ny.int32)

proc get_cloth_mesh(h, cid: int): (seq[float64], seq[int32], int32, int32) {.exportpy.} =
  let s = sims[h]
  if cid == 0: packClothMesh(s.peritoneum) else: packClothMesh(s.mesh)

proc get_vessel(h, vid: int): (seq[float64], float64, int32) {.exportpy.} =
  template vs: Vessel = sims[h].vessels[VesselId(clamp(vid, 0, 3))]
  (packVec3s(vs.pos), vs.radius, ord(vs.bleeding).int32)

proc get_nerves(h: int): (seq[float64], seq[float64]) {.exportpy.} =
  let s = sims[h]
  (packVec3s(s.nerves[0].pos), packVec3s(s.nerves[1].pos))

proc get_fibers(h: int): (seq[float64], seq[int32], seq[int32]) {.exportpy.} =
  ## kind 0 = peritoneal flap peel fibers, kind 1 = hernia sac-neck adhesion fibers
  let
    s = sims[h]
    nP = s.peritoneum.peelFibers.len
    nS = s.sacFibers.len
    nf = nP + nS
  var
    ab = newSeqUninit[float64](nf * 6)
    kind = newSeqUninit[int32](nf)
    intact = newSeqUninit[int32](nf)
  for i, f in s.peritoneum.peelFibers:
    packVec3At(ab, 6 * i, s.peritoneum.pos[f.clothVert])
    packVec3At(ab, 6 * i + 3, s.fem.pos[f.femVert])
    kind[i] = 0'i32
    intact[i] = ord(f.intact).int32
  for j, f in s.sacFibers:
    let i = nP + j
    packVec3At(ab, 6 * i, s.fem.pos[f.sacVert])
    packVec3At(ab, 6 * i + 3, s.fem.pos[f.wallVert])
    kind[i] = 1'i32
    intact[i] = ord(f.intact).int32
  (ab, kind, intact)

proc get_tacks(h: int): (seq[float64], seq[int32], seq[int32], seq[int32]) {.exportpy.} =
  let
    s = sims[h]
    nt = s.tacks.len
  var
    pos = newSeqUninit[float64](nt * 3)
    cid = newSeqUninit[int32](nt)
    unsafe = newSeqUninit[int32](nt)
    lm = newSeqUninit[int32](nt)
  for i, tk in s.tacks:
    packVec3At(pos, 3 * i, tk.pos)
    cid[i] = ord(tk.clothId).int32
    unsafe[i] = ord(tk.isUnsafe).int32
    lm[i] = tk.landmark
  (pos, cid, unsafe, lm)

proc get_droplets(h: int): seq[float64] {.exportpy.} =
  let
    s = sims[h]
    nd = s.droplets.len
  result = newSeqUninit[float64](nd * 3)
  for i, dr in s.droplets:
    packVec3At(result, 3 * i, dr.pos)

proc get_landmarks(h: int): array[24, float64] {.exportpy.} =
  ## Returns defect center, sac COM, Cooper center, peritoneum top mid, mesh medial mid,
  ## mesh lateral mid, mesh medial-sup tack pt, mesh lateral-sup tack pt.
  let
    s = sims[h]
    sc = s.sacCurrentCom()
    pTop = clothEdgeMid(s.peritoneum, s.peritoneum.ny)
    stride = s.mesh.nx + 1
    mMed = clothColMid(s.mesh, 0)
    mLat = clothColMid(s.mesh, s.mesh.nx)
    mMedSup = s.mesh.pos[s.mesh.ny * stride + 1]
    mLatSup = s.mesh.pos[s.mesh.ny * stride + (s.mesh.nx - 1)]
  [
    s.defectCenter.x, s.defectCenter.y, s.defectCenter.z,
    sc.x, sc.y, sc.z,
    s.cooperCenter.x, s.cooperCenter.y, s.cooperCenter.z,
    pTop.x, pTop.y, pTop.z,
    mMed.x, mMed.y, mMed.z,
    mLat.x, mLat.y, mLat.z,
    mMedSup.x, mMedSup.y, mMedSup.z,
    mLatSup.x, mLatSup.y, mLatSup.z,
  ]

proc get_instrument(h, arm: int): (array[20, float64], array[4, int32]) {.exportpy.} =
  template d: Instrument = sims[h].inst[arm]
  let
    tip = d.tipWorld()
    back = d.shaftBackWorld()
  let graspTarget =
    if d.femGrasp.active: 1'i32 # hernia sac / FEM
    elif d.clothGrasp.active and d.clothGrasp.clothId == int32(clPeritoneum): 2'i32
    elif d.clothGrasp.active and d.clothGrasp.clothId == int32(clMesh): 3'i32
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
    ], [nAnc, d.clothGrasp.slipEvents.int32, int32(10 + d.clothGrasp.clothId)])
  packJawState(d.lastGeom, d.femGrasp, d.pinchForce)

proc get_telemetry(h: int): (array[12, float64], array[25, int32]) {.exportpy.} =
  let s = sims[h]
  var flapIntact, flapTotal, sacIntact, sacTotal, meshTacks, flapTacks, unsafeTacks: int32
  for f in s.peritoneum.peelFibers:
    inc flapTotal
    if f.intact: inc flapIntact
  for f in s.sacFibers:
    inc sacTotal
    if f.intact: inc sacIntact
  for tk in s.tacks:
    if tk.isUnsafe: inc unsafeTacks
    elif tk.clothId == clMesh: inc meshTacks
    else: inc flapTacks

  let sacCom = s.sacCurrentCom()
  let sacRetrMm = max(0.0, s.sacRestCom.y - sacCom.y) * 1000.0
  let spread = s.meshSpreadFrac()
  let cov = s.defectCoverageFrac()
  let peelF = s.flapPeelFrac()
  let reappF = s.flapReapproxFrac()
  let sacRed = s.sacEverReduced or s.sacReducedNow()
  let meshPos = spread >= 0.80 and cov >= 0.84
  let allMeshSafe = s.tackCooper and s.tackMedialSup and s.tackLateralSup
  let flapClosed = s.flapMedTacked and s.flapLatTacked and reappF >= 0.65
  let noInjury = (not s.iliacInjured) and (not s.nerveInjured) and (not s.epigastricInjured) and (not s.cordInjured)
  let complete = ord(
    flapIntact == 0 and sacIntact <= 1 and sacRed and meshPos and allMeshSafe and flapClosed and
    noInjury and s.bloodLossMl < 1e-6 and unsafeTacks == 0
  ).int32

  let leftTarget =
    if s.inst[0].femGrasp.active: 1'i32
    elif s.inst[0].clothGrasp.active and s.inst[0].clothGrasp.clothId == int32(clPeritoneum): 2'i32
    elif s.inst[0].clothGrasp.active and s.inst[0].clothGrasp.clothId == int32(clMesh): 3'i32
    else: 0'i32
  let rightTarget =
    if s.inst[1].clothGrasp.active and s.inst[1].clothGrasp.clothId == int32(clPeritoneum): 2'i32
    elif s.inst[1].clothGrasp.active and s.inst[1].clothGrasp.clothId == int32(clMesh): 3'i32
    else: 0'i32

  (
    [
      s.simTime, s.bloodLossMl, s.maxSacStress, sacRetrMm,
      spread, cov, peelF, reappF,
      s.wallPeakStress, s.inst[0].femGrasp.slipDistMm + s.inst[0].clothGrasp.slipDistMm,
      norm(s.inst[1].force), s.defectRadius * 1000.0,
    ],
    [
      flapIntact, flapTotal, sacIntact, sacTotal,
      ord(sacRed).int32, ord(meshPos).int32,
      meshTacks, flapTacks, unsafeTacks,
      ord(s.tackCooper).int32, ord(s.tackMedialSup).int32, ord(s.tackLateralSup).int32,
      ord(s.flapMedTacked).int32, ord(s.flapLatTacked).int32, ord(flapClosed).int32,
      ord(s.iliacInjured).int32, ord(s.nerveInjured).int32,
      ord(s.epigastricInjured).int32, ord(s.cordInjured).int32,
      s.tissueTears.int32, leftTarget, rightTarget,
      complete, s.toolCollisions.int32, s.herniaType,
    ],
  )

# Native Z-buffered endoscopic rendering

proc renderHerniaFrame(s: HerniaSim, cam: CamParams, warpDepthSeg = false) =
  s.fb.ensureSize(cam.width, cam.height)
  s.fb.clearEmpty()
  let ap = s.appearance
  let resp = s.phys.curRespDisp

  # 1. Deformable FEM anatomy FIRST (early-Z avoids overdraw on surrounding parietal wall arch)
  let wallMat = ap.styleTissueMat(
    makeTissueMat(
      rgb(186, 94, 98), specPow = 24.0'f32, specGain = 0.32'f32, fresnel = 0.16'f32,
      texAmp = 0.22'f32, texFreq = 220.0'f32, texKind = tkMuscleWall, bumpAmp = 0.28'f32, sss = 0.44'f32,
    ),
    clinicalBase = rgb(174, 102, 104), slot = 0, applyInflam = true,
  )
  let sacMat = ap.styleTissueMat(
    makeTissueMat(
      rgb(228, 184, 96), specPow = 28.0'f32, specGain = 0.40'f32, fresnel = 0.20'f32,
      texAmp = 0.24'f32, texFreq = 260.0'f32, texKind = tkFat, bumpAmp = 0.34'f32, sss = 0.38'f32,
    ),
    clinicalBase = ap.drFatCol, slot = 1,
  )
  let cooperMat = ap.styleTissueMat(
    makeTissueMat(
      rgb(232, 226, 214), specPow = 36.0'f32, specGain = 0.46'f32, fresnel = 0.20'f32,
      texAmp = 0.16'f32, texFreq = 240.0'f32, texKind = tkLigament, bumpAmp = 0.22'f32, sss = 0.26'f32,
    ),
    clinicalBase = rgb(214, 198, 184), slot = 2,
  )
  let organMats = [wallMat, sacMat, cooperMat]
  let organSegs = [SegOrgan0, SegOrgan1, SegOrgan2]
  s.fb.drawFemMesh(cam, s.fem, organMats, organSegs)

  # 1b. Continuous curved anterior parietal abdominal wall arch & inferior pelvic viscera
  let surroundMats = [
    wallMat,
    ap.styleTissueMat(
      makeTissueMat(
        rgb(220, 178, 94), specPow = 26.0'f32, specGain = 0.36'f32, fresnel = 0.18'f32,
        texAmp = 0.24'f32, texFreq = 250.0'f32, texKind = tkFat, bumpAmp = 0.32'f32, sss = 0.38'f32,
      ),
      clinicalBase = ap.drFatCol, slot = 1,
    ),
    ap.styleTissueMat(
      makeTissueMat(
        rgb(196, 118, 122), specPow = 26.0'f32, specGain = 0.34'f32, fresnel = 0.18'f32,
        texAmp = 0.22'f32, texFreq = 220.0'f32, texKind = tkBowel, bumpAmp = 0.28'f32, sss = 0.44'f32,
      ),
      clinicalBase = rgb(184, 124, 124), slot = 3,
    ),
  ]
  s.fb.drawStaticVisMesh(cam, s.surround, surroundMats, SegBackground, offset = resp)

  # Subtle dark recessed shadow ring inside hernia defect orifice so defect is unmistakable at any resolution
  let defShadowCol = rgb(72, 22, 28)
  let ringMat = ap.styleTissueMat(
    makeTissueMat(rgb(218, 168, 166), specPow = 28.0'f32, specGain = 0.36'f32, fresnel = 0.18'f32, texAmp = 0.12'f32, texKind = tkLigament, bumpAmp = 0.14'f32, sss = 0.30'f32),
    clinicalBase = rgb(198, 152, 148), slot = 2,
  )
  const nRing = 14
  let defC = s.defectCenter + resp
  var prevR = defC + vec3(s.defectRadius, -0.0008, 0.0)
  for k in 1 .. nRing:
    let th = 2.0 * PI * float64(k) / float64(nRing)
    let curR = defC + vec3(cos(th) * s.defectRadius, -0.0008, sin(th) * s.defectRadius)
    s.fb.drawCapsule(cam, prevR, curR, 0.00075, ringMat, SegOrgan0, minPixelRadius = 0.7)
    prevR = curR
  # Dark cavity core disc slightly inside the defect pocket
  let pocketMat = makeTissueMat(defShadowCol, specPow = 12.0'f32, specGain = 0.14'f32, fresnel = 0.06'f32, texAmp = 0.0'f32, texKind = tkNone, bumpAmp = 0.0'f32, sss = 0.15'f32)
  s.fb.drawSphere(cam, defC + vec3(0.0, 0.0065, 0.0), s.defectRadius * 0.72, pocketMat, SegOrgan0, minPixelRadius = 1.0)

  # 2. Critical Neurovascular Landmarks (External Iliac, Inferior Epigastric, Vas Deferens, Gonadal)
  let vesselMats = [
    ap.styleTissueMat(
      makeTissueMat(rgb(212, 24, 34), specPow = 40.0'f32, specGain = 0.54'f32, fresnel = 0.24'f32, texAmp = 0.16'f32, texFreq = 280.0'f32, texKind = tkVessel, bumpAmp = 0.18'f32, sss = 0.48'f32),
      clinicalBase = rgb(168, 72, 78), slot = 0, isVessel = true,
    ),
    ap.styleTissueMat(
      makeTissueMat(rgb(220, 42, 54), specPow = 36.0'f32, specGain = 0.48'f32, fresnel = 0.22'f32, texAmp = 0.16'f32, texFreq = 280.0'f32, texKind = tkVessel, bumpAmp = 0.18'f32, sss = 0.46'f32),
      clinicalBase = rgb(178, 86, 88), slot = 1, isVessel = true,
    ),
    ap.styleTissueMat(
      makeTissueMat(rgb(236, 224, 198), specPow = 34.0'f32, specGain = 0.44'f32, fresnel = 0.20'f32, texAmp = 0.14'f32, texFreq = 260.0'f32, texKind = tkVessel, bumpAmp = 0.16'f32, sss = 0.32'f32),
      clinicalBase = rgb(212, 192, 178), slot = 2, isVessel = true,
    ),
    ap.styleTissueMat(
      makeTissueMat(rgb(132, 46, 88), specPow = 34.0'f32, specGain = 0.44'f32, fresnel = 0.22'f32, texAmp = 0.16'f32, texFreq = 280.0'f32, texKind = tkVessel, bumpAmp = 0.18'f32, sss = 0.42'f32),
      clinicalBase = rgb(148, 76, 94), slot = 3, isVessel = true,
    ),
  ]
  let vesselSegs = [SegVessel0, SegVessel1, SegVessel2, SegVessel2]
  for vid in VesselId:
    template vs: Vessel = s.vessels[vid]
    let baseMat = vesselMats[ord(vid)]
    let vSeg = vesselSegs[ord(vid)]
    let isArtery = vid in {vExtIliac, vInfEpigastric}
    var perfused = isArtery
    var arcS = 0.0
    for i in 0 ..< max(0, vs.pos.len - 1):
      let segLen = norm(vs.pos[i + 1] - vs.pos[i])
      if isArtery and i > 0 and vs.segCut[i - 1]: perfused = false
      let (radScale, blush) =
        if isArtery and perfused: s.phys.arteryRenderPulse(s.simTime, arcS, true)
        else: (1.0, 0.0'f32)
      let vMat = stylePulsingArteryMat(baseMat, blush)
      s.fb.drawCapsule(cam, vs.pos[i], vs.pos[i + 1], vs.radius * radScale, vMat, vSeg, minPixelRadius = 0.9, uOffset = arcS)
      arcS += segLen

  # 3. Inguinal Nerves inside the Triangle of Pain (never pulsate; muted cream-tan in clinical mode!)
  let nerveCol = if s.nerveInjured and not ap.clinicalTools: rgb(255, 112, 76) else: rgb(246, 224, 128)
  let nerveMat = ap.styleTissueMat(
    makeTissueMat(nerveCol, specPow = 36.0'f32, specGain = 0.46'f32, fresnel = 0.22'f32, texAmp = 0.16'f32, texFreq = 260.0'f32, texKind = tkNerve, bumpAmp = 0.16'f32, sss = 0.34'f32),
    clinicalBase = rgb(214, 192, 148), slot = 3, isVessel = true,
  )
  for k in 0..1:
    var arcS = 0.0
    for i in 0 ..< max(0, s.nerves[k].pos.len - 1):
      let pa = s.nerves[k].pos[i] + resp
      let pb = s.nerves[k].pos[i + 1] + resp
      let segLen = norm(pb - pa)
      s.fb.drawCapsule(cam, pa, pb, s.nerves[k].radius, nerveMat, SegNerve, minPixelRadius = 0.85, uOffset = arcS)
      arcS += segLen

  # 4. Adhesion & Peritoneal Reflection Fibers
  let peelFibMat = makeTissueMat(rgb(244, 212, 218), specPow = 16.0'f32, specGain = 0.22'f32, fresnel = 0.14'f32, texAmp = 0.0'f32, texKind = tkNone, bumpAmp = 0.0'f32, sss = 0.40'f32)
  for f in s.peritoneum.peelFibers:
    if f.intact:
      s.fb.drawCapsule(cam, s.peritoneum.pos[f.clothVert], s.fem.pos[f.femVert], 0.00058, peelFibMat, SegFiber, minPixelRadius = 0.7)
  let sacFibMat = makeTissueMat(rgb(248, 236, 218), specPow = 18.0'f32, specGain = 0.24'f32, fresnel = 0.14'f32, texAmp = 0.0'f32, texKind = tkNone, bumpAmp = 0.0'f32, sss = 0.40'f32)
  for f in s.sacFibers:
    if f.intact:
      s.fb.drawCapsule(cam, s.fem.pos[f.sacVert], s.fem.pos[f.wallVert], 0.00056, sacFibMat, SegFiber, minPixelRadius = 0.7)

  # 5. Fill remaining background cavity pixels before porous mesh & translucent peritoneal flap
  s.fb.fillPeritonealCavity(cam, vec3(0.0, -0.024, 0.030) + s.off + resp)
  # Macroporous Polypropylene Surgical Mesh (alpha-cutout woven strands + orientation lines)
  let meshMat = makeTissueMat(
    if ap.isClinical(): rgb(224, 228, 234) else: rgb(236, 244, 252),
    specPow = 48.0'f32, specGain = 0.62'f32, fresnel = 0.24'f32,
    texAmp = 0.18'f32, texFreq = 320.0'f32, texKind = tkSurgicalMesh, bumpAmp = 0.0'f32, sss = 0.08'f32,
  )
  s.fb.drawClothMesh(
    cam, s.mesh, meshMat, SegMesh,
    isPorousMesh = true, poresU = 12.0'f32, poresV = 8.0'f32,
    stripeCol = ap.styleStripeColor(rgb(32, 118, 242)),
  )

  # 6. Deployed Helical Titanium/Absorbable Tacks
  for tk in s.tacks:
    s.fb.drawHelicalTack(cam, tk.pos, tk.normal, isUnsafe = tk.isUnsafe, warmEnv = true, clinicalMetal = ap.clinicalTools)

  # 7. Arterial Blood Droplets (if Triangle of Doom or Epigastric injured!)
  let bloodMat = makeTissueMat(rgb(228, 20, 30), specPow = 54.0'f32, specGain = 0.72'f32, fresnel = 0.28'f32, texAmp = 0.0'f32, texKind = tkNone, bumpAmp = 0.0'f32, sss = 0.45'f32)
  for dr in s.droplets:
    s.fb.drawSphere(cam, dr.pos, 0.00115, bloodMat, SegBlood, minPixelRadius = 1.0)

  # 8. Translucent Peritoneal Flap
  let peritMat = ap.styleTissueMat(
    makeTissueMat(
      rgb(218, 134, 144), specPow = 32.0'f32, specGain = 0.44'f32, fresnel = 0.24'f32,
      texAmp = 0.20'f32, texFreq = 230.0'f32, texKind = tkPeritoneum, bumpAmp = 0.22'f32, sss = 0.46'f32,
    ),
    clinicalBase = ap.drPeritCol, slot = 2,
  )
  s.fb.drawClothMesh(cam, s.peritoneum, peritMat, SegMembrane, isPorousMesh = false, translucentAlpha = 0.58'f32)

  # 9. Articulated Bimanual Surgical Instruments (Left Grasper + Right Dissector / Scissors / Helical Tacker)
  for a in 0..1:
    template d: Instrument = s.inst[a]
    let segId = if a == 0: SegToolLeft else: SegToolRight
    if a == 1 and d.toolMode == tmTacker:
      let (tCol, _) = ap.styleToolColors(rgb(32, 198, 214), rgb(206, 232, 244), 2)
      s.fb.drawHelicalTacker(cam, d.lastGeom, tCol, segId, firing = d.tackerFiring, warmEnv = true, clinicalMetal = ap.clinicalTools)
    else:
      let (tbCollar, tbJaw, tVar) =
        if a == 0: (rgb(56, 148, 245), rgb(202, 218, 236), 0)
        else:
          case d.toolMode
          of tmDissector: (rgb(242, 178, 48), rgb(224, 208, 178), 1)
          of tmScissors: (rgb(238, 68, 138), rgb(236, 238, 246), 3)
          of tmTacker: (rgb(32, 198, 214), rgb(206, 232, 244), 2)
      let (collarCol, jawCol) = ap.styleToolColors(tbCollar, tbJaw, tVar)
      s.fb.drawInstrument(cam, d.lastGeom, collarCol, jawCol, segId, warmEnv = true)

  s.fb.applyOptics(cam, s.optics, warmCavity = true, warpDepthSeg = warpDepthSeg)

proc render_camera(
  h: int, ex, ey, ez, tx, ty, tz, ux, uy, uz, fovDeg: float64,
  width, height: int, includeDepthSeg: bool,
): (seq[byte], seq[byte], seq[byte]) {.exportpy.} =
  let s = sims[h]
  let cam = makeCam(vec3(ex, ey, ez), vec3(tx, ty, tz), vec3(ux, uy, uz), fovDeg, width, height)
  s.renderHerniaFrame(cam, warpDepthSeg = includeDepthSeg)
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
    s.renderHerniaFrame(cam, warpDepthSeg = includeDepthSeg)
    s.fb.appendFrame(includeDepthSeg, outRgb, outDepth, outSeg)
  (outRgb, outDepth, outSeg)
