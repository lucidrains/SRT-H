## XPBD Laparoscopic Cholecystectomy (Gallbladder Removal) physics core.
## Imported from Python via `nimporter_plus` + `nimpy`.

import std/[algorithm, math, sequtils]
import nimpy
import ./[math3d, fem]

type
  ToolMode = enum
    tmDissector = 0, tmClipApplier = 1, tmScissors = 2

  VesselId = enum
    vCbd = 0, vCysticDuct = 1, vCysticArtery = 2

  OrganId = enum
    orgLiver = 0, orgGallbladder = 1

  FiberKind = enum
    fkCalot = 0, fkLiverBed = 1

  EndpointKind = enum
    epTissue = 0, epVessel = 1

  DropletKind = enum
    dkBlood = 0, dkBile = 1

  Vessel = object
    radius, stretchCompliance, bendCompliance: float64
    pos, prevPos, vel: seq[Vec3]
    invMass, restLen: seq[float64]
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
    jawAngle, jawLength, shaftLength: float64
    toolMode: ToolMode
    squeezeFrames: int
    toolFired, hasGrasp: bool
    graspedGbVerts: seq[int32]
    graspLocalOffsets: seq[Vec3]
    force, torque: Vec3
    pinchForce: float64

  CholeParams = object
    dt: float64
    substeps, solverIters: int
    gravity: Vec3
    damping, liverYoung, gbYoung, poisson, tissueDensity: float64
    gbTearForce, minClipSpacing, clipCaptureRadius: float64
    cutCaptureRadius, dissectRadius, graspRadius: float64

  CholeSim = ref object
    params: CholeParams
    simTime: float64
    fem: FemMesh
    gbRestCom, gbNeckRest: Vec3
    gbVertIndices, gbNeckVerts: seq[int32]
    vessels: array[VesselId, Vessel]
    clips: seq[TitaniumClip]
    fibers: seq[AdhesionFiber]
    droplets: seq[FluidDroplet]
    inst: array[2, Instrument]
    cbdInjured: bool
    tissueTears: int
    bloodLossMl, bileLeakMl, maxGbStress: float64
    rngState: uint32

func defaultParams(): CholeParams =
  CholeParams(
    dt: 1.0 / 60.0, substeps: 12, solverIters: 2,
    gravity: vec3(0.0, 0.0, -2.5), damping: 0.992,
    liverYoung: 6500.0, gbYoung: 3800.0, poisson: 0.42, tissueDensity: 1040.0,
    gbTearForce: 4.5, minClipSpacing: 0.0032, clipCaptureRadius: 0.0058,
    cutCaptureRadius: 0.0058, dissectRadius: 0.0085, graspRadius: 0.0095,
  )

func defaultInstrument(): Instrument =
  let p = vec3(0.0, 0.0, 0.05)
  Instrument(
    pos: p, prevPos: p, targetPos: p,
    quat: QuatId, prevQuat: QuatId, targetQuat: QuatId,
    jawAngle: 1.0, jawLength: 0.013, shaftLength: 0.085,
  )

func defaultVessel(): Vessel =
  Vessel(radius: 0.0016, stretchCompliance: 1.5e-5, bendCompliance: 4.5e-5, cutSegIdx: -1)

{.push inline.}
func tipWorld(d: Instrument): Vec3 = d.pos + qRot(d.quat, vec3(0.0, 0.0, d.jawLength))
func shaftBackWorld(d: Instrument): Vec3 = d.pos + qRot(d.quat, vec3(0.0, 0.0, -d.shaftLength))

func fiberPos(s: CholeSim, kind: EndpointKind, vid: VesselId, idx: int): Vec3 =
  if kind == epTissue: s.fem.pos[idx] else: s.vessels[vid].pos[idx]

func fiberInvMass(s: CholeSim, kind: EndpointKind, vid: VesselId, idx: int): float64 =
  if kind == epTissue: s.fem.invMass[idx] else: s.vessels[vid].invMass[idx]

proc rand01(s: CholeSim): float64 =
  s.rngState = s.rngState * 1664525'u32 + 1013904223'u32
  float64(s.rngState and 0x00FFFFFF'u32) / 16777216.0
{.pop.}

proc resetState(s: CholeSim) =
  s.simTime = 0.0
  s.fem.clear()
  s.gbVertIndices.setLen(0); s.gbNeckVerts.setLen(0)
  for v in VesselId: s.vessels[v] = defaultVessel()
  s.clips.setLen(0); s.fibers.setLen(0); s.droplets.setLen(0)
  for a in 0..1: s.inst[a] = defaultInstrument()
  s.cbdInjured = false; s.tissueTears = 0
  s.bloodLossMl = 0.0; s.bileLeakMl = 0.0; s.maxGbStress = 0.0
  s.rngState = 1337'u32

# anatomy generation

proc initAnatomyImpl(s: CholeSim, offX, offY, offZ, ductZJit, arteryZJit, gbScale: float64) =
  s.resetState()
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
  )

  # 2. Pear-shaped deformable gallbladder (entirely free, suspended by fibers & vessels)
  const (gbNx, gbNy, gbNz) = (5, 2, 2)
  let gbBase = s.fem.addKuhnGrid(
    int32(orgGallbladder), gbNx, gbNy, gbNz,
    s.params.gbYoung, s.params.poisson, s.params.tissueDensity, 1e-6,
    proc(fx, fy, fz: float64): Vec3 =
      let prof = 0.42 + 0.65 * sin(pow(fx, 0.72) * PI * 0.88)
      let uy = (fy - 0.5) * 2.0
      let uz = (fz - 0.5) * 2.0
      vec3(
        (0.008 + fx * 0.033) * gbScale,
        0.002 + uy * (0.0080 * prof * gbScale) * (1.0 - 0.14 * uz * uz),
        0.026 + 0.003 * fx + uz * (0.0095 * prof * gbScale) * (1.0 - 0.14 * uy * uy),
      ) + off,
    proc(ix, iy, iz, nx, ny, nz: int): bool = false,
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

  # 3. Tubular vessels: CBD, Cystic Duct, Cystic Artery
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
    vs.nodeClipped = newSeq[bool](n)
    s.vessels[vid] = vs

  block: # CBD
    var pts = newSeq[Vec3](16)
    for i in 0..15:
      let f = float64(i) / 15.0
      pts[i] = vec3(-0.025 + 0.002 * sin(f * PI), 0.002, 0.004 + f * 0.042) + off
    buildVessel(vCbd, 0.0022, pts, 0.004, true)

  block: # Cystic Duct
    let p0 = vec3(-0.024, 0.002, 0.0185 + ductZJit) + off
    let p1 = vec3(0.008 * gbScale, 0.002, 0.0215 + ductZJit * 0.5) + off
    var pts = newSeq[Vec3](16)
    for i in 0..15:
      let f = float64(i) / 15.0
      pts[i] = p0 * (1.0 - f) + p1 * f - vec3(0.0, 0.0, 0.0012 * sin(f * PI))
    buildVessel(vCysticDuct, 0.0016, pts, 0.0020, false)
    for v in s.gbNeckVerts:
      if s.fem.pos[v].z <= s.gbNeckRest.z + 0.002:
        s.vessels[vCysticDuct].gbAttachVerts.add(v)
        s.vessels[vCysticDuct].gbAttachOffsets.add(s.fem.pos[v] - pts[^1])

  block: # Cystic Artery
    let p0 = vec3(-0.024, 0.003, 0.0310 + arteryZJit) + off
    let p1 = vec3(0.009 * gbScale, 0.002, 0.0305 + arteryZJit * 0.5) + off
    var pts = newSeq[Vec3](16)
    for i in 0..15:
      let f = float64(i) / 15.0
      pts[i] = p0 * (1.0 - f) + p1 * f + vec3(0.0, 0.0, 0.0012 * sin(f * PI))
    buildVessel(vCysticArtery, 0.00125, pts, 0.0016, false)
    for v in s.gbNeckVerts:
      if s.fem.pos[v].z >= s.gbNeckRest.z - 0.002:
        s.vessels[vCysticArtery].gbAttachVerts.add(v)
        s.vessels[vCysticArtery].gbAttachOffsets.add(s.fem.pos[v] - pts[^1])

  # 4a. Calot's triangle fascia (10 fibers bridging duct <-> artery)
  for idx in 3..12:
    s.fibers.add(AdhesionFiber(
      kind: fkCalot, aKind: epVessel, bKind: epVessel,
      aVessel: vCysticDuct, bVessel: vCysticArtery, aIdx: idx, bIdx: idx,
      restLen: norm(s.vessels[vCysticDuct].pos[idx] - s.vessels[vCysticArtery].pos[idx]),
      compliance: 3.5e-4, maxStretch: 2.8, intact: true,
    ))

  # 4b. Liver-bed serosal attachments
  var liverVisceral: seq[int]
  for v in 0 ..< gbBase:
    if s.fem.invMass[v] > 0.0: liverVisceral.add(v)

  for ix in 1..gbNx:
    for iz in 0..gbNz:
      let gbV = gbBase + (ix * (gbNy + 1) + gbNy) * (gbNz + 1) + iz
      var bestLv = -1; var bestD2 = 1e9
      for lv in liverVisceral:
        let d2 = norm2(s.fem.pos[gbV] - s.fem.pos[lv])
        if d2 < bestD2: (bestD2 = d2; bestLv = lv)
      if bestLv >= 0 and bestD2 < 0.018 * 0.018:
        s.fibers.add(AdhesionFiber(
          kind: fkLiverBed, aKind: epTissue, bKind: epTissue,
          aIdx: gbV, bIdx: bestLv, restLen: sqrt(bestD2),
          compliance: 2.0e-4, maxStretch: 3.6, intact: true,
        ))

# surgical tool interactions & graph-reachability lumen occlusion

proc recomputeVesselLeaks(s: CholeSim, vid: VesselId) =
  if vid == vCbd: return
  template vs: Vessel = s.vessels[vid]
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

proc attemptGbGrasp(s: CholeSim) =
  template d: Instrument = s.inst[0]
  let tip = d.tipWorld()
  let r2 = s.params.graspRadius * s.params.graspRadius
  var cands: seq[(float64, int32)]
  for v in s.gbVertIndices:
    let d2 = norm2(s.fem.pos[v] - tip)
    if d2 < r2: cands.add((d2, v))
  if cands.len == 0: return
  cands.sort(proc(a, b: (float64, int32)): int = cmp(a[0], b[0]))
  d.graspedGbVerts.setLen(0); d.graspLocalOffsets.setLen(0)
  let qinv = qConj(d.quat)
  for k in 0 ..< min(4, cands.len):
    let v = cands[k][1]
    d.graspedGbVerts.add(v)
    d.graspLocalOffsets.add(qRot(qinv, s.fem.pos[v] - d.pos))
  d.hasGrasp = true

proc executeRightToolAction(s: CholeSim) =
  template d: Instrument = s.inst[1]
  let tip = d.tipWorld()
  let closingNow = d.jawAngle < 0.35

  case d.toolMode
  of tmDissector:
    if closingNow or norm(d.pos - d.prevPos) > 1e-4:
      let r2 = s.params.dissectRadius * s.params.dissectRadius
      for f in s.fibers.mitems:
        if not f.intact or (f.kind == fkLiverBed and not closingNow): continue
        if pointSegDist2(tip, s.fiberPos(f.aKind, f.aVessel, f.aIdx), s.fiberPos(f.bKind, f.bVessel, f.bIdx)) < r2:
          f.intact = false
          d.pinchForce = max(d.pinchForce, 0.45)

  of tmClipApplier:
    if not (closingNow and d.squeezeFrames >= 4 and not d.toolFired): return
    var found = false; var bestV = vCbd; var bestN = -1
    var bestD2 = s.params.clipCaptureRadius * s.params.clipCaptureRadius
    for vid in VesselId:
      for i in 1 ..< s.vessels[vid].pos.len - 1:
        let d2 = norm2(s.vessels[vid].pos[i] - tip)
        if d2 < bestD2: (bestD2 = d2; bestV = vid; bestN = i; found = true)
    if not found: return
    if bestV == vCbd: s.cbdInjured = true
    for c in s.clips:
      if c.vesselId == bestV and norm(s.vessels[bestV].pos[c.nodeIdx] - s.vessels[bestV].pos[bestN]) < s.params.minClipSpacing:
        return
    s.clips.add(TitaniumClip(vesselId: bestV, nodeIdx: bestN, axis: qRot(d.quat, vec3(0.0, 1.0, 0.0))))
    s.vessels[bestV].nodeClipped[bestN] = true
    d.toolFired = true
    d.pinchForce = max(d.pinchForce, 1.6)
    s.recomputeVesselLeaks(bestV)

  of tmScissors:
    if not closingNow: return
    let fr = s.params.dissectRadius * 1.40
    let fr2 = fr * fr
    for f in s.fibers.mitems:
      if f.intact and pointSegDist2(tip, s.fiberPos(f.aKind, f.aVessel, f.aIdx), s.fiberPos(f.bKind, f.bVessel, f.bIdx)) < fr2:
        f.intact = false
        d.pinchForce = max(d.pinchForce, 0.65)
    if not (d.squeezeFrames >= 4 and not d.toolFired): return
    var found = false; var bestV = vCbd; var bestSeg = -1
    var bestD2 = s.params.cutCaptureRadius * s.params.cutCaptureRadius
    for vid in VesselId:
      if vid != vCbd and s.vessels[vid].cutSegIdx >= 0: continue
      for i in 1 ..< s.vessels[vid].segCut.len - 1:
        if s.vessels[vid].segCut[i]: continue
        let d2 = pointSegDist2(tip, s.vessels[vid].pos[i], s.vessels[vid].pos[i + 1])
        if d2 < bestD2: (bestD2 = d2; bestV = vid; bestSeg = i; found = true)
    if not found: return
    template vs: Vessel = s.vessels[bestV]
    vs.segCut[bestSeg] = true
    vs.cutSegIdx = bestSeg
    d.toolFired = true
    d.pinchForce = max(d.pinchForce, 1.3)
    if bestV == vCbd: s.cbdInjured = true
    let dir = vs.pos[bestSeg + 1] - vs.pos[bestSeg]
    let dn = norm(dir)
    if dn > 1e-6:
      let u = dir / dn
      if vs.invMass[bestSeg] > 0.0: vs.vel[bestSeg] -= u * 0.025
      if vs.invMass[bestSeg + 1] > 0.0: vs.vel[bestSeg + 1] += u * 0.025
    s.recomputeVesselLeaks(bestV)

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
      let restB = vs.restLen[i - 1] + vs.restLen[i]
      let d = vs.pos[i + 1] - vs.pos[i - 1]; let ln = norm(d)
      if ln < 1e-9 or ln >= restB: continue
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

proc solveAdhesionFibers(s: CholeSim, invH2: float64) =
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
      if f.kind == fkLiverBed: inc s.tissueTears
      continue
    let dl = -(ln - f.restLen) / (wa + wb + f.compliance * invH2)
    let dir = d / ln
    if f.aKind == epTissue: s.fem.pos[f.aIdx] -= (wa * dl) * dir
    else: s.vessels[f.aVessel].pos[f.aIdx] -= (wa * dl) * dir
    if f.bKind == epTissue: s.fem.pos[f.bIdx] += (wb * dl) * dir
    else: s.vessels[f.bVessel].pos[f.bIdx] += (wb * dl) * dir

proc solveLeftGrasp(s: CholeSim, invH2: float64) =
  template d: Instrument = s.inst[0]
  if not d.hasGrasp: return
  let alpha = 2.0e-5 * invH2
  var totalF = Vec3Zero
  for k, v in d.graspedGbVerts:
    let w = s.fem.invMass[v]
    if w <= 0.0: continue
    let diff = s.fem.pos[v] - (d.pos + qRot(d.quat, d.graspLocalOffsets[k]))
    let dist = norm(diff)
    if dist < 1e-9: continue
    let dl = -dist / (w + alpha)
    let u = diff / dist
    s.fem.pos[v] += (w * dl) * u
    totalF += (-dl * invH2) * u
  d.force += totalF / float64(s.params.substeps)
  let fmag = norm(totalF)
  s.maxGbStress = max(s.maxGbStress, fmag)
  if fmag > s.params.gbTearForce:
    inc s.tissueTears
    d.graspedGbVerts.setLen(0); d.graspLocalOffsets.setLen(0); d.hasGrasp = false

proc updateFluidLeaks(s: CholeSim, h: float64) =
  for vid in [vCysticDuct, vCysticArtery]:
    template vs: Vessel = s.vessels[vid]
    if vs.cutSegIdx < 0: continue
    let kind = if vid == vCysticArtery: dkBlood else: dkBile
    let pulse = if kind == dkBlood: 1.0 + 0.45 * sin(2.0 * PI * 1.2 * s.simTime) else: 0.7

    proc emit(nodeIdx, dirSign: int, rateMlS: float64) =
      let dvol = rateMlS * pulse * h
      if kind == dkBlood: s.bloodLossMl += dvol else: s.bileLeakMl += dvol
      if s.droplets.len < 260 and s.rand01() < (if kind == dkBlood: 0.35 else: 0.22):
        let p = s.vessels[vid].pos[nodeIdx]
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

    if vs.proxLeaking: emit(vs.cutSegIdx, 1, if kind == dkBlood: 4.5 else: 1.8)
    if vs.distLeaking: emit(vs.cutSegIdx + 1, -1, if kind == dkBlood: 1.2 else: 1.4)

  for dr in s.droplets.mitems:
    dr.vel += s.params.gravity * h
    dr.pos += dr.vel * h
    dr.age += h
    if dr.pos.z < 0.002: (dr.pos.z = 0.002; dr.vel *= 0.3)
  s.droplets.keepItIf(it.age <= 2.0)

proc stepImpl(s: CholeSim, nFrames: int) =
  let h = s.params.dt / float64(s.params.substeps)
  let invH = 1.0 / h; let invH2 = invH * invH
  for _ in 0 ..< nFrames:
    for a in 0..1:
      s.inst[a].force = Vec3Zero; s.inst[a].torque = Vec3Zero; s.inst[a].pinchForce = 0.0
    s.maxGbStress = 0.0
    let p0 = [s.inst[0].pos, s.inst[1].pos]
    let q0 = [s.inst[0].quat, s.inst[1].quat]

    for sub in 0 ..< s.params.substeps:
      let frac = float64(sub + 1) / float64(s.params.substeps)
      for a in 0..1:
        s.inst[a].prevPos = s.inst[a].pos; s.inst[a].prevQuat = s.inst[a].quat
        s.inst[a].pos = p0[a] * (1.0 - frac) + s.inst[a].targetPos * frac
        s.inst[a].quat = qNlerp(q0[a], s.inst[a].targetQuat, frac)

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

      if sub == s.params.substeps - 1: s.executeRightToolAction()

      for _ in 0 ..< s.params.solverIters:
        s.fem.solveNeoHookean(invH2)
        s.solveVessels(invH2)
        s.solveAdhesionFibers(invH2)
        s.solveLeftGrasp(invH2)

      let velScale = invH * s.params.damping
      for v in 0 ..< s.fem.pos.len:
        s.fem.vel[v] = if s.fem.invMass[v] <= 0.0: Vec3Zero else: (s.fem.pos[v] - s.fem.prevPos[v]) * velScale
      for vid in VesselId:
        template vs: Vessel = s.vessels[vid]
        for i in 0 ..< vs.pos.len:
          vs.vel[i] = if vs.invMass[i] <= 0.0: Vec3Zero else: (vs.pos[i] - vs.prevPos[i]) * velScale

      s.simTime += h
      s.updateFluidLeaks(h)

func gbCurrentCom(s: CholeSim): Vec3 =
  if s.gbVertIndices.len == 0: return Vec3Zero
  for v in s.gbVertIndices: result += s.fem.pos[v]
  result = result / float64(s.gbVertIndices.len)

# Python exports via nimpy

defineHandlePool(CholeSim, sims, freeHandles)

proc create_sim(): int {.exportpy.} =
  allocHandle(CholeSim(params: defaultParams(), rngState: 1337'u32))

proc destroy_sim(h: int) {.exportpy.} = releaseHandle(h)

proc set_params(h: int, dt: float64, substeps, solverIters: int, gx, gy, gz, gbTearForce: float64) {.exportpy.} =
  template p: CholeParams = sims[h].params
  p.dt = dt; p.substeps = substeps; p.solverIters = solverIters
  p.gravity = vec3(gx, gy, gz); p.gbTearForce = gbTearForce

proc init_anatomy(h: int, offX, offY, offZ, ductZJit, arteryZJit, gbScale: float64) {.exportpy.} =
  sims[h].initAnatomyImpl(offX, offY, offZ, ductZJit, arteryZJit, gbScale)

proc set_instrument_instant(h, arm: int, px, py, pz, qx, qy, qz, qw, jaw: float64, toolMode: int) {.exportpy.} =
  template d: Instrument = sims[h].inst[arm]
  let p = vec3(px, py, pz); let q = qNorm(Quat(x: qx, y: qy, z: qz, w: qw))
  d.pos = p; d.prevPos = p; d.targetPos = p
  d.quat = q; d.prevQuat = q; d.targetQuat = q
  d.jawAngle = clamp(jaw, 0.0, 1.0)
  d.toolMode = ToolMode(clamp(toolMode, 0, 2))
  d.toolFired = false; d.squeezeFrames = 0; d.hasGrasp = false
  d.graspedGbVerts.setLen(0); d.graspLocalOffsets.setLen(0)

proc set_instrument_target(h, arm: int, px, py, pz, qx, qy, qz, qw, jaw: float64, toolMode: int) {.exportpy.} =
  let s = sims[h]
  template d: Instrument = s.inst[arm]
  d.targetPos = vec3(px, py, pz)
  d.targetQuat = qNorm(Quat(x: qx, y: qy, z: qz, w: qw))
  d.jawAngle = clamp(jaw, 0.0, 1.0)
  if arm == 1:
    let tm = ToolMode(clamp(toolMode, 0, 2))
    if d.toolMode != tm: (d.toolMode = tm; d.toolFired = false; d.squeezeFrames = 0)
    if d.jawAngle > 0.55: (d.toolFired = false; d.squeezeFrames = 0)
    elif d.jawAngle < 0.35: inc d.squeezeFrames
    else: d.squeezeFrames = 0
  else:
    if d.jawAngle > 0.45 and d.hasGrasp:
      d.graspedGbVerts.setLen(0); d.graspLocalOffsets.setLen(0); d.hasGrasp = false
    if d.jawAngle < 0.25 and not d.hasGrasp:
      s.attemptGbGrasp()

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
  ([
    d.pos.x, d.pos.y, d.pos.z, d.quat.x, d.quat.y, d.quat.z, d.quat.w,
    tip.x, tip.y, tip.z, back.x, back.y, back.z,
    d.force.x, d.force.y, d.force.z, d.torque.x, d.torque.y, d.torque.z, d.jawAngle,
  ], ord(d.toolMode).int32, ord(d.hasGrasp).int32)

proc get_gb_com(h: int): array[6, float64] {.exportpy.} =
  let s = sims[h]; let c = s.gbCurrentCom()
  var nk = Vec3Zero
  if s.gbNeckVerts.len > 0:
    for v in s.gbNeckVerts: nk += s.fem.pos[v]
    nk = nk / float64(s.gbNeckVerts.len)
  [c.x, c.y, c.z, nk.x, nk.y, nk.z]

proc get_telemetry(h: int): (array[6, float64], array[16, int32]) {.exportpy.} =
  let s = sims[h]
  var calotIntact, calotTotal, bedIntact, bedTotal, ductClips, arteryClips: int32
  for f in s.fibers:
    if f.kind == fkCalot: (inc calotTotal; if f.intact: inc calotIntact)
    else: (inc bedTotal; if f.intact: inc bedIntact)
  for c in s.clips:
    if c.vesselId == vCysticDuct: inc ductClips
    elif c.vesselId == vCysticArtery: inc arteryClips

  let com = s.gbCurrentCom()
  let retr = norm(com - s.gbRestCom) * 1000.0
  let extr = max(0.0, com.z - s.gbRestCom.z) * 1000.0 + max(0.0, com.x - s.gbRestCom.x) * 1000.0
  let ductClean = ord(s.vessels[vCysticDuct].cleanlyDivided).int32
  let artClean = ord(s.vessels[vCysticArtery].cleanlyDivided).int32
  let cbdInj = ord(s.cbdInjured).int32
  let complete = ord(
    ductClean == 1 and artClean == 1 and bedIntact == 0 and cbdInj == 0 and
    s.bloodLossMl < 1e-6 and s.bileLeakMl < 1e-6 and extr >= 14.0
  ).int32
  (
    [s.simTime, s.bloodLossMl, s.bileLeakMl, s.maxGbStress, retr, extr],
    [
      calotIntact, calotTotal, bedIntact, bedTotal,
      ductClips, arteryClips,
      ord(s.vessels[vCysticDuct].cutSegIdx >= 0).int32,
      ord(s.vessels[vCysticArtery].cutSegIdx >= 0).int32,
      ductClean, artClean, cbdInj, s.tissueTears.int32,
      ord(s.inst[0].hasGrasp).int32, ord(s.inst[1].toolMode).int32,
      ord(calotIntact <= 1 and retr >= 3.0).int32, complete,
    ],
  )
