## Biomechanical Viscoelastic Areolar Fascia & Procedural Cobweb Physics.
##
## Models laparoscopic hepatocystic / mesoappendiceal / serosal areolar connective tissue
## ("angel-hair" cobweb fascia) with:
##   1. Fung / HGO-inspired nonlinear J-curve collagen elasticity (soft wavy toe region
##      transitioning smoothly into steeply stiffening taut collagen fibrils).
##   2. Kelvin-Voigt axial viscoelastic damping + irreversible plastic creep above yield
##      strain (`yieldStretch`), progressively thinning and blanching under surgical traction.
##   3. Live 3-node interior XPBD elastic web splines per bridge + pre-tensioned lateral &
##      diagonal spiderweb cross-links (producing authentic hyperbolic catenary pinching).
##   4. Real-time 3D tool-cobweb tenting contact (instruments deflect and bow the translucent
##      web around steel jaws before blunt jaw-spreading / scissors tear it open).
##   5. Damped viscoelastic snap-back recoil of ruptured cobweb wisps back onto vessel/organ walls.

import std/math
import ./[math3d, contact]

const
  FasciaSubNodes* = 3  # 3 live interior XPBD nodes -> 4 curved sub-segments per strand
  FasciaNodeInvMass = 2200.0  # lightweight gossamer tissue (~0.45 mg effective nodal mass)

type
  FasciaStrand* = object
    kind*: int32              # procedure-defined group (0=window/Calot, 1=serosal bed/leaf)
    pa*, pb*: Vec3            # latest synced anchor world endpoints
    q*, prevQ*, vel*: array[FasciaSubNodes, Vec3]
    origRestLen*: float64     # anatomical resting length L0
    restLen*: float64         # current rest length (elongates irreversibly via plastic creep)
    baseCompliance*: float64  # toe-region compliance (soft crimped collagen)
    jCurveGain*: float64      # quadratic stiffening gain in taut collagen heel/linear zone
    viscDamping*: float64     # Kelvin-Voigt axial strain-rate damping
    yieldStretch*: float64    # stretch ratio where collagen micro-fibrils yield & creep
    creepRate*: float64       # irreversible plastic elongation rate (s^-1)
    maxStretch*: float64      # ultimate rupture stretch ratio
    stretch*: float64         # live elastic stretch ratio (curved arcLen / origRestLen)
    integrity*: float64       # 1.0 intact -> degrades near yield -> 0.0 snapped
    snappedAge*: float64      # seconds elapsed since rupture (drives damped recoil)
    intact*: bool
    snapped*: bool
    uCoord*: float32          # continuous web U coordinate along bridge strip
    archBias*: Vec3           # organic deterministic micro-billow & asymmetry offset
    seedPhase*: float32

  FasciaCrossLink* = object
    sA*, sB*: int32
    nA*, nB*: int32
    restLen*: float64
    compliance*: float64
    intact*: bool

  FasciaBay* = object
    ## Triangulable cobweb membrane bay bridging two adjacent strands `sA` and `sB`.
    sA*, sB*: int32
    kind*: int32
    u0*, u1*: float32

  FasciaWeb* = object
    strands*: seq[FasciaStrand]
    crossLinks*: seq[FasciaCrossLink]
    bays*: seq[FasciaBay]

proc clear*(w: var FasciaWeb) =
  w.strands.setLen(0)
  w.crossLinks.setLen(0)
  w.bays.setLen(0)

func detHash01(idx: int32): float64 {.inline.} =
  var h = uint32(idx) * 2654435761'u32
  h = (h xor (h shr 13)) * 1274126177'u32
  float64((h xor (h shr 16)) and 0xFFFF'u32) / 65536.0

proc addStrand*(
  w: var FasciaWeb,
  kind: int32,
  pa, pb: Vec3,
  restLen, compliance, maxStretch: float64,
  uCoord: float32 = 0.0'f32,
  billowDir: Vec3 = vec3(0.0, -1.0, 0.0),
): int32 =
  ## Appends a live 3-interior-node viscoelastic fascia strand and returns its index.
  let idx = int32(w.strands.len)
  let rl = max(1e-4, restLen)
  let h1 = detHash01(idx * 3 + 1) - 0.5
  let h2 = detHash01(idx * 3 + 2) - 0.5
  let dir = normalized(pb - pa, vec3(0.0, 0.0, 1.0))
  let lat = normalized(cross(dir, billowDir), vec3(1.0, 0.0, 0.0))
  let billow = normalized(billowDir, vec3(0.0, -1.0, 0.0))
  # Subtle organic anterior/posterior billow + micro lateral irregularity (breaks straight picket-fence lines!)
  let arch = billow * (rl * (0.045 + 0.040 * h1)) + lat * (rl * 0.055 * h2)

  var st = FasciaStrand(
    kind: kind,
    pa: pa, pb: pb,
    origRestLen: rl,
    restLen: rl,
    baseCompliance: compliance * 2.6,  # soft Fung toe-region when uncrimping
    jCurveGain: 6.8,                   # exponential-like stiffening when collagen tautens
    viscDamping: 0.24,                 # wet biological Kelvin-Voigt damping
    yieldStretch: max(1.38, maxStretch * 0.60),
    creepRate: 0.22,
    maxStretch: maxStretch,
    stretch: 1.0,
    integrity: 1.0,
    snappedAge: 0.0,
    intact: true,
    snapped: false,
    uCoord: uCoord,
    archBias: arch,
    seedPhase: float32(detHash01(idx * 5 + 7) * 6.28318),
  )
  for m in 0 ..< FasciaSubNodes:
    let t = float64(m + 1) / float64(FasciaSubNodes + 1)
    let curveW = sin(t * PI)
    let p = pa * (1.0 - t) + pb * t + arch * curveW
    st.q[m] = p
    st.prevQ[m] = p
    st.vel[m] = Vec3Zero
  w.strands.add(st)
  idx

proc connectBay*(w: var FasciaWeb, sA, sB: int32, preTension = 0.90) =
  ## Links two neighboring fascia strands into a triangulated cobweb bay with elastic spiderweb cross-threads.
  if sA < 0 or sB < 0 or sA == sB or sA >= int32(w.strands.len) or sB >= int32(w.strands.len):
    return
  let stA = w.strands[sA]
  let stB = w.strands[sB]
  w.bays.add(FasciaBay(sA: sA, sB: sB, kind: stA.kind, u0: stA.uCoord, u1: stB.uCoord))

  # 3 horizontal spiderweb rungs + 2 diagonal cross-braces (pre-tensioned for hyperbolic catenary waist!)
  const pairs = [(0'i32, 0'i32), (1'i32, 1'i32), (2'i32, 2'i32), (0'i32, 1'i32), (2'i32, 1'i32)]
  for (na, nb) in pairs:
    let d0 = max(1e-4, norm(stB.q[nb] - stA.q[na]))
    w.crossLinks.add(FasciaCrossLink(
      sA: sA, sB: sB, nA: na, nB: nb,
      restLen: d0 * preTension,
      compliance: 1.8e-2,  # gentle elastic cobweb surface-tension coupling
      intact: true,
    ))

proc buildSerosalBays*(w: var FasciaWeb, serosalIndices: openArray[int32], maxNeighborDist = 0.0145) =
  ## Automatically connects nearby 3D serosal attachments (liver bed / mesoappendix leaf)
  ## into organic "angel-hair" cobweb sheets and cross-links.
  let n = serosalIndices.len
  for i in 0 ..< n:
    let sA = serosalIndices[i]
    let midA = w.strands[sA].q[1]
    # Connect each serosal strand to its 1-2 closest spatial neighbors (avoid duplicate pairs)
    var best1 = -1'i32; var bestD1 = maxNeighborDist * maxNeighborDist
    var best2 = -1'i32; var bestD2 = maxNeighborDist * maxNeighborDist
    for j in (i + 1) ..< n:
      let sB = serosalIndices[j]
      let d2 = norm2(w.strands[sB].q[1] - midA)
      if d2 < bestD1:
        best2 = best1; bestD2 = bestD1
        best1 = sB; bestD1 = d2
      elif d2 < bestD2:
        best2 = sB; bestD2 = d2
    if best1 >= 0: w.connectBay(sA, best1, preTension = 0.93)
    if best2 >= 0: w.connectBay(sA, best2, preTension = 0.95)

proc ruptureStrand*(w: var FasciaWeb, idx: int) =
  ## Ruptures strand `idx`, severing attached cross-links and imparting elastic snap-back recoil velocity!
  if idx < 0 or idx >= w.strands.len: return
  template st: FasciaStrand = w.strands[idx]
  if not st.intact: return
  st.intact = false
  st.snapped = true
  st.snappedAge = 0.0
  st.integrity = 0.0
  # Stored elastic energy recoils the two torn halves back toward their vessel/organ anchors!
  let tensionBoost = clamp(st.stretch - 0.85, 0.25, 1.8)
  let dirA = normalized(st.pa - st.q[0], Vec3Zero)
  let dirB = normalized(st.pb - st.q[2], Vec3Zero)
  st.vel[0] += dirA * (0.042 * tensionBoost)
  st.vel[2] += dirB * (0.042 * tensionBoost)
  st.vel[1] *= 0.2
  for cl in w.crossLinks.mitems:
    if cl.sA == int32(idx) or cl.sB == int32(idx):
      cl.intact = false

proc predictNodes*(w: var FasciaWeb, gravity: Vec3, h: float64) =
  ## Semi-implicit integration of lightweight interior cobweb nodes + damped snap-back recoil of torn wisps.
  let gWeb = gravity * 0.18
  for st in w.strands.mitems:
    if st.intact:
      for m in 0 ..< FasciaSubNodes:
        st.prevQ[m] = st.q[m]
        st.vel[m] = (st.vel[m] + gWeb * h) * 0.965
        st.q[m] += st.vel[m] * h
    elif st.snapped and st.snappedAge < 0.70:
      st.snappedAge += h
      # Damped elastic recoil: torn strand halves contract & curl smoothly onto anchor walls
      let decay = exp(-st.snappedAge * 7.5)
      let stubFrac = 0.06 + 0.19 * decay
      let dir = normalized(st.pb - st.pa, vec3(0.0, 0.0, 1.0))
      let tgtA = st.pa + dir * (st.origRestLen * stubFrac) + st.archBias * (0.45 * decay)
      let tgtB = st.pb - dir * (st.origRestLen * stubFrac) + st.archBias * (0.45 * decay)
      let kPull = min(1.0, 22.0 * h)
      st.q[0] = st.q[0] * (1.0 - kPull) + tgtA * kPull
      st.q[2] = st.q[2] * (1.0 - kPull) + tgtB * kPull
      st.q[1] = 0.5 * (st.q[0] + st.q[2])

func nonlinearJCurveStep*(
  st: var FasciaStrand, pa, pb: Vec3, wa, wb, invH2, h: float64,
): tuple[ruptured: bool, corrA, corrB: Vec3] =
  ## Evaluates Fung / HGO nonlinear J-curve collagen elasticity + viscoelastic plastic creep
  ## between endpoints `pa` and `pb`. Returns endpoint XPBD corrections and whether ultimate rupture occurred.
  st.pa = pa
  st.pb = pb
  if not st.intact:
    return (false, Vec3Zero, Vec3Zero)
  let d = pb - pa
  let ln = norm(d)
  if ln < 1e-9:
    return (false, Vec3Zero, Vec3Zero)

  # Ultimate mechanical over-stretch rupture
  if ln > st.origRestLen * st.maxStretch:
    return (true, Vec3Zero, Vec3Zero)

  # Irreversible collagen plastic creep & progressive micro-yielding above yieldStretch
  let lamOrig = ln / st.origRestLen
  if lamOrig > st.yieldStretch:
    let excess = lamOrig - st.yieldStretch
    let maxCreepLen = st.origRestLen * (st.maxStretch * 0.88)
    st.restLen = min(maxCreepLen, st.restLen + st.origRestLen * st.creepRate * excess * h)
    st.integrity = clamp(1.0 - excess / max(0.25, st.maxStretch - st.yieldStretch), 0.15, 1.0)
  else:
    st.integrity = min(1.0, st.integrity + 0.08 * h)

  if ln <= st.restLen or wa + wb <= 0.0:
    return (false, Vec3Zero, Vec3Zero)

  # Nonlinear J-curve stiffness: soft compliant toe -> quadratically stiffening taut collagen!
  let strain = (ln - st.restLen) / max(1e-4, st.restLen)
  let stiffMult = (1.0 + st.jCurveGain * strain * strain) * (0.45 + 0.55 * st.integrity)
  let effCompliance = st.baseCompliance / max(0.25, stiffMult)
  let dl = -(ln - st.restLen) / (wa + wb + effCompliance * invH2)
  let dir = d / ln
  (false, -(wa * dl) * dir, (wb * dl) * dir)

proc solveInteriorWeb*(w: var FasciaWeb, invH2: float64) =
  ## Solves internal 4-segment curved cobweb chains + pre-tensioned spiderweb cross-links.
  let wN = FasciaNodeInvMass
  # 1. Axial 4-segment nonlinear chain along each intact strand (anchored to live pa, pb)
  for st in w.strands.mitems:
    if not st.intact: continue
    let segRest = st.restLen * 0.25
    let segAlpha = (st.baseCompliance * 0.35) * invH2
    # Segment 0: pa (anchored) <-> q[0]
    block:
      let d = st.q[0] - st.pa; let ln = norm(d)
      if ln > 1e-9:
        let strain = max(0.0, (ln - segRest) / max(1e-4, segRest))
        let aEff = segAlpha / (1.0 + st.jCurveGain * strain * strain)
        let dl = -(ln - segRest) / (wN + aEff)
        st.q[0] += (wN * dl / ln) * d
    # Interior segments: q[0] <-> q[1] and q[1] <-> q[2]
    for m in 0 ..< FasciaSubNodes - 1:
      let d = st.q[m + 1] - st.q[m]; let ln = norm(d)
      if ln > 1e-9:
        let strain = max(0.0, (ln - segRest) / max(1e-4, segRest))
        let aEff = segAlpha / (1.0 + st.jCurveGain * strain * strain)
        let dl = -(ln - segRest) / (2.0 * wN + aEff)
        let step = (wN * dl / ln) * d
        st.q[m] -= step
        st.q[m + 1] += step
    # Final segment: q[2] <-> pb (anchored)
    block:
      let d = st.pb - st.q[2]; let ln = norm(d)
      if ln > 1e-9:
        let strain = max(0.0, (ln - segRest) / max(1e-4, segRest))
        let aEff = segAlpha / (1.0 + st.jCurveGain * strain * strain)
        let dl = -(ln - segRest) / (wN + aEff)
        st.q[2] -= (wN * dl / ln) * d

    # Gentle organic arch bias + Laplacian silk smoothing (vanishes naturally as strand stretches taut!)
    let chordLen = norm(st.pb - st.pa)
    let slackWeight = clamp(1.25 - chordLen / max(1e-4, st.origRestLen), 0.0, 1.0)
    if slackWeight > 0.01:
      for m in 0 ..< FasciaSubNodes:
        let t = float64(m + 1) / float64(FasciaSubNodes + 1)
        let restCurved = st.pa * (1.0 - t) + st.pb * t + st.archBias * sin(t * PI)
        st.q[m] = st.q[m] * (1.0 - 0.04 * slackWeight) + restCurved * (0.04 * slackWeight)

  # 2. Lateral & diagonal spiderweb cross-links (2 passes so tool tenting ripples smoothly across neighboring bays!)
  for passIdx in 0..1:
    for cl in w.crossLinks.mitems:
      if not cl.intact: continue
      template sA: FasciaStrand = w.strands[cl.sA]
      template sB: FasciaStrand = w.strands[cl.sB]
      if not (sA.intact and sB.intact):
        cl.intact = false
        continue
      let d = sB.q[cl.nB] - sA.q[cl.nA]
      let ln = norm(d)
      if ln <= cl.restLen or ln < 1e-9: continue
      if ln > cl.restLen * 2.55:
        # Cross-thread snaps progressively when instruments spread the cobweb wide!
        cl.intact = false
        continue
      let dl = -(ln - cl.restLen) / (2.0 * wN + cl.compliance * invH2)
      let step = (wN * dl / ln) * d
      sA.q[cl.nA] -= step
      sB.q[cl.nB] += step

proc solveToolContact*(w: var FasciaWeb, g: JawGeometry, rep: var ContactReport) =
  ## Deflects & tents interior cobweb nodes smoothly around instrument jaw capsules,
  ## returning realistic delicate fascia traction force feedback.
  let padR = g.profile.jawRadius + 0.0014
  let padR2 = padR * padR
  for st in w.strands.mitems:
    if not st.intact: continue
    for m in 0 ..< FasciaSubNodes:
      var p = st.q[m]
      for segIdx in 0..1:
        let (a, b) = if segIdx == 0: (g.uBase, g.uTip) else: (g.lBase, g.lTip)
        let ab = b - a
        let ab2 = dot(ab, ab)
        let t = if ab2 > 1e-14: clamp(dot(p - a, ab) / ab2, 0.0, 1.0) else: 0.0
        let cp = a + ab * t
        let diff = p - cp
        let d2 = norm2(diff)
        if d2 < padR2:
          let dist = sqrt(max(d2, 1e-16))
          let n = if dist > 1e-7: diff / dist else: g.eOpen
          let pen = padR - dist
          p += n * (pen * 0.85)
          # Subtle tactile resistance (~0.06-0.18 N) when tenting wet cobweb fascia
          let fMag = min(0.18, pen * 95.0 * (0.5 + 0.6 * max(0.0, st.stretch - 0.9)))
          let fVec = -n * fMag
          rep.force += fVec
          rep.torque += cross(cp - g.clevis, fVec)
      st.q[m] = p

proc finalizeNodes*(w: var FasciaWeb, invH: float64) =
  ## Updates viscoelastic velocities & live curved elastic stretch ratio (drives cobweb blanching & pore stretch!).
  for st in w.strands.mitems:
    if not st.intact: continue
    for m in 0 ..< FasciaSubNodes:
      let vRaw = (st.q[m] - st.prevQ[m]) * invH
      st.vel[m] = vRaw * (1.0 - st.viscDamping * 0.28)
    let arcLen =
      norm(st.q[0] - st.pa) +
      norm(st.q[1] - st.q[0]) +
      norm(st.q[2] - st.q[1]) +
      norm(st.pb - st.q[2])
    st.stretch = clamp(arcLen / max(1e-4, st.origRestLen), 0.75, 2.8)

func jawHitsStrand*(g: JawGeometry, st: FasciaStrand, openRefAngle: float64, pad = 0.0018): (bool, Vec3) =
  ## Tests whether jaws enclose or touch ANY sub-segment of the curved deformed cobweb strand!
  let pts = [st.pa, st.q[0], st.q[1], st.q[2], st.pb]
  for k in 0..3:
    let enc = segmentJawEnclosure(g, pts[k], pts[k + 1], 0.0006, openRefAngle = openRefAngle)
    if enc.enclosed: return (true, enc.worldPt)
    let (touched, hitPt) = jawTouchesSegment(g, pts[k], pts[k + 1], 0.0006, pad = pad)
    if touched: return (true, hitPt)
  (false, Vec3Zero)
