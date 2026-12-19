## Shared 7-DoF da Vinci Research Kit (dVRK) PSM & EndoWrist arm kinematics,
## trocar Remote Center of Motion (RCM) constraint, Prandtl-Ishlinskii cable
## hysteresis/backlash, two-way tendon compliance, command latency ring buffer,
## and motor-encoder vs. true distal Forward Kinematics (FK) readout.
##
## Zero heap allocations in the 720-1500 Hz substep hot loop; bit-exact deterministic.

import std/math
import ./math3d

const
  MaxLatencySteps* = 8
  DvrkStateLen* = 35
  DvrkConfigLen* = 32

type
  DvrkParams* = object
    rcmEnabled*: bool
    rcmPos*: Vec3             # Abdominal-wall trocar Remote Center of Motion (m)
    portAxis*: Vec3           # Nominal unit vector from rcmPos into surgical cavity
    portRefUp*: Vec3          # Reference up hint defining zero-roll cannula frame
    rcmConeMaxRad*: float64   # Max trocar pivot half-cone angle (rad, ~70 deg)
    minInsert*: float64       # Min shaft insertion depth from RCM to clevis (m)
    maxInsert*: float64       # Max shaft insertion depth from RCM to clevis (m)
    rollLimitRad*: float64    # EndoWrist shaft roll joint limit (rad, ~+/-260 deg)
    wristMaxBendRad*: float64 # EndoWrist distal clevis pitch/yaw bend limit (rad, ~78 deg)

    # Joint velocity caps (outer yaw/pitch, insertion, roll, wrist pitch/yaw, jaw)
    maxRcmVelRadS*: float64
    maxInsertVelMS*: float64
    maxRollVelRadS*: float64
    maxWristVelRadS*: float64
    maxJawVelS*: float64

    # Prandtl-Ishlinskii play-operator half-backlash bands (cable hysteresis!)
    rcmBacklashRad*: float64
    insertBacklashM*: float64
    rollBacklashRad*: float64
    wristBacklashRad*: float64
    jawBacklash*: float64

    # Actuator first-order bandwidth lag (s) & discrete control latency (frames)
    servoTauS*: float64
    latencySteps*: int32

    # Two-way elastic cable/cannula compliance under tissue/tool contact wrench
    compliancePosMPerN*: float64
    complianceRotRadPerNm*: float64
    complianceMaxPosM*: float64
    complianceMaxRotRad*: float64

    # Proximal potentiometer / encoder FK error (bias + slow random-walk drift + white noise)
    fkBiasPos*: Vec3
    fkBiasRotVec*: Vec3
    fkDriftPosRate*: float64
    fkDriftRotRate*: float64
    fkNoisePos*: float64
    fkNoiseRot*: float64
    fkJawBias*: float64

  DvrkFkResult* = object
    pos*: Vec3
    quat*: Quat
    shaftDir*: Vec3
    cannulaQuat*: Quat  # Zero-roll trocar cannula frame (+z = shaftDir) for wrist-cam mount
    shaftQuat*: Quat    # Rolled inner-shaft frame (+z = shaftDir, rolled by q[3])
    jaw*: float64

  DvrkArm* = object
    params*: DvrkParams
    # Cached port orthonormal basis (u0, v0, w0) and reference quat (local +z == w0)
    portU0*, portV0*, portW0*: Vec3
    portRefQuat*: Quat

    # 7-DoF joint coordinates:
    #   q[0]: outer RCM yaw (rad)
    #   q[1]: outer RCM pitch (rad)
    #   q[2]: shaft insertion depth from RCM to clevis (m)
    #   q[3]: continuous unwrapped EndoWrist shaft roll (rad)
    #   q[4]: distal EndoWrist clevis pitch (rad)
    #   q[5]: distal EndoWrist clevis yaw (rad)
    #   q[6]: jaw grip opening (0..1)
    qCmd*: array[7, float64]
    qServoStart*: array[7, float64]
    qServo*: array[7, float64]   # Motor / encoder side (pre-backlash, pre-compliance)
    qAct*: array[7, float64]     # Distal cable-output side (post-backlash)

    # Zero-allocation circular command delay buffer (for both joint-space & ideal Cartesian modes)
    cmdRing*: array[MaxLatencySteps, array[7, float64]]
    cartPosRing*: array[MaxLatencySteps, Vec3]
    cartQuatRing*: array[MaxLatencySteps, Quat]
    cartJawRing*: array[MaxLatencySteps, float64]
    cmdHead*: int32
    cmdFilled*: bool

    # Ideal-mode (rcmEnabled=false) Cartesian tracking registers
    cartCmdPos*, cartStartPos*, cartServoPos*: Vec3
    cartCmdQuat*, cartStartQuat*, cartServoQuat*: Quat
    cartCmdJaw*, cartStartJaw*, cartServoJaw*: float64

    # Filtered reaction wrench & damped elastic compliance deflection
    filtForce*, filtTorque*: Vec3
    compDisp*, compRotVec*, appliedCompDisp*: Vec3

    # Non-stationary potentiometer drift state
    driftPos*, driftRotVec*: Vec3

    # True distal physics state (post-backlash + post-compliance)
    truePos*, prevTruePos*: Vec3
    trueQuat*, prevTrueQuat*: Quat
    trueJaw*, prevTrueJaw*: float64
    shaftDir*, prevShaftDir*: Vec3
    cannulaQuat*, shaftQuat*: Quat

    # Encoder-side FK readout (pre-backlash, pre-compliance + homing bias + drift + noise)
    encPos*: Vec3
    measPos*: Vec3
    measQuat*: Quat
    measJaw*: float64

    # Live diagnostics
    wristBendRad*: float64
    insertionM*: float64
    backlashErrMm*: float64
    complianceDeflMm*: float64

    rngState*: uint32

# deterministic zero-alloc PRNG & Gaussian helper

{.push inline.}

proc nextRand01(state: var uint32): float64 =
  state = state * 1664525'u32 + 1013904223'u32
  float64(state and 0x00FFFFFF'u32) / 16777216.0

proc nextRandNorm(state: var uint32): float64 =
  # Fast Irwin-Hall(6) zero-trig approximate N(0, 1) (deterministic, bounded in [-sqrt(12), +sqrt(12)])
  let s = nextRand01(state) + nextRand01(state) + nextRand01(state) +
          nextRand01(state) + nextRand01(state) + nextRand01(state) - 3.0
  s * 1.4142135623730951 # sqrt(2): variance of sum of 6 U(0,1) is 6/12 = 0.5 -> *sqrt(2) gives var=1

func clampNorm(v: Vec3, maxMag: float64): Vec3 =
  if maxMag <= 0.0: return Vec3Zero
  let n2 = norm2(v)
  if n2 > maxMag * maxMag:
    v * (maxMag / sqrt(n2))
  else:
    v

func playBacklash(actual, cmd, halfBand: float64): float64 =
  ## Rate-independent Prandtl-Ishlinskii play operator for tendon/cable backlash.
  if halfBand <= 0.0: return cmd
  clamp(actual, cmd - halfBand, cmd + halfBand)

func unwrapAngle(target, reference: float64): float64 =
  var d = target - reference
  while d > PI: d -= 2.0 * PI
  while d < -PI: d += 2.0 * PI
  reference + d

func sFromRcm(u0, v0, w0: Vec3, qYaw, qPitch: float64): Vec3 =
  let cp = cos(qPitch)
  u0 * (sin(qYaw) * cp) + v0 * sin(qPitch) + w0 * (cos(qYaw) * cp)

func qFromBend(bx, by: float64): Quat =
  let ang = hypot(bx, by)
  if ang < 1e-11: return QuatId
  let half = 0.5 * ang
  let s = sin(half) / ang
  Quat(x: bx * s, y: by * s, z: 0.0, w: cos(half))

{.pop.}

# port basis & default parameter builders

proc updatePortBasis*(arm: var DvrkArm) =
  let w0 = normalized(arm.params.portAxis, vec3(0.0, 1.0, 0.0))
  var up = normalized(arm.params.portRefUp, vec3(0.0, 0.0, 1.0))
  if abs(dot(w0, up)) > 0.94:
    up = if abs(w0.y) < 0.9: vec3(0.0, 1.0, 0.0) else: vec3(1.0, 0.0, 0.0)
  let u0 = normalized(cross(up, w0), vec3(1.0, 0.0, 0.0))
  let v0 = cross(w0, u0)
  arm.portU0 = u0
  arm.portV0 = v0
  arm.portW0 = w0
  arm.portRefQuat = mat3ToQuat(mat3(u0, v0, w0))

func defaultDvrkParams*(
  rcmPos: Vec3,
  portAxis: Vec3,
  rcmEnabled = true,
  wristMaxBendRad = 1.361356816555577, # 78 deg
): DvrkParams =
  DvrkParams(
    rcmEnabled: rcmEnabled,
    rcmPos: rcmPos,
    portAxis: normalized(portAxis, vec3(0.0, 1.0, 0.0)),
    portRefUp: vec3(0.0, 0.0, 1.0),
    rcmConeMaxRad: 1.2566370614359172,  # 72 deg half-cone
    minInsert: 0.022,
    maxInsert: 0.240,
    rollLimitRad: 4.537856055185257,    # +/-260 deg EndoWrist roll
    wristMaxBendRad: wristMaxBendRad,
    maxRcmVelRadS: 6.5,
    maxInsertVelMS: 0.45,
    maxRollVelRadS: 18.0,
    maxWristVelRadS: 18.0,
    maxJawVelS: 36.0,
    rcmBacklashRad: 0.0,
    insertBacklashM: 0.0,
    rollBacklashRad: 0.0,
    wristBacklashRad: 0.0,
    jawBacklash: 0.0,
    servoTauS: 0.0,
    latencySteps: 0'i32,
    compliancePosMPerN: 0.00022,        # light physical cannula compliance (~0.22 mm/N)
    complianceRotRadPerNm: 0.035,
    complianceMaxPosM: 0.0045,
    complianceMaxRotRad: 0.16,
    fkBiasPos: Vec3Zero,
    fkBiasRotVec: Vec3Zero,
    fkDriftPosRate: 0.0,
    fkDriftRotRate: 0.0,
    fkNoisePos: 0.0,
    fkNoiseRot: 0.0,
    fkJawBias: 0.0,
  )

proc initDvrkArm*(
  rcmPos: Vec3,
  portAxis: Vec3,
  rcmEnabled = true,
  rngSeed: uint32 = 1337'u32,
): DvrkArm =
  result.params = defaultDvrkParams(rcmPos, portAxis, rcmEnabled = rcmEnabled)
  result.rngState = if rngSeed == 0'u32: 1337'u32 else: rngSeed
  result.updatePortBasis()
  result.trueQuat = QuatId
  result.prevTrueQuat = QuatId
  result.cannulaQuat = result.portRefQuat
  result.shaftQuat = result.portRefQuat
  result.measQuat = QuatId
  result.shaftDir = result.portW0
  result.prevShaftDir = result.portW0
  result.trueJaw = 1.0
  result.prevTrueJaw = 1.0
  result.measJaw = 1.0
  result.cartCmdQuat = QuatId
  result.cartStartQuat = QuatId
  result.cartServoQuat = QuatId
  result.cartCmdJaw = 1.0
  result.cartStartJaw = 1.0
  result.cartServoJaw = 1.0

# exact 7-DoF analytical Inverse & Forward Kinematics

func solveDvrkIK*(
  arm: DvrkArm,
  targetPos: Vec3,
  targetQuat: Quat,
  targetJaw: float64,
  prevRoll: float64,
  maxBendOverride = -1.0,
): array[7, float64] =
  let p = arm.params
  let v = targetPos - p.rcmPos
  let rawIns = norm(v)
  var s = if rawIns > 1e-6: v / rawIns else: arm.portW0

  # Clamp shaft axis inside trocar entry cone around portW0
  let szRaw = dot(s, arm.portW0)
  let cosMax = cos(p.rcmConeMaxRad)
  if szRaw < cosMax:
    let perp = s - arm.portW0 * szRaw
    let perpDir = normalized(perp, arm.portU0)
    s = arm.portW0 * cosMax + perpDir * sin(p.rcmConeMaxRad)

  let sx = dot(s, arm.portU0)
  let sy = dot(s, arm.portV0)
  let sz = dot(s, arm.portW0)

  let qYaw = arctan2(sx, max(sz, 1e-9))
  let qPitch = arcsin(clamp(sy, -0.999999, 0.999999))
  let qIns = clamp(rawIns, p.minInsert, p.maxInsert)

  # Exact zero-roll cannula frame (shortest-arc parallel transport from portW0 -> s)
  let sExact = sFromRcm(arm.portU0, arm.portV0, arm.portW0, qYaw, qPitch)
  let qCannula = qNorm(qMul(qFromTwoVectors(arm.portW0, sExact), arm.portRefQuat))

  # Twist-swing decomposition: qRel = qRoll(q3) * qBend(q4, q5)
  var qRel = qNorm(qMul(qConj(qCannula), qNorm(targetQuat)))
  if qRel.w < 0.0:
    qRel = Quat(x: -qRel.x, y: -qRel.y, z: -qRel.z, w: -qRel.w)

  let twNorm = hypot(qRel.z, qRel.w)
  let rawRoll = if twNorm > 1e-10: 2.0 * arctan2(qRel.z, qRel.w) else: prevRoll
  let qRollAng = clamp(unwrapAngle(rawRoll, prevRoll), -p.rollLimitRad, p.rollLimitRad)
  let qRoll = Quat(x: 0.0, y: 0.0, z: sin(0.5 * qRollAng), w: cos(0.5 * qRollAng))

  var qBend = qNorm(qMul(qConj(qRoll), qRel))
  if qBend.w < 0.0:
    qBend = Quat(x: -qBend.x, y: -qBend.y, z: -qBend.z, w: -qBend.w)

  let sinHalf = hypot(qBend.x, qBend.y)
  let bendAng = 2.0 * arctan2(sinHalf, max(qBend.w, 0.0))
  let maxBend = if maxBendOverride >= 0.0: maxBendOverride else: p.wristMaxBendRad
  let clampedAng = min(bendAng, maxBend)
  var qWristP = 0.0
  var qWristY = 0.0
  if sinHalf > 1e-10:
    let sc = clampedAng / sinHalf
    qWristP = qBend.x * sc
    qWristY = qBend.y * sc

  [qYaw, qPitch, qIns, qRollAng, qWristP, qWristY, clamp(targetJaw, 0.0, 1.0)]

func evalDvrkFK*(arm: DvrkArm, q: array[7, float64]): DvrkFkResult =
  let s = sFromRcm(arm.portU0, arm.portV0, arm.portW0, q[0], q[1])
  let pos = arm.params.rcmPos + s * q[2]
  let qCannula = qNorm(qMul(qFromTwoVectors(arm.portW0, s), arm.portRefQuat))
  let qRoll = Quat(x: 0.0, y: 0.0, z: sin(0.5 * q[3]), w: cos(0.5 * q[3]))
  let qShaft = qNorm(qMul(qCannula, qRoll))
  let qBend = qFromBend(q[4], q[5])
  let qDist = qNorm(qMul(qShaft, qBend))
  DvrkFkResult(
    pos: pos,
    quat: qDist,
    shaftDir: s,
    cannulaQuat: qCannula,
    shaftQuat: qShaft,
    jaw: clamp(q[6], 0.0, 1.0),
  )

# configuration & instant reset

proc applyDvrkConfig*(
  arm: var DvrkArm,
  rcmEnabled: bool,
  latencySteps: int,
  rngSeed: int,
  cfg: openArray[float64],
) =
  ## Applies a packed 29-float dVRK arm configuration array from Python.
  ## Preserves current physical pose cleanly (caller may call resetDvrkInstant after).
  if cfg.len < DvrkConfigLen: return
  template p: DvrkParams = arm.params
  p.rcmEnabled = rcmEnabled
  p.latencySteps = int32(clamp(latencySteps, 0, MaxLatencySteps - 1))
  p.rcmPos = vec3(cfg[0], cfg[1], cfg[2])
  p.portAxis = normalized(vec3(cfg[3], cfg[4], cfg[5]), vec3(0.0, 1.0, 0.0))
  p.rcmConeMaxRad = clamp(cfg[6], 0.2, 1.50)
  p.minInsert = max(0.005, cfg[7])
  p.maxInsert = max(p.minInsert + 0.02, cfg[8])
  p.rollLimitRad = max(0.5, cfg[9])
  p.wristMaxBendRad = clamp(cfg[10], 0.05, PI)
  p.rcmBacklashRad = max(0.0, cfg[11])
  p.insertBacklashM = max(0.0, cfg[12])
  p.rollBacklashRad = max(0.0, cfg[13])
  p.wristBacklashRad = max(0.0, cfg[14])
  p.jawBacklash = max(0.0, cfg[15])
  p.servoTauS = max(0.0, cfg[16])
  p.compliancePosMPerN = max(0.0, cfg[17])
  p.complianceRotRadPerNm = max(0.0, cfg[18])
  p.complianceMaxPosM = max(0.0, cfg[19])
  p.complianceMaxRotRad = max(0.0, cfg[20])
  p.fkBiasPos = vec3(cfg[21], cfg[22], cfg[23])
  p.fkBiasRotVec = vec3(cfg[24], cfg[25], cfg[26])
  p.fkDriftPosRate = max(0.0, cfg[27])
  p.fkDriftRotRate = max(0.0, cfg[28])
  if cfg.len >= 32:
    p.fkNoisePos = max(0.0, cfg[29])
    p.fkNoiseRot = max(0.0, cfg[30])
    p.fkJawBias = cfg[31]
  arm.rngState = if rngSeed == 0: 1337'u32 else: uint32(rngSeed)
  arm.updatePortBasis()

proc updateMeasuredFk*(arm: var DvrkArm, dt: float64, addNoise: bool) =
  let p = arm.params
  var encPos: Vec3
  var encQuat: Quat
  var encJaw: float64
  if p.rcmEnabled:
    let fkEnc = arm.evalDvrkFK(arm.qServo)
    encPos = fkEnc.pos
    encQuat = fkEnc.quat
    encJaw = fkEnc.jaw
  else:
    encPos = arm.cartServoPos
    encQuat = arm.cartServoQuat
    encJaw = arm.cartServoJaw

  if addNoise and dt > 0.0:
    let sDt = sqrt(dt)
    if p.fkDriftPosRate > 0.0:
      arm.driftPos += vec3(
        nextRandNorm(arm.rngState),
        nextRandNorm(arm.rngState),
        nextRandNorm(arm.rngState),
      ) * (p.fkDriftPosRate * sDt)
      arm.driftPos = clampNorm(arm.driftPos, 0.005)
    if p.fkDriftRotRate > 0.0:
      arm.driftRotVec += vec3(
        nextRandNorm(arm.rngState),
        nextRandNorm(arm.rngState),
        nextRandNorm(arm.rngState),
      ) * (p.fkDriftRotRate * sDt)
      arm.driftRotVec = clampNorm(arm.driftRotVec, 0.07)

  var nPos = Vec3Zero
  var nRot = Vec3Zero
  var nJaw = 0.0
  if addNoise:
    if p.fkNoisePos > 0.0:
      nPos = vec3(nextRandNorm(arm.rngState), nextRandNorm(arm.rngState), nextRandNorm(arm.rngState)) * p.fkNoisePos
    if p.fkNoiseRot > 0.0:
      nRot = vec3(nextRandNorm(arm.rngState), nextRandNorm(arm.rngState), nextRandNorm(arm.rngState)) * p.fkNoiseRot
    if p.fkNoisePos > 0.0:
      nJaw = nextRandNorm(arm.rngState) * 0.004

  arm.encPos = encPos
  arm.measPos = encPos + p.fkBiasPos + arm.driftPos + nPos
  arm.measQuat = qApplyWorldDtheta(encQuat, p.fkBiasRotVec + arm.driftRotVec + nRot)
  arm.measJaw = clamp(encJaw + p.fkJawBias + nJaw, 0.0, 1.0)

proc snapJaw*(arm: var DvrkArm, jaw: float64) =
  ## Immediately synchronizes jaw command, servo, and distal registers (e.g. on tool swap or zero-lag latch).
  let j = clamp(jaw, 0.0, 1.0)
  arm.qCmd[6] = j
  arm.qServoStart[6] = j
  arm.qServo[6] = j
  arm.qAct[6] = j
  arm.cartCmdJaw = j
  arm.cartStartJaw = j
  arm.cartServoJaw = j
  arm.trueJaw = j
  arm.prevTrueJaw = j
  for k in 0 ..< MaxLatencySteps:
    arm.cmdRing[k][6] = j
    arm.cartJawRing[k] = j

proc resetDvrkInstant*(
  arm: var DvrkArm,
  pos: Vec3,
  quat: Quat,
  jaw: float64,
  maxBendOverride = -1.0,
) =
  let qn = qNorm(quat)
  let j = clamp(jaw, 0.0, 1.0)
  arm.updatePortBasis()

  arm.filtForce = Vec3Zero
  arm.filtTorque = Vec3Zero
  arm.compDisp = Vec3Zero
  arm.compRotVec = Vec3Zero
  arm.appliedCompDisp = Vec3Zero
  arm.driftPos = Vec3Zero
  arm.driftRotVec = Vec3Zero
  arm.cmdHead = 0'i32
  arm.cmdFilled = true

  let qInit = arm.solveDvrkIK(pos, qn, j, 0.0, maxBendOverride)
  arm.qCmd = qInit
  arm.qServoStart = qInit
  arm.qServo = qInit
  arm.qAct = qInit
  for k in 0 ..< MaxLatencySteps:
    arm.cmdRing[k] = qInit
    arm.cartPosRing[k] = pos
    arm.cartQuatRing[k] = qn
    arm.cartJawRing[k] = j

  arm.cartCmdPos = pos; arm.cartStartPos = pos; arm.cartServoPos = pos
  arm.cartCmdQuat = qn; arm.cartStartQuat = qn; arm.cartServoQuat = qn
  arm.cartCmdJaw = j;   arm.cartStartJaw = j;   arm.cartServoJaw = j

  if arm.params.rcmEnabled:
    let fk = arm.evalDvrkFK(qInit)
    arm.truePos = fk.pos; arm.prevTruePos = fk.pos
    arm.trueQuat = fk.quat; arm.prevTrueQuat = fk.quat
    arm.trueJaw = fk.jaw; arm.prevTrueJaw = fk.jaw
    arm.shaftDir = fk.shaftDir; arm.prevShaftDir = fk.shaftDir
    arm.cannulaQuat = fk.cannulaQuat; arm.shaftQuat = fk.shaftQuat
    arm.wristBendRad = hypot(qInit[4], qInit[5])
    arm.insertionM = qInit[2]
  else:
    let eFwd = qAxisZ(qn)
    arm.truePos = pos; arm.prevTruePos = pos
    arm.trueQuat = qn; arm.prevTrueQuat = qn
    arm.trueJaw = j; arm.prevTrueJaw = j
    arm.shaftDir = eFwd; arm.prevShaftDir = eFwd
    arm.cannulaQuat = qn; arm.shaftQuat = qn
    arm.wristBendRad = 0.0
    arm.insertionM = norm(pos - arm.params.rcmPos)

  arm.backlashErrMm = 0.0
  arm.complianceDeflMm = 0.0
  arm.updateMeasuredFk(0.0, addNoise = false)

# per-frame command enqueue & per-substep actuator physics

proc beginFrameDvrk*(
  arm: var DvrkArm,
  targetPos: Vec3,
  targetQuat: Quat,
  targetJaw: float64,
  maxBendOverride = -1.0,
) =
  ## Enqueues one control-rate target into the command latency ring buffer and latches
  ## the delayed target for this frame's substeps.
  let qn = qNorm(targetQuat)
  let j = clamp(targetJaw, 0.0, 1.0)
  let qTgt = arm.solveDvrkIK(targetPos, qn, j, arm.qCmd[3], maxBendOverride)

  if not arm.cmdFilled:
    for k in 0 ..< MaxLatencySteps:
      arm.cmdRing[k] = qTgt
      arm.cartPosRing[k] = targetPos
      arm.cartQuatRing[k] = qn
      arm.cartJawRing[k] = j
    arm.cmdHead = 0'i32
    arm.cmdFilled = true
  else:
    arm.cmdHead = (arm.cmdHead + 1'i32) mod int32(MaxLatencySteps)
    arm.cmdRing[arm.cmdHead] = qTgt
    arm.cartPosRing[arm.cmdHead] = targetPos
    arm.cartQuatRing[arm.cmdHead] = qn
    arm.cartJawRing[arm.cmdHead] = j

  let lag = clamp(arm.params.latencySteps, 0'i32, int32(MaxLatencySteps - 1))
  let readIdx = (arm.cmdHead - lag + int32(MaxLatencySteps)) mod int32(MaxLatencySteps)

  arm.qServoStart = arm.qServo
  arm.qCmd = arm.cmdRing[readIdx]
  arm.cartStartPos = arm.cartServoPos
  arm.cartStartQuat = arm.cartServoQuat
  arm.cartStartJaw = arm.cartServoJaw
  arm.cartCmdPos = arm.cartPosRing[readIdx]
  arm.cartCmdQuat = arm.cartQuatRing[readIdx]
  arm.cartCmdJaw = arm.cartJawRing[readIdx]

proc stepDvrkSubstep*(arm: var DvrkArm, h, frac: float64) =
  ## Advances motor servo lag, joint velocity caps, Prandtl-Ishlinskii cable play backlash,
  ## exact 7-DoF FK, and two-way tendon compliance deflection for one physics substep.
  let p = arm.params
  arm.prevTruePos = arm.truePos
  arm.prevTrueQuat = arm.trueQuat
  arm.prevTrueJaw = arm.trueJaw
  arm.prevShaftDir = arm.shaftDir

  if p.rcmEnabled:
    let maxVels = [
      p.maxRcmVelRadS, p.maxRcmVelRadS, p.maxInsertVelMS,
      p.maxRollVelRadS, p.maxWristVelRadS, p.maxWristVelRadS, p.maxJawVelS,
    ]
    let backlashes = [
      p.rcmBacklashRad, p.rcmBacklashRad, p.insertBacklashM,
      p.rollBacklashRad, p.wristBacklashRad, p.wristBacklashRad, p.jawBacklash,
    ]

    let useExp = p.servoTauS > 1e-6
    let alpha = if useExp: 1.0 - exp(-h / p.servoTauS) else: 1.0

    for j in 0..6:
      if useExp:
        let desired = arm.qServo[j] + (arm.qCmd[j] - arm.qServo[j]) * alpha
        let maxStep = maxVels[j] * h
        arm.qServo[j] += clamp(desired - arm.qServo[j], -maxStep, maxStep)
      else:
        arm.qServo[j] = arm.qServoStart[j] * (1.0 - frac) + arm.qCmd[j] * frac
      arm.qAct[j] = playBacklash(arm.qAct[j], arm.qServo[j], backlashes[j])

    # Enforce physical joint limits on distal side
    arm.qAct[2] = clamp(arm.qAct[2], p.minInsert, p.maxInsert)
    arm.qAct[3] = clamp(arm.qAct[3], -p.rollLimitRad, p.rollLimitRad)
    arm.qAct[6] = clamp(arm.qAct[6], 0.0, 1.0)
    let bend = hypot(arm.qAct[4], arm.qAct[5])
    if bend > p.wristMaxBendRad and bend > 1e-10:
      let sc = p.wristMaxBendRad / bend
      arm.qAct[4] *= sc
      arm.qAct[5] *= sc

    let fkAct = arm.evalDvrkFK(arm.qAct)
    let fkEnc = arm.evalDvrkFK(arm.qServo)

    arm.truePos = fkAct.pos + arm.compDisp
    arm.appliedCompDisp = arm.compDisp
    arm.trueQuat = qApplyWorldDtheta(fkAct.quat, arm.compRotVec)
    arm.trueJaw = fkAct.jaw
    # Trocar-aligned shaft passes cleanly from rcmPos through deflected clevis
    arm.shaftDir = normalized(arm.truePos - p.rcmPos, fkAct.shaftDir)
    arm.cannulaQuat = qNorm(qMul(qFromTwoVectors(arm.portW0, arm.shaftDir), arm.portRefQuat))
    let qRoll = Quat(x: 0.0, y: 0.0, z: sin(0.5 * arm.qAct[3]), w: cos(0.5 * arm.qAct[3]))
    arm.shaftQuat = qNorm(qMul(arm.cannulaQuat, qRoll))

    arm.wristBendRad = hypot(arm.qAct[4], arm.qAct[5])
    arm.insertionM = norm(arm.truePos - p.rcmPos)
    arm.backlashErrMm = norm(fkAct.pos - fkEnc.pos) * 1000.0
    arm.complianceDeflMm = norm(arm.compDisp) * 1000.0
  else:
    # Unconstrained 6-DoF floating-wrist ablation mode ('ideal')
    if p.servoTauS > 1e-6:
      let alpha = 1.0 - exp(-h / p.servoTauS)
      arm.cartServoPos += (arm.cartCmdPos - arm.cartServoPos) * alpha
      arm.cartServoQuat = qNlerp(arm.cartServoQuat, arm.cartCmdQuat, alpha)
      arm.cartServoJaw += (arm.cartCmdJaw - arm.cartServoJaw) * alpha
    else:
      arm.cartServoPos = arm.cartStartPos * (1.0 - frac) + arm.cartCmdPos * frac
      arm.cartServoQuat = qNlerp(arm.cartStartQuat, arm.cartCmdQuat, frac)
      arm.cartServoJaw = arm.cartStartJaw * (1.0 - frac) + arm.cartCmdJaw * frac

    arm.truePos = arm.cartServoPos + arm.compDisp
    arm.appliedCompDisp = arm.compDisp
    arm.trueQuat = qApplyWorldDtheta(arm.cartServoQuat, arm.compRotVec)
    arm.trueJaw = clamp(arm.cartServoJaw, 0.0, 1.0)
    arm.shaftDir = qAxisZ(arm.trueQuat)
    arm.cannulaQuat = arm.trueQuat
    arm.shaftQuat = arm.trueQuat
    arm.wristBendRad = 0.0
    arm.insertionM = norm(arm.truePos - p.rcmPos)
    arm.backlashErrMm = 0.0
    arm.complianceDeflMm = norm(arm.compDisp) * 1000.0

proc applyClashShift*(arm: var DvrkArm, deltaPos: Vec3) =
  ## Keeps arm truePos and trocar shaft axis coherent after tool-tool collision resolution.
  arm.truePos += deltaPos
  if arm.params.rcmEnabled:
    arm.shaftDir = normalized(arm.truePos - arm.params.rcmPos, arm.shaftDir)
    arm.cannulaQuat = qNorm(qMul(qFromTwoVectors(arm.portW0, arm.shaftDir), arm.portRefQuat))

proc feedbackDvrkWrench*(arm: var DvrkArm, frameForce, frameTorque: Vec3, dt: float64) =
  ## Updates critically damped two-way cable/cannula elastic compliance and encoder FK readout.
  let p = arm.params
  let alphaW = 1.0 - exp(-dt / 0.025)
  arm.filtForce += (frameForce - arm.filtForce) * alphaW
  arm.filtTorque += (frameTorque - arm.filtTorque) * alphaW

  let targDisp =
    if p.compliancePosMPerN > 0.0 and p.complianceMaxPosM > 0.0:
      clampNorm(arm.filtForce * p.compliancePosMPerN, p.complianceMaxPosM)
    else:
      Vec3Zero
  let targRot =
    if p.complianceRotRadPerNm > 0.0 and p.complianceMaxRotRad > 0.0:
      clampNorm(arm.filtTorque * p.complianceRotRadPerNm, p.complianceMaxRotRad)
    else:
      Vec3Zero

  let alphaC = 1.0 - exp(-dt / 0.030)
  arm.compDisp += (targDisp - arm.compDisp) * alphaC
  arm.compRotVec += (targRot - arm.compRotVec) * alphaC

  arm.updateMeasuredFk(dt, addNoise = true)

# uniform Nim -> Python packing (32 float64s)

func packDvrkState*(arm: DvrkArm): array[DvrkStateLen, float64] =
  [
    # [0..6]: actual 7-DoF joints (yaw, pitch, insertion_m, roll, wrist_pitch, wrist_yaw, jaw)
    arm.qAct[0], arm.qAct[1], arm.qAct[2], arm.qAct[3], arm.qAct[4], arm.qAct[5], arm.qAct[6],
    # [7..9]: abdominal trocar RCM port world position (m)
    arm.params.rcmPos.x, arm.params.rcmPos.y, arm.params.rcmPos.z,
    # [10..12]: true trocar-aligned cannula shaft unit vector (rcm -> clevis)
    arm.shaftDir.x, arm.shaftDir.y, arm.shaftDir.z,
    # [13..16]: zero-roll cannula frame quaternion (xyzw, +z = shaftDir) for rigid wrist-cam mount
    arm.cannulaQuat.x, arm.cannulaQuat.y, arm.cannulaQuat.z, arm.cannulaQuat.w,
    # [17..19]: encoder-measured FK clevis position (m)
    arm.measPos.x, arm.measPos.y, arm.measPos.z,
    # [20..23]: encoder-measured FK wrist quaternion (xyzw)
    arm.measQuat.x, arm.measQuat.y, arm.measQuat.z, arm.measQuat.w,
    # [24]: encoder-measured jaw opening (0..1)
    arm.measJaw,
    # [25..28]: live physical diagnostics (wrist bend rad, insertion m, backlash mm, compliance mm)
    arm.wristBendRad, arm.insertionM, arm.backlashErrMm, arm.complianceDeflMm,
    # [29..31]: instantaneous compliance deflection vector applied to truePos (m)
    arm.appliedCompDisp.x, arm.appliedCompDisp.y, arm.appliedCompDisp.z,
    # [32..34]: proximal motor-encoder FK clevis position (m, pre-backlash & pre-compliance; zero oracle distal leak)
    arm.encPos.x, arm.encPos.y, arm.encPos.z,
  ]
