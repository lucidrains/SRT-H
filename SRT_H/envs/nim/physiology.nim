## Shared living surgical physiology kernel:
##   1. Mechanical ventilator / diaphragmatic respiratory motion (0.18-0.32 Hz)
##      displacing anchored abdominal organ/vessel boundaries & cavity walls smoothly
##      so deformable FEM viscera, vessels, and fascia breathe organically via XPBD.
##   2. Intact arterial cardiac pulsation (1.0-1.55 Hz, systolic peak + dicrotic notch
##      + pulse-wave velocity phase propagation) producing radial distension, subtle
##      transverse mechanical throb, and systolic blush ONLY on perfused arteries —
##      stopping cleanly distal to clips, endoloops, bipolar coagulation, or division!
##
## Zero heap allocations in the 720-1500 Hz substep hot loop; bit-exact deterministic.

import std/math
import ./[math3d, fem, render]

const
  PhysiologyConfigLen* = 16
  PhysiologyStateLen* = 8

type
  PhysiologyParams* = object
    enabled*: bool
    rngSeed*: uint32
    # Diaphragmatic ventilation parameters
    respFreqHz*: float64        # 0.18 .. 0.32 Hz (11-19 breaths/min)
    respAmp*: Vec3              # Peak-to-zero cranio-caudal / AP / ML excursion vector (m)
    respPhase0*: float64        # Initial respiratory phase (rad)
    # Cardiac arterial pulsation parameters
    heartRateHz*: float64       # 1.0 .. 1.55 Hz (60-93 bpm)
    heartPhase0*: float64       # Initial cardiac phase (rad)
    pulseRadFrac*: float64      # Radial systolic expansion fraction on intact arteries (e.g. 0.15)
    pulseLatAmpM*: float64      # Subtle mechanical lateral pulse amplitude (m, e.g. 0.00035)
    pulseWaveSpeed*: float64    # Pulse wave velocity along arterial lumen (m/s, ~0.65)
    pulseBlushAmp*: float32     # Subtle systolic hemoglobin specular/albedo blush (0..0.25)

    # Live runtime state (updated deterministically every substep)
    curRespDisp*: Vec3
    prevRespDisp*: Vec3
    curRespPhase*: float64      # Normalized breathing scalar in [-1, 1]
    curPulseRoot*: float64      # Cardiac systolic pulse wave at vessel root in [0, 1]
    prevPulseRoot*: float64

func defaultPhysiologyParams*(): PhysiologyParams =
  PhysiologyParams(
    enabled: false,
    rngSeed: 1337'u32,
    respFreqHz: 0.23,
    respAmp: Vec3Zero,
    respPhase0: 0.0,
    heartRateHz: 1.20,
    heartPhase0: 0.0,
    pulseRadFrac: 0.0,
    pulseLatAmpM: 0.0,
    pulseWaveSpeed: 0.65,
    pulseBlushAmp: 0.0'f32,
    curRespDisp: Vec3Zero,
    prevRespDisp: Vec3Zero,
    curRespPhase: 0.0,
    curPulseRoot: 0.0,
    prevPulseRoot: 0.0,
  )

proc resetPhysiologyRuntime*(p: var PhysiologyParams) {.inline.} =
  p.curRespDisp = Vec3Zero
  p.prevRespDisp = Vec3Zero
  p.curRespPhase = 0.0
  p.curPulseRoot = 0.0
  p.prevPulseRoot = 0.0

proc applyPhysiologyConfig*(
  p: var PhysiologyParams,
  enabled: bool,
  rngSeed: int,
  cfg: openArray[float64],
) =
  p = defaultPhysiologyParams()
  p.enabled = enabled
  p.rngSeed = if rngSeed == 0: 1337'u32 else: uint32(rngSeed)
  if cfg.len >= PhysiologyConfigLen:
    p.respFreqHz = clamp(cfg[0], 0.0, 0.8)
    p.respAmp = vec3(cfg[1], cfg[2], cfg[3])
    p.respPhase0 = cfg[4]
    p.heartRateHz = clamp(cfg[5], 0.0, 3.0)
    p.heartPhase0 = cfg[6]
    p.pulseRadFrac = clamp(cfg[7], 0.0, 0.40)
    p.pulseLatAmpM = clamp(cfg[8], 0.0, 0.0020)
    p.pulseWaveSpeed = clamp(cfg[9], 0.15, 10.0)
    p.pulseBlushAmp = clamp(float32(cfg[10]), 0.0'f32, 0.35'f32)
  p.resetPhysiologyRuntime()

# Realistic physiological waveforms (zero-alloc, C1-smooth)

func evalRespScalar*(p: PhysiologyParams, simTime: float64): float64 {.inline.} =
  ## Zero-mean asymmetric ventilator breathing wave (crisp inspiratory rise + smooth expiratory dwell)
  ## with a 0.15 s soft start ramp so t=0 never injects an impulse jump regardless of initial phase.
  if not p.enabled or p.respFreqHz <= 1e-6:
    return 0.0
  let ramp = clamp(simTime / 0.15, 0.0, 1.0)
  let smoothRamp = ramp * ramp * (3.0 - 2.0 * ramp)
  let ph = 2.0 * PI * p.respFreqHz * simTime + p.respPhase0
  # 0.80*sin(ph) - 0.20*sin(2*ph) has exact zero mean, asymmetric slope, and peak ~0.95
  let wave = (0.80 * sin(ph) - 0.20 * sin(2.0 * ph)) * 1.05
  wave * smoothRamp

func evalArteryPulse*(p: PhysiologyParams, simTime: float64, arcDist: float64 = 0.0): float64 {.inline.} =
  ## Realistic arterial pressure waveform: sharp systolic upstroke + dicrotic notch + diastolic runoff.
  ## Returns value in [0.0, 1.0] with traveling pulse-wave delay along `arcDist` (m).
  if not p.enabled or p.heartRateHz <= 1e-6:
    return 0.0
  let tDelay = simTime - arcDist / max(0.15, p.pulseWaveSpeed)
  let cyc = tDelay * p.heartRateHz + p.heartPhase0 / (2.0 * PI)
  let ph = cyc - floor(cyc) # [0, 1)
  let d1 = (ph - 0.17) / 0.075
  let d2 = (ph - 0.38) / 0.115
  let sysPeak = exp(-d1 * d1)
  let dicrotic = 0.38 * exp(-d2 * d2)
  let runoff = 0.10 * max(0.0, 1.0 - ph)
  clamp(sysPeak + dicrotic + runoff - 0.08, 0.0, 1.0)

proc updatePhysiologyStep*(
  p: var PhysiologyParams,
  simTime: float64,
  axisScale: Vec3 = vec3(1.0, 1.0, 1.0),
) {.inline.} =
  ## Updates cached respiratory displacement and root arterial pulse once per substep.
  p.prevRespDisp = p.curRespDisp
  p.prevPulseRoot = p.curPulseRoot
  if not p.enabled:
    p.curRespDisp = Vec3Zero
    p.curRespPhase = 0.0
    p.curPulseRoot = 0.0
    return
  let s = p.evalRespScalar(simTime)
  p.curRespPhase = s
  p.curRespDisp = vec3(
    p.respAmp.x * axisScale.x * s,
    p.respAmp.y * axisScale.y * s,
    p.respAmp.z * axisScale.z * s,
  )
  p.curPulseRoot = p.evalArteryPulse(simTime, 0.0)

proc applyRespToFemAnchors*(fem: var FemMesh, p: PhysiologyParams) {.inline.} =
  ## Smoothly moves anchored boundary vertices (`invMass <= 0`) by `curRespDisp`.
  ## Free deformable interior vertices follow organically via Neo-Hookean XPBD constraints!
  if not p.enabled: return
  let disp = p.curRespDisp
  for v in 0 ..< fem.pos.len:
    if fem.invMass[v] <= 0.0:
      fem.pos[v] = fem.restPos[v] + disp

proc applyRespToVesselAnchors*(
  pos: var seq[Vec3],
  restPos: seq[Vec3],
  invMass: seq[float64],
  p: PhysiologyParams,
) {.inline.} =
  if not p.enabled or restPos.len != pos.len: return
  let disp = p.curRespDisp
  for i in 0 ..< pos.len:
    if invMass[i] <= 0.0:
      pos[i] = restPos[i] + disp

proc applyArteryPulsation*(
  pos: var seq[Vec3],
  invMass: seq[float64],
  p: PhysiologyParams,
  simTime, h: float64,
  perfusedUpTo: int,
  pulseAxisHint: Vec3 = vec3(0.0, -0.82, 0.57),
) {.inline.} =
  ## Applies a gentle, zero-drift incremental transverse systolic kick ONLY to perfused
  ## interior nodes of an intact artery. Stops cleanly downstream of clips/coagulation/cuts!
  if not p.enabled or p.pulseLatAmpM <= 1e-8 or pos.len < 3: return
  let lastP = min(perfusedUpTo, pos.len - 2)
  if lastP < 1: return
  var arcS = 0.0
  for i in 1 .. lastP:
    arcS += norm(pos[i] - pos[i - 1])
    if invMass[i] <= 0.0: continue
    let tang = normalized(pos[i + 1] - pos[i - 1], vec3(1.0, 0.0, 0.0))
    var perp = pulseAxisHint - tang * dot(pulseAxisHint, tang)
    let pn = norm(perp)
    if pn < 1e-6:
      perp = cross(tang, vec3(0.0, 0.0, 1.0))
    let dir = normalized(perp, vec3(0.0, -1.0, 0.0))
    # Smooth incremental delta d(pulse) between t-h and t -> zero net drift!
    let pNow = p.evalArteryPulse(simTime, arcS)
    let pPrev = p.evalArteryPulse(max(0.0, simTime - h), arcS)
    let dPulse = pNow - pPrev
    let envelope = sin(float64(i) / float64(pos.len - 1) * PI)
    pos[i] += dir * (p.pulseLatAmpM * envelope * dPulse)

func arteryRenderPulse*(
  p: PhysiologyParams,
  simTime, arcDist: float64,
  isPerfused: bool,
): tuple[radScale: float64, blush: float32] {.inline.} =
  if (not p.enabled) or (not isPerfused):
    return (1.0, 0.0'f32)
  let w = p.evalArteryPulse(simTime, arcDist)
  (1.0 + p.pulseRadFrac * w, p.pulseBlushAmp * float32(w))

func stylePulsingArteryMat*(mat: Material, blush: float32): Material {.inline.} =
  result = mat
  if blush <= 1e-4'f32: return
  result.base = lerpRgb(mat.base, rgb(224, 62, 68), clamp(blush * 0.65'f32, 0.0'f32, 0.35'f32))
  result.specGain = min(0.92'f32, mat.specGain + blush * 0.28'f32)

func packPhysiologyState*(p: PhysiologyParams, simTime: float64): array[PhysiologyStateLen, float64] {.inline.} =
  [
    if p.enabled: 1.0 else: 0.0,
    p.curRespDisp.x, p.curRespDisp.y, p.curRespDisp.z,
    p.curRespPhase,
    p.curPulseRoot,
    p.respFreqHz,
    p.heartRateHz,
  ]
