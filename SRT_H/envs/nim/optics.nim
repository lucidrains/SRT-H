## Shared Physically-Based Endoscopic Optics, Coaxial Shadows, SSAO, Bloom, DoF & Sensor Pipeline.
##
## Runs as a deterministic, zero-allocation native post-rasterization pass on `FrameBuffer`
## (`rgb`, `depth`, `seg`), transforming clean rasterized frames into authentic laparoscopic &
## dVRK wrist-camera imagery:
##   1. Coaxial Headlamp Parallax Shadows: screen-space depth-buffer ray marching from every
##      visible surface point toward the offset coaxial LED (`cam.lightPos`), casting soft,
##      warm hemoglobin-tinted shadows from jaws, clips, vessels, sutures, and mesh strands
##      that converge onto contact points as instruments approach tissue.
##   2. Multi-Scale Metric Depth SSAO: 8-tap rotated Vogel-spiral depth occlusion at 3.5 mm
##      and 9.0 mm world radii, grounding anatomical crevices, vessel beds, and wound clefts.
##   3. Wet-Tissue Specular Halation / Bloom: quarter-res separable Gaussian bloom around
##      intense coaxial specular highlights on moist serosa and surgical steel.
##   4. Autofocus Metric Depth-of-Field (DoF): circle-of-confusion blur focused dynamically on
##      the surgical working plane (center-ROI median depth), gently defocusing far cavity
##      walls and extreme near cannula edges.
##   5. Endoscopic Lens Optics & CMOS Sensor: Brown-Conrady radial barrel distortion (stronger
##      on wide-angle wrist cameras), lateral chromatic aberration, circular/rounded scope
##      aperture falloff, auto-exposure luminance adaptation, smoke/insufflation haze veil,
##      deterministic lens condensation/blood droplets, and CMOS photon shot + read noise.

import std/math
import ./math3d

const
  OpticsConfigLen* = 24
  MaxLensDrops* = 8
  FarDepthOpt* = 1.0e8'f32

type
  OpticsParams* = object
    enabled*: bool
    shadowStrength*: float32    # Coaxial headlamp shadow intensity (0..0.75)
    shadowMaxDistM*: float32    # Max 3D march distance toward headlamp (m, ~0.028)
    ssaoStrength*: float32      # Metric depth-space ambient occlusion strength (0..0.65)
    ssaoRadiusM*: float32       # Outer world-space SSAO radius (m, ~0.0085)
    bloomStrength*: float32     # Wet specular halation intensity (0..0.6)
    bloomThresh*: float32       # Luminance threshold (0..255, ~205)
    dofStrength*: float32       # Optical depth-of-field blur strength (0..1)
    dofRangeM*: float32         # Depth-of-field sharp half-range around working plane (m)
    barrelK1Scope*: float32     # Brown-Conrady k1 radial distortion for laparoscope (<0 = barrel)
    barrelK1Wrist*: float32     # Brown-Conrady k1 radial distortion for wide-angle wrist cam
    barrelK2*: float32          # Quartic radial distortion k2
    chromaAb*: float32          # Lateral R/B chromatic aberration scale at corners
    scopeVignette*: float32     # Optical barrel/aperture edge falloff strength
    aeStrength*: float32        # Auto-exposure adaptation strength (0..0.6)
    aeTargetLuma*: float32      # Target mean scene luminance (0..255, ~96)
    hazeStrength*: float32      # Base laparoscopic insufflation/smoke haze veil
    smudgeStrength*: float32    # Lens condensation/blood droplet refraction & blur strength
    smudgeCount*: int32         # Number of deterministic per-episode lens droplets (0..8)
    shotNoise*: float32         # Photon shot noise scale (luminance-dependent)
    readNoise*: float32         # Additive CMOS read noise sigma (in 0..255 pixel units)
    warmShift*: float32         # Subtle per-episode white-balance color temperature shift
    gainBias*: float32          # Static exposure gain bias (+/-)
    seed*: uint32               # Per-episode deterministic RNG seed

  LensDrop* = object
    u*, v*, rad*, tintRed*: float32

  OpticsScratch* = object
    rgbCopy*: seq[byte]
    depthCopy*: seq[float32]
    segCopy*: seq[byte]
    occBuf*: seq[float32]
    bloomW*, bloomH*: int
    bloomA*: seq[float32] # 3 floats per pixel (RGB)
    bloomB*: seq[float32]
    frameCounter*: uint32
    aeGain*: float32
    dropsValid*: bool
    dropsSeed*: uint32
    drops*: array[MaxLensDrops, LensDrop]
    dynDropsValid*: bool
    dynDropsSeed*: uint32
    dynDrops*: array[MaxLensDrops, LensDrop]

{.push inline, boundChecks: off, overflowChecks: off, rangeChecks: off.}

func defaultOpticsParams*(): OpticsParams =
  ## Default `'clinical'` profile: crisp coaxial shadows, metric SSAO, subtle wet specular bloom,
  ## and gentle autofocus DoF with zero distortion/noise (preserves pinhole geometry for tests).
  OpticsParams(
    enabled: true,
    shadowStrength: 0.44'f32,
    shadowMaxDistM: 0.026'f32,
    ssaoStrength: 0.34'f32,
    ssaoRadiusM: 0.0085'f32,
    bloomStrength: 0.24'f32,
    bloomThresh: 204.0'f32,
    dofStrength: 0.16'f32,
    dofRangeM: 0.032'f32,
    barrelK1Scope: 0.0'f32,
    barrelK1Wrist: 0.0'f32,
    barrelK2: 0.0'f32,
    chromaAb: 0.0'f32,
    scopeVignette: 0.14'f32,
    aeStrength: 0.0'f32,
    aeTargetLuma: 96.0'f32,
    hazeStrength: 0.0'f32,
    smudgeStrength: 0.0'f32,
    smudgeCount: 0'i32,
    shotNoise: 0.0'f32,
    readNoise: 0.0'f32,
    warmShift: 0.0'f32,
    gainBias: 0.0'f32,
    seed: 1337'u32,
  )

proc resetOpticsRuntime*(sc: var OpticsScratch) =
  sc.frameCounter = 0'u32
  sc.aeGain = 0.0'f32
  sc.dropsValid = false
  sc.dynDropsValid = false

proc applyOpticsConfig*(p: var OpticsParams, enabled: bool, rngSeed: int, cfg: openArray[float64]) =
  p.enabled = enabled
  p.seed = if rngSeed == 0: 1337'u32 else: uint32(rngSeed)
  if cfg.len < OpticsConfigLen: return
  p.shadowStrength = float32(clamp(cfg[0], 0.0, 0.85))
  p.shadowMaxDistM = float32(clamp(cfg[1], 0.004, 0.08))
  p.ssaoStrength = float32(clamp(cfg[2], 0.0, 0.75))
  p.ssaoRadiusM = float32(clamp(cfg[3], 0.002, 0.03))
  p.bloomStrength = float32(clamp(cfg[4], 0.0, 1.0))
  p.bloomThresh = float32(clamp(cfg[5], 120.0, 250.0))
  p.dofStrength = float32(clamp(cfg[6], 0.0, 1.0))
  p.dofRangeM = float32(clamp(cfg[7], 0.006, 0.15))
  p.barrelK1Scope = float32(clamp(cfg[8], -0.45, 0.25))
  p.barrelK1Wrist = float32(clamp(cfg[9], -0.45, 0.25))
  p.barrelK2 = float32(clamp(cfg[10], -0.25, 0.25))
  p.chromaAb = float32(clamp(cfg[11], 0.0, 0.025))
  p.scopeVignette = float32(clamp(cfg[12], 0.0, 0.75))
  p.aeStrength = float32(clamp(cfg[13], 0.0, 0.75))
  p.aeTargetLuma = float32(clamp(cfg[14], 40.0, 180.0))
  p.hazeStrength = float32(clamp(cfg[15], 0.0, 0.55))
  p.smudgeStrength = float32(clamp(cfg[16], 0.0, 1.0))
  p.smudgeCount = int32(clamp(int(round(cfg[17])), 0, MaxLensDrops))
  p.shotNoise = float32(clamp(cfg[18], 0.0, 1.5))
  p.readNoise = float32(clamp(cfg[19], 0.0, 20.0))
  p.warmShift = float32(clamp(cfg[20], -0.25, 0.25))
  p.gainBias = float32(clamp(cfg[21], -0.35, 0.35))

func clampByte(x: float32): byte =
  if x <= 0.0'f32: 0'u8
  elif x >= 255.0'f32: 255'u8
  else: byte(x + 0.5'f32)

func smoothf(e0, e1, x: float32): float32 =
  let t = clamp((x - e0) / max(e1 - e0, 1e-6'f32), 0.0'f32, 1.0'f32)
  t * t * (3.0'f32 - 2.0'f32 * t)

func hashPixel(x, y: int, seed: uint32): float32 =
  var h = (uint32(x) * 374761393'u32) xor (uint32(y) * 668265263'u32) xor (seed * 2246822519'u32)
  h = (h xor (h shr 13)) * 1274126177'u32
  h = h xor (h shr 16)
  float32(h and 0xFFFF'u32) * (1.0'f32 / 65535.0'f32)

proc nextU01(st: var uint32): float32 =
  st = st * 1664525'u32 + 1013904223'u32
  float32(st and 0x00FFFFFF'u32) * (1.0'f32 / 16777216.0'f32)

const
  BayerMat = [
    0.0625'f32, 0.5625'f32, 0.1875'f32, 0.6875'f32,
    0.8125'f32, 0.3125'f32, 0.9375'f32, 0.4375'f32,
    0.2500'f32, 0.7500'f32, 0.1250'f32, 0.6250'f32,
    1.0000'f32, 0.5000'f32, 0.8750'f32, 0.3750'f32,
  ]
  SsaoDirX = [1.0'f32, -0.7374'f32, 0.0875'f32, 0.6088'f32, -0.9781'f32, 0.8090'f32, -0.2079'f32, -0.5000'f32]
  SsaoDirY = [0.0'f32, 0.6755'f32, -0.9962'f32, 0.7934'f32, -0.2079'f32, -0.5878'f32, 0.9781'f32, -0.8660'f32]
  SsaoRadScale = [0.32'f32, 0.44'f32, 0.56'f32, 0.68'f32, 0.78'f32, 0.86'f32, 0.93'f32, 1.00'f32]

proc buildSsaoLut(): tuple[ox, oy: array[16, array[8, float32]]] {.compileTime.} =
  for b in 0..15:
    let ang = BayerMat[b] * 6.2831853'f32
    let ca = cos(ang); let sa = sin(ang)
    for k in 0..7:
      result.ox[b][k] = (SsaoDirX[k] * ca - SsaoDirY[k] * sa) * SsaoRadScale[k]
      result.oy[b][k] = (SsaoDirX[k] * sa + SsaoDirY[k] * ca) * SsaoRadScale[k]

const SsaoLut = buildSsaoLut()

func bayer4Idx(x, y: int): int {.inline.} =
  ((y and 3) shl 2) or (x and 3)

func fastRoundIdx(x: float32): int {.inline.} =
  if x >= 0.0'f32: int(x + 0.5'f32) else: int(x - 0.5'f32)

func sampleChanBilinear(buf: openArray[byte], w, h: int, fx, fy: float32, ch: int): float32 =
  let x = clamp(fx, 0.0'f32, float32(w - 1))
  let y = clamp(fy, 0.0'f32, float32(h - 1))
  let x0 = int(x); let y0 = int(y)
  let x1 = min(w - 1, x0 + 1); let y1 = min(h - 1, y0 + 1)
  let tx = x - float32(x0); let ty = y - float32(y0)
  let w00 = (1.0'f32 - tx) * (1.0'f32 - ty)
  let w10 = tx * (1.0'f32 - ty)
  let w01 = (1.0'f32 - tx) * ty
  let w11 = tx * ty
  let i00 = (y0 * w + x0) * 3 + ch
  let i10 = (y0 * w + x1) * 3 + ch
  let i01 = (y1 * w + x0) * 3 + ch
  let i11 = (y1 * w + x1) * 3 + ch
  float32(buf[i00]) * w00 + float32(buf[i10]) * w10 + float32(buf[i01]) * w01 + float32(buf[i11]) * w11

func sampleRgbBilinear(buf: openArray[byte], w, h: int, fx, fy: float32): tuple[r, g, b: float32] =
  let x = clamp(fx, 0.0'f32, float32(w - 1))
  let y = clamp(fy, 0.0'f32, float32(h - 1))
  let x0 = int(x); let y0 = int(y)
  let x1 = min(w - 1, x0 + 1); let y1 = min(h - 1, y0 + 1)
  let tx = x - float32(x0); let ty = y - float32(y0)
  let w00 = (1.0'f32 - tx) * (1.0'f32 - ty)
  let w10 = tx * (1.0'f32 - ty)
  let w01 = (1.0'f32 - tx) * ty
  let w11 = tx * ty
  let i00 = (y0 * w + x0) * 3
  let i10 = (y0 * w + x1) * 3
  let i01 = (y1 * w + x0) * 3
  let i11 = (y1 * w + x1) * 3
  result.r = float32(buf[i00 + 0]) * w00 + float32(buf[i10 + 0]) * w10 + float32(buf[i01 + 0]) * w01 + float32(buf[i11 + 0]) * w11
  result.g = float32(buf[i00 + 1]) * w00 + float32(buf[i10 + 1]) * w10 + float32(buf[i01 + 1]) * w01 + float32(buf[i11 + 1]) * w11
  result.b = float32(buf[i00 + 2]) * w00 + float32(buf[i10 + 2]) * w10 + float32(buf[i01 + 2]) * w01 + float32(buf[i11 + 2]) * w11

{.pop.}

proc ensureDrops(sc: var OpticsScratch, seed: uint32, count: int32) =
  if sc.dropsValid and sc.dropsSeed == seed: return
  var rng = seed xor 0x9E3779B9'u32
  if rng == 0'u32: rng = 918273'u32
  for i in 0 ..< MaxLensDrops:
    # Prefer outer-mid lens annulus where surgical droplets & fog accumulate most naturally
    let ang = nextU01(rng) * 2.0'f32 * float32(PI)
    let r = 0.24'f32 + 0.56'f32 * nextU01(rng)
    sc.drops[i] = LensDrop(
      u: 0.5'f32 + 0.5'f32 * r * cos(ang),
      v: 0.5'f32 + 0.5'f32 * r * sin(ang),
      rad: 0.032'f32 + 0.055'f32 * nextU01(rng),
      tintRed: if nextU01(rng) < 0.45'f32: 1.0'f32 else: 0.0'f32, # blood droplet vs condensation
    )
  sc.dropsValid = true
  sc.dropsSeed = seed

proc ensureDynSplatter(sc: var OpticsScratch, seed: uint32) =
  if sc.dynDropsValid and sc.dynDropsSeed == seed: return
  var rng = (seed xor 0x6A09E667'u32) + 17'u32
  if rng == 0'u32: rng = 738192'u32
  for i in 0 ..< MaxLensDrops:
    # Arterial splatter lands right across central & mid endoscopic viewing field!
    let ang = nextU01(rng) * 2.0'f32 * float32(PI)
    let r = 0.06'f32 + 0.44'f32 * nextU01(rng)
    sc.dynDrops[i] = LensDrop(
      u: 0.5'f32 + 0.5'f32 * r * cos(ang),
      v: 0.5'f32 + 0.5'f32 * r * sin(ang),
      rad: 0.048'f32 + 0.068'f32 * nextU01(rng),
      tintRed: 1.0'f32,
    )
  sc.dynDropsValid = true
  sc.dynDropsSeed = seed

{.push boundChecks: off, overflowChecks: off, rangeChecks: off.}

proc applyDynSplatterPixel(
  sc: OpticsScratch, w, h, px, py, dynSplCount: int,
  sx, sy, dynSpl: float32,
  rCol, gCol, bCol: var float32,
) {.noinline.} =
  let uf = (float32(px) + 0.5'f32) / float32(w)
  let vf = (float32(py) + 0.5'f32) / float32(h)
  let minWh = float32(min(w, h))
  for di in 0 ..< dynSplCount:
    let dr = sc.dynDrops[di]
    let du = uf - dr.u; let dv = vf - dr.v
    let d2 = du * du + dv * dv
    if d2 < dr.rad * dr.rad:
      let distF = sqrt(d2) / dr.rad
      let t = 1.0'f32 - distF
      let m = clamp(smoothf(0.0'f32, 0.32'f32, t) * dynSpl, 0.0'f32, 0.96'f32)
      let rimDark = smoothf(0.0'f32, 0.16'f32, t) * (1.0'f32 - smoothf(0.16'f32, 0.38'f32, t)) * dynSpl
      let blurR = dr.rad * minWh * 0.45'f32
      let cb = sampleRgbBilinear(sc.rgbCopy, w, h, sx - du * blurR * 2.4'f32, sy - dv * blurR * 2.4'f32)
      let glintDx = (du + dr.rad * 0.28'f32) / max(dr.rad * 0.28'f32, 1e-4'f32)
      let glintDy = (dv + dr.rad * 0.28'f32) / max(dr.rad * 0.28'f32, 1e-4'f32)
      let glint = exp(-(glintDx * glintDx + glintDy * glintDy) * 2.8'f32) * 85.0'f32 * dynSpl
      rCol = (rCol * (1.0'f32 - 0.84'f32 * m) + (0.42'f32 * cb.r + 74.0'f32) * (0.84'f32 * m)) * (1.0'f32 - 0.35'f32 * rimDark) + glint
      gCol = (gCol * (1.0'f32 - 0.94'f32 * m) + (0.10'f32 * cb.g + 4.0'f32) * (0.94'f32 * m)) * (1.0'f32 - 0.45'f32 * rimDark) + glint * 0.72'f32
      bCol = (bCol * (1.0'f32 - 0.94'f32 * m) + (0.12'f32 * cb.b + 6.0'f32) * (0.94'f32 * m)) * (1.0'f32 - 0.45'f32 * rimDark) + glint * 0.70'f32

proc applyEndoscopicOptics*(
  rgb: var seq[byte],
  depth: var seq[float32],
  seg: var seq[byte],
  sc: var OpticsScratch,
  w, h: int,
  eye, right, camUp, fwd, lightPos: Vec3,
  focal, invFocal, cx, cy, fovDeg: float64,
  params: OpticsParams,
  smokeHazeBoost: float32 = 0.0'f32,
  warmCavity: bool = true,
  warpDepthSeg: bool = false,
  dynSplatter: float32 = 0.0'f32,
) =
  ## Full physically-based endoscopic lighting & optics post-pass (zero per-frame heap allocs).
  if not params.enabled or w <= 4 or h <= 4: return
  let nPix = w * h
  if rgb.len < nPix * 3 or depth.len < nPix or seg.len < nPix: return
  let isWrist = fovDeg >= 50.0

  # 1. Coaxial Headlamp Parallax Shadows + Multi-Scale Metric Depth SSAO
  let doShadow = params.shadowStrength > 0.005'f32
  let doSsao = params.ssaoStrength > 0.005'f32
  if doShadow or doSsao:
    # Coaxial headlamp offset in camera coordinates (typically right=+5.5..8mm, up=+7.5..10mm, z=0)
    let relL = lightPos - eye
    let lCamXf = float32(dot(relL, right))
    let lCamYf = float32(dot(relL, camUp))
    let lCamZf = float32(dot(relL, fwd))
    let maxDistF = params.shadowMaxDistM
    let nShadowSteps = if w >= 180: 10 else: 7
    let invShadowStepsF = 1.0'f32 / float32(nShadowSteps)

    let ssaoR = params.ssaoRadiusM
    let focalF = float32(focal)
    let invFocalF = float32(invFocal)
    let cxF = float32(cx)
    let cyF = float32(cy)
    let maxPixRad = float32(min(w, h)) * 0.14'f32
    let rangeZ = ssaoR * 2.1'f32
    let invRangeZ = 1.0'f32 / max(rangeZ, 1e-6'f32)
    let ssaoSmoothSpan = ssaoR * 0.55'f32
    let invSsaoSpan = 1.0'f32 / max(ssaoSmoothSpan, 1e-6'f32)
    if sc.occBuf.len != nPix: sc.occBuf.setLen(nPix)

    for py in 0 ..< h:
      let rowBase = py * w
      let ryF = (cyF - (float32(py) + 0.5'f32)) * invFocalF
      for px in 0 ..< w:
        let idx = rowBase + px
        let z0f = depth[idx]
        if z0f >= FarDepthOpt or z0f <= 0.003'f32 or (seg[idx] == 0'u8 and z0f > 0.132'f32):
          sc.occBuf[idx] = 1.0'f32
          continue
        let bIdx = bayer4Idx(px, py)
        let dither = BayerMat[bIdx]

        # 1a. Multi-scale metric depth SSAO (grounding crevices between organs, vessels, jaws, wound lips)
        var ao = 0.0'f32
        if doSsao:
          let pixRad = clamp(ssaoR * focalF / z0f, 1.8'f32, maxPixRad)
          let biasZ = 0.00055'f32 + 0.004'f32 * z0f
          var occ = 0.0'f32
          for k in 0..7:
            let sx = clamp(px + fastRoundIdx(SsaoLut.ox[bIdx][k] * pixRad), 0, w - 1)
            let sy = clamp(py + fastRoundIdx(SsaoLut.oy[bIdx][k] * pixRad), 0, h - 1)
            let dz = z0f - depth[sy * w + sx] # positive if neighbor is CLOSER than current pixel
            if dz > biasZ and dz < rangeZ:
              let u = clamp((dz - biasZ) * invSsaoSpan, 0.0'f32, 1.0'f32)
              occ += (u * u * (3.0'f32 - 2.0'f32 * u)) * (1.0'f32 - dz * invRangeZ)
          ao = clamp((occ * 0.24'f32) * params.ssaoStrength, 0.0'f32, 0.72'f32)

        # 1b. Screen-space coaxial headlamp parallax shadow marching
        var sh = 0.0'f32
        if doShadow:
          let rxF = (float32(px) + 0.5'f32 - cxF) * invFocalF
          let x0F = rxF * z0f
          let y0F = ryF * z0f
          let dxL = lCamXf - x0F
          let dyL = lCamYf - y0F
          let dzL = lCamZf - z0f
          let lLen = sqrt(dxL * dxL + dyL * dyL + dzL * dzL)
          if lLen > 1e-4'f32:
            let stepMax = min(maxDistF, lLen * 0.85'f32)
            let invLen = stepMax / lLen
            let vx = dxL * invLen
            let vy = dyL * invLen
            let vz = dzL * invLen
            var maxOcc = 0.0'f32
            let fBase = (-0.5'f32 + dither * 0.5'f32) * invShadowStepsF
            for k in 1 .. nShadowSteps:
              let f = float32(k) * invShadowStepsF + fBase
              let qz = z0f + vz * f
              if qz <= 0.004'f32: break
              let invQz = focalF / qz
              let uq = fastRoundIdx(cxF + (x0F + vx * f) * invQz)
              let vq = fastRoundIdx(cyF - (y0F + vy * f) * invQz)
              if uq < 0 or uq >= w or vq < 0 or vq >= h: break
              let gap = qz - depth[vq * w + uq]
              let zBias = 0.00075'f32 + 0.006'f32 * qz
              let fStep = f * stepMax
              let maxThick = 0.017'f32 + 0.14'f32 * fStep
              if gap > zBias and gap < maxThick:
                let pen = smoothf(zBias, zBias + 0.0018'f32 + 0.04'f32 * fStep, gap)
                let distFade = 1.0'f32 - f * 0.54'f32
                let thickFade = 1.0'f32 - smoothf(maxThick * 0.65'f32, maxThick, gap)
                let cand = pen * distFade * thickFade
                if cand > maxOcc: maxOcc = cand
            sh = clamp(maxOcc * params.shadowStrength, 0.0'f32, 0.80'f32)

        sc.occBuf[idx] = clamp(1.0'f32 - ao - sh * (1.0'f32 - 0.45'f32 * ao), 0.20'f32, 1.0'f32)

    # 1c. Edge-preserving depth-aware bilateral smooth removes Bayer dither while keeping crisp silhouettes
    for py in 0 ..< h:
      let rowBase = py * w
      let yM = max(0, py - 1) * w
      let yP = min(h - 1, py + 1) * w
      for px in 0 ..< w:
        let idx = rowBase + px
        let z0f = depth[idx]
        if z0f >= FarDepthOpt or z0f <= 0.003'f32: continue
        let xM = max(0, px - 1)
        let xP = min(w - 1, px + 1)
        let invZTol = 1.0'f32 / (0.0038'f32 + 0.025'f32 * z0f)
        var acc = sc.occBuf[idx] * 0.36'f32
        var wSum = 0.36'f32
        template tap(nIdx: int, wt: float32) =
          let dz = abs(depth[nIdx] - z0f) * invZTol
          if dz < 1.0'f32:
            let bw = wt * (1.0'f32 - dz)
            acc += sc.occBuf[nIdx] * bw
            wSum += bw
        tap(rowBase + xM, 0.16'f32)
        tap(rowBase + xP, 0.16'f32)
        tap(yM + px, 0.16'f32)
        tap(yP + px, 0.16'f32)
        tap(yM + xM, 0.08'f32)
        tap(yM + xP, 0.08'f32)
        tap(yP + xM, 0.08'f32)
        tap(yP + xP, 0.08'f32)
        let dark = acc / wSum
        if dark < 0.998'f32:
          # Subsurface hemoglobin-tinted shadows in wet peritoneal cavity (red scatters deeper than G/B!)
          let rMult = if warmCavity: dark + (1.0'f32 - dark) * 0.13'f32 else: dark
          let gMult = dark
          let bMult = if warmCavity: dark * (1.0'f32 - 0.06'f32 * (1.0'f32 - dark)) else: dark
          let off = idx * 3
          rgb[off + 0] = clampByte(float32(rgb[off + 0]) * rMult)
          rgb[off + 1] = clampByte(float32(rgb[off + 1]) * gMult)
          rgb[off + 2] = clampByte(float32(rgb[off + 2]) * bMult)

  # 2. Quarter-resolution separable Gaussian wet-tissue specular bloom / halation
  if params.bloomStrength > 0.005'f32:
    let bw = max(8, w shr 2)
    let bh = max(8, h shr 2)
    if sc.bloomW != bw or sc.bloomH != bh or sc.bloomA.len != bw * bh * 3:
      sc.bloomW = bw; sc.bloomH = bh
      sc.bloomA.setLen(bw * bh * 3)
      sc.bloomB.setLen(bw * bh * 3)

    let thresh = params.bloomThresh
    let invRange = 1.0'f32 / max(255.0'f32 - thresh, 12.0'f32)
    let sxStep = float32(w) / float32(bw)
    let syStep = float32(h) / float32(bh)

    for by in 0 ..< bh:
      let y0 = int(float32(by) * syStep)
      let y1 = min(h, max(y0 + 1, int(float32(by + 1) * syStep)))
      for bx in 0 ..< bw:
        let x0 = int(float32(bx) * sxStep)
        let x1 = min(w, max(x0 + 1, int(float32(bx + 1) * sxStep)))
        var ar = 0.0'f32; var ag = 0.0'f32; var ab = 0.0'f32
        var cnt = 0.0'f32
        for sy in y0 ..< y1:
          let rb = sy * w
          for sx in x0 ..< x1:
            let o = (rb + sx) * 3
            let r = float32(rgb[o + 0]); let g = float32(rgb[o + 1]); let b = float32(rgb[o + 2])
            let luma = 0.299'f32 * r + 0.587'f32 * g + 0.114'f32 * b
            if luma > thresh:
              let k = (luma - thresh) * invRange
              ar += r * k; ag += g * k; ab += b * k
            cnt += 1.0'f32
        let bo = (by * bw + bx) * 3
        let invC = 1.0'f32 / max(cnt, 1.0'f32)
        sc.bloomA[bo + 0] = ar * invC
        sc.bloomA[bo + 1] = ag * invC
        sc.bloomA[bo + 2] = ab * invC

    # 5-tap separable Gaussian blur (H then V)
    const gw = [0.06136'f32, 0.24477'f32, 0.38774'f32, 0.24477'f32, 0.06136'f32]
    for by in 0 ..< bh:
      let rb = by * bw
      for bx in 0 ..< bw:
        var sr = 0.0'f32; var sg = 0.0'f32; var sb = 0.0'f32
        for k in -2..2:
          let ix = clamp(bx + k, 0, bw - 1)
          let o = (rb + ix) * 3
          let wt = gw[k + 2]
          sr += sc.bloomA[o + 0] * wt; sg += sc.bloomA[o + 1] * wt; sb += sc.bloomA[o + 2] * wt
        let dst = (rb + bx) * 3
        sc.bloomB[dst + 0] = sr; sc.bloomB[dst + 1] = sg; sc.bloomB[dst + 2] = sb

    for by in 0 ..< bh:
      for bx in 0 ..< bw:
        var sr = 0.0'f32; var sg = 0.0'f32; var sb = 0.0'f32
        for k in -2..2:
          let iy = clamp(by + k, 0, bh - 1)
          let o = (iy * bw + bx) * 3
          let wt = gw[k + 2]
          sr += sc.bloomB[o + 0] * wt; sg += sc.bloomB[o + 1] * wt; sb += sc.bloomB[o + 2] * wt
        let dst = (by * bw + bx) * 3
        sc.bloomA[dst + 0] = sr; sc.bloomA[dst + 1] = sg; sc.bloomA[dst + 2] = sb

    # Bilinear upsample & screen-like additive wet specular halo composite
    let bGain = params.bloomStrength * 0.85'f32
    let uxScale = float32(bw - 1) / float32(max(1, w - 1))
    let uyScale = float32(bh - 1) / float32(max(1, h - 1))
    for py in 0 ..< h:
      let fy = float32(py) * uyScale
      let y0 = int(fy); let y1 = min(bh - 1, y0 + 1); let ty = fy - float32(y0)
      let rowBase = py * w
      for px in 0 ..< w:
        let fx = float32(px) * uxScale
        let x0 = int(fx); let x1 = min(bw - 1, x0 + 1); let tx = fx - float32(x0)
        let w00 = (1.0'f32 - tx) * (1.0'f32 - ty)
        let w10 = tx * (1.0'f32 - ty)
        let w01 = (1.0'f32 - tx) * ty
        let w11 = tx * ty
        let i00 = (y0 * bw + x0) * 3; let i10 = (y0 * bw + x1) * 3
        let i01 = (y1 * bw + x0) * 3; let i11 = (y1 * bw + x1) * 3
        let br = (sc.bloomA[i00] * w00 + sc.bloomA[i10] * w10 + sc.bloomA[i01] * w01 + sc.bloomA[i11] * w11) * bGain
        let bg = (sc.bloomA[i00 + 1] * w00 + sc.bloomA[i10 + 1] * w10 + sc.bloomA[i01 + 1] * w01 + sc.bloomA[i11 + 1] * w11) * bGain
        let bb = (sc.bloomA[i00 + 2] * w00 + sc.bloomA[i10 + 2] * w10 + sc.bloomA[i01 + 2] * w01 + sc.bloomA[i11 + 2] * w11) * bGain
        if br + bg + bb > 0.3'f32:
          let o = (rowBase + px) * 3
          rgb[o + 0] = clampByte(float32(rgb[o + 0]) + br)
          rgb[o + 1] = clampByte(float32(rgb[o + 1]) + bg)
          rgb[o + 2] = clampByte(float32(rgb[o + 2]) + bb)

  # 3. Autofocus Metric Depth-of-Field (DoF), Lens Distortion, CA, Smudge, AE, Haze & CMOS Sensor Noise
  let k1 = if isWrist: params.barrelK1Wrist else: params.barrelK1Scope
  let doWarp = abs(k1) > 1e-4'f32 or abs(params.barrelK2) > 1e-4'f32 or params.chromaAb > 1e-5'f32
  let doDof = params.dofStrength > 0.01'f32
  let doSmudge = params.smudgeStrength > 0.01'f32 and params.smudgeCount > 0'i32
  let dynSpl = if isWrist: clamp(dynSplatter * 0.35'f32, 0.0'f32, 1.0'f32) else: clamp(dynSplatter, 0.0'f32, 1.0'f32)
  let doDynSplatter = dynSpl > 0.015'f32
  let dynSplCount = if doDynSplatter: clamp(int(ceil(dynSpl * float32(MaxLensDrops))), 1, MaxLensDrops) else: 0
  let totHaze = clamp(params.hazeStrength + smokeHazeBoost, 0.0'f32, 0.55'f32)
  let doSensor =
    params.scopeVignette > 0.005'f32 or params.aeStrength > 0.005'f32 or
    totHaze > 0.005'f32 or params.shotNoise > 1e-4'f32 or params.readNoise > 1e-4'f32 or
    abs(params.warmShift) > 1e-4'f32 or abs(params.gainBias) > 1e-4'f32

  if not (doWarp or doDof or doSmudge or doDynSplatter or doSensor):
    return

  # Autofocus working distance: mean valid depth in central 40% ROI
  var focusZ = if isWrist: 0.044'f32 else: 0.095'f32
  if doDof:
    var zSum = 0.0'f32; var zCnt = 0
    let xA = w * 3 div 10; let xB = w * 7 div 10
    let yA = h * 3 div 10; let yB = h * 7 div 10
    let step = max(1, min(w, h) div 24)
    var py = yA
    while py < yB:
      let rb = py * w
      var px = xA
      while px < xB:
        let z = depth[rb + px]
        if z > 0.005'f32 and z < 0.45'f32:
          zSum += z; inc zCnt
        px += step
      py += step
    if zCnt > 4:
      focusZ = zSum / float32(zCnt)

  # Auto-exposure luminance estimate (camera control unit gain)
  var aeGain = 1.0'f32 + params.gainBias
  if params.aeStrength > 0.005'f32:
    var lSum = 0.0'f32; var lCnt = 0
    let step = max(1, min(w, h) div 24)
    var py = 0
    while py < h:
      let rb = py * w
      var px = 0
      while px < w:
        let o = (rb + px) * 3
        lSum += 0.299'f32 * float32(rgb[o]) + 0.587'f32 * float32(rgb[o + 1]) + 0.114'f32 * float32(rgb[o + 2])
        inc lCnt
        px += step
      py += step
    let meanL = lSum / max(1.0'f32, float32(lCnt))
    let rawGain = clamp(params.aeTargetLuma / max(meanL, 24.0'f32), 0.72'f32, 1.38'f32)
    let targGain = 1.0'f32 + (rawGain - 1.0'f32) * params.aeStrength + params.gainBias
    if sc.aeGain <= 0.1'f32: sc.aeGain = targGain
    else: sc.aeGain = sc.aeGain + 0.35'f32 * (targGain - sc.aeGain)
    aeGain = clamp(sc.aeGain, 0.68'f32, 1.45'f32)

  if doSmudge:
    sc.ensureDrops(params.seed, params.smudgeCount)
  if doDynSplatter:
    sc.ensureDynSplatter(params.seed)

  let needCopy = doWarp or doDof or doSmudge or doDynSplatter
  if needCopy:
    if sc.rgbCopy.len != nPix * 3: sc.rgbCopy.setLen(nPix * 3)
    copyMem(addr sc.rgbCopy[0], unsafeAddr rgb[0], nPix * 3)
    if doWarp and warpDepthSeg:
      if sc.depthCopy.len != nPix: sc.depthCopy.setLen(nPix)
      if sc.segCopy.len != nPix: sc.segCopy.setLen(nPix)
      copyMem(addr sc.depthCopy[0], unsafeAddr depth[0], nPix * sizeof(float32))
      copyMem(addr sc.segCopy[0], unsafeAddr seg[0], nPix)

  inc sc.frameCounter
  let frameSeed = params.seed xor (sc.frameCounter * 747796405'u32)
  let halfW = 0.5'f32 * float32(w)
  let halfH = 0.5'f32 * float32(h)
  let invHalfW = 1.0'f32 / max(halfW, 1.0'f32)
  let invHalfH = 1.0'f32 / max(halfH, 1.0'f32)
  let maxDofPix = float32(min(w, h)) * 0.018'f32 * params.dofStrength
  let invDofRange = 1.0'f32 / max(params.dofRangeM, 0.004'f32)
  let rGain = aeGain * (1.0'f32 + 0.55'f32 * params.warmShift)
  let gGain = aeGain
  let bGain = aeGain * (1.0'f32 - 0.65'f32 * params.warmShift)
  let hazeR = if warmCavity: 158.0'f32 else: 132.0'f32
  let hazeG = if warmCavity: 122.0'f32 else: 136.0'f32
  let hazeB = if warmCavity: 126.0'f32 else: 146.0'f32

  for py in 0 ..< h:
    let ny = (float32(py) + 0.5'f32 - halfH) * invHalfH
    let ny2 = ny * ny
    let rowBase = py * w
    for px in 0 ..< w:
      let nx = (float32(px) + 0.5'f32 - halfW) * invHalfW
      let r2 = nx * nx + ny2
      let idx = rowBase + px
      let off = idx * 3

      # Source coordinates (Brown-Conrady barrel distortion: k1 < 0 pulls corners inward like real fisheye/endoscope)
      var sx = float32(px)
      var sy = float32(py)
      var outOfBounds = false
      if doWarp:
        # Inverse Brown-Conrady radial map: k1 < 0 = barrel distortion (straight lines bow outward!)
        let normDen = max(0.55'f32, 1.0'f32 - k1 * 1.08'f32 - params.barrelK2 * 1.18'f32)
        let radScale = (1.0'f32 - k1 * r2 - params.barrelK2 * r2 * r2) / normDen
        sx = halfW + nx * radScale * halfW - 0.5'f32
        sy = halfH + ny * radScale * halfH - 0.5'f32
        if sx < 0.0'f32 or sx > float32(w - 1) or sy < 0.0'f32 or sy > float32(h - 1):
          outOfBounds = true

      var rCol, gCol, bCol: float32
      var bezelFade = 1.0'f32
      if outOfBounds:
        rCol = 2.0'f32; gCol = 1.0'f32; bCol = 2.0'f32
        if warpDepthSeg:
          depth[idx] = FarDepthOpt * 10.0'f32
          seg[idx] = 0'u8
      elif needCopy:
        if doWarp:
          let minEdge = min(min(sx, float32(w - 1) - sx), min(sy, float32(h - 1) - sy))
          bezelFade = smoothf(0.0'f32, 2.5'f32, minEdge)
        if doWarp and params.chromaAb > 1e-5'f32:
          # Lateral chromatic aberration: R shifts slightly outward, B slightly inward (1-channel bilinear per channel!)
          let ca = params.chromaAb * r2
          let dxCa = nx * ca * halfW
          let dyCa = ny * ca * halfH
          rCol = sampleChanBilinear(sc.rgbCopy, w, h, sx + dxCa, sy + dyCa, 0)
          gCol = sampleChanBilinear(sc.rgbCopy, w, h, sx, sy, 1)
          bCol = sampleChanBilinear(sc.rgbCopy, w, h, sx - dxCa, sy - dyCa, 2)
        elif doWarp:
          let c = sampleRgbBilinear(sc.rgbCopy, w, h, sx, sy)
          rCol = c.r; gCol = c.g; bCol = c.b
        else:
          rCol = float32(sc.rgbCopy[off + 0])
          gCol = float32(sc.rgbCopy[off + 1])
          bCol = float32(sc.rgbCopy[off + 2])

        if doWarp and warpDepthSeg:
          let nIdx = clamp(int(round(sy)), 0, h - 1) * w + clamp(int(round(sx)), 0, w - 1)
          depth[idx] = sc.depthCopy[nIdx]
          seg[idx] = sc.segCopy[nIdx]

        # Metric Depth-of-Field circle-of-confusion 4-tap bokeh blend
        if doDof:
          let zLoc =
            if doWarp and warpDepthSeg: depth[idx]
            else: depth[clamp(int(round(sy)), 0, h - 1) * w + clamp(int(round(sx)), 0, w - 1)]
          let defocus =
            if zLoc >= FarDepthOpt: 1.0'f32
            else: clamp((abs(zLoc - focusZ) - params.dofRangeM * 0.45'f32) * invDofRange, 0.0'f32, 1.0'f32)
          let coc = defocus * maxDofPix
          if coc > 0.35'f32:
            let c1 = sampleRgbBilinear(sc.rgbCopy, w, h, sx + coc, sy + 0.4'f32 * coc)
            let c2 = sampleRgbBilinear(sc.rgbCopy, w, h, sx - coc, sy - 0.4'f32 * coc)
            let c3 = sampleRgbBilinear(sc.rgbCopy, w, h, sx - 0.4'f32 * coc, sy + coc)
            let c4 = sampleRgbBilinear(sc.rgbCopy, w, h, sx + 0.4'f32 * coc, sy - coc)
            let mixB = clamp(defocus * 0.68'f32, 0.0'f32, 0.72'f32)
            let invM = 1.0'f32 - mixB
            rCol = rCol * invM + 0.25'f32 * (c1.r + c2.r + c3.r + c4.r) * mixB
            gCol = gCol * invM + 0.25'f32 * (c1.g + c2.g + c3.g + c4.g) * mixB
            bCol = bCol * invM + 0.25'f32 * (c1.b + c2.b + c3.b + c4.b) * mixB

        # Deterministic lens condensation / blood droplets on endoscope/wrist glass
        if doSmudge:
          let uf = (float32(px) + 0.5'f32) / float32(w)
          let vf = (float32(py) + 0.5'f32) / float32(h)
          for di in 0 ..< int(params.smudgeCount):
            let dr = sc.drops[di]
            let du = uf - dr.u; let dv = vf - dr.v
            let d2 = du * du + dv * dv
            if d2 < dr.rad * dr.rad:
              let t = 1.0'f32 - sqrt(d2) / dr.rad
              let m = t * t * params.smudgeStrength
              # Refract & blur background through curved droplet meniscus
              let blurR = dr.rad * float32(min(w, h)) * 0.38'f32
              let cb = sampleRgbBilinear(sc.rgbCopy, w, h, sx - du * blurR * 2.5'f32, sy - dv * blurR * 2.5'f32)
              if dr.tintRed > 0.5'f32:
                # Translucent crimson blood smear on glass
                rCol = rCol * (1.0'f32 - 0.55'f32 * m) + (0.65'f32 * cb.r + 48.0'f32) * (0.55'f32 * m)
                gCol = gCol * (1.0'f32 - 0.72'f32 * m) + (0.25'f32 * cb.g + 6.0'f32) * (0.72'f32 * m)
                bCol = bCol * (1.0'f32 - 0.72'f32 * m) + (0.28'f32 * cb.b + 8.0'f32) * (0.72'f32 * m)
              else:
                # Foggy condensation droplet softening contrast
                rCol = rCol * (1.0'f32 - 0.65'f32 * m) + (0.85'f32 * cb.r + 22.0'f32) * (0.65'f32 * m)
                gCol = gCol * (1.0'f32 - 0.65'f32 * m) + (0.85'f32 * cb.g + 22.0'f32) * (0.65'f32 * m)
                bCol = bCol * (1.0'f32 - 0.65'f32 * m) + (0.85'f32 * cb.b + 24.0'f32) * (0.65'f32 * m)

        # Dynamic intraoperative arterial blood splatter on scope glass (cleared by saline lens-wash!)
        if doDynSplatter:
          applyDynSplatterPixel(sc, w, h, px, py, dynSplCount, sx, sy, dynSpl, rCol, gCol, bCol)
      else:
        rCol = float32(rgb[off + 0])
        gCol = float32(rgb[off + 1])
        bCol = float32(rgb[off + 2])

      if not outOfBounds:
        # Insufflation / electrocautery smoke contrast veil
        if totHaze > 0.005'f32:
          rCol = rCol * (1.0'f32 - totHaze) + hazeR * totHaze
          gCol = gCol * (1.0'f32 - totHaze) + hazeG * totHaze
          bCol = bCol * (1.0'f32 - totHaze) + hazeB * totHaze

        # Endoscopic optical vignette + auto-exposure + white balance + anti-aliased barrel bezel
        let vig =
          if params.scopeVignette > 0.005'f32:
            clamp(1.0'f32 - params.scopeVignette * (0.45'f32 * r2 + 0.30'f32 * r2 * r2), 0.28'f32, 1.0'f32)
          else:
            1.0'f32
        let gBezel = vig * bezelFade
        rCol *= rGain * gBezel
        gCol *= gGain * gBezel
        bCol *= bGain * gBezel

        # CMOS photon shot noise + read noise (deterministic per pixel & frame)
        if params.shotNoise > 1e-4'f32 or params.readNoise > 1e-4'f32:
          let u1 = hashPixel(px, py, frameSeed)
          let u2 = hashPixel(px + 37, py + 71, frameSeed xor 0x517CC1B7'u32)
          let u3 = hashPixel(px + 97, py + 13, frameSeed xor 0x27D4EB2D'u32)
          # Fast triangular zero-mean noise in [-1, 1] (~std 0.41 -> scale * 2.2 for ~unit sigma)
          let nR = (u1 + u2 - 1.0'f32) * 2.2'f32
          let nG = (u2 + u3 - 1.0'f32) * 2.2'f32
          let nB = (u3 + u1 - 1.0'f32) * 2.2'f32
          let shotSig = params.shotNoise * sqrt(max(1.0'f32, 0.299'f32 * rCol + 0.587'f32 * gCol + 0.114'f32 * bCol))
          let totSig = (shotSig + params.readNoise) * bezelFade
          rCol += nR * totSig
          gCol += nG * totSig
          bCol += nB * totSig

      rgb[off + 0] = clampByte(rCol)
      rgb[off + 1] = clampByte(gCol)
      rgb[off + 2] = clampByte(bCol)

{.pop.}
