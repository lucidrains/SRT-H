## Shared 2.5D Shallow-Water Surgical Fluid Basin (Blood / Bile / Saline) & Active Bleeders.
##
## Features:
##   1. Zero-allocation 36x24 virtual-pipe shallow-water heightfield solver over an anatomical
##      fossa floor (`bedZ`) with gravity-tilt drainage, blood-viscosity damping, tool-stirring
##      ripples, and positivity-preserving flux limiting (exact mass conservation, zero blowups).
##   2. Conservative upwind 3-species volume transport (`hBlood`, `hBile`, `hSaline`) so sterile
##      saline irrigation physically dilutes dark crimson blood into translucent rose-pink -> clear
##      and suction creates a real drawdown funnel.
##   3. Fast-path dormancy (`active == false` when dry -> zero CPU cost on clean happy-path episodes).
##   4. Anchored parenchymal tissue bleeders (`TissueBleeder`) coupling living arterial pulsation
##      (`physiology.nim`) to volumetric bioheat coagulation (`fem.nim`, 62-105 C hemostasis window).

import std/math
import ./math3d

const
  FluidNx* = 36
  FluidNy* = 24
  FluidN* = FluidNx * FluidNy
  MaxBleeders* = 8

type
  FluidSpecies* = enum
    fsBlood = 0
    fsBile = 1
    fsSaline = 2

  TissueBleeder* = object
    active*: bool
    femVert*: int32
    organId*: int32
    rateMlS*: float64
    coagProgress*: float64   # 0.0 active -> 1.0 sealed hemostasis
    pulsatile*: bool
    isBile*: bool

  FluidBasin* = object
    initialized*: bool
    active*: bool            # true iff any cell has non-negligible fluid (fast skip when dry!)
    xMin*, xMax*, yMin*, yMax*: float64
    dx*, dy*, invDx*, invDy*, cellArea*: float64
    baseOffset*: Vec3        # anatomy offset + live respiratory shift
    bedZ*: array[FluidN, float64]
    h*: array[FluidN, float64]
    hBlood*: array[FluidN, float64]
    hBile*: array[FluidN, float64]
    hSaline*: array[FluidN, float64]
    # Virtual-pipe signed volumetric fluxes (m^3/s): right (ix->ix+1) and up (iy->iy+1)
    fR*: array[FluidN, float64]
    fU*: array[FluidN, float64]
    # Scratch arrays (preallocated inside struct -> zero heap allocs in hot loop)
    kOut: array[FluidN, float64]
    dBlood: array[FluidN, float64]
    dBile: array[FluidN, float64]
    dSaline: array[FluidN, float64]
    # Live telemetry (mL and mm)
    totalVolMl*: float64
    bloodPoolMl*: float64
    bilePoolMl*: float64
    salinePoolMl*: float64
    maxDepthMm*: float64
    maxSurfaceZ*: float64
    aspiratedBloodMl*: float64
    aspiratedBileMl*: float64
    aspiratedSalineMl*: float64
    irrigatedSalineMl*: float64

{.push inline.}

func cellIdx*(ix, iy: int): int = iy * FluidNx + ix

func cellWorldX*(b: FluidBasin, ix: int): float64 =
  b.xMin + (float64(ix) + 0.5) * b.dx + b.baseOffset.x

func cellWorldY*(b: FluidBasin, iy: int): float64 =
  b.yMin + (float64(iy) + 0.5) * b.dy + b.baseOffset.y

func cellSurfaceZ*(b: FluidBasin, i: int): float64 =
  b.bedZ[i] + b.baseOffset.z + b.h[i]

func worldToGrid*(b: FluidBasin, wx, wy: float64): (int, int) =
  let ix = clamp(int(floor((wx - b.baseOffset.x - b.xMin) * b.invDx)), 0, FluidNx - 1)
  let iy = clamp(int(floor((wy - b.baseOffset.y - b.yMin) * b.invDy)), 0, FluidNy - 1)
  (ix, iy)

{.pop.}

proc clear*(b: var FluidBasin) =
  b.active = false
  for i in 0 ..< FluidN:
    b.h[i] = 0.0
    b.hBlood[i] = 0.0
    b.hBile[i] = 0.0
    b.hSaline[i] = 0.0
    b.fR[i] = 0.0
    b.fU[i] = 0.0
  b.totalVolMl = 0.0
  b.bloodPoolMl = 0.0
  b.bilePoolMl = 0.0
  b.salinePoolMl = 0.0
  b.maxDepthMm = 0.0
  b.maxSurfaceZ = 0.0
  b.aspiratedBloodMl = 0.0
  b.aspiratedBileMl = 0.0
  b.aspiratedSalineMl = 0.0
  b.irrigatedSalineMl = 0.0

proc initCholeBasin*(b: var FluidBasin, off: Vec3) =
  ## Initializes an anatomical subhepatic / Morison's pouch fossa basin beneath Calot's triangle.
  ## Concave parabolic bed centered at (-0.004, 0.003) so 4-12 mL of pooled blood realistically
  ## rises to submerge the cystic duct and lower hepatocystic triangle.
  b.clear()
  b.xMin = -0.054
  b.xMax = 0.058
  b.yMin = -0.048
  b.yMax = 0.028
  b.dx = (b.xMax - b.xMin) / float64(FluidNx)
  b.dy = (b.yMax - b.yMin) / float64(FluidNy)
  b.invDx = 1.0 / b.dx
  b.invDy = 1.0 / b.dy
  b.cellArea = b.dx * b.dy
  b.baseOffset = off

  const
    cx = -0.004
    cy = -0.006
    baseZ = 0.0035
    invRx = 1.0 / 0.025
    invRy = 1.0 / 0.022

  for iy in 0 ..< FluidNy:
    let ly = b.yMin + (float64(iy) + 0.5) * b.dy
    let ry = (ly - cy) * invRy
    for ix in 0 ..< FluidNx:
      let lx = b.xMin + (float64(ix) + 0.5) * b.dx
      let rx = (lx - cx) * invRx
      let r2 = rx * rx + ry * ry
      # Deep anatomical Morison's pouch nestled behind/above the duodenal-hepatic crease
      let rim = 0.033 * min(r2, 2.4) + 0.0040 * max(0.0, (ly - 0.010) / 0.018)
      b.bedZ[cellIdx(ix, iy)] = baseZ + rim
  b.initialized = true

proc initFossaBasin*(
  b: var FluidBasin,
  off: Vec3,
  xMin, xMax, yMin, yMax, cx, cy, baseZ, rx, ry, bowlRise: float64,
  backYStart: float64 = 0.010,
  backSlope: float64 = 0.0040,
) =
  ## Parameterized anatomical cavity fossa basin initializer for intracorporeal procedures.
  b.clear()
  b.xMin = xMin
  b.xMax = xMax
  b.yMin = yMin
  b.yMax = yMax
  b.dx = (b.xMax - b.xMin) / float64(FluidNx)
  b.dy = (b.yMax - b.yMin) / float64(FluidNy)
  b.invDx = 1.0 / b.dx
  b.invDy = 1.0 / b.dy
  b.cellArea = b.dx * b.dy
  b.baseOffset = off

  let invRx = 1.0 / max(rx, 1e-4)
  let invRy = 1.0 / max(ry, 1e-4)
  let backSpan = max(b.yMax - backYStart, 0.010)
  for iy in 0 ..< FluidNy:
    let ly = b.yMin + (float64(iy) + 0.5) * b.dy
    let ny = (ly - cy) * invRy
    for ix in 0 ..< FluidNx:
      let lx = b.xMin + (float64(ix) + 0.5) * b.dx
      let nx = (lx - cx) * invRx
      let r2 = nx * nx + ny * ny
      let rim = bowlRise * min(r2, 2.4) + backSlope * max(0.0, (ly - backYStart) / backSpan)
      b.bedZ[cellIdx(ix, iy)] = baseZ + rim
  b.initialized = true

proc initAppendBasin*(b: var FluidBasin, off: Vec3) =
  ## Right iliac / paracolic gutter fossa beneath the mesoappendix window & appendiceal artery.
  b.initFossaBasin(
    off,
    xMin = -0.052, xMax = 0.062, yMin = -0.048, yMax = 0.028,
    cx = 0.002, cy = -0.005, baseZ = 0.0040,
    rx = 0.026, ry = 0.022, bowlRise = 0.033,
    backYStart = 0.010, backSlope = 0.0040,
  )

proc initHerniaBasin*(b: var FluidBasin, off: Vec3) =
  ## Dependent retropubic / pelvic gutter fossa beneath the myopectineal orifice & Triangle of Doom.
  b.initFossaBasin(
    off,
    xMin = -0.054, xMax = 0.054, yMin = -0.046, yMax = 0.028,
    cx = 0.000, cy = -0.004, baseZ = 0.0025,
    rx = 0.029, ry = 0.024, bowlRise = 0.029,
    backYStart = 0.012, backSlope = 0.0045,
  )

proc initVentralBasin*(b: var FluidBasin, off: Vec3) =
  ## Dependent inferior peritoneal gutter beneath the midline ventral defect & adherent bowel loop.
  b.initFossaBasin(
    off,
    xMin = -0.056, xMax = 0.056, yMin = -0.046, yMax = 0.028,
    cx = 0.000, cy = -0.004, baseZ = 0.0025,
    rx = 0.030, ry = 0.024, bowlRise = 0.028,
    backYStart = 0.012, backSlope = 0.0045,
  )

proc recomputeTelemetry*(b: var FluidBasin) =
  var sB, sBi, sS, maxH, maxEta = 0.0
  for i in 0 ..< FluidN:
    let hi = b.h[i]
    if hi > 0.0:
      sB += b.hBlood[i]
      sBi += b.hBile[i]
      sS += b.hSaline[i]
      if hi > maxH: maxH = hi
      let eta = b.bedZ[i] + b.baseOffset.z + hi
      if eta > maxEta: maxEta = eta
  let scaleMl = b.cellArea * 1.0e6 # m^3 -> mL
  b.bloodPoolMl = sB * scaleMl
  b.bilePoolMl = sBi * scaleMl
  b.salinePoolMl = sS * scaleMl
  b.totalVolMl = b.bloodPoolMl + b.bilePoolMl + b.salinePoolMl
  b.maxDepthMm = maxH * 1000.0
  b.maxSurfaceZ = maxEta
  b.active = b.totalVolMl > 1.0e-4

proc addFluidVolume*(
  b: var FluidBasin,
  worldPos: Vec3,
  volMl: float64,
  species: FluidSpecies,
  spreadRadiusM: float64 = 0.0055,
  radialKick: float64 = 0.0,
) =
  ## Deposits `volMl` (mL) of blood, bile, or saline into the basin around `worldPos.xy`
  ## with a smooth compact kernel and exact volume conservation.
  if not b.initialized or volMl <= 0.0: return
  let (cx, cy) = b.worldToGrid(worldPos.x, worldPos.y)
  let rCellsX = max(1, int(ceil(spreadRadiusM * b.invDx)))
  let rCellsY = max(1, int(ceil(spreadRadiusM * b.invDy)))
  let invR2 = 1.0 / max(spreadRadiusM * spreadRadiusM, 1e-8)

  var wSum = 0.0
  let x0 = max(0, cx - rCellsX); let x1 = min(FluidNx - 1, cx + rCellsX)
  let y0 = max(0, cy - rCellsY); let y1 = min(FluidNy - 1, cy + rCellsY)
  for iy in y0 .. y1:
    let dyW = b.cellWorldY(iy) - worldPos.y
    for ix in x0 .. x1:
      let dxW = b.cellWorldX(ix) - worldPos.x
      let q = 1.0 - (dxW * dxW + dyW * dyW) * invR2
      if q > 0.0:
        wSum += q * q
  if wSum <= 1e-12:
    let idx = cellIdx(cx, cy)
    let dh = (volMl * 1.0e-6) / b.cellArea
    case species
    of fsBlood: b.hBlood[idx] += dh
    of fsBile: b.hBile[idx] += dh
    of fsSaline: b.hSaline[idx] += dh
    b.h[idx] = b.hBlood[idx] + b.hBile[idx] + b.hSaline[idx]
    b.active = true
    return

  let totalH = (volMl * 1.0e-6) / b.cellArea
  let invWSum = 1.0 / wSum
  for iy in y0 .. y1:
    let dyW = b.cellWorldY(iy) - worldPos.y
    for ix in x0 .. x1:
      let dxW = b.cellWorldX(ix) - worldPos.x
      let q = 1.0 - (dxW * dxW + dyW * dyW) * invR2
      if q <= 0.0: continue
      let w = (q * q) * invWSum
      let dh = totalH * w
      let idx = cellIdx(ix, iy)
      case species
      of fsBlood: b.hBlood[idx] += dh
      of fsBile: b.hBile[idx] += dh
      of fsSaline: b.hSaline[idx] += dh
      b.h[idx] = b.hBlood[idx] + b.hBile[idx] + b.hSaline[idx]
      if radialKick > 0.0:
        let dist = sqrt(dxW * dxW + dyW * dyW) + 1e-5
        if ix < FluidNx - 1: b.fR[idx] += radialKick * w * (dxW / dist)
        if iy < FluidNy - 1: b.fU[idx] += radialKick * w * (dyW / dist)
  b.active = true

proc stirWithTool*(b: var FluidBasin, tipPos, prevTipPos: Vec3, dt: float64) =
  ## Injects gentle capillary/gravity surface ripples when an instrument tip sweeps through pooled fluid.
  if not b.active or dt <= 1e-6: return
  let v = (tipPos - prevTipPos) / dt
  let spd2 = v.x * v.x + v.y * v.y
  if spd2 < 1e-5: return
  let (cx, cy) = b.worldToGrid(tipPos.x, tipPos.y)
  let cIdx = cellIdx(cx, cy)
  if b.h[cIdx] < 0.0004: return
  let surfZ = b.cellSurfaceZ(cIdx)
  if tipPos.z > surfZ + 0.003: return
  let kickScale = 0.045 * b.cellArea * min(0.012, b.h[cIdx])
  for iy in max(0, cy - 1) .. min(FluidNy - 1, cy + 1):
    for ix in max(0, cx - 1) .. min(FluidNx - 1, cx + 1):
      let i = cellIdx(ix, iy)
      if b.h[i] <= 0.0002: continue
      if ix < FluidNx - 1: b.fR[i] += kickScale * clamp(v.x, -0.35, 0.35)
      if iy < FluidNy - 1: b.fU[i] += kickScale * clamp(v.y, -0.35, 0.35)

proc aspirateAt*(
  b: var FluidBasin,
  tipPos: Vec3,
  maxRateMlS, dt: float64,
  radiusM: float64 = 0.016,
  zClearanceM: float64 = 0.010,
): tuple[bloodMl, bileMl, salineMl, totalMl: float64] =
  ## Physically aspirates pooled blood/bile/saline within `radiusM` of the suction port,
  ## creating an inward drawdown pressure gradient while conserving exact species ratios.
  if not b.active or maxRateMlS <= 0.0 or dt <= 0.0: return
  let (cx, cy) = b.worldToGrid(tipPos.x, tipPos.y)
  let rCellsX = max(1, int(ceil(radiusM * b.invDx)))
  let rCellsY = max(1, int(ceil(radiusM * b.invDy)))
  let invR2 = 1.0 / max(radiusM * radiusM, 1e-8)
  let x0 = max(0, cx - rCellsX); let x1 = min(FluidNx - 1, cx + rCellsX)
  let y0 = max(0, cy - rCellsY); let y1 = min(FluidNy - 1, cy + rCellsY)

  # Weighted available suction volume around fenestrated tip
  var availH = 0.0
  for iy in y0 .. y1:
    let dyW = b.cellWorldY(iy) - tipPos.y
    for ix in x0 .. x1:
      let dxW = b.cellWorldX(ix) - tipPos.x
      let q = 1.0 - (dxW * dxW + dyW * dyW) * invR2
      if q <= 0.0: continue
      let i = cellIdx(ix, iy)
      let hi = b.h[i]
      if hi <= 1e-6: continue
      let surfZ = b.cellSurfaceZ(i)
      let zAbove = tipPos.z - surfZ
      if zAbove > zClearanceM: continue
      let zWeight = if zAbove <= 0.0: 1.0 else: clamp(1.0 - zAbove / zClearanceM, 0.0, 1.0)
      availH += hi * q * zWeight

  if availH <= 1e-9: return
  let maxTargetH = (maxRateMlS * dt * 1.0e-6) / b.cellArea
  let takeFrac = min(1.0, maxTargetH / availH)
  let scaleMl = b.cellArea * 1.0e6
  let pullGain = 0.55 * maxTargetH * b.cellArea / max(dt, 1e-4)

  for iy in y0 .. y1:
    let dyW = b.cellWorldY(iy) - tipPos.y
    for ix in x0 .. x1:
      let dxW = b.cellWorldX(ix) - tipPos.x
      let q = 1.0 - (dxW * dxW + dyW * dyW) * invR2
      if q <= 0.0: continue
      let i = cellIdx(ix, iy)
      let hi = b.h[i]
      if hi <= 1e-6: continue
      let surfZ = b.cellSurfaceZ(i)
      let zAbove = tipPos.z - surfZ
      if zAbove > zClearanceM: continue
      let zWeight = if zAbove <= 0.0: 1.0 else: clamp(1.0 - zAbove / zClearanceM, 0.0, 1.0)
      let frac = min(0.95, takeFrac * q * zWeight)
      let dB = b.hBlood[i] * frac
      let dBi = b.hBile[i] * frac
      let dS = b.hSaline[i] * frac
      b.hBlood[i] -= dB
      b.hBile[i] -= dBi
      b.hSaline[i] -= dS
      b.h[i] = max(0.0, b.hBlood[i] + b.hBile[i] + b.hSaline[i])
      result.bloodMl += dB * scaleMl
      result.bileMl += dBi * scaleMl
      result.salineMl += dS * scaleMl
      # Pull surrounding liquid inward toward suction funnel
      let dist = sqrt(dxW * dxW + dyW * dyW) + 1e-5
      if ix < FluidNx - 1: b.fR[i] -= pullGain * q * (dxW / dist) * 0.15
      if iy < FluidNy - 1: b.fU[i] -= pullGain * q * (dyW / dist) * 0.15

  result.totalMl = result.bloodMl + result.bileMl + result.salineMl
  b.aspiratedBloodMl += result.bloodMl
  b.aspiratedBileMl += result.bileMl
  b.aspiratedSalineMl += result.salineMl

{.push boundChecks: off, overflowChecks: off, rangeChecks: off.}

proc stepShallowWater*(b: var FluidBasin, dt: float64, gravity: Vec3, nSubsteps: int = 4) =
  ## Advances the 2.5D virtual-pipe shallow-water heightfield & 3-species conservative advection.
  if not b.initialized or not b.active:
    return
  let sub = max(1, nSubsteps)
  let hStep = dt / float64(sub)
  let gz = max(0.5, abs(gravity.z))
  # Effective gravity tilt gradients along X and Y (e.g. Trendelenburg / lateral roll!)
  let tiltX = (gravity.x / gz) * b.dx
  let tiltY = (gravity.y / gz) * b.dy
  let pipeX = (gz * b.dy) / b.dx
  let pipeY = (gz * b.dx) / b.dy
  let invArea = 1.0 / b.cellArea
  # Whole blood is ~3.5x more viscous than water -> natural smooth damped wave decay
  let damp = exp(-4.8 * hStep)

  for _ in 0 ..< sub:
    # 1. Update virtual-pipe edge fluxes from surface elevation difference + gravity tilt
    for iy in 0 ..< FluidNy:
      let row = iy * FluidNx
      for ix in 0 ..< FluidNx:
        let i = row + ix
        let hi = b.h[i]
        let etaI = b.bedZ[i] + hi
        if ix < FluidNx - 1:
          let j = i + 1
          let hj = b.h[j]
          if hi > 1e-6 or hj > 1e-6:
            let hEdge = clamp(0.5 * (hi + hj), 0.0002, 0.018)
            let dEta = (etaI - (b.bedZ[j] + hj)) + tiltX
            b.fR[i] = b.fR[i] * damp + (pipeX * hEdge) * hStep * dEta
          else:
            b.fR[i] = 0.0
        else:
          b.fR[i] = 0.0

        if iy < FluidNy - 1:
          let j = i + FluidNx
          let hj = b.h[j]
          if hi > 1e-6 or hj > 1e-6:
            let hEdge = clamp(0.5 * (hi + hj), 0.0002, 0.018)
            let dEta = (etaI - (b.bedZ[j] + hj)) + tiltY
            b.fU[i] = b.fU[i] * damp + (pipeY * hEdge) * hStep * dEta
          else:
            b.fU[i] = 0.0
        else:
          b.fU[i] = 0.0

    # 2. Positivity-preserving flux limiter per cell (guarantees h >= 0 & exact mass conservation!)
    for iy in 0 ..< FluidNy:
      let row = iy * FluidNx
      for ix in 0 ..< FluidNx:
        let i = row + ix
        var outQ = 0.0
        if ix < FluidNx - 1 and b.fR[i] > 0.0: outQ += b.fR[i]
        if ix > 0 and b.fR[i - 1] < 0.0: outQ -= b.fR[i - 1]
        if iy < FluidNy - 1 and b.fU[i] > 0.0: outQ += b.fU[i]
        if iy > 0 and b.fU[i - FluidNx] < 0.0: outQ -= b.fU[i - FluidNx]
        let vol = b.h[i] * b.cellArea
        let outVol = outQ * hStep
        b.kOut[i] = if outVol > vol and outVol > 1e-15: clamp(vol / outVol, 0.0, 1.0) else: 1.0
        b.dBlood[i] = 0.0
        b.dBile[i] = 0.0
        b.dSaline[i] = 0.0

    # 3. Conservative upwind 3-species advection across all interior edges
    template advectEdge(src, dst: int, qPos: float64) =
      let hSrc = b.h[src]
      if hSrc > 1e-9 and qPos > 0.0:
        let dh = qPos * hStep * invArea
        let invHSrc = 1.0 / hSrc
        let db = dh * (b.hBlood[src] * invHSrc)
        let dbi = dh * (b.hBile[src] * invHSrc)
        let ds = dh * (b.hSaline[src] * invHSrc)
        b.dBlood[src] -= db; b.dBlood[dst] += db
        b.dBile[src] -= dbi; b.dBile[dst] += dbi
        b.dSaline[src] -= ds; b.dSaline[dst] += ds

    for iy in 0 ..< FluidNy:
      let row = iy * FluidNx
      for ix in 0 ..< FluidNx:
        let i = row + ix
        if ix < FluidNx - 1:
          let f = b.fR[i]
          if f > 0.0:
            let q = f * b.kOut[i]
            b.fR[i] = q
            advectEdge(i, i + 1, q)
          elif f < 0.0:
            let q = (-f) * b.kOut[i + 1]
            b.fR[i] = -q
            advectEdge(i + 1, i, q)
        if iy < FluidNy - 1:
          let f = b.fU[i]
          if f > 0.0:
            let q = f * b.kOut[i]
            b.fU[i] = q
            advectEdge(i, i + FluidNx, q)
          elif f < 0.0:
            let q = (-f) * b.kOut[i + FluidNx]
            b.fU[i] = -q
            advectEdge(i + FluidNx, i, q)

    # 4. Commit height updates
    for i in 0 ..< FluidN:
      b.hBlood[i] = max(0.0, b.hBlood[i] + b.dBlood[i])
      b.hBile[i] = max(0.0, b.hBile[i] + b.dBile[i])
      b.hSaline[i] = max(0.0, b.hSaline[i] + b.dSaline[i])
      let tot = b.hBlood[i] + b.hBile[i] + b.hSaline[i]
      if tot < 1e-8:
        b.hBlood[i] = 0.0; b.hBile[i] = 0.0; b.hSaline[i] = 0.0; b.h[i] = 0.0
      else:
        b.h[i] = tot

  b.recomputeTelemetry()

{.pop.}

func sampleDeepestPoolPoint*(b: FluidBasin): tuple[found: bool, pos: Vec3, depthM: float64] =
  ## Returns the 3D surface center of the deepest fluid pocket (for suction guidance / telemetry).
  if not b.active: return
  var bestI = -1
  var bestH = 0.0004
  for i in 0 ..< FluidN:
    if b.h[i] > bestH:
      bestH = b.h[i]
      bestI = i
  if bestI < 0: return
  let ix = bestI mod FluidNx
  let iy = bestI div FluidNx
  (true, vec3(b.cellWorldX(ix), b.cellWorldY(iy), b.cellSurfaceZ(bestI)), bestH)

func samplePoolAt*(b: FluidBasin, worldPos: Vec3): tuple[depthM, bloodFrac, bileFrac, salineFrac, surfZ: float64] =
  if not b.active: return
  let (ix, iy) = b.worldToGrid(worldPos.x, worldPos.y)
  let i = cellIdx(ix, iy)
  let hi = b.h[i]
  if hi <= 1e-7: return
  let invH = 1.0 / hi
  (hi, b.hBlood[i] * invH, b.hBile[i] * invH, b.hSaline[i] * invH, b.cellSurfaceZ(i))

func sampleFluidBilinear*(
  b: FluidBasin, wx, wy: float64,
): tuple[inBounds: bool, h, hBlood, hBile, hSaline, eta, dEdx, dEdy: float64] {.inline.} =
  ## Smooth C0 bilinear heightfield + species + surface gradient evaluation for ray-heightfield rendering.
  let gx = (wx - b.baseOffset.x - b.xMin) * b.invDx - 0.5
  let gy = (wy - b.baseOffset.y - b.yMin) * b.invDy - 0.5
  if gx < -0.5 or gx > float64(FluidNx) - 0.5 or gy < -0.5 or gy > float64(FluidNy) - 0.5:
    return
  let cx = clamp(gx, 0.0, float64(FluidNx - 1) - 1e-6)
  let cy = clamp(gy, 0.0, float64(FluidNy - 1) - 1e-6)
  let x0 = int(cx); let y0 = int(cy)
  let x1 = min(FluidNx - 1, x0 + 1); let y1 = min(FluidNy - 1, y0 + 1)
  let tx = cx - float64(x0); let ty = cy - float64(y0)
  let w00 = (1.0 - tx) * (1.0 - ty)
  let w10 = tx * (1.0 - ty)
  let w01 = (1.0 - tx) * ty
  let w11 = tx * ty
  let i00 = y0 * FluidNx + x0; let i10 = y0 * FluidNx + x1
  let i01 = y1 * FluidNx + x0; let i11 = y1 * FluidNx + x1

  let e00 = b.bedZ[i00] + b.baseOffset.z + b.h[i00]
  let e10 = b.bedZ[i10] + b.baseOffset.z + b.h[i10]
  let e01 = b.bedZ[i01] + b.baseOffset.z + b.h[i01]
  let e11 = b.bedZ[i11] + b.baseOffset.z + b.h[i11]

  result.inBounds = true
  result.h = b.h[i00] * w00 + b.h[i10] * w10 + b.h[i01] * w01 + b.h[i11] * w11
  result.hBlood = b.hBlood[i00] * w00 + b.hBlood[i10] * w10 + b.hBlood[i01] * w01 + b.hBlood[i11] * w11
  result.hBile = b.hBile[i00] * w00 + b.hBile[i10] * w10 + b.hBile[i01] * w01 + b.hBile[i11] * w11
  result.hSaline = b.hSaline[i00] * w00 + b.hSaline[i10] * w10 + b.hSaline[i01] * w01 + b.hSaline[i11] * w11
  result.eta = e00 * w00 + e10 * w10 + e01 * w01 + e11 * w11
  result.dEdx = ((e10 - e00) * (1.0 - ty) + (e11 - e01) * ty) * b.invDx
  result.dEdy = ((e01 - e00) * (1.0 - tx) + (e11 - e10) * tx) * b.invDy
