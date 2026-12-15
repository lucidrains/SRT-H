## Enclosed 3D Wet Pneumoperitoneum Cavity & Organic Surrounding Viscera.
##
## Replaces flat dark 2D backdrops and floating rectangular FEM slab edges with:
##   1. Analytic 3D ray-cast wet pneumoperitoneum dome (`clearPeritonealCavity`) writing real
##      metric depth (enabling true stereo cavity parallax, wrist-cam response, and natural
##      autofocus DoF falloff) while preserving `SegBackground` (0).
##   2. Precomputed zero-allocation organic surrounding anatomical meshes (`StaticVisMesh`)
##      built once per reset: sweeping curved hepatic lobes + falciform fold, haustrated
##      ascending colon / duodenum / ileum loops, golden omental adipose lobules, and
##      continuous curved anterior abdominal wall skirts.

import std/math
import ./math3d

type
  StaticVisTri* = object
    idx*: array[3, int32]
    matIdx*: int32

  StaticVisMesh* = object
    pos*, restPos*, norms*: seq[Vec3]
    tris*: seq[StaticVisTri]

proc clear*(m: var StaticVisMesh) =
  m.pos.setLen(0)
  m.restPos.setLen(0)
  m.norms.setLen(0)
  m.tris.setLen(0)

proc computeSmoothNormals*(m: var StaticVisMesh) =
  let nv = m.pos.len
  m.norms.setLen(nv)
  for i in 0 ..< nv: m.norms[i] = Vec3Zero
  for tr in m.tris:
    let (i0, i1, i2) = (tr.idx[0], tr.idx[1], tr.idx[2])
    let fn = cross(m.pos[i1] - m.pos[i0], m.pos[i2] - m.pos[i0])
    m.norms[i0] += fn
    m.norms[i1] += fn
    m.norms[i2] += fn
  for i in 0 ..< nv:
    m.norms[i] = normalized(m.norms[i], vec3(0.0, -1.0, 0.0))

proc addOrganicPatch*(
  m: var StaticVisMesh,
  matIdx: int32,
  nu, nv: int,
  posFn: proc(u, v: float64): Vec3,
  flipWinding = false,
) =
  ## Appends a smooth parametric anatomical surface patch (`nu x nv` quads).
  let baseV = int32(m.pos.len)
  let stride = nv + 1
  for iu in 0 .. nu:
    let u = float64(iu) / float64(nu)
    for iv in 0 .. nv:
      let v = float64(iv) / float64(nv)
      let p = posFn(u, v)
      m.pos.add(p)
      m.restPos.add(p)
  for iu in 0 ..< nu:
    for iv in 0 ..< nv:
      let v00 = baseV + int32(iu * stride + iv)
      let v10 = baseV + int32((iu + 1) * stride + iv)
      let v01 = baseV + int32(iu * stride + (iv + 1))
      let v11 = baseV + int32((iu + 1) * stride + (iv + 1))
      if not flipWinding:
        m.tris.add(StaticVisTri(idx: [v00, v10, v11], matIdx: matIdx))
        m.tris.add(StaticVisTri(idx: [v00, v11, v01], matIdx: matIdx))
      else:
        m.tris.add(StaticVisTri(idx: [v00, v11, v10], matIdx: matIdx))
        m.tris.add(StaticVisTri(idx: [v00, v01, v11], matIdx: matIdx))

proc addHaustratedTube*(
  m: var StaticVisMesh,
  matIdx: int32,
  spine: openArray[Vec3],
  baseRadius: float64,
  nCirc: int = 12,
  haustraAmp: float64 = 0.16,
  haustraCycles: float64 = 4.5,
  taperEnds: bool = true,
) =
  ## Appends an organically curved haustrated bowel / colon / duodenal tube along `spine`.
  let nS = spine.len
  if nS < 2: return
  let baseV = int32(m.pos.len)

  var prevN = Vec3Zero
  for i in 0 ..< nS:
    let f = float64(i) / float64(nS - 1)
    let tang =
      if i == 0: normalized(spine[1] - spine[0], vec3(1.0, 0.0, 0.0))
      elif i == nS - 1: normalized(spine[nS - 1] - spine[nS - 2], vec3(1.0, 0.0, 0.0))
      else: normalized(spine[i + 1] - spine[i - 1], vec3(1.0, 0.0, 0.0))
    var n1: Vec3
    if i == 0:
      let refV = if abs(tang.y) < 0.85: vec3(0.0, -1.0, 0.0) else: vec3(0.0, 0.0, 1.0)
      n1 = normalized(cross(tang, refV), vec3(1.0, 0.0, 0.0))
    else:
      # Parallel transport normal frame along spine to prevent twist pinch
      n1 = normalized(prevN - tang * dot(prevN, tang), vec3(0.0, -1.0, 0.0))
    prevN = n1
    let n2 = cross(tang, n1)
    let endScale = if taperEnds: 0.58 + 0.42 * sin(f * PI) else: 1.0
    let haust = 1.0 + haustraAmp * sin(f * haustraCycles * 2.0 * PI)
    for k in 0 ..< nCirc:
      let th = 2.0 * PI * float64(k) / float64(nCirc)
      let lob = 1.0 + 0.08 * cos(3.0 * th) # subtle taenia-coli trilobed cross-section
      let r = baseRadius * endScale * haust * lob
      let p = spine[i] + (n1 * cos(th) + n2 * sin(th)) * r
      m.pos.add(p)
      m.restPos.add(p)

  for i in 0 ..< nS - 1:
    let r0 = baseV + int32(i * nCirc)
    let r1 = baseV + int32((i + 1) * nCirc)
    for k in 0 ..< nCirc:
      let kNext = (k + 1) mod nCirc
      let v00 = r0 + int32(k)
      let v01 = r0 + int32(kNext)
      let v10 = r1 + int32(k)
      let v11 = r1 + int32(kNext)
      m.tris.add(StaticVisTri(idx: [v00, v11, v10], matIdx: matIdx))
      m.tris.add(StaticVisTri(idx: [v00, v01, v11], matIdx: matIdx))

proc addOrganicLobule*(
  m: var StaticVisMesh,
  matIdx: int32,
  center: Vec3,
  rx, ry, rz: float64,
  nu: int = 12,
  nv: int = 8,
  phase: float64 = 0.0,
) =
  ## Appends a smooth organically undulating rounded visceral/adipose lobule.
  let baseV = int32(m.pos.len)
  let stride = nu + 1
  for iv in 0 .. nv:
    let phi = PI * float64(iv) / float64(nv)
    let sp = sin(phi); let cp = cos(phi)
    for iu in 0 .. nu:
      let th = 2.0 * PI * float64(iu) / float64(nu)
      let ct = cos(th); let st = sin(th)
      let bump = 1.0 + 0.11 * sin(3.0 * th + phase) * sp + 0.08 * cos(2.0 * phi - phase)
      let p = vec3(
        center.x + rx * sp * ct * bump,
        center.y + ry * sp * st * bump,
        center.z + rz * cp * bump,
      )
      m.pos.add(p)
      m.restPos.add(p)
  for iv in 0 ..< nv:
    for iu in 0 ..< nu:
      let v00 = baseV + int32(iv * stride + iu)
      let v01 = baseV + int32(iv * stride + (iu + 1))
      let v10 = baseV + int32((iv + 1) * stride + iu)
      let v11 = baseV + int32((iv + 1) * stride + (iu + 1))
      m.tris.add(StaticVisTri(idx: [v00, v10, v11], matIdx: matIdx))
      m.tris.add(StaticVisTri(idx: [v00, v11, v01], matIdx: matIdx))

# Procedure-specific seamless organic surrounding viscera recipes
# All surrounding viscera stay strictly behind/outside the active FEM surgical envelope
# so zero contact forces, cameras, or instruments are ever obstructed.

proc buildCholeSurroundingAnatomy*(m: var StaticVisMesh, off: Vec3) =
  ## Mats: 0=Liver lobe, 1=Bowel/Duodenum/Colon, 2=Omental fat, 3=Falciform ligament
  m.clear()

  # 1. Sweeping curved Right & Left Hepatic Lobes seamlessly enveloping the active liver FEM bed.
  #    Matches the FEM liver bed surface tangentially along its border so zero step-seam appears.
  m.addOrganicPatch(0'i32, 12, 9, proc(u, v: float64): Vec3 =
    let s = (u - 0.5) * 2.0
    let x = -0.098 + u * 0.200 + off.x
    let notch = 0.008 * exp(-((s + 0.30) * (s + 0.30)) / 0.045)
    let zInf = 0.003 + 0.011 * s * s + notch + 0.005 * max(0.0, -s)
    let zSup = 0.088 - 0.016 * s * s
    let z = zInf + v * (zSup - zInf) + off.z
    # Gently match y ~ 0.0130 at the FEM liver rim, curving softly back outward & behind center
    let dx = abs(x - (0.002 + off.x)) / 0.043
    let dz = abs(z - (0.025 + off.z)) / 0.019
    let rBox = max(dx, dz)
    let centerRecess = 0.0038 * exp(-rBox * rBox * 2.2)
    let outerRoll = 0.024 * max(0.0, rBox - 0.92) * max(0.0, rBox - 0.92)
    let domeCurve = 0.014 * s * s + 0.012 * (v - 0.35) * (v - 0.35)
    let lipRound = 0.009 * exp(-v * 7.0)
    let undul = 0.0014 * sin(x * 72.0) * cos(z * 66.0)
    let y = 0.0128 + off.y + centerRecess + domeCurve + outerRoll + lipRound + undul
    vec3(x, y, z)
  )

  # 2. Pearlescent Falciform / Round Ligament draping along medial hepatic cleft outside active bed
  m.addHaustratedTube(
    3'i32,
    [
      vec3(-0.050, 0.020, 0.018) + off,
      vec3(-0.046, 0.018, 0.036) + off,
      vec3(-0.038, 0.021, 0.056) + off,
      vec3(-0.028, 0.030, 0.076) + off,
    ],
    baseRadius = 0.0028, nCirc = 8, haustraAmp = 0.06, haustraCycles = 2.0, taperEnds = true,
  )

  # 3. Duodenal C-loop & Transverse Colon curving gracefully below Calot's triangle
  m.addHaustratedTube(
    1'i32,
    [
      vec3(-0.088, 0.030, -0.004) + off,
      vec3(-0.054, 0.020, -0.005) + off,
      vec3(-0.018, 0.016, -0.004) + off,
      vec3(+0.020, 0.018, -0.006) + off,
      vec3(+0.058, 0.024, -0.002) + off,
      vec3(+0.092, 0.038, +0.008) + off,
    ],
    baseRadius = 0.0115, nCirc = 9, haustraAmp = 0.16, haustraCycles = 5.0, taperEnds = false,
  )

  # 4. Recessed Greater Omental Golden-Yellow Adipose Lobules flanking inferior/lateral recesses
  m.addOrganicLobule(2'i32, vec3(-0.064, 0.024, +0.004) + off, 0.024, 0.010, 0.014, nu = 9, nv = 6, phase = 0.4)
  m.addOrganicLobule(2'i32, vec3(+0.066, 0.025, +0.004) + off, 0.026, 0.011, 0.015, nu = 9, nv = 6, phase = 1.8)
  m.addOrganicLobule(2'i32, vec3(+0.004, 0.028, -0.014) + off, 0.036, 0.012, 0.013, nu = 9, nv = 6, phase = 2.9)

  m.computeSmoothNormals()

proc buildAppendSurroundingAnatomy*(m: var StaticVisMesh, off: Vec3, anatomyVariant: int32 = 0) =
  ## Mats: 0=Bowel/Colon/Ileum, 1=Retroperitoneal adipose bed
  m.clear()

  let (zMid, zHalf) =
    if anatomyVariant == 1'i32: (0.035, 0.028)
    elif anatomyVariant == 2'i32: (0.020, 0.019)
    else: (0.022, 0.017)

  # 1. Broad curved retroperitoneal golden-adipose iliac fossa seamlessly matching mesoappendix rim
  m.addOrganicPatch(1'i32, 12, 9, proc(u, v: float64): Vec3 =
    let s = (u - 0.5) * 2.0
    let t = (v - 0.5) * 2.0
    let x = -0.088 + u * 0.192 + off.x
    let z = -0.014 + v * 0.104 + off.z
    let dx = abs(x - (0.015 + off.x)) / 0.030
    let dz = abs(z - (zMid + off.z)) / zHalf
    let rBox = max(dx, dz)
    let centerRecess = 0.0032 * exp(-rBox * rBox * 2.4)
    let curve = 0.022 * s * s + 0.020 * t * t
    let wave = 0.0020 * sin(x * 64.0 + 0.5) * cos(z * 58.0)
    let y = 0.0130 + off.y + centerRecess + curve + wave
    vec3(x, y, z)
  )

  # 2. Ascending Colon continuing organically upward from inside the haustrated cecum
  m.addHaustratedTube(
    0'i32,
    [
      vec3(-0.042, 0.018, 0.028) + off,
      vec3(-0.045, 0.016, 0.048) + off,
      vec3(-0.050, 0.021, 0.072) + off,
      vec3(-0.055, 0.034, 0.094) + off,
    ],
    baseRadius = 0.0175, nCirc = 9, haustraAmp = 0.17, haustraCycles = 3.5, taperEnds = true,
  )

  # 3. Lateral cecal dome extension curving seamlessly off left margin
  m.addOrganicLobule(0'i32, vec3(-0.054, 0.016, 0.024) + off, 0.022, 0.014, 0.021, nu = 9, nv = 6, phase = 0.7)

  # 4. Terminal Ileum loop entering medial-inferior cecal junction
  m.addHaustratedTube(
    0'i32,
    [
      vec3(-0.094, 0.034, 0.002) + off,
      vec3(-0.068, 0.020, 0.005) + off,
      vec3(-0.040, 0.014, 0.011) + off,
    ],
    baseRadius = 0.0108, nCirc = 9, haustraAmp = 0.14, haustraCycles = 3.0, taperEnds = false,
  )

  # 5. Recessed small bowel loops along deep inferior pelvic floor
  let pelvY = if anatomyVariant == 2'i32: 0.004 else: 0.0
  let pelvZ = if anatomyVariant == 2'i32: -0.003 else: 0.0
  m.addHaustratedTube(
    0'i32,
    [
      vec3(-0.045, 0.026 + pelvY, -0.008 + pelvZ) + off,
      vec3(+0.002, 0.020 + pelvY, -0.008 + pelvZ) + off,
      vec3(+0.048, 0.024 + pelvY, -0.004 + pelvZ) + off,
      vec3(+0.088, 0.036 + pelvY, +0.010 + pelvZ) + off,
    ],
    baseRadius = 0.0110, nCirc = 9, haustraAmp = 0.15, haustraCycles = 4.5, taperEnds = false,
  )

  m.computeSmoothNormals()

proc buildHerniaSurroundingAnatomy*(m: var StaticVisMesh, off: Vec3, isVentral = false) =
  ## Mats: 0=Continuous anterior/lateral parietal abdominal wall, 1=Omental fat, 2=Inferior bowel
  m.clear()

  # 1. Continuous curved parietal abdominal wall seamlessly matching the active FEM wall rim
  let yRim = if isVentral: 0.0172 else: 0.0165
  let halfX = if isVentral: 0.046 else: 0.042
  let halfZ = if isVentral: 0.027 else: 0.025
  m.addOrganicPatch(0'i32, 12, 10, proc(u, v: float64): Vec3 =
    let s = (u - 0.5) * 2.0
    let t = (v - 0.5) * 2.0
    let x = -0.122 + u * 0.244 + off.x
    let z = -0.026 + v * 0.124 + off.z
    let dx = abs(x - off.x) / halfX
    let dz = abs(z - (0.031 + off.z)) / halfZ
    let rBox = max(dx, dz)
    # Recessed deeply behind the defect center, rising tangentially to match the FEM rim at rBox ~ 1.0!
    let insideMask = exp(-rBox * rBox * rBox * rBox * 2.8)
    let recess = insideMask * 0.014
    let ux = (x - off.x) / 0.048
    let arch = 0.0028 * min(ux * ux, 1.35)
    let flankCurve = 0.022 * s * s * s * s + 0.016 * t * t * t * t
    let undul = 0.0012 * sin(x * 58.0) * cos(z * 52.0)
    let y = yRim + off.y + recess + arch + flankCurve + undul
    vec3(x, y, z)
  )

  # 2. Recessed pelvic / inferior greater omental adipose & bowel folds along bottom floor
  m.addOrganicLobule(1'i32, vec3(-0.056, 0.020, -0.010) + off, 0.032, 0.012, 0.015, nu = 9, nv = 6, phase = 0.6)
  m.addOrganicLobule(1'i32, vec3(+0.056, 0.020, -0.010) + off, 0.032, 0.012, 0.015, nu = 9, nv = 6, phase = 2.1)
  m.addHaustratedTube(
    2'i32,
    [
      vec3(-0.082, 0.028, -0.014) + off,
      vec3(-0.024, 0.016, -0.014) + off,
      vec3(+0.028, 0.016, -0.014) + off,
      vec3(+0.084, 0.028, -0.010) + off,
    ],
    baseRadius = 0.0115, nCirc = 9, haustraAmp = 0.15, haustraCycles = 4.5, taperEnds = false,
  )

  m.computeSmoothNormals()
