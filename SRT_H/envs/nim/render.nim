## Shared native Z-buffered multi-view endoscopic software rasterizer.
## Zero-GPU, deterministic per-pixel Z-buffering with:
## - rest-pose material-locked procedural biological textures (zero texture swimming)
## - single-pass analytic 3D value-noise + gradient bump mapping with automatic distance LOD
## - organ-specific shaders (hepatic lobules, gallbladder serosal capillaries, haustral bowel,
##   hyperemic appendix, adipose fat globules, dermal pores & fibrous wound margins,
##   fibromuscular/charred vessels, braided suture, brushed surgical steel & serrated jaws)
## - biological subsurface scattering (RGB wrap diffuse) + dual-hemisphere metal reflections
## - coaxial laparoscopic headlamp attenuation, filmic highlight shoulder, wispy cautery smoke,
##   crinkled translucent Endobag film, metric depth (float32), and 16-class segmentation IDs.

import std/math
import ./[math3d, fem, contact, cloth, optics, cavity, fascia, fluid]

# semantic segmentation class IDs (shared across all surgical envs)

const
  SegBackground*  = 0'u8
  SegOrgan0*      = 1'u8  # liver / cecum / wound lip 0 / abdominal wall
  SegOrgan1*      = 2'u8  # gallbladder / appendix / wound lip 1 / hernia sac
  SegOrgan2*      = 3'u8  # mesoappendix bed / Cooper's ligament
  SegVessel0*     = 4'u8  # CBD / ileocolic artery / external iliac artery
  SegVessel1*     = 5'u8  # cystic duct / appendiceal base / inferior epigastric vessels
  SegVessel2*     = 6'u8  # cystic artery / appendiceal artery / spermatic cord (vas + gonadal)
  SegFiber*       = 7'u8  # adhesion / fascia / serosal fibers
  SegFastener*    = 8'u8  # titanium clips / Roeder endoloops / helical tacks
  SegBagOrNeedle* = 9'u8  # laparoscopic endobag / curved needle
  SegSuture*      = 10'u8 # Cosserat suture thread / piercing anchors
  SegToolLeft*    = 11'u8 # left surgical instrument
  SegToolRight*   = 12'u8 # right surgical instrument
  SegBlood*       = 13'u8 # arterial blood droplets
  SegBileEnteric* = 14'u8 # bile / enteric fluid droplets
  SegSmoke*       = 15'u8 # electrocautery smoke plumes
  SegMesh*        = 16'u8 # macroporous polypropylene surgical mesh
  SegMembrane*    = 17'u8 # translucent peritoneal membrane / flap
  SegNerve*       = 18'u8 # inguinal / pelvic nerves (Triangle of Pain)

  NearPlane* = 0.0035
  FarDepth*  = 1.0e9'f32

# types

type
  TexKind* = enum
    tkNone          # smooth wet material (droplets, fibers)
    tkLiver         # Glisson's capsule hepatic lobules & venous mottling
    tkGallbladder   # biliary olive marbling & fine red subserosal capillaries
    tkBowel         # haustral rose-salmon mucosa & branching mesenteric venules
    tkAppendix      # hyperemic erythematous serosa, engorged vessels & fibrin flecks
    tkFat           # bubbly golden-ochre adipose globules & vascular septa
    tkVessel        # fibromuscular rings, adventitia & thermal char (texParam = coag)
    tkSkinLip       # dermal pore micro-grain -> fibrous wet wound margin (texParam = wound)
    tkBraidedSuture # helical braided silk/Vicryl cord weave (cylindrical u, phi)
    tkBrushedMetal  # longitudinal brushed surgical steel + tissue environment bounce
    tkKnurledJaw    # atraumatic transverse jaw serrations + metallic reflection
    tkMatteCollar   # micro-stippled satin elastomer tool-ID sleeve
    tkMuscleWall    # striated transversalis / rectus abdominal wall muscle & aponeurosis
    tkLigament      # pearlescent white-ivory fibrous Cooper's ligament / iliopubic tract
    tkNerve         # glistening pale-yellow myelinated inguinal nerve fascicles
    tkPeritoneum    # delicate translucent peritoneal serosal membrane with fine capillaries
    tkSurgicalMesh  # knitted macroporous polypropylene surgical mesh with blue guide lines

  Rgb* = object
    r*, g*, b*: float32

  Material* = object
    base*: Rgb
    specPow*: float32
    specGain*: float32
    fresnel*: float32
    texAmp*: float32
    texFreq*: float32
    metallic*: float32
    emissive*: float32
    sss*: float32        # subsurface scatter wrap strength (0..1)
    bumpAmp*: float32    # analytic normal perturbation strength
    texKind*: TexKind
    texParam*: float32   # shader-specific param (coagulation, wound blend, etc.)
    warmEnv*: bool       # true = peritoneal warm crimson bounce, false = cool benchtop

  CamParams* = object
    eye*, target*, up*: Vec3
    right*, camUp*, fwd*: Vec3
    lightPos*: Vec3
    fovDeg*: float64
    width*, height*: int
    focal*, invFocal*, cx*, cy*: float64

  FrameBuffer* = object
    width*, height*: int
    rgb*: seq[byte]
    depth*: seq[float32]
    seg*: seq[byte]
    vNorms*: seq[Vec3]
    projU*, projV*, projZ*: seq[float64]
    opticsScratch*: OpticsScratch

const
  FillLightDir = vec3(0.2206, -0.6819, 0.7019) # normalized(0.22, -0.68, 0.70)

{.push inline, boundChecks: off, overflowChecks: off, rangeChecks: off.}

func rgb*(r, g, b: float32): Rgb = Rgb(r: r, g: g, b: b)

func lerpRgb*(a, b: Rgb, t: float32): Rgb =
  let u = clamp(t, 0.0'f32, 1.0'f32)
  let s = 1.0'f32 - u
  Rgb(r: a.r * s + b.r * u, g: a.g * s + b.g * u, b: a.b * s + b.b * u)

func toByte(x: float32): byte =
  if x <= 0.0'f32: 0'u8
  elif x >= 255.0'f32: 255'u8
  else: byte(x + 0.5'f32)

func toneMapByte(x: float32): byte =
  # Linear up to 196, smooth C1 filmic highlight rolloff above 196 -> preserves rich wet specular color
  if x <= 0.0'f32: 0'u8
  elif x <= 196.0'f32: byte(x + 0.5'f32)
  else:
    let over = x - 196.0'f32
    let mapped = 196.0'f32 + 59.0'f32 * (over / (over + 59.0'f32))
    if mapped >= 255.0'f32: 255'u8 else: byte(mapped + 0.5'f32)

func smoothstepf(e0, e1, x: float32): float32 =
  let t = clamp((x - e0) / (e1 - e0), 0.0'f32, 1.0'f32)
  t * t * (3.0'f32 - 2.0'f32 * t)

func makeTissueMat*(
  base: Rgb,
  specPow = 24.0'f32,
  specGain = 0.34'f32,
  fresnel = 0.16'f32,
  texAmp = 0.18'f32,
  texFreq = 220.0'f32,
  texKind = tkNone,
  bumpAmp = 0.22'f32,
  sss = 0.38'f32,
  texParam = 0.0'f32,
  warmEnv = true,
): Material =
  Material(
    base: base, specPow: specPow, specGain: specGain, fresnel: fresnel,
    texAmp: texAmp, texFreq: texFreq, metallic: 0.0'f32, emissive: 0.0'f32,
    sss: sss, bumpAmp: bumpAmp, texKind: texKind, texParam: texParam, warmEnv: warmEnv,
  )

func makeMetalMat*(
  base: Rgb,
  specPow = 44.0'f32,
  specGain = 0.58'f32,
  fresnel = 0.24'f32,
  emissive = 0.0'f32,
  texKind = tkBrushedMetal,
  bumpAmp = 0.10'f32,
  warmEnv = true,
): Material =
  Material(
    base: base, specPow: specPow, specGain: specGain, fresnel: fresnel,
    texAmp: 0.14'f32, texFreq: 260.0'f32, metallic: 0.72'f32, emissive: emissive,
    sss: 0.0'f32, bumpAmp: bumpAmp, texKind: texKind, texParam: 0.0'f32, warmEnv: warmEnv,
  )

func makeCam*(eye, target, up: Vec3, fovDeg: float64, width, height: int): CamParams =
  let fwd = normalized(target - eye, vec3(0.0, 1.0, 0.0))
  var right = cross(fwd, up)
  if norm(right) < 1e-6:
    right = cross(fwd, vec3(0.0, 1.0, 0.0))
  right = normalized(right, vec3(1.0, 0.0, 0.0))
  let camUp = cross(right, fwd)
  let focal = 0.5 * float64(height) / tan(degToRad(fovDeg) * 0.5)
  # coaxial endoscopic light slightly offset from lens axis (produces realistic parallax contact shadows)
  let lightPos = eye + camUp * 0.0105 + right * 0.0078
  CamParams(
    eye: eye, target: target, up: up,
    right: right, camUp: camUp, fwd: fwd, lightPos: lightPos,
    fovDeg: fovDeg, width: width, height: height,
    focal: focal, invFocal: 1.0 / max(focal, 1e-6),
    cx: 0.5 * float64(width), cy: 0.5 * float64(height),
  )

func projectPoint*(cam: CamParams, p: Vec3): (float64, float64, float64) =
  let rel = p - cam.eye
  let xc = dot(rel, cam.right)
  let yc = dot(rel, cam.camUp)
  let zc = dot(rel, cam.fwd)
  let invZ = 1.0 / max(zc, 1e-5)
  (cam.cx + cam.focal * xc * invZ, cam.cy - cam.focal * yc * invZ, zc)

func pixelRay*(cam: CamParams, px, py: int): Vec3 =
  let rx = (float64(px) + 0.5 - cam.cx) * cam.invFocal
  let ry = (cam.cy - (float64(py) + 0.5)) * cam.invFocal
  normalized(cam.fwd + cam.right * rx + cam.camUp * ry)

func fastSpecPow(x, n: float64): float32 =
  # Schlick squared rational specular lobe (5 FLOPs, zero libm pow)
  let d = 1.0 - x
  let q = x / (x + 0.5 * n * d + 1e-9)
  float32(q * q)

# Deterministic zero-trig 3D value noise with exact analytic gradient (8 integer hashes per octave)

func hash3f(ix, iy, iz: int32): float32 =
  var h = (cast[uint32](ix) * 374761393'u32) xor (cast[uint32](iy) * 668265263'u32) xor (cast[uint32](iz) * 2147483647'u32)
  h = (h xor (h shr 13)) * 1274126177'u32
  h = h xor (h shr 16)
  float32(h and 0xFFFF'u32) * (1.0'f32 / 65535.0'f32)

func hash2f(ix, iy: int32): float32 =
  var h = (cast[uint32](ix) * 374761393'u32) xor (cast[uint32](iy) * 668265263'u32)
  h = (h xor (h shr 13)) * 1274126177'u32
  h = h xor (h shr 16)
  float32(h and 0xFFFF'u32) * (1.0'f32 / 65535.0'f32)

func vnoise2(x, y: float32): float32 =
  let fx = floor(x); let fy = floor(y)
  let ix = int32(fx); let iy = int32(fy)
  let tx = x - fx; let ty = y - fy
  let ux = tx * tx * (3.0'f32 - 2.0'f32 * tx)
  let uy = ty * ty * (3.0'f32 - 2.0'f32 * ty)
  let a = hash2f(ix, iy)
  let b = hash2f(ix + 1, iy)
  let c = hash2f(ix, iy + 1)
  let d = hash2f(ix + 1, iy + 1)
  let ab = a + (b - a) * ux
  let cd = c + (d - c) * ux
  ab + (cd - ab) * uy

func vnoise3Grad(x, y, z: float32): tuple[v, gx, gy, gz: float32] =
  let fx = floor(x); let fy = floor(y); let fz = floor(z)
  let ix = int32(fx); let iy = int32(fy); let iz = int32(fz)
  let tx = x - fx; let ty = y - fy; let tz = z - fz
  let ux = tx * tx * (3.0'f32 - 2.0'f32 * tx)
  let uy = ty * ty * (3.0'f32 - 2.0'f32 * ty)
  let uz = tz * tz * (3.0'f32 - 2.0'f32 * tz)
  let dux = 6.0'f32 * tx * (1.0'f32 - tx)
  let duy = 6.0'f32 * ty * (1.0'f32 - ty)
  let duz = 6.0'f32 * tz * (1.0'f32 - tz)

  let c000 = hash3f(ix, iy, iz)
  let c100 = hash3f(ix + 1, iy, iz)
  let c010 = hash3f(ix, iy + 1, iz)
  let c110 = hash3f(ix + 1, iy + 1, iz)
  let c001 = hash3f(ix, iy, iz + 1)
  let c101 = hash3f(ix + 1, iy, iz + 1)
  let c011 = hash3f(ix, iy + 1, iz + 1)
  let c111 = hash3f(ix + 1, iy + 1, iz + 1)

  let k0 = c000
  let k1 = c100 - c000
  let k2 = c010 - c000
  let k3 = c001 - c000
  let k4 = c000 - c100 - c010 + c110
  let k5 = c000 - c010 - c001 + c011
  let k6 = c000 - c100 - c001 + c101
  let k7 = -c000 + c100 + c010 + c001 - c110 - c011 - c101 + c111

  let uxy = ux * uy; let uyz = uy * uz; let uzx = uz * ux
  result.v = k0 + k1 * ux + k2 * uy + k3 * uz + k4 * uxy + k5 * uyz + k6 * uzx + k7 * uxy * uz
  result.gx = dux * (k1 + k4 * uy + k6 * uz + k7 * uyz)
  result.gy = duy * (k2 + k5 * uz + k4 * ux + k7 * uzx)
  result.gz = duz * (k3 + k6 * ux + k5 * uy + k7 * uxy)

func fastCos01(t: float32): float32 =
  # Fast C1 periodic cosine approximation for t in cycles (period = 1.0, range [-1, 1])
  let x = (t - floor(t)) * 2.0'f32 - 1.0'f32 # [-1, 1]
  let ax = abs(x)
  let u = ax * ax * (3.0'f32 - 2.0'f32 * ax)
  2.0'f32 * u - 1.0'f32

func fastSin01(t: float32): float32 =
  fastCos01(t - 0.25'f32)

func ridgeThin(v: float32): float32 =
  # Crisp, hair-thin branching micro-capillaries along the 0.5 isosurface of domain-warped noise
  let r = 1.0'f32 - abs(2.0'f32 * v - 1.0'f32)
  let r2 = r * r
  let r4 = r2 * r2
  r4 * r4

func ridgeMed(v: float32): float32 =
  let r = 1.0'f32 - abs(2.0'f32 * v - 1.0'f32)
  let r2 = r * r
  r2 * r2

# Orthonormal irrational-angle 3D domain rotations eliminate cubic-lattice grid alignment completely
func rotOct1(x, y, z: float32): tuple[x, y, z: float32] =
  (0.80'f32 * x - 0.60'f32 * y,
   0.48'f32 * x + 0.64'f32 * y - 0.60'f32 * z,
   0.36'f32 * x + 0.48'f32 * y + 0.80'f32 * z)

func rotOct2(x, y, z: float32): tuple[x, y, z: float32] =
  (0.36'f32 * x + 0.48'f32 * y - 0.80'f32 * z,
   -0.80'f32 * x + 0.60'f32 * y,
   0.48'f32 * x + 0.64'f32 * y + 0.60'f32 * z)

# Map gradient from rotated noise space back into world space (transpose of orthonormal rotOct1/2)
func unrotGrad1(gx, gy, gz: float32): tuple[x, y, z: float32] =
  (0.80'f32 * gx + 0.48'f32 * gy + 0.36'f32 * gz,
   -0.60'f32 * gx + 0.64'f32 * gy + 0.48'f32 * gz,
   -0.60'f32 * gy + 0.80'f32 * gz)

func unrotGrad2(gx, gy, gz: float32): tuple[x, y, z: float32] =
  (0.36'f32 * gx - 0.80'f32 * gy + 0.48'f32 * gz,
   0.48'f32 * gx + 0.60'f32 * gy + 0.64'f32 * gz,
   -0.80'f32 * gx + 0.60'f32 * gz)

# Domain-rotated 3D value-noise octaves with automatic pixel-footprint LOD & world-space gradient

func sampleOct1(x, y, z, freq, pixWorld: float32, minLod = 0.14'f32): tuple[v, gx, gy, gz, lod: float32] =
  let lod = clamp(1.35'f32 - freq * pixWorld * 1.9'f32, minLod, 1.0'f32)
  if lod <= 0.02'f32: return (0.5'f32, 0.0'f32, 0.0'f32, 0.0'f32, 0.0'f32)
  let p = rotOct1(x, y, z)
  let n = vnoise3Grad(p.x, p.y, p.z)
  let g = unrotGrad1(n.gx, n.gy, n.gz)
  (n.v, g.x, g.y, g.z, lod)

func sampleOct2(x, y, z, freq, pixWorld: float32): tuple[v, gx, gy, gz, lod: float32] =
  let lod = clamp(1.35'f32 - freq * pixWorld * 2.0'f32, 0.0'f32, 1.0'f32)
  if lod <= 0.02'f32: return (0.5'f32, 0.0'f32, 0.0'f32, 0.0'f32, 0.0'f32)
  let p = rotOct2(x, y, z)
  let n = vnoise3Grad(p.x, p.y, p.z)
  let g = unrotGrad2(n.gx, n.gy, n.gz)
  (n.v, g.x, g.y, g.z, lod)

func perturbNormal(n: Vec3, gx, gy, gz, strength: float32): Vec3 =
  if strength <= 1e-5'f32: return n
  let g = vec3(float64(gx), float64(gy), float64(gz))
  let gTan = g - n * dot(g, n)
  normalized(n - gTan * float64(strength), n)

func shadeEndoscopic*(
  cam: CamParams,
  worldP, restP, nIn: Vec3,
  mat: Material,
  cylU: float32 = 0.0'f32,
  cylCPhi: float32 = 1.0'f32,
  cylSPhi: float32 = 0.0'f32,
  cylAxis: Vec3 = Vec3Zero,
): Rgb =
  let toEye = cam.eye - worldP
  let eyeDist = max(norm(toEye), 1e-6)
  let viewDir = toEye / eyeDist

  let toLight = cam.lightPos - worldP
  let lDist = max(norm(toLight), 1e-6)
  let lDir = toLight / lDist

  var n = nIn
  if dot(n, viewDir) < 0.0:
    n = -n

  # Automatic procedural LOD factor (prevents aliasing at 64x64 / far views, crisps up in wrist cams)
  let pixWorld = float32(eyeDist * cam.invFocal)

  var base = mat.base
  var specGain = mat.specGain
  var specPow = mat.specPow
  var fresnel = mat.fresnel
  var sss = mat.sss
  var gx = 0.0'f32; var gy = 0.0'f32; var gz = 0.0'f32
  var bumpStrength = mat.bumpAmp

  let rx = float32(restP.x)
  let ry = float32(restP.y)
  let rz = float32(restP.z)
  let fBase = mat.texFreq

  case mat.texKind
  of tkNone:
    bumpStrength = 0.0'f32

  of tkLiver:
    # Hepatic parenchyma: rich burgundy-mahogany with fine 1-2 mm lobular speckling & wet Glisson's capsule
    let f1 = fBase * 0.90'f32; let f2 = fBase * 2.15'f32
    let o1 = sampleOct1(rx * f1, ry * f1, rz * f1, f1, pixWorld, 0.12'f32)
    let o2 = sampleOct2(rx * f2 + o1.v * 0.75'f32, ry * f2 - o1.v * 0.65'f32, rz * f2 + 2.3'f32, f2, pixWorld)

    let mottle = smoothstepf(0.18'f32, 0.84'f32, o1.v * 0.55'f32 + o2.v * 0.45'f32)
    let darkLob = rgb(base.r * 0.74'f32, base.g * 0.66'f32, base.b * 0.76'f32)
    let warmLob = rgb(min(255.0'f32, base.r * 1.14'f32), min(255.0'f32, base.g * 1.18'f32), min(255.0'f32, base.b * 1.04'f32))
    base = lerpRgb(darkLob, warmLob, mottle)
    base = lerpRgb(base, rgb(164, 72, 70), 0.26'f32 * ridgeThin(o2.v) * o2.lod)
    base = lerpRgb(base, rgb(68, 18, 26), 0.44'f32 * ridgeThin(o1.v * 0.72'f32 + o2.v * 0.28'f32) * o1.lod)
    specGain *= (0.86'f32 + 0.34'f32 * o2.v)

    gx = o1.gx * 0.35'f32 * o1.lod + o2.gx * 0.72'f32 * o2.lod
    gy = o1.gy * 0.35'f32 * o1.lod + o2.gy * 0.72'f32 * o2.lod
    gz = o1.gz * 0.35'f32 * o1.lod + o2.gz * 0.72'f32 * o2.lod

  of tkGallbladder:
    # Translucent biliary serosa: isotropic olive-emerald marbling + hair-thin branching crimson capillaries
    let f1 = fBase * 0.72'f32; let f2 = fBase * 1.65'f32
    let o1 = sampleOct1(rx * f1 + 1.1'f32, ry * f1 - 0.7'f32, rz * f1 + 2.4'f32, f1, pixWorld, 0.15'f32)
    let w1 = o1.v - 0.5'f32
    let o2 = sampleOct2(rx * f2 + w1 * 1.35'f32, ry * f2 + o1.gx * 0.45'f32, rz * f2 - w1 * 1.25'f32 + 4.1'f32, f2, pixWorld)

    let marble = smoothstepf(0.18'f32, 0.82'f32, o1.v * 0.70'f32 + o2.v * 0.30'f32)
    let deepBile = rgb(base.r * 0.64'f32, base.g * 0.78'f32, base.b * 0.82'f32)
    let ochreSerosa = rgb(min(255.0'f32, base.r * 1.38'f32), min(255.0'f32, base.g * 1.12'f32), base.b * 0.82'f32)
    base = lerpRgb(deepBile, ochreSerosa, marble)

    let cap = ridgeThin(o2.v) * o2.lod
    base = lerpRgb(base, rgb(148, 36, 44), 0.62'f32 * cap)
    specGain *= (0.88'f32 + 0.40'f32 * cap + 0.16'f32 * o2.v)

    let w2 = (0.55'f32 + 0.45'f32 * cap) * o2.lod
    gx = o1.gx * 0.42'f32 * o1.lod + o2.gx * w2
    gy = o1.gy * 0.42'f32 * o1.lod + o2.gy * w2
    gz = o1.gz * 0.42'f32 * o1.lod + o2.gz * w2

  of tkBowel:
    # Haustral rose-salmon cecum / colon wall + delicate branching mesenteric venules
    let f1 = fBase * 0.68'f32; let f2 = fBase * 1.55'f32
    let o1 = sampleOct1(rx * f1, ry * f1, rz * f1, f1, pixWorld, 0.14'f32)
    let w1 = o1.v - 0.5'f32
    let o2 = sampleOct2(rx * f2 + w1 * 1.45'f32, ry * f2 - w1 * 1.20'f32 + 2.3'f32, rz * f2 + o1.gy * 0.40'f32, f2, pixWorld)

    let haustra = 0.5'f32 + 0.5'f32 * fastCos01(rx * 48.0'f32 + o1.v * 0.35'f32)
    let tone = clamp(o1.v * 0.58'f32 + haustra * 0.24'f32 + o2.v * 0.18'f32, 0.0'f32, 1.0'f32)
    let roseDeep = rgb(base.r * 0.82'f32, base.g * 0.70'f32, base.b * 0.74'f32)
    let peachLight = rgb(min(255.0'f32, base.r * 1.12'f32), min(255.0'f32, base.g * 1.15'f32), min(255.0'f32, base.b * 1.08'f32))
    base = lerpRgb(roseDeep, peachLight, tone)
    base = lerpRgb(base, rgb(164, 32, 46), 0.54'f32 * ridgeThin(o2.v) * o2.lod)

    gx = o1.gx * 0.45'f32 * o1.lod + o2.gx * 0.52'f32 * o2.lod + fastSin01(rx * 48.0'f32) * 0.18'f32 * o1.lod
    gy = o1.gy * 0.45'f32 * o1.lod + o2.gy * 0.52'f32 * o2.lod
    gz = o1.gz * 0.45'f32 * o1.lod + o2.gz * 0.52'f32 * o2.lod

  of tkAppendix:
    # Acutely inflamed hyperemic appendix: erythematous mottling, engorged fine vessels, pale fibrin flecks
    let f1 = fBase * 0.78'f32; let f2 = fBase * 1.75'f32
    let o1 = sampleOct1(rx * f1 + 2.1'f32, ry * f1 - 1.3'f32, rz * f1, f1, pixWorld, 0.15'f32)
    let w1 = o1.v - 0.5'f32
    let o2 = sampleOct2(rx * f2 + w1 * 1.35'f32, ry * f2 - w1 * 1.25'f32, rz * f2 + 3.1'f32, f2, pixWorld)

    let hyper = smoothstepf(0.18'f32, 0.82'f32, o1.v * 0.65'f32 + o2.v * 0.35'f32)
    let darkInflam = rgb(base.r * 0.74'f32, base.g * 0.50'f32, base.b * 0.58'f32)
    let brightEryth = rgb(min(255.0'f32, base.r * 1.10'f32), min(255.0'f32, base.g * 1.20'f32), min(255.0'f32, base.b * 1.08'f32))
    base = lerpRgb(darkInflam, brightEryth, hyper)
    base = lerpRgb(base, rgb(120, 14, 24), 0.66'f32 * ridgeThin(o2.v) * o2.lod)
    base = lerpRgb(base, rgb(232, 214, 178), 0.38'f32 * smoothstepf(0.76'f32, 0.90'f32, o1.v * 0.60'f32 + o2.v * 0.40'f32) * o2.lod)

    gx = o1.gx * 0.45'f32 * o1.lod + o2.gx * 0.62'f32 * o2.lod
    gy = o1.gy * 0.45'f32 * o1.lod + o2.gy * 0.62'f32 * o2.lod
    gz = o1.gz * 0.45'f32 * o1.lod + o2.gz * 0.62'f32 * o2.lod

  of tkFat:
    # Tightly packed creamy-golden laparoscopic adipose lobules + soft pink connective septa & micro-capillaries
    let f1 = fBase * 1.32'f32; let f2 = fBase * 2.45'f32
    let o1 = sampleOct1(rx * f1, ry * f1, rz * f1, f1, pixWorld, 0.16'f32)
    let o2 = sampleOct2(rx * f2 + (o1.v - 0.5'f32) * 0.85'f32 + 5.2'f32, ry * f2 - 3.4'f32, rz * f2 + 1.7'f32, f2, pixWorld)

    let globule = smoothstepf(0.24'f32, 0.70'f32, o1.v * 0.58'f32 + o2.v * 0.42'f32)
    let fatDomeCol = rgb(min(255.0'f32, base.r * 1.14'f32), min(255.0'f32, base.g * 1.15'f32), min(255.0'f32, base.b * 1.12'f32))
    base = lerpRgb(rgb(168, 108, 76), fatDomeCol, globule)
    base = lerpRgb(base, rgb(176, 40, 48), 0.58'f32 * ridgeThin(o2.v) * (1.0'f32 - 0.45'f32 * globule) * o2.lod)
    specGain *= (0.65'f32 + 0.85'f32 * globule)

    gx = o1.gx * 0.95'f32 * o1.lod + o2.gx * 0.80'f32 * o2.lod
    gy = o1.gy * 0.95'f32 * o1.lod + o2.gy * 0.80'f32 * o2.lod
    gz = o1.gz * 0.95'f32 * o1.lod + o2.gz * 0.80'f32 * o2.lod

  of tkVessel:
    # Tubular ducts & arteries: organic longitudinal adventitia, faint fibromuscular texture & thermal eschar
    let f1 = fBase * 1.25'f32
    let o1 = sampleOct1(rx * f1, ry * f1, rz * f1, f1, pixWorld, 0.0'f32)
    let lodFine = clamp(1.30'f32 - 420.0'f32 * pixWorld * 2.1'f32, 0.0'f32, 1.0'f32)
    let longStria = (vnoise2(cylCPhi * 8.0'f32 + cylSPhi * 8.0'f32, cylU * 110.0'f32) - 0.5'f32) * lodFine
    let ring = fastCos01(cylU * 260.0'f32 + o1.v * 0.35'f32) * 0.07'f32 * lodFine

    let coag = clamp(mat.texParam, 0.0'f32, 1.0'f32)
    let modv = 1.0'f32 + mat.texAmp * ((o1.v - 0.5'f32) * 0.95'f32 + longStria * 0.65'f32 + ring)
    base = rgb(base.r * modv, base.g * modv, base.b * modv)
    if coag > 0.05'f32:
      base = lerpRgb(base, rgb(74, 52, 40), 0.60'f32 * smoothstepf(0.42'f32, 0.82'f32, o1.v) * coag)
      specGain *= (1.0'f32 - 0.70'f32 * coag)
      bumpStrength *= (1.0'f32 + 1.40'f32 * coag)
      sss *= (1.0'f32 - 0.82'f32 * coag)

    gx = o1.gx * 0.60'f32 * o1.lod + float32(n.y) * longStria * 0.35'f32
    gy = o1.gy * 0.60'f32 * o1.lod - float32(n.x) * longStria * 0.35'f32
    gz = o1.gz * 0.60'f32 * o1.lod

  of tkSkinLip:
    # Suturing skin/dermal pad: fine isotropic skin-pore micro-grain -> moist fibrous crimson wound margin
    let wound = clamp(mat.texParam, 0.0'f32, 1.0'f32)
    let f1 = fBase * 0.72'f32; let f2 = fBase * 2.10'f32
    let o1 = sampleOct1(rx * f1, ry * f1, rz * f1, f1, pixWorld, 0.14'f32)
    let o2 = sampleOct2(rx * f2, ry * f2, rz * f2 * (1.0'f32 - 0.55'f32 * wound), f2, pixWorld)

    let subMottle = (o1.v - 0.5'f32) * o1.lod
    let skinMod = 1.0'f32 + 0.14'f32 * subMottle + 0.11'f32 * (o2.v - 0.5'f32) * o2.lod
    let warmDrop = max(0.0'f32, -subMottle)
    var skinCol = rgb(base.r * skinMod, base.g * (skinMod - 0.025'f32 * warmDrop), base.b * (skinMod - 0.035'f32 * warmDrop))

    let porePit = smoothstepf(0.72'f32, 0.92'f32, o2.v) * (1.0'f32 - wound) * o2.lod
    skinCol = lerpRgb(skinCol, rgb(base.r * 0.80'f32, base.g * 0.74'f32, base.b * 0.76'f32), 0.32'f32 * porePit)
    if wound > 0.02'f32:
      skinCol = lerpRgb(skinCol, rgb(120, 24, 34), 0.48'f32 * wound * ridgeThin(o2.v) * o2.lod)
      specGain += 0.18'f32 * wound
      specPow += 14.0'f32 * wound
    base = skinCol

    let w2 = (0.62'f32 + 0.42'f32 * wound) * o2.lod
    gx = o1.gx * 0.30'f32 * o1.lod + o2.gx * w2
    gy = o1.gy * 0.30'f32 * o1.lod + o2.gy * w2
    gz = o1.gz * 0.30'f32 * o1.lod + o2.gz * w2

  of tkBraidedSuture:
    # Helical braided silk/Vicryl suture weave (seamless across phi via trig identities, zero atan2)
    let braidFreq = 950.0'f32
    let lodB = clamp(1.35'f32 - braidFreq * pixWorld * 1.9'f32, 0.0'f32, 1.0'f32)
    if lodB > 0.02'f32:
      let c2p = cylCPhi * cylCPhi - cylSPhi * cylSPhi
      let s2p = 2.0'f32 * cylCPhi * cylSPhi
      let cu = fastCos01(cylU * braidFreq)
      let su = fastSin01(cylU * braidFreq)
      let h1 = cu * c2p - su * s2p
      let h2 = cu * c2p + su * s2p
      let weave = max(h1, h2)
      let modv = 1.0'f32 + 0.24'f32 * weave * lodB
      base = rgb(base.r * modv, base.g * modv, base.b * modv)
      specGain *= (0.75'f32 + 0.55'f32 * max(0.0'f32, weave) * lodB)
      let slope = (h1 - h2) * 0.75'f32 * lodB
      gx = float32(cylAxis.x) * slope
      gy = float32(cylAxis.y) * slope
      gz = float32(cylAxis.z) * slope
    else:
      bumpStrength = 0.0'f32

  of tkBrushedMetal:
    # Sleek longitudinal brushed surgical stainless steel
    let lodM = clamp(1.40'f32 - 380.0'f32 * pixWorld * 1.8'f32, 0.0'f32, 1.0'f32)
    if lodM > 0.02'f32:
      let s2 = vnoise2(cylCPhi * 16.0'f32 + cylSPhi * 16.0'f32, cylU * 32.0'f32)
      let grain = (s2 - 0.5'f32) * lodM
      let modv = 1.0'f32 + 0.18'f32 * grain
      base = rgb(base.r * modv, base.g * modv, base.b * modv)
      specGain *= (0.90'f32 + 0.35'f32 * grain)
      gx = float32(n.y) * grain * 0.55'f32
      gy = float32(-n.x) * grain * 0.55'f32
      gz = grain * 0.25'f32
    else:
      bumpStrength = 0.0'f32

  of tkKnurledJaw:
    # Fine precision-milled surgical steel serrations (0.55 mm pitch, stronger on gripping face, sleek metal back)
    let teethFreq = 1800.0'f32
    let lodT = clamp(1.35'f32 - teethFreq * pixWorld * 1.9'f32, 0.0'f32, 1.0'f32)
    if lodT > 0.02'f32:
      let gripMask = 0.28'f32 + 0.72'f32 * smoothstepf(0.15'f32, 0.72'f32, abs(cylSPhi))
      let tooth = fastCos01(cylU * teethFreq)
      let toothSlope = fastSin01(cylU * teethFreq)
      let modv = 1.0'f32 + 0.13'f32 * tooth * gripMask * lodT
      base = rgb(base.r * modv, base.g * modv, base.b * modv)
      specGain *= (0.86'f32 + 0.30'f32 * max(0.0'f32, tooth) * gripMask * lodT)
      let sl = toothSlope * 0.65'f32 * gripMask * lodT
      gx = float32(cylAxis.x) * sl
      gy = float32(cylAxis.y) * sl
      gz = float32(cylAxis.z) * sl
    else:
      bumpStrength = 0.0'f32

  of tkMatteCollar:
    # Micro-stippled satin anodized / elastomer instrument sleeve
    let f1 = 540.0'f32
    let lodC = clamp(1.35'f32 - f1 * pixWorld * 2.0'f32, 0.0'f32, 1.0'f32)
    if lodC > 0.02'f32:
      let g = vnoise2(cylCPhi * 18.0'f32 + cylU * 380.0'f32, cylSPhi * 18.0'f32 - cylU * 380.0'f32) - 0.5'f32
      let modv = 1.0'f32 + 0.14'f32 * g * lodC
      base = rgb(base.r * modv, base.g * modv, base.b * modv)
      gx = float32(cylAxis.x) * g * 0.40'f32 * lodC
      gy = float32(cylAxis.y) * g * 0.40'f32 * lodC
      gz = float32(cylAxis.z) * g * 0.40'f32 * lodC
    else:
      bumpStrength = 0.0'f32

  of tkMuscleWall:
    # Striated abdominal wall / transversalis fascia: myofibril bands + glistening aponeurosis
    let
      f1 = fBase * 0.85'f32
      f2 = fBase * 1.90'f32
    let o1 = sampleOct1(rx * f1, ry * f1, rz * f1, f1, pixWorld, 0.14'f32)
    let o2 = sampleOct2(rx * f2 + o1.v * 0.65'f32, ry * f2, rz * f2 - o1.v * 0.55'f32 + 1.9'f32, f2, pixWorld)
    let stria = 0.5'f32 + 0.5'f32 * fastCos01((rx * 180.0'f32 + rz * 72.0'f32) + o1.v * 0.55'f32)
    let deepMusc = rgb(base.r * 0.78'f32, base.g * 0.68'f32, base.b * 0.72'f32)
    let fascSheen = rgb(min(255.0'f32, base.r * 1.18'f32), min(255.0'f32, base.g * 1.24'f32), min(255.0'f32, base.b * 1.22'f32))
    base = lerpRgb(deepMusc, fascSheen, clamp(o1.v * 0.50'f32 + stria * 0.34'f32 + o2.v * 0.16'f32, 0.0'f32, 1.0'f32))
    base = lerpRgb(base, rgb(228, 206, 204), 0.24'f32 * smoothstepf(0.68'f32, 0.88'f32, o1.v) * o1.lod)
    base = lerpRgb(base, rgb(146, 28, 38), 0.42'f32 * ridgeThin(o2.v) * o2.lod)
    specGain *= (0.85'f32 + 0.32'f32 * stria)
    let sl = fastSin01((rx * 180.0'f32 + rz * 72.0'f32) + o1.v * 0.55'f32) * 0.34'f32 * o1.lod
    gx = o1.gx * 0.40'f32 * o1.lod + o2.gx * 0.45'f32 * o2.lod + sl
    gy = o1.gy * 0.40'f32 * o1.lod + o2.gy * 0.45'f32 * o2.lod
    gz = o1.gz * 0.40'f32 * o1.lod + o2.gz * 0.45'f32 * o2.lod + sl * 0.40'f32

  of tkLigament:
    # Pearlescent ivory-white Cooper's ligament: tight longitudinal collagen sheen
    let f1 = fBase * 0.90'f32
    let o1 = sampleOct1(rx * f1, ry * f1, rz * f1, f1, pixWorld, 0.12'f32)
    let fib = 0.5'f32 + 0.5'f32 * fastCos01(rz * 320.0'f32 + o1.v * 0.40'f32)
    let ivory = rgb(min(255.0'f32, base.r * 1.06'f32), min(255.0'f32, base.g * 1.06'f32), min(255.0'f32, base.b * 1.04'f32))
    let shadeL = rgb(base.r * 0.84'f32, base.g * 0.82'f32, base.b * 0.80'f32)
    base = lerpRgb(shadeL, ivory, clamp(0.45'f32 * o1.v + 0.55'f32 * fib, 0.0'f32, 1.0'f32))
    specGain *= (0.90'f32 + 0.38'f32 * fib)
    gx = o1.gx * 0.25'f32 * o1.lod
    gy = o1.gy * 0.25'f32 * o1.lod
    gz = o1.gz * 0.25'f32 * o1.lod + fastSin01(rz * 320.0'f32 + o1.v * 0.40'f32) * 0.42'f32 * o1.lod

  of tkNerve:
    # Glistening pale-yellow myelinated inguinal nerve trunk with fine longitudinal epineurial bands
    let lodN = clamp(1.35'f32 - 360.0'f32 * pixWorld * 1.9'f32, 0.0'f32, 1.0'f32)
    let band = fastCos01(cylU * 140.0'f32 + cylCPhi * 2.0'f32) * 0.12'f32 * lodN
    let modv = 1.0'f32 + band
    base = rgb(min(255.0'f32, base.r * modv), min(255.0'f32, base.g * modv), min(255.0'f32, base.b * modv))
    specGain *= (0.95'f32 + 0.30'f32 * abs(band))
    gx = float32(n.y) * band * 0.40'f32
    gy = float32(-n.x) * band * 0.40'f32
    gz = 0.0'f32

  of tkPeritoneum:
    # Delicate translucent pink-rose peritoneal serosal sheet with fine branching micro-vessels
    let
      f1 = fBase * 0.85'f32
      f2 = fBase * 1.85'f32
    let o1 = sampleOct1(rx * f1 + 0.7'f32, ry * f1, rz * f1 - 1.2'f32, f1, pixWorld, 0.14'f32)
    let o2 = sampleOct2(rx * f2 + (o1.v - 0.5'f32) * 1.2'f32, ry * f2, rz * f2 - (o1.v - 0.5'f32) * 1.1'f32, f2, pixWorld)
    let cap = ridgeThin(o2.v) * o2.lod
    let paleSer = rgb(min(255.0'f32, base.r * 1.12'f32), min(255.0'f32, base.g * 1.16'f32), min(255.0'f32, base.b * 1.14'f32))
    let deepSer = rgb(base.r * 0.84'f32, base.g * 0.76'f32, base.b * 0.80'f32)
    base = lerpRgb(deepSer, paleSer, smoothstepf(0.20'f32, 0.80'f32, o1.v))
    base = lerpRgb(base, rgb(186, 36, 48), 0.58'f32 * cap)
    specGain *= (0.90'f32 + 0.35'f32 * cap)
    gx = o1.gx * 0.35'f32 * o1.lod + o2.gx * 0.40'f32 * o2.lod
    gy = o1.gy * 0.35'f32 * o1.lod + o2.gy * 0.40'f32 * o2.lod
    gz = o1.gz * 0.35'f32 * o1.lod + o2.gz * 0.40'f32 * o2.lod

  of tkSurgicalMesh:
    # Knitted polypropylene monofilament strand shading (alpha-cutout handled in drawClothMesh)
    let knit = 0.5'f32 + 0.5'f32 * fastCos01((rx + rz) * 820.0'f32)
    let modv = 0.88'f32 + 0.24'f32 * knit
    base = rgb(min(255.0'f32, base.r * modv), min(255.0'f32, base.g * modv), min(255.0'f32, base.b * modv))
    specGain *= (0.85'f32 + 0.45'f32 * knit)
    bumpStrength = 0.0'f32

  if bumpStrength > 1e-5'f32:
    n = perturbNormal(n, gx, gy, gz, bumpStrength)

  # Coaxial endoscopic headlamp inverse-square falloff (normalized around 85 mm working distance)
  let dRatio = lDist / 0.085
  let atten = clamp(1.22 / (0.34 + 0.66 * dRatio * dRatio), 0.34, 1.44)

  let rawNdotL = dot(n, lDir)
  let ndotl0 = max(0.0, rawNdotL)
  let ndotl1 = max(0.0, dot(n, FillLightDir))
  let ndotv = max(0.0, dot(n, viewDir))

  # Biologically authentic RGB wrap subsurface scattering (warm hemoglobin red scatter in shadow terminator)
  var diffR, diffG, diffB: float32
  if sss > 0.01'f32:
    let wR = float64(0.55'f32 * sss)
    let wG = float64(0.22'f32 * sss)
    let wB = float64(0.10'f32 * sss)
    let sR = clamp((rawNdotL + wR) / (1.0 + wR), 0.0, 1.0)
    let sG = clamp((rawNdotL + wG) / (1.0 + wG), 0.0, 1.0)
    let sB = clamp((rawNdotL + wB) / (1.0 + wB), 0.0, 1.0)
    # Soft cavity bounce tint (warm deep rose in abdomen, cool slate on bench)
    let ambR = if mat.warmEnv: 0.20'f32 else: 0.18'f32
    let ambG = if mat.warmEnv: 0.14'f32 else: 0.18'f32
    let ambB = if mat.warmEnv: 0.15'f32 else: 0.21'f32
    diffR = ambR + float32(0.76 * sR * atten + 0.16 * ndotl1)
    diffG = ambG + float32(0.74 * sG * atten + 0.16 * ndotl1)
    diffB = ambB + float32(0.72 * sB * atten + 0.18 * ndotl1)
  else:
    let dBase = float32(0.16 + 0.72 * ndotl0 * atten + 0.18 * ndotl1)
    diffR = dBase; diffG = dBase; diffB = dBase

  let hVec = normalized(lDir + viewDir)
  let ndoth = max(0.0, dot(n, hVec))
  let spec = specGain * fastSpecPow(ndoth, float64(specPow)) * float32(atten)
  let oneMinusV = 1.0 - ndotv
  let fres = fresnel * float32(oneMinusV * oneMinusV * oneMinusV * atten)

  let m = mat.metallic
  # Physically motivated PBR metallic energy conservation: metals trade flat diffuse for crisp env/specular contrast
  let diffMetalScale = 1.0'f32 - 0.42'f32 * m
  diffR *= diffMetalScale; diffG *= diffMetalScale; diffB *= diffMetalScale

  var envR = 0.0'f32; var envG = 0.0'f32; var envB = 0.0'f32
  if m > 0.1'f32:
    let refl = n * (2.0 * ndotv) - viewDir
    let upF = float32(clamp(0.5 + 0.5 * refl.z, 0.0, 1.0))
    let sharpBand = fastSpecPow(float64(upF), 8.0)
    let botCol = if mat.warmEnv: rgb(72, 26, 30) else: rgb(22, 28, 42)
    let midCol = if mat.warmEnv: rgb(118, 92, 98) else: rgb(72, 84, 102)
    let topCol = rgb(228, 236, 248)
    let envCol = if upF < 0.5'f32: lerpRgb(botCol, midCol, upF * 2.0'f32) else: lerpRgb(midCol, topCol, (upF - 0.5'f32) * 2.0'f32)
    let envGain = m * (0.28'f32 + 0.34'f32 * sharpBand) * float32(atten)
    # Tint reflection slightly by conductor base color (keeps colored collars vibrant while steel gleams silver)
    let tR = 0.45'f32 + 0.55'f32 * (base.r / 220.0'f32)
    let tG = 0.45'f32 + 0.55'f32 * (base.g / 220.0'f32)
    let tB = 0.45'f32 + 0.55'f32 * (base.b / 220.0'f32)
    envR = envCol.r * envGain * tR
    envG = envCol.g * envGain * tG
    envB = envCol.b * envGain * tB

  let specR = (1.0'f32 - m) * 255.0'f32 + m * (0.45'f32 * base.r + 145.0'f32)
  let specG = (1.0'f32 - m) * 248.0'f32 + m * (0.45'f32 * base.g + 148.0'f32)
  let specB = (1.0'f32 - m) * 240.0'f32 + m * (0.45'f32 * base.b + 152.0'f32)

  let em = mat.emissive
  let fresR = if mat.warmEnv: 242.0'f32 else: 228.0'f32
  let fresG = if mat.warmEnv: 228.0'f32 else: 232.0'f32
  let fresB = if mat.warmEnv: 224.0'f32 else: 242.0'f32

  Rgb(
    r: base.r * (diffR + em) + specR * spec + fresR * fres + envR,
    g: base.g * (diffG + em) + specG * spec + fresG * fres + envG,
    b: base.b * (diffB + em) + specB * spec + fresB * fres + envB,
  )

proc writePixel(fb: var FrameBuffer, idx: int, z: float32, c: Rgb, segId: byte) =
  fb.depth[idx] = z
  fb.seg[idx] = segId
  let off = idx * 3
  fb.rgb[off + 0] = toneMapByte(c.r)
  fb.rgb[off + 1] = toneMapByte(c.g)
  fb.rgb[off + 2] = toneMapByte(c.b)

proc blendPixel(fb: var FrameBuffer, idx: int, c: Rgb, alpha: float32) =
  let a = clamp(alpha, 0.0'f32, 1.0'f32)
  let inv = 1.0'f32 - a
  let off = idx * 3
  fb.rgb[off + 0] = toByte(float32(fb.rgb[off + 0]) * inv + c.r * a)
  fb.rgb[off + 1] = toByte(float32(fb.rgb[off + 1]) * inv + c.g * a)
  fb.rgb[off + 2] = toByte(float32(fb.rgb[off + 2]) * inv + c.b * a)

func edgeFn(ax, ay, bx, by, px, py: float64): float64 =
  (px - ax) * (by - ay) - (py - ay) * (bx - ax)

{.pop.}

# framebuffer lifecycle & zero-copy binary depth packing

proc ensureSize*(fb: var FrameBuffer, w, h: int) =
  let nPix = w * h
  fb.width = w; fb.height = h
  if fb.rgb.len != nPix * 3:
    fb.rgb.setLen(nPix * 3)
  if fb.depth.len != nPix:
    fb.depth.setLen(nPix)
  if fb.seg.len != nPix:
    fb.seg.setLen(nPix)

proc clearBackdrop*(fb: var FrameBuffer, baseRgb: Rgb, vignetteScale = 0.62'f32, cavityTexture = false) =
  let w = fb.width; let h = fb.height
  let halfW = 0.5'f32 * float32(w)
  let halfH = 0.5'f32 * float32(h)
  let invSx = 1.0'f32 / max(vignetteScale * float32(w), 1.0'f32)
  let invSy = 1.0'f32 / max(vignetteScale * float32(h), 1.0'f32)
  let invW = 1.0'f32 / max(float32(w), 1.0'f32)
  let invH = 1.0'f32 / max(float32(h), 1.0'f32)
  for py in 0 ..< h:
    let dy = (float32(py) - halfH) * invSy
    let dy2 = dy * dy
    let ny = float32(py) * invH * 5.2'f32
    let rowBase = py * w
    for px in 0 ..< w:
      let dx = (float32(px) - halfW) * invSx
      let r = sqrt(dx * dx + dy2)
      var glow = clamp(1.06'f32 - 0.66'f32 * r, 0.16'f32, 1.08'f32)
      if cavityTexture:
        # Fast smooth out-of-focus deep peritoneal cavity bokeh (zero lattice noise overhead)
        let nx = float32(px) * invW * 1.45'f32
        let w1 = fastCos01(nx * 1.15'f32 + ny * 0.22'f32) * fastCos01(ny * 0.28'f32 - nx * 0.65'f32)
        let w2 = fastCos01(nx * 2.35'f32 - ny * 0.41'f32 + 0.31'f32)
        glow *= (0.94'f32 + 0.22'f32 * w1 + 0.09'f32 * w2)
      let idx = rowBase + px
      fb.depth[idx] = FarDepth
      fb.seg[idx] = SegBackground
      let off = idx * 3
      fb.rgb[off + 0] = toByte(baseRgb.r * glow)
      fb.rgb[off + 1] = toByte(baseRgb.g * glow)
      fb.rgb[off + 2] = toByte(baseRgb.b * glow)

proc clearEmpty*(fb: var FrameBuffer) =
  ## Fast Z/seg clear before opaque geometry when using late early-Z `fillPeritonealCavity`.
  let n = fb.width * fb.height
  for i in 0 ..< n:
    fb.depth[i] = FarDepth
    fb.seg[i] = SegBackground

{.push boundChecks: off, overflowChecks: off, rangeChecks: off.}

proc fillPeritonealCavity*(
  fb: var FrameBuffer,
  cam: CamParams,
  center: Vec3,
  radii: Vec3 = vec3(0.168, 0.148, 0.114),
) =
  ## Analytic 3D ray-cast wet CO2 pneumoperitoneum cavity dome, shading ONLY pixels still at
  ## `FarDepth` after opaque geometry (zero wasted overdraw, bit-identical output!).
  let w = fb.width; let h = fb.height
  let invRx = 1.0 / max(radii.x, 0.02)
  let invRy = 1.0 / max(radii.y, 0.02)
  let invRz = 1.0 / max(radii.z, 0.02)
  let invRx2 = invRx * invRx
  let invRy2 = invRy * invRy
  let invRz2 = invRz * invRz
  let relE = cam.eye - center
  let ex = relE.x * invRx; let ey = relE.y * invRy; let ez = relE.z * invRz
  let c0 = min(ex * ex + ey * ey + ez * ez - 1.0, -0.02)

  for py in 0 ..< h:
    let ry = (cam.cy - (float64(py) + 0.5)) * cam.invFocal
    let rowBase = py * w
    for px in 0 ..< w:
      let idx = rowBase + px
      if fb.depth[idx] < FarDepth * 0.5'f32: continue
      let rx = (float64(px) + 0.5 - cam.cx) * cam.invFocal
      let rd = normalized(cam.fwd + cam.right * rx + cam.camUp * ry)
      let dx = rd.x * invRx; let dy = rd.y * invRy; let dz = rd.z * invRz
      let a = dx * dx + dy * dy + dz * dz
      let b = ex * dx + ey * dy + ez * dz
      let disc = max(0.0, b * b - a * c0)
      let t = max(0.015, (-b + sqrt(disc)) / max(a, 1e-12))
      let wp = cam.eye + rd * t
      let relW = wp - center
      let nRaw = vec3(-relW.x * invRx2, -relW.y * invRy2, -relW.z * invRz2)
      let nBase = normalized(nRaw, -rd)

      let wpx = float32(wp.x); let wpy = float32(wp.y); let wpz = float32(wp.z)
      let fold1 = fastCos01(wpx * 44.0'f32 + wpz * 26.0'f32)
      let fold2 = fastCos01(wpy * 48.0'f32 - wpx * 32.0'f32 + wpz * 20.0'f32)
      let rib = fastCos01(wpz * 112.0'f32 + fold1 * 0.45'f32)
      let micro = 0.5'f32 + 0.5'f32 * fastCos01(wpx * 96.0'f32 + wpy * 88.0'f32 - wpz * 74.0'f32)

      let n = normalized(nBase + vec3(
        float64(fold1 * 0.14'f32 + fold2 * 0.08'f32),
        float64(fold2 * 0.10'f32),
        float64(rib * 0.14'f32 - fold1 * 0.08'f32),
      ), nBase)

      let zFrac = clamp(float32(relW.z * invRz) * 0.5'f32 + 0.5'f32, 0.0'f32, 1.0'f32)
      let backFrac = clamp(float32(relW.y * invRy) * 0.5'f32 + 0.5'f32, 0.0'f32, 1.0'f32)
      var col = lerpRgb(rgb(92, 34, 42), rgb(156, 68, 76), zFrac)
      let flank = clamp(abs(float32(relW.x * invRx)) * (1.0'f32 - 0.65'f32 * zFrac), 0.0'f32, 1.0'f32)
      col = lerpRgb(col, rgb(146, 94, 68), 0.30'f32 * flank * (0.5'f32 + 0.5'f32 * fold2))
      let stria = (0.5'f32 + 0.5'f32 * rib) * zFrac
      col = lerpRgb(col, rgb(182, 114, 116), 0.18'f32 * stria)
      col = lerpRgb(col, rgb(col.r * 0.72'f32, col.g * 0.52'f32, col.b * 0.58'f32), 0.34'f32 * backFrac + 0.16'f32 * micro)

      let toL = cam.lightPos - wp
      let distL = max(norm(toL), 0.01)
      let lDir = toL / distL
      let vDir = -rd
      let ndotl = max(0.0, dot(n, lDir))
      let wrapD = float32(0.28 + 0.72 * ndotl)
      let halfV = normalized(lDir + vDir, n)
      let spec = fastSpecPow(max(0.0, dot(n, halfV)), 26.0) * 0.24'f32
      let f1 = float32(clamp(1.0 - max(0.0, dot(n, vDir)), 0.0, 1.0))
      let fres = (f1 * f1 * f1) * 0.12'f32
      let att = float32(clamp(0.92 / (0.26 + 34.0 * distL * distL), 0.14, 0.94))

      fb.depth[idx] = float32(t * dot(rd, cam.fwd))
      fb.seg[idx] = SegBackground
      let off = idx * 3
      fb.rgb[off + 0] = toneMapByte((col.r * wrapD + 255.0'f32 * spec + 188.0'f32 * fres) * att)
      fb.rgb[off + 1] = toneMapByte((col.g * wrapD + 240.0'f32 * spec + 132.0'f32 * fres) * att)
      fb.rgb[off + 2] = toneMapByte((col.b * wrapD + 232.0'f32 * spec + 136.0'f32 * fres) * att)

proc drawStaticVisMesh*(
  fb: var FrameBuffer,
  cam: CamParams,
  mesh: StaticVisMesh,
  mats: openArray[Material],
  segId: byte = SegBackground,
  offset: Vec3 = Vec3Zero,
) =
  ## Fast Z-buffered rasterizer for precomputed surrounding anatomical viscera & cavity skirts.
  let nv = mesh.pos.len
  if nv == 0 or mesh.tris.len == 0: return

  fb.projU.setLen(nv); fb.projV.setLen(nv); fb.projZ.setLen(nv)
  for i in 0 ..< nv:
    let (u, v, z) = cam.projectPoint(mesh.pos[i] + offset)
    fb.projU[i] = u; fb.projV[i] = v; fb.projZ[i] = z

  let w = fb.width; let h = fb.height
  for tri in mesh.tris:
    let (i0, i1, i2) = (tri.idx[0], tri.idx[1], tri.idx[2])
    let (z0, z1, z2) = (fb.projZ[i0], fb.projZ[i1], fb.projZ[i2])
    if z0 <= NearPlane or z1 <= NearPlane or z2 <= NearPlane: continue

    let (p0, p1, p2) = (mesh.pos[i0] + offset, mesh.pos[i1] + offset, mesh.pos[i2] + offset)
    let faceN = cross(p1 - p0, p2 - p0)
    let fn2 = norm2(faceN)
    if fn2 < 1e-22: continue
    let cent = (p0 + p1 + p2) * (1.0 / 3.0)
    let viewV = cam.eye - cent
    let ndv = dot(faceN, viewV)
    if ndv < 0.0 and ndv * ndv > 0.0144 * fn2 * norm2(viewV): continue

    let (u0, v0) = (fb.projU[i0], fb.projV[i0])
    let (u1, v1) = (fb.projU[i1], fb.projV[i1])
    let (u2, v2) = (fb.projU[i2], fb.projV[i2])
    let area = edgeFn(u0, v0, u1, v1, u2, v2)
    if abs(area) < 1e-5: continue
    let invArea = 1.0 / area

    let xMin = max(0, int(floor(min3(u0, u1, u2))))
    let xMax = min(w - 1, int(ceil(max3(u0, u1, u2))))
    let yMin = max(0, int(floor(min3(v0, v1, v2))))
    let yMax = min(h - 1, int(ceil(max3(v0, v1, v2))))
    if xMin > xMax or yMin > yMax: continue

    var mat = mats[clamp(int(tri.matIdx), 0, mats.high)]
    if w <= 96 and segId == SegBackground:
      mat.bumpAmp = 0.0'f32
      mat.texKind = tkNone
    let (iz0, iz1, iz2) = (1.0 / z0, 1.0 / z1, 1.0 / z2)
    let (n0, n1, n2) = (mesh.norms[i0], mesh.norms[i1], mesh.norms[i2])
    let (r0, r1, r2) = (mesh.restPos[i0], mesh.restPos[i1], mesh.restPos[i2])

    let ds0dx = (v2 - v1) * invArea
    let ds1dx = (v0 - v2) * invArea
    for py in yMin .. yMax:
      let yf = float64(py) + 0.5
      let rowBase = py * w
      let xf0 = float64(xMin) + 0.5
      var s0 = edgeFn(u1, v1, u2, v2, xf0, yf) * invArea
      var s1 = edgeFn(u2, v2, u0, v0, xf0, yf) * invArea
      for px in xMin .. xMax:
        let c0 = s0; let c1 = s1
        s0 += ds0dx; s1 += ds1dx
        if c0 < -1e-5 or c1 < -1e-5: continue
        let c2 = 1.0 - c0 - c1
        if c2 < -1e-5: continue

        let invZ = c0 * iz0 + c1 * iz1 + c2 * iz2
        if invZ <= 0.0: continue
        let z = 1.0 / invZ
        let idx = rowBase + px
        if float32(z) >= fb.depth[idx]: continue

        let w0 = c0 * iz0 * z
        let w1 = c1 * iz1 * z
        let w2 = 1.0 - w0 - w1
        let wp = p0 * w0 + p1 * w1 + p2 * w2
        let rp = r0 * w0 + r1 * w1 + r2 * w2
        var n = normalized(n0 * w0 + n1 * w1 + n2 * w2)
        if dot(n, cam.eye - wp) < 0.0: n = -n
        fb.writePixel(idx, float32(z), shadeEndoscopic(cam, wp, rp, n, mat), segId)

{.pop.}

proc applyOptics*(
  fb: var FrameBuffer,
  cam: CamParams,
  params: OpticsParams,
  smokeHazeBoost: float32 = 0.0'f32,
  warmCavity: bool = true,
  warpDepthSeg: bool = false,
  dynSplatter: float32 = 0.0'f32,
) =
  applyEndoscopicOptics(
    fb.rgb, fb.depth, fb.seg, fb.opticsScratch,
    fb.width, fb.height,
    cam.eye, cam.right, cam.camUp, cam.fwd, cam.lightPos,
    cam.focal, cam.invFocal, cam.cx, cam.cy, cam.fovDeg,
    params, smokeHazeBoost = smokeHazeBoost, warmCavity = warmCavity,
    warpDepthSeg = warpDepthSeg, dynSplatter = dynSplatter,
  )

proc packDepthBytes*(fb: FrameBuffer): seq[byte] =
  let nBytes = fb.depth.len * sizeof(float32)
  result = newSeqUninit[byte](nBytes)
  if nBytes > 0:
    copyMem(addr result[0], unsafeAddr fb.depth[0], nBytes)

proc appendFrame*(
  fb: FrameBuffer,
  includeDepthSeg: bool,
  outRgb, outDepth, outSeg: var seq[byte],
) =
  let baseRgb = outRgb.len
  outRgb.setLen(baseRgb + fb.rgb.len)
  if fb.rgb.len > 0:
    copyMem(addr outRgb[baseRgb], unsafeAddr fb.rgb[0], fb.rgb.len)
  if includeDepthSeg:
    let dBytes = fb.depth.len * sizeof(float32)
    let baseD = outDepth.len
    outDepth.setLen(baseD + dBytes)
    if dBytes > 0:
      copyMem(addr outDepth[baseD], unsafeAddr fb.depth[0], dBytes)
    let baseS = outSeg.len
    outSeg.setLen(baseS + fb.seg.len)
    if fb.seg.len > 0:
      copyMem(addr outSeg[baseS], unsafeAddr fb.seg[0], fb.seg.len)

proc parseCamSpec*(camSpecs: openArray[float64], offset, width, height: int): CamParams {.inline.} =
  makeCam(
    vec3(camSpecs[offset + 0], camSpecs[offset + 1], camSpecs[offset + 2]),
    vec3(camSpecs[offset + 3], camSpecs[offset + 4], camSpecs[offset + 5]),
    vec3(camSpecs[offset + 6], camSpecs[offset + 7], camSpecs[offset + 8]),
    camSpecs[offset + 9], width, height,
  )

# Z-buffered textured silicone surgical benchtop mat & metric grid (suturing)

proc drawFloorGrid*(fb: var FrameBuffer, cam: CamParams, floorZ: float64, halfExtent = 0.045, step = 0.010) =
  let w = fb.width; let h = fb.height
  let halfStep = step * 0.5
  for py in 0 ..< h:
    let ry = (cam.cy - (float64(py) + 0.5)) * cam.invFocal
    let rowBase = py * w
    for px in 0 ..< w:
      let rx = (float64(px) + 0.5 - cam.cx) * cam.invFocal
      let rd = normalized(cam.fwd + cam.right * rx + cam.camUp * ry)
      if rd.z >= -1e-6: continue
      let t = (floorZ - cam.eye.z) / rd.z
      if t <= NearPlane: continue
      let p = cam.eye + rd * t
      if abs(p.x) > halfExtent or abs(p.y) > halfExtent: continue
      let zCam = float32(dot(p - cam.eye, cam.fwd))
      let idx = rowBase + px
      if zCam >= fb.depth[idx]: continue

      # Anti-aliased major 10 mm metric grid + subtle 5 mm minor ticks + matte silicone grain
      let pixFoot = max(0.00025, t * cam.invFocal)
      let gx = abs(p.x - round(p.x / step) * step)
      let gy = abs(p.y - round(p.y / step) * step)
      let dMaj = min(gx, gy)
      let majW = max(0.00036, pixFoot * 0.65)
      let majAlpha = clamp(1.0 - (dMaj - majW * 0.4) / (majW * 0.9), 0.0, 1.0)

      let gx2 = abs(p.x - round(p.x / halfStep) * halfStep)
      let gy2 = abs(p.y - round(p.y / halfStep) * halfStep)
      let dMin = min(gx2, gy2)
      let minAlpha = clamp(1.0 - (dMin - majW * 0.25) / (majW * 0.7), 0.0, 1.0) * 0.26

      let lineMix = float32(max(majAlpha, minAlpha))
      let grain = (vnoise2(float32(p.x * 650.0), float32(p.y * 650.0)) - 0.5'f32) * 0.14'f32
      let dRatio = t / 0.095
      let radFall = clamp(1.0 - (p.x * p.x + p.y * p.y) / (halfExtent * halfExtent * 1.65), 0.42, 1.0)
      let att = float32(clamp(1.18 / (0.44 + 0.56 * dRatio * dRatio), 0.35, 1.18) * radFall)

      let matCol = rgb((23.0'f32 + 23.0'f32 * grain) * att, (29.0'f32 + 28.0'f32 * grain) * att, (40.0'f32 + 34.0'f32 * grain) * att)
      let lineCol = rgb(62.0'f32 * att, 78.0'f32 * att, 102.0'f32 * att)
      fb.writePixel(idx, zCam, lerpRgb(matCol, lineCol, lineMix), SegBackground)

# Smooth Phong Z-buffered FEM surface mesh rasterizer with rest-pose material coordinates

{.push boundChecks: off, overflowChecks: off, rangeChecks: off.}

proc drawFemMesh*(
  fb: var FrameBuffer,
  cam: CamParams,
  fem: var FemMesh,
  groupMats: openArray[Material],
  groupSegs: openArray[byte],
  innerWoundHighlight = false,
  woundMat: Material = makeTissueMat(rgb(185, 62, 68)),
  refreshSkin = true,
) =
  ## Renders the Loop-subdivided organic visual skin linearly bound to `fem` (zero allocs).
  if fem.pos.len == 0 or fem.surfTris.len == 0: return
  if refreshSkin or not fem.vis.built:
    fem.updateVisualSkin()
  let nv = fem.vis.nVerts
  if nv == 0 or fem.vis.tris.len == 0: return
  let hasBlood = fem.vis.bloodStain.len == nv
  let hasBile = fem.vis.bileStain.len == nv
  let hasTherm = fem.hasThermalDamage and fem.vis.thermalDamage.len == nv and fem.vis.temp.len == nv

  # 1. Area-weighted smooth per-vertex normals on the curved visual manifold (cached across multi-cam views!)
  if refreshSkin or fb.vNorms.len != nv:
    fb.vNorms.setLen(nv)
    for i in 0 ..< nv: fb.vNorms[i] = Vec3Zero
    for tri in fem.vis.tris:
      let (i0, i1, i2) = (tri.idx[0], tri.idx[1], tri.idx[2])
      let fn = cross(fem.vis.pos[i1] - fem.vis.pos[i0], fem.vis.pos[i2] - fem.vis.pos[i0])
      fb.vNorms[i0] += fn
      fb.vNorms[i1] += fn
      fb.vNorms[i2] += fn
    for i in 0 ..< nv:
      fb.vNorms[i] = normalized(fb.vNorms[i], vec3(0.0, 0.0, 1.0))

  # 2. Project all visual vertices once
  fb.projU.setLen(nv); fb.projV.setLen(nv); fb.projZ.setLen(nv)
  for i in 0 ..< nv:
    let (u, v, z) = cam.projectPoint(fem.vis.pos[i])
    fb.projU[i] = u; fb.projV[i] = v; fb.projZ[i] = z

  let w = fb.width; let h = fb.height
  for tri in fem.vis.tris:
    let (i0, i1, i2) = (tri.idx[0], tri.idx[1], tri.idx[2])
    let (z0, z1, z2) = (fb.projZ[i0], fb.projZ[i1], fb.projZ[i2])
    if z0 <= NearPlane or z1 <= NearPlane or z2 <= NearPlane: continue

    let (p0, p1, p2) = (fem.vis.pos[i0], fem.vis.pos[i1], fem.vis.pos[i2])
    let faceN = cross(p1 - p0, p2 - p0)
    let fn2 = norm2(faceN)
    if fn2 < 1e-22: continue
    let cent = (p0 + p1 + p2) * (1.0 / 3.0)
    let viewV = cam.eye - cent
    let ndv = dot(faceN, viewV)
    if ndv < 0.0 and ndv * ndv > 0.01 * fn2 * norm2(viewV): continue

    let (u0, v0) = (fb.projU[i0], fb.projV[i0])
    let (u1, v1) = (fb.projU[i1], fb.projV[i1])
    let (u2, v2) = (fb.projU[i2], fb.projV[i2])

    let area = edgeFn(u0, v0, u1, v1, u2, v2)
    if abs(area) < 1e-5: continue
    let invArea = 1.0 / area

    let xMin = max(0, int(floor(min3(u0, u1, u2))))
    let xMax = min(w - 1, int(ceil(max3(u0, u1, u2))))
    let yMin = max(0, int(floor(min3(v0, v1, v2))))
    let yMax = min(h - 1, int(ceil(max3(v0, v1, v2))))
    if xMin > xMax or yMin > yMax: continue

    let gid = clamp(int(tri.groupId), 0, groupMats.high)
    let baseMat = groupMats[gid]
    let segId = groupSegs[clamp(int(tri.groupId), 0, groupSegs.high)]
    let (iz0, iz1, iz2) = (1.0 / z0, 1.0 / z1, 1.0 / z2)
    let (n0, n1, n2) = (fb.vNorms[i0], fb.vNorms[i1], fb.vNorms[i2])
    let (r0, r1, r2) = (fem.vis.restPos[i0], fem.vis.restPos[i1], fem.vis.restPos[i2])
    let triBlood = hasBlood and (fem.vis.bloodStain[i0] + fem.vis.bloodStain[i1] + fem.vis.bloodStain[i2] > 0.01'f32)
    let triBile = hasBile and (fem.vis.bileStain[i0] + fem.vis.bileStain[i1] + fem.vis.bileStain[i2] > 0.01'f32)
    let triTherm = hasTherm and (
      fem.vis.thermalDamage[i0] + fem.vis.thermalDamage[i1] + fem.vis.thermalDamage[i2] > 0.02'f32 or
      fem.vis.temp[i0] > 105.0'f32 or fem.vis.temp[i1] > 105.0'f32 or fem.vis.temp[i2] > 105.0'f32
    )

    let ds0dx = (v2 - v1) * invArea
    let ds1dx = (v0 - v2) * invArea
    for py in yMin .. yMax:
      let yf = float64(py) + 0.5
      let rowBase = py * w
      let xf0 = float64(xMin) + 0.5
      var s0 = edgeFn(u1, v1, u2, v2, xf0, yf) * invArea
      var s1 = edgeFn(u2, v2, u0, v0, xf0, yf) * invArea
      for px in xMin .. xMax:
        let c0 = s0; let c1 = s1
        s0 += ds0dx; s1 += ds1dx
        if c0 < -1e-5 or c1 < -1e-5: continue
        let c2 = 1.0 - c0 - c1
        if c2 < -1e-5: continue

        let invZ = c0 * iz0 + c1 * iz1 + c2 * iz2
        if invZ <= 0.0: continue
        let z = 1.0 / invZ
        let idx = rowBase + px
        if float32(z) >= fb.depth[idx]: continue

        let w0 = c0 * iz0 * z
        let w1 = c1 * iz1 * z
        let w2 = 1.0 - w0 - w1
        let wp = p0 * w0 + p1 * w1 + p2 * w2
        let rp = r0 * w0 + r1 * w1 + r2 * w2
        let n = normalized(n0 * w0 + n1 * w1 + n2 * w2)
        var mat = baseMat
        if innerWoundHighlight:
          let ax = abs(rp.x)
          if ax < 0.0052:
            let blend = float32(clamp((0.0052 - ax) / 0.0022, 0.0, 1.0))
            let sBlend = blend * blend * (3.0'f32 - 2.0'f32 * blend)
            mat.base = lerpRgb(baseMat.base, woundMat.base, sBlend)
            mat.specGain = baseMat.specGain * (1.0'f32 - sBlend) + woundMat.specGain * sBlend
            mat.texParam = sBlend
        if triBlood:
          let bs = clamp(fem.vis.bloodStain[i0] * float32(w0) + fem.vis.bloodStain[i1] * float32(w1) + fem.vis.bloodStain[i2] * float32(w2), 0.0'f32, 1.0'f32)
          if bs > 0.01'f32:
            # Glossy wet hemoglobin crimson pooling film over tissue surface
            mat.base = lerpRgb(mat.base, rgb(92, 8, 14), 0.78'f32 * bs)
            mat.specGain = min(0.95'f32, mat.specGain + 0.42'f32 * bs)
            mat.specPow = min(72.0'f32, mat.specPow + 26.0'f32 * bs)
            mat.bumpAmp *= (1.0'f32 - 0.55'f32 * bs)
        if triBile:
          let bi = clamp(fem.vis.bileStain[i0] * float32(w0) + fem.vis.bileStain[i1] * float32(w1) + fem.vis.bileStain[i2] * float32(w2), 0.0'f32, 1.0'f32)
          if bi > 0.01'f32:
            mat.base = lerpRgb(mat.base, rgb(138, 152, 22), 0.72'f32 * bi)
            mat.specGain = min(0.90'f32, mat.specGain + 0.30'f32 * bi)
            mat.specPow = min(64.0'f32, mat.specPow + 18.0'f32 * bi)
        if triTherm:
          let td = clamp(fem.vis.thermalDamage[i0] * float32(w0) + fem.vis.thermalDamage[i1] * float32(w1) + fem.vis.thermalDamage[i2] * float32(w2), 0.0'f32, 1.0'f32)
          if td > 0.02'f32:
            # Blanching coagulum (0..0.45) -> brown desiccation (0.45..0.80) -> black carbon eschar (0.80..1.0)
            let burnCol =
              if td < 0.45'f32: lerpRgb(mat.base, rgb(224, 208, 188), td / 0.45'f32)
              elif td < 0.80'f32: lerpRgb(rgb(224, 208, 188), rgb(106, 62, 34), (td - 0.45'f32) / 0.35'f32)
              else: lerpRgb(rgb(106, 62, 34), rgb(24, 20, 18), (td - 0.80'f32) / 0.20'f32)
            mat.base = lerpRgb(mat.base, burnCol, clamp(td * 1.4'f32, 0.0'f32, 0.96'f32))
            mat.specGain *= (1.0'f32 - 0.65'f32 * td)
            mat.bumpAmp = min(0.55'f32, mat.bumpAmp + 0.22'f32 * td)
          let tp = fem.vis.temp[i0] * float32(w0) + fem.vis.temp[i1] * float32(w1) + fem.vis.temp[i2] * float32(w2)
          if tp > 105.0'f32:
            let glow = clamp((tp - 105.0'f32) / 95.0'f32, 0.0'f32, 1.0'f32)
            mat.base = lerpRgb(mat.base, rgb(255, 168, 52), 0.55'f32 * glow)
            mat.emissive = max(mat.emissive, 0.65'f32 * glow)
        fb.writePixel(idx, float32(z), shadeEndoscopic(cam, wp, rp, n, mat), segId)

{.pop.}

# Exact analytic 3D ray-capsule rasterizer with cylindrical material coords (near-plane clipped for wrist cams!)

{.push boundChecks: off, overflowChecks: off, rangeChecks: off.}

proc drawCapsule*(
  fb: var FrameBuffer,
  cam: CamParams,
  p0In, p1In: Vec3,
  radius: float64,
  mat0, mat1: Material,
  segId: byte,
  minPixelRadius = 0.65,
  uOffset = 0.0,
  refDir: Vec3 = Vec3Zero,
) =
  let z0Raw = dot(p0In - cam.eye, cam.fwd)
  let z1Raw = dot(p1In - cam.eye, cam.fwd)
  if z0Raw <= NearPlane and z1Raw <= NearPlane: return

  # clip segment against camera near plane so wrist-cam shafts extend cleanly off-frame
  var p0 = p0In; var p1 = p1In
  var uStart = 0.0; var uEnd = 1.0
  if z0Raw < NearPlane:
    let f = (NearPlane - z0Raw) / max(z1Raw - z0Raw, 1e-9)
    p0 = p0In + (p1In - p0In) * f
    uStart = f
  elif z1Raw < NearPlane:
    let f = (NearPlane - z1Raw) / max(z0Raw - z1Raw, 1e-9)
    p1 = p1In + (p0In - p1In) * f
    uEnd = 1.0 - f

  let (u0, v0, z0) = cam.projectPoint(p0)
  let (u1, v1, z1) = cam.projectPoint(p1)
  let zMid = 0.5 * (z0 + z1)
  let effRad = max(radius, (zMid * minPixelRadius) * cam.invFocal)
  let r0 = effRad * cam.focal / max(z0, NearPlane) + 1.5
  let r1 = effRad * cam.focal / max(z1, NearPlane) + 1.5

  let w = fb.width; let h = fb.height
  let xMin = max(0, int(floor(min(u0 - r0, u1 - r1))))
  let xMax = min(w - 1, int(ceil(max(u0 + r0, u1 + r1))))
  let yMin = max(0, int(floor(min(v0 - r0, v1 - r1))))
  let yMax = min(h - 1, int(ceil(max(v0 + r0, v1 + r1))))
  if xMin > xMax or yMin > yMax: return

  let segDx = u1 - u0; let segDy = v1 - v0
  let segL2 = segDx * segDx + segDy * segDy
  let dr = r1 - r0
  let zMinBound = float32(max(NearPlane, min(z0, z1) - effRad))

  let fullLen = norm(p1In - p0In)
  let ba = p1 - p0
  let oa = cam.eye - p0
  let baba = dot(ba, ba)
  let baoa = dot(ba, oa)
  let oaoa = dot(oa, oa)
  let r2 = effRad * effRad
  let invR = 1.0 / effRad
  let sameMat = (mat0.base.r == mat1.base.r and mat0.base.g == mat1.base.g and mat0.base.b == mat1.base.b and mat0.texParam == mat1.texParam)

  # Orthonormal cylindrical basis for seamless azimuthal material coordinates (tU, tV)
  let cylAx = normalized(p1In - p0In, vec3(0.0, 0.0, 1.0))
  let refV =
    if norm2(refDir) > 1e-6 and abs(dot(cylAx, normalized(refDir))) < 0.96: refDir
    elif abs(cylAx.z) < 0.9: vec3(0.0, 0.0, 1.0)
    else: vec3(1.0, 0.0, 0.0)
  let tU = normalized(cross(cylAx, refV), vec3(1.0, 0.0, 0.0))
  let tV = cross(cylAx, tU)
  let needCyl = mat0.texKind in {tkVessel, tkNerve, tkBraidedSuture, tkBrushedMetal, tkKnurledJaw, tkMatteCollar}

  for py in yMin .. yMax:
    let yf = float64(py) + 0.5
    let rowBase = py * w
    for px in xMin .. xMax:
      let idx = rowBase + px
      if zMinBound >= fb.depth[idx]: continue
      let xf = float64(px) + 0.5
      let qx = xf - u0; let qy = yf - v0
      let t2d = if segL2 > 1e-6: clamp((qx * segDx + qy * segDy) / segL2, 0.0, 1.0) else: 0.0
      let rLoc = r0 + dr * t2d
      let ex = qx - t2d * segDx; let ey = qy - t2d * segDy
      if ex * ex + ey * ey > rLoc * rLoc: continue

      let rd = cam.pixelRay(px, py)
      var tHit = -1.0
      var uAlong = 0.0

      if baba > 1e-16:
        let bard = dot(ba, rd)
        let rdoa = dot(rd, oa)
        let a = baba - bard * bard
        let b = baba * rdoa - baoa * bard
        let c = baba * oaoa - baoa * baoa - r2 * baba
        let disc = b * b - a * c
        if disc >= 0.0:
          let sq = sqrt(disc)
          let tCyl = if abs(a) > 1e-16: (-b - sq) / a else: -1.0
          let y = baoa + tCyl * bard
          if y > 0.0 and y < baba and tCyl > NearPlane:
            tHit = tCyl
            uAlong = y / baba
          else:
            let oc = if y <= 0.0: oa else: cam.eye - p1
            let b2 = dot(rd, oc)
            let c2 = dot(oc, oc) - r2
            let h2 = b2 * b2 - c2
            if h2 >= 0.0:
              let tCap = -b2 - sqrt(h2)
              if tCap > NearPlane:
                tHit = tCap
                uAlong = if y <= 0.0: 0.0 else: 1.0
      else:
        let b2 = dot(rd, oa)
        let c2 = oaoa - r2
        let h2 = b2 * b2 - c2
        if h2 >= 0.0:
          let tCap = -b2 - sqrt(h2)
          if tCap > NearPlane:
            tHit = tCap; uAlong = 0.5

      if tHit <= 0.0: continue
      let hitP = cam.eye + rd * tHit
      let zCam = float32(dot(hitP - cam.eye, cam.fwd))
      if zCam >= fb.depth[idx]: continue

      let axisP = p0 + ba * uAlong
      let n = (hitP - axisP) * invR
      let uFull = uStart + (uEnd - uStart) * uAlong
      var mat = mat0
      if not sameMat:
        let uf = float32(uFull)
        mat.base = lerpRgb(mat0.base, mat1.base, uf)
        mat.texParam = mat0.texParam * (1.0'f32 - uf) + mat1.texParam * uf
        mat.emissive = mat0.emissive * (1.0'f32 - uf) + mat1.emissive * uf

      if needCyl:
        let sMeter = float32(uOffset + uFull * fullLen)
        let cPhi = float32(dot(n, tU))
        let sPhi = float32(dot(n, tV))
        # Material-locked 3D coord on the capsule (cylindrical arc + local azimuthal offset)
        let matP = vec3(float64(sMeter), float64(cPhi) * radius, float64(sPhi) * radius)
        fb.writePixel(idx, zCam, shadeEndoscopic(cam, hitP, matP, n, mat, sMeter, cPhi, sPhi, cylAx), segId)
      else:
        fb.writePixel(idx, zCam, shadeEndoscopic(cam, hitP, hitP, n, mat), segId)

proc drawCapsule*(
  fb: var FrameBuffer, cam: CamParams, p0, p1: Vec3, radius: float64,
  mat: Material, segId: byte, minPixelRadius = 0.65, uOffset = 0.0, refDir: Vec3 = Vec3Zero,
) {.inline.} =
  fb.drawCapsule(cam, p0, p1, radius, mat, mat, segId, minPixelRadius, uOffset, refDir)

# Exact analytic 3D spheres (droplets, drawstring tab, anchors) & wispy turbulent smoke plumes

proc drawSphere*(fb: var FrameBuffer, cam: CamParams, center: Vec3, radius: float64, mat: Material, segId: byte, minPixelRadius = 0.9) =
  let (uc, vc, zc) = cam.projectPoint(center)
  if zc <= NearPlane: return
  let effR = max(radius, (zc * minPixelRadius) * cam.invFocal)
  let pixR = effR * cam.focal / zc + 1.0
  let w = fb.width; let h = fb.height
  let xMin = max(0, int(floor(uc - pixR)))
  let xMax = min(w - 1, int(ceil(uc + pixR)))
  let yMin = max(0, int(floor(vc - pixR)))
  let yMax = min(h - 1, int(ceil(vc + pixR)))
  if xMin > xMax or yMin > yMax: return

  let oc = cam.eye - center
  let cVal = dot(oc, oc) - effR * effR
  let invR = 1.0 / effR
  for py in yMin .. yMax:
    let rowBase = py * w
    for px in xMin .. xMax:
      let rd = cam.pixelRay(px, py)
      let bVal = dot(rd, oc)
      let disc = bVal * bVal - cVal
      if disc < 0.0: continue
      let t = -bVal - sqrt(disc)
      if t <= NearPlane: continue
      let hitP = cam.eye + rd * t
      let zCam = float32(dot(hitP - cam.eye, cam.fwd))
      let idx = rowBase + px
      if zCam >= fb.depth[idx]: continue
      let n = (hitP - center) * invR
      fb.writePixel(idx, zCam, shadeEndoscopic(cam, hitP, hitP, n, mat), segId)

proc drawAlphaSphere*(
  fb: var FrameBuffer, cam: CamParams, center: Vec3, radius: float64,
  col: Rgb, maxAlpha: float32, segId: byte = SegSmoke, writeSegThresh: float32 = 0.30'f32,
  wispy = true,
) =
  let (uc, vc, zc) = cam.projectPoint(center)
  if zc <= NearPlane: return
  let pixR = max(1.5, radius * cam.focal / zc)
  let w = fb.width; let h = fb.height
  let xMin = max(0, int(floor(uc - pixR)))
  let xMax = min(w - 1, int(ceil(uc + pixR)))
  let yMin = max(0, int(floor(vc - pixR)))
  let yMax = min(h - 1, int(ceil(vc + pixR)))
  if xMin > xMax or yMin > yMax: return

  let invR = 1.0 / pixR
  let invR2 = invR * invR
  let zTest = float32(max(NearPlane, zc - radius * 0.5))
  let seedX = float32(center.x * 180.0)
  let seedY = float32(center.y * 180.0 + center.z * 90.0)
  for py in yMin .. yMax:
    let dy = float64(py) + 0.5 - vc
    let rowBase = py * w
    for px in xMin .. xMax:
      let dx = float64(px) + 0.5 - uc
      let r2 = (dx * dx + dy * dy) * invR2
      if r2 >= 1.0: continue
      let idx = rowBase + px
      if zTest >= fb.depth[idx]: continue
      var falloff = float32((1.0 - r2) * (1.0 - r2))
      if wispy:
        let wisp = 0.55'f32 + 0.72'f32 * vnoise2(float32(dx * invR * 2.4) + seedX, float32(dy * invR * 2.4) + seedY)
        falloff *= wisp
      let alpha = clamp(maxAlpha * falloff, 0.0'f32, 0.92'f32)
      fb.blendPixel(idx, col, alpha)
      if alpha >= writeSegThresh:
        fb.seg[idx] = segId

# Translucent Z-tested triangle (crinkled sterile polyurethane Endobag pouch walls)

proc drawAlphaTriangle*(
  fb: var FrameBuffer, cam: CamParams, p0, p1, p2: Vec3,
  col: Rgb, baseAlpha: float32, segId: byte = SegBagOrNeedle,
) =
  let (u0, v0, z0) = cam.projectPoint(p0)
  let (u1, v1, z1) = cam.projectPoint(p1)
  let (u2, v2, z2) = cam.projectPoint(p2)
  if z0 <= NearPlane or z1 <= NearPlane or z2 <= NearPlane: return

  let area = edgeFn(u0, v0, u1, v1, u2, v2)
  if abs(area) < 1e-5: return
  let invArea = 1.0 / area

  let w = fb.width; let h = fb.height
  let xMin = max(0, int(floor(min3(u0, u1, u2))))
  let xMax = min(w - 1, int(ceil(max3(u0, u1, u2))))
  let yMin = max(0, int(floor(min3(v0, v1, v2))))
  let yMax = min(h - 1, int(ceil(max3(v0, v1, v2))))
  if xMin > xMax or yMin > yMax: return

  let n = normalized(cross(p1 - p0, p2 - p0))
  let cent = (p0 + p1 + p2) * (1.0 / 3.0)
  let viewDir = normalized(cam.eye - cent)
  let ndotv = abs(dot(n, viewDir))
  # plastic pouch Fresnel rim: crisper specular highlights at grazing edge, clear in center
  let rim = float32(1.0 - ndotv)
  let alphaBase = clamp(baseAlpha + 0.24'f32 * rim * rim, 0.05'f32, 0.70'f32)
  let shadeBase = rgb(col.r * (0.76'f32 + 0.36'f32 * rim), col.g * (0.78'f32 + 0.34'f32 * rim), col.b * (0.82'f32 + 0.30'f32 * rim))
  let (iz0, iz1, iz2) = (1.0 / z0, 1.0 / z1, 1.0 / z2)

  for py in yMin .. yMax:
    let yf = float64(py) + 0.5
    let rowBase = py * w
    for px in xMin .. xMax:
      let xf = float64(px) + 0.5
      let s0 = edgeFn(u1, v1, u2, v2, xf, yf) * invArea
      if s0 < -1e-5: continue
      let s1 = edgeFn(u2, v2, u0, v0, xf, yf) * invArea
      if s1 < -1e-5: continue
      let s2 = 1.0 - s0 - s1
      if s2 < -1e-5: continue
      let invZ = s0 * iz0 + s1 * iz1 + s2 * iz2
      if invZ <= 0.0: continue
      let z = float32(1.0 / invZ)
      let idx = rowBase + px
      if z >= fb.depth[idx]: continue

      # Subtle sterile polyurethane crinkle streaks along diagonal surface bands
      let crinkle = ridgeMed(vnoise2(float32(s0 * 3.8 + s1 * 2.1), float32(s1 * 5.2 - s2 * 1.9)))
      let a = clamp(alphaBase + 0.16'f32 * crinkle, 0.05'f32, 0.78'f32)
      let c = lerpRgb(shadeBase, rgb(235, 248, 255), 0.38'f32 * crinkle)
      fb.blendPixel(idx, c, a)
      if fb.seg[idx] == SegBackground:
        fb.seg[idx] = segId

# Shared articulated 3-capsule laparoscopic instrument renderer (brushed steel + stippled collar + serrated jaws)

proc drawInstrument*(
  fb: var FrameBuffer,
  cam: CamParams,
  g: JawGeometry,
  collarCol, jawCol: Rgb,
  segId: byte,
  jawEmissive = 0.0'f32,
  warmEnv = true,
) =
  let sDir = if norm2(g.eShaft) > 0.25: g.eShaft else: g.eFwd
  let collarPos = g.clevis - sDir * 0.014
  let clevisBack = g.clevis - sDir * 0.0024
  let shaftMat = makeMetalMat(rgb(132, 142, 158), specPow = 58.0'f32, specGain = 0.78'f32, texKind = tkBrushedMetal, bumpAmp = 0.09'f32, warmEnv = warmEnv)
  var collarMat = makeMetalMat(collarCol, specPow = 28.0'f32, specGain = 0.34'f32, texKind = tkMatteCollar, bumpAmp = 0.11'f32, warmEnv = warmEnv)
  collarMat.metallic = 0.28'f32
  let clevisMat = makeMetalMat(rgb(172, 184, 200), specPow = 68.0'f32, specGain = 0.86'f32, texKind = tkBrushedMetal, bumpAmp = 0.07'f32, warmEnv = warmEnv)
  let jawMat = makeMetalMat(jawCol, specPow = 66.0'f32, specGain = 0.84'f32, emissive = jawEmissive, texKind = tkKnurledJaw, bumpAmp = 0.14'f32, warmEnv = warmEnv)

  # Trocar-aligned cannula shaft & wrist collar -> EndoWrist clevis pulley joint -> articulated jaws
  fb.drawCapsule(cam, g.sBack, collarPos, g.profile.shaftRadius, shaftMat, segId, minPixelRadius = 0.9, refDir = g.eOpen)
  fb.drawCapsule(cam, collarPos, clevisBack, g.profile.shaftRadius * 1.12, collarMat, segId, minPixelRadius = 0.9, refDir = g.eOpen)
  fb.drawSphere(cam, g.clevis, g.profile.shaftRadius * 0.96, clevisMat, segId, minPixelRadius = 1.0)
  fb.drawCapsule(cam, g.clevis, g.clevis + g.eFwd * 0.0020, g.profile.shaftRadius * 0.82, clevisMat, segId, minPixelRadius = 0.85, refDir = g.eOpen)
  fb.drawCapsule(cam, g.uBase, g.uTip, max(g.profile.jawRadius * 1.15, 0.00105), jawMat, segId, minPixelRadius = 0.8, refDir = g.eOpen)
  fb.drawCapsule(cam, g.lBase, g.lTip, max(g.profile.jawRadius * 1.15, 0.00105), jawMat, segId, minPixelRadius = 0.8, refDir = g.eOpen)

proc drawDiathermyHook*(
  fb: var FrameBuffer, cam: CamParams, g: JawGeometry,
  collarCol, electrodeCol: Rgb, segId: byte, energized = false, warmEnv = true,
) =
  ## Monopolar ceramic-insulated L-hook electrosurgical electrode with active plasma arc glow.
  let sDir = if norm2(g.eShaft) > 0.25: g.eShaft else: g.eFwd
  let (collarPos, sleeveEnd) = (g.clevis - sDir * 0.014, g.clevis + g.eFwd * (g.profile.jawLength * 0.56))
  let elbow = g.clevis + g.eFwd * g.profile.jawLength
  let hookTip = elbow + normalized(g.eOpen + g.eHinge * 0.85) * 0.0040
  let shaftMat = makeMetalMat(rgb(132, 142, 158), specPow = 58.0'f32, specGain = 0.78'f32, texKind = tkBrushedMetal, bumpAmp = 0.09'f32, warmEnv = warmEnv)
  var collarMat = makeMetalMat(collarCol, specPow = 28.0'f32, specGain = 0.34'f32, texKind = tkMatteCollar, bumpAmp = 0.11'f32, warmEnv = warmEnv)
  var ceramMat = makeMetalMat(rgb(232, 228, 220), specPow = 42.0'f32, specGain = 0.45'f32, texKind = tkNone, bumpAmp = 0.03'f32, warmEnv = warmEnv)
  collarMat.metallic = 0.25'f32; ceramMat.metallic = 0.15'f32
  let elCol = if energized: lerpRgb(electrodeCol, rgb(255, 192, 82), 0.72'f32) else: electrodeCol
  let elMat = makeMetalMat(elCol, specPow = 78.0'f32, specGain = 0.90'f32, emissive = (if energized: 0.75'f32 else: 0.0'f32), texKind = tkBrushedMetal, bumpAmp = 0.04'f32, warmEnv = warmEnv)
  fb.drawCapsule(cam, g.sBack, collarPos, g.profile.shaftRadius, shaftMat, segId, minPixelRadius = 0.9, refDir = g.eOpen)
  fb.drawCapsule(cam, collarPos, g.clevis, g.profile.shaftRadius * 1.10, collarMat, segId, minPixelRadius = 0.9, refDir = g.eOpen)
  fb.drawCapsule(cam, g.clevis, sleeveEnd, g.profile.shaftRadius * 0.72, ceramMat, segId, minPixelRadius = 0.85, refDir = g.eOpen)
  fb.drawCapsule(cam, sleeveEnd, elbow, 0.00072, elMat, segId, minPixelRadius = 0.8, refDir = g.eOpen)
  fb.drawCapsule(cam, elbow, hookTip, 0.00068, elMat, segId, minPixelRadius = 0.8, refDir = g.eFwd)
  if energized:
    fb.drawAlphaSphere(cam, elbow * 0.5 + hookTip * 0.5, 0.0030, rgb(255, 204, 84), 0.52'f32, SegSmoke, wispy = false)

proc drawSuctionIrrigator*(
  fb: var FrameBuffer,
  cam: CamParams,
  g: JawGeometry,
  collarCol: Rgb,
  segId: byte,
  suctionStrength: float32 = 0.0'f32,
  irrigateStrength: float32 = 0.0'f32,
  warmEnv = true,
) =
  ## 5 mm laparoscopic atraumatic fenestrated suction-irrigator cannula with perforated distal
  ## aspiration eyelets, shimmering saline irrigation jet, and subtle suction shimmer.
  let sDir = if norm2(g.eShaft) > 0.25: g.eShaft else: g.eFwd
  let collarPos = g.clevis - sDir * 0.015
  let clevisBack = g.clevis - sDir * 0.0020
  let tipEnd = g.clevis + g.eFwd * g.profile.jawLength
  let shaftMat = makeMetalMat(rgb(138, 148, 164), specPow = 60.0'f32, specGain = 0.80'f32, texKind = tkBrushedMetal, bumpAmp = 0.08'f32, warmEnv = warmEnv)
  var collarMat = makeMetalMat(collarCol, specPow = 30.0'f32, specGain = 0.36'f32, texKind = tkMatteCollar, bumpAmp = 0.10'f32, warmEnv = warmEnv)
  collarMat.metallic = 0.26'f32
  let cannulaMat = makeMetalMat(rgb(198, 208, 222), specPow = 74.0'f32, specGain = 0.88'f32, texKind = tkBrushedMetal, bumpAmp = 0.05'f32, warmEnv = warmEnv)
  let portMat = makeMetalMat(rgb(28, 32, 38), specPow = 16.0'f32, specGain = 0.14'f32, texKind = tkNone, bumpAmp = 0.0'f32, warmEnv = warmEnv)

  fb.drawCapsule(cam, g.sBack, collarPos, g.profile.shaftRadius, shaftMat, segId, minPixelRadius = 0.9, refDir = g.eOpen)
  fb.drawCapsule(cam, collarPos, clevisBack, g.profile.shaftRadius * 1.14, collarMat, segId, minPixelRadius = 0.9, refDir = g.eOpen)
  fb.drawCapsule(cam, clevisBack, tipEnd, g.profile.shaftRadius * 0.92, cannulaMat, segId, minPixelRadius = 0.9, refDir = g.eOpen)
  # Distal atraumatic lumen bore + 4 fenestrated side aspiration ports
  fb.drawSphere(cam, tipEnd + g.eFwd * 0.0004, g.profile.shaftRadius * 0.52, portMat, segId, minPixelRadius = 0.7)
  let rPort = g.profile.shaftRadius * 0.82
  for ring in 0..1:
    let zBack = 0.0024 + float64(ring) * 0.0026
    let pRing = tipEnd - g.eFwd * zBack
    let dA = if ring == 0: g.eOpen else: g.eHinge
    fb.drawSphere(cam, pRing + dA * rPort, 0.00058, portMat, segId, minPixelRadius = 0.6)
    fb.drawSphere(cam, pRing - dA * rPort, 0.00058, portMat, segId, minPixelRadius = 0.6)

  if irrigateStrength > 0.05'f32:
    # Fine sparkling sterile 0.9% NaCl lavage stream extending forward from tip
    for k in 1..4:
      let f = float64(k) / 4.0
      let pJet = tipEnd + g.eFwd * (0.0020 + f * 0.013)
      let rJet = 0.00075 + f * 0.0011
      let aJet = clamp((0.28'f32 - 0.05'f32 * float32(k)) * irrigateStrength, 0.04'f32, 0.26'f32)
      fb.drawAlphaSphere(cam, pJet, rJet, rgb(210, 240, 255), aJet, SegSmoke, writeSegThresh = 0.95'f32, wispy = false)
  elif suctionStrength > 0.05'f32:
    # Subtle inward aspiration shimmer right around the fenestrated suction ports
    fb.drawAlphaSphere(cam, tipEnd - g.eFwd * 0.0012, 0.0028, rgb(186, 218, 232), 0.14'f32 * suctionStrength, SegSmoke, writeSegThresh = 0.95'f32, wispy = true)

# Laparoscopic helical tacker (5 mm cylindrical barrel + recessed coil tip) & deployed spiral tacks

proc drawHelicalTacker*(
  fb: var FrameBuffer,
  cam: CamParams,
  g: JawGeometry,
  collarCol: Rgb,
  segId: byte,
  firing = false,
  warmEnv = true,
  clinicalMetal = false,
) =
  let sDir = if norm2(g.eShaft) > 0.25: g.eShaft else: g.eFwd
  let collarPos = g.clevis - sDir * 0.015
  let clevisBack = g.clevis - sDir * 0.0022
  let tipEnd = g.clevis + g.eFwd * g.profile.jawLength
  let coilStart = g.clevis + g.eFwd * (g.profile.jawLength - 0.0032)
  let shaftMat = makeMetalMat(rgb(138, 148, 164), specPow = 58.0'f32, specGain = 0.78'f32, texKind = tkBrushedMetal, bumpAmp = 0.09'f32, warmEnv = warmEnv)
  var collarMat = makeMetalMat(collarCol, specPow = 28.0'f32, specGain = 0.36'f32, texKind = tkMatteCollar, bumpAmp = 0.11'f32, warmEnv = warmEnv)
  collarMat.metallic = 0.28'f32
  let clevisMat = makeMetalMat(rgb(176, 188, 204), specPow = 68.0'f32, specGain = 0.86'f32, texKind = tkBrushedMetal, bumpAmp = 0.07'f32, warmEnv = warmEnv)
  let barrelMat = makeMetalMat(rgb(212, 224, 238), specPow = 68.0'f32, specGain = 0.86'f32, texKind = tkBrushedMetal, bumpAmp = 0.08'f32, warmEnv = warmEnv)
  let coilCol =
    if clinicalMetal: (if firing: rgb(214, 220, 226) else: rgb(192, 198, 206))
    else: (if firing: rgb(110, 255, 224) else: rgb(180, 232, 252))
  let coilEm = if clinicalMetal: 0.0'f32 elif firing: 0.42'f32 else: 0.0'f32
  let coilMat = makeMetalMat(coilCol, specPow = 74.0'f32, specGain = 0.90'f32, emissive = coilEm, texKind = tkBrushedMetal, bumpAmp = 0.06'f32, warmEnv = warmEnv)

  fb.drawCapsule(cam, g.sBack, collarPos, g.profile.shaftRadius, shaftMat, segId, minPixelRadius = 0.9, refDir = g.eOpen)
  fb.drawCapsule(cam, collarPos, clevisBack, g.profile.shaftRadius * 1.15, collarMat, segId, minPixelRadius = 0.9, refDir = g.eOpen)
  fb.drawSphere(cam, g.clevis, g.profile.shaftRadius * 0.96, clevisMat, segId, minPixelRadius = 1.0)
  fb.drawCapsule(cam, g.clevis, coilStart, g.profile.shaftRadius * 0.96, barrelMat, segId, minPixelRadius = 0.9, refDir = g.eOpen)
  fb.drawCapsule(cam, coilStart, tipEnd, g.profile.jawRadius * 1.05, coilMat, segId, minPixelRadius = 0.9, refDir = g.eOpen)

proc drawHelicalTack*(
  fb: var FrameBuffer,
  cam: CamParams,
  center, normal: Vec3,
  isUnsafe = false,
  warmEnv = true,
  clinicalMetal = false,
) =
  ## Renders a gleaming titanium/absorbable laparoscopic spiral helical tack flush on mesh or flap.
  let ax = normalized(normal, vec3(0.0, -1.0, 0.0))
  let refV = if abs(ax.z) < 0.9: vec3(0.0, 0.0, 1.0) else: vec3(1.0, 0.0, 0.0)
  let uB = normalized(cross(ax, refV))
  let vB = cross(ax, uB)
  let tackCol =
    if clinicalMetal: rgb(196, 202, 210)
    elif isUnsafe: rgb(255, 76, 76)
    else: rgb(172, 238, 255)
  let tackEm = if clinicalMetal: 0.0'f32 elif isUnsafe: 0.28'f32 else: 0.08'f32
  let tMat = makeMetalMat(tackCol, specPow = 72.0'f32, specGain = 0.92'f32, emissive = tackEm, texKind = tkBrushedMetal, bumpAmp = 0.06'f32, warmEnv = warmEnv)
  const nSeg = 8
  let rad = 0.0019
  var prevP = center + uB * rad + ax * 0.0005
  for k in 1 .. nSeg:
    let th = 2.0 * PI * float64(k) / float64(nSeg)
    let curP = center + (uB * cos(th) + vB * sin(th)) * rad + ax * (0.0005 - 0.0003 * float64(k) / float64(nSeg))
    fb.drawCapsule(cam, prevP, curP, 0.00048, tMat, SegFastener, minPixelRadius = 0.85)
    prevP = curP
  fb.drawSphere(cam, center + ax * 0.0004, 0.00075, tMat, SegFastener, minPixelRadius = 1.0)

# Double-sided deformable XPBD cloth / translucent membrane / macroporous surgical mesh rasterizer

proc drawClothMesh*(
  fb: var FrameBuffer,
  cam: CamParams,
  c: ClothMesh,
  mat: Material,
  segId: byte,
  isPorousMesh = false,
  translucentAlpha: float32 = 1.0'f32,
  poresU: float32 = 10.0'f32,
  poresV: float32 = 7.0'f32,
  stripeCol: Rgb = rgb(36, 118, 236),
) =
  ## Renders a deformable 2D ClothMesh with smooth double-sided normals and rest-pose UVs.
  ## - `isPorousMesh = true`: knitted polypropylene mesh with true alpha-cutout pores & blue orientation lines
  ## - `translucentAlpha < 0.99`: Z-tested translucent biological membrane (e.g. peritoneal flap)
  let nv = c.pos.len
  if nv == 0 or c.tris.len == 0: return
  let hasUv = c.uv.len == nv
  let hasRest = c.restPos.len == nv
  let hasBlood = c.bloodStain.len == nv

  # 1. Area-weighted smooth per-vertex normals
  fb.vNorms.setLen(nv)
  for i in 0 ..< nv: fb.vNorms[i] = Vec3Zero
  for tri in c.tris:
    let (i0, i1, i2) = (tri[0], tri[1], tri[2])
    let fn = cross(c.pos[i1] - c.pos[i0], c.pos[i2] - c.pos[i0])
    fb.vNorms[i0] += fn
    fb.vNorms[i1] += fn
    fb.vNorms[i2] += fn
  for i in 0 ..< nv:
    fb.vNorms[i] = normalized(fb.vNorms[i], vec3(0.0, -1.0, 0.0))

  # 2. Project vertices once
  fb.projU.setLen(nv)
  fb.projV.setLen(nv)
  fb.projZ.setLen(nv)
  for i in 0 ..< nv:
    let (u, v, z) = cam.projectPoint(c.pos[i])
    fb.projU[i] = u
    fb.projV[i] = v
    fb.projZ[i] = z

  let
    w = fb.width
    h = fb.height
  let isTranslucent = (not isPorousMesh) and (translucentAlpha < 0.99'f32)

  for tri in c.tris:
    let (i0, i1, i2) = (tri[0], tri[1], tri[2])
    let (z0, z1, z2) = (fb.projZ[i0], fb.projZ[i1], fb.projZ[i2])
    if z0 <= NearPlane or z1 <= NearPlane or z2 <= NearPlane: continue

    let (u0, v0) = (fb.projU[i0], fb.projV[i0])
    let (u1, v1) = (fb.projU[i1], fb.projV[i1])
    let (u2, v2) = (fb.projU[i2], fb.projV[i2])

    let area = edgeFn(u0, v0, u1, v1, u2, v2)
    if abs(area) < 1e-5: continue
    let invArea = 1.0 / area

    let xMin = max(0, int(floor(min3(u0, u1, u2))))
    let xMax = min(w - 1, int(ceil(max3(u0, u1, u2))))
    let yMin = max(0, int(floor(min3(v0, v1, v2))))
    let yMax = min(h - 1, int(ceil(max3(v0, v1, v2))))
    if xMin > xMax or yMin > yMax: continue

    let (p0, p1, p2) = (c.pos[i0], c.pos[i1], c.pos[i2])
    let (r0, r1, r2) = if hasRest: (c.restPos[i0], c.restPos[i1], c.restPos[i2]) else: (p0, p1, p2)
    let (n0, n1, n2) = (fb.vNorms[i0], fb.vNorms[i1], fb.vNorms[i2])
    let (iz0, iz1, iz2) = (1.0 / z0, 1.0 / z1, 1.0 / z2)
    let (uv0, uv1, uv2) = if hasUv: (c.uv[i0], c.uv[i1], c.uv[i2]) else: ([0.0, 0.0], [1.0, 0.0], [0.0, 1.0])

    let ds0dx = (v2 - v1) * invArea
    let ds1dx = (v0 - v2) * invArea
    for py in yMin .. yMax:
      let yf = float64(py) + 0.5
      let rowBase = py * w
      let xf0 = float64(xMin) + 0.5
      var s0 = edgeFn(u1, v1, u2, v2, xf0, yf) * invArea
      var s1 = edgeFn(u2, v2, u0, v0, xf0, yf) * invArea
      for px in xMin .. xMax:
        let c0 = s0; let c1 = s1
        s0 += ds0dx; s1 += ds1dx
        if c0 < -1e-5 or c1 < -1e-5: continue
        let c2 = 1.0 - c0 - c1
        if c2 < -1e-5: continue

        let invZ = c0 * iz0 + c1 * iz1 + c2 * iz2
        if invZ <= 0.0: continue
        let z = 1.0 / invZ
        let idx = rowBase + px
        if float32(z) >= fb.depth[idx]: continue

        let w0 = c0 * iz0 * z
        let w1 = c1 * iz1 * z
        let w2 = 1.0 - w0 - w1
        let wp = p0 * w0 + p1 * w1 + p2 * w2
        let rp = r0 * w0 + r1 * w1 + r2 * w2
        let n = normalized(n0 * w0 + n1 * w1 + n2 * w2, vec3(0.0, -1.0, 0.0))

        if isPorousMesh:
          let uu = float32(uv0[0] * w0 + uv1[0] * w1 + uv2[0] * w2)
          let vv = float32(uv0[1] * w0 + uv1[1] * w1 + uv2[1] * w2)
          let
            cu = uu * poresU
            cv = vv * poresV
          let fu = abs((cu - floor(cu)) - 0.5'f32) * 2.0'f32
          let fv = abs((cv - floor(cv)) - 0.5'f32) * 2.0'f32
          let strand = max(fu, fv)
          let isBorder = uu < 0.055'f32 or uu > 0.945'f32 or vv < 0.075'f32 or vv > 0.925'f32
          let isCenterStripe = abs(vv - 0.5'f32) < 0.055'f32 or abs(uu - 0.5'f32) < 0.038'f32
          let strandThresh = if isBorder: 0.42'f32 else: 0.60'f32
          if strand < strandThresh:
            # Open macroporous window: subtle polymer veil lets underlying anatomy shine through!
            fb.blendPixel(idx, rgb(216, 232, 246), 0.10'f32)
            continue
          var mLoc = mat
          if isBorder or isCenterStripe:
            mLoc.base = stripeCol
          if hasBlood:
            let bs = clamp(c.bloodStain[i0] * float32(w0) + c.bloodStain[i1] * float32(w1) + c.bloodStain[i2] * float32(w2), 0.0'f32, 1.0'f32)
            if bs > 0.01'f32:
              mLoc.base = lerpRgb(mLoc.base, rgb(104, 10, 16), 0.76'f32 * bs)
              mLoc.specGain = min(0.90'f32, mLoc.specGain + 0.36'f32 * bs)
          let cShaded = shadeEndoscopic(cam, wp, rp, n, mLoc)
          fb.writePixel(idx, float32(z), cShaded, segId)
        elif isTranslucent:
          var mLoc = mat
          if hasBlood:
            let bs = clamp(c.bloodStain[i0] * float32(w0) + c.bloodStain[i1] * float32(w1) + c.bloodStain[i2] * float32(w2), 0.0'f32, 1.0'f32)
            if bs > 0.01'f32:
              mLoc.base = lerpRgb(mLoc.base, rgb(108, 12, 18), 0.72'f32 * bs)
              mLoc.specGain = min(0.90'f32, mLoc.specGain + 0.32'f32 * bs)
          let cShaded = shadeEndoscopic(cam, wp, rp, n, mLoc)
          let viewDir = normalized(cam.eye - wp)
          let rim = float32(1.0 - abs(dot(n, viewDir)))
          let a = clamp(translucentAlpha + 0.24'f32 * rim * rim, 0.12'f32, 0.92'f32)
          fb.blendPixel(idx, cShaded, a)
          if a >= 0.30'f32:
            fb.seg[idx] = segId
        else:
          fb.writePixel(idx, float32(z), shadeEndoscopic(cam, wp, rp, n, mat), segId)

# AAA Procedural Cobweb & Wet Areolar Fascia ("Angel-Hair" Connective Tissue) Renderer

func hash22Web(ix, iy: int32): (float32, float32) {.inline.} =
  var h = uint32(ix) * 374761393'u32 + uint32(iy) * 668265263'u32
  h = (h xor (h shr 13)) * 1274126177'u32
  let hx = float32((h xor (h shr 16)) and 0xFFFF'u32) * (1.0'f32 / 65536.0'f32)
  h = h * 1664525'u32 + 1013904223'u32
  let hy = float32((h xor (h shr 16)) and 0xFFFF'u32) * (1.0'f32 / 65536.0'f32)
  (0.14'f32 + 0.72'f32 * hx, 0.14'f32 + 0.72'f32 * hy)

func voronoiEdge2D(x, y: float32, fast2x2 = false): (float32, float32) {.inline.} =
  ## Exact Euclidean distance to nearest Voronoi web filament (`sqrt(d2) - sqrt(d1)`) + cell ID.
  ## Stretched along the tension axis, produces authentic polygonal cobweb lace & flared Y-junctions!
  let ix = int32(floor(x)); let iy = int32(floor(y))
  let fx = x - float32(ix); let fy = y - float32(iy)
  var d1 = 8.0'f32; var d2 = 8.0'f32; var bestId = 0.0'f32
  let lox = if fast2x2: (if fx < 0.5'f32: -1'i32 else: 0'i32) else: -1'i32
  let hix = if fast2x2: lox + 1'i32 else: 1'i32
  let loy = if fast2x2: (if fy < 0.5'f32: -1'i32 else: 0'i32) else: -1'i32
  let hiy = if fast2x2: loy + 1'i32 else: 1'i32
  for dy in loy .. hiy:
    for dx in lox .. hix:
      let (rx, ry) = hash22Web(ix + dx, iy + dy)
      let vx = float32(dx) + rx - fx
      let vy = float32(dy) + ry - fy
      let dd = vx * vx + vy * vy
      if dd < d1:
        d2 = d1; d1 = dd; bestId = rx
      elif dd < d2:
        d2 = dd
  (sqrt(d2) - sqrt(d1), bestId)

proc drawGossamerStrand*(
  fb: var FrameBuffer,
  cam: CamParams,
  p0, p1: Vec3,
  r0, r1: float64,
  col: Rgb,
  maxAlpha: float32,
  segId: byte = SegFiber,
  blanch: float32 = 0.0'f32,
) =
  ## Renders a delicate, feathered, translucent 3D wet silk / collagen filament (zero opaque picket-fence bars!).
  let (u0, v0, z0) = cam.projectPoint(p0)
  let (u1, v1, z1) = cam.projectPoint(p1)
  if z0 <= NearPlane or z1 <= NearPlane: return
  let pr0 = max(0.55, r0 * cam.focal / z0)
  let pr1 = max(0.55, r1 * cam.focal / z1)
  let padR = max(pr0, pr1) + 1.2
  let w = fb.width; let h = fb.height
  let xMin = max(0, int(floor(min(u0, u1) - padR)))
  let xMax = min(w - 1, int(ceil(max(u0, u1) + padR)))
  let yMin = max(0, int(floor(min(v0, v1) - padR)))
  let yMax = min(h - 1, int(ceil(max(v0, v1) + padR)))
  if xMin > xMax or yMin > yMax: return

  let du = u1 - u0; let dv = v1 - v0
  let segLen2 = du * du + dv * dv
  let invSegLen2 = if segLen2 > 1e-9: 1.0 / segLen2 else: 0.0
  let iz0 = 1.0 / z0; let iz1 = 1.0 / z1
  let coreCol = lerpRgb(col, rgb(255, 250, 246), clamp(0.45'f32 + 0.40'f32 * blanch, 0.0'f32, 0.92'f32))
  let edgeCol = rgb(col.r * 0.88'f32, col.g * 0.84'f32, col.b * 0.85'f32)

  for py in yMin .. yMax:
    let yf = float64(py) + 0.5
    let rowBase = py * w
    for px in xMin .. xMax:
      let xf = float64(px) + 0.5
      let t = if segLen2 > 1e-9: clamp(((xf - u0) * du + (yf - v0) * dv) * invSegLen2, 0.0, 1.0) else: 0.5
      let cu = u0 + du * t
      let cv = v0 + dv * t
      let dx = xf - cu; let dy = yf - cv
      let pr = pr0 * (1.0 - t) + pr1 * t
      let d2 = dx * dx + dy * dy
      let prOuter = pr + 0.65
      if d2 >= prOuter * prOuter: continue
      let invZ = iz0 * (1.0 - t) + iz1 * t
      if invZ <= 0.0: continue
      let z = float32(1.0 / invZ)
      let idx = rowBase + px
      if z >= fb.depth[idx]: continue

      let distNorm = float32(sqrt(d2) / prOuter)
      # Smooth Gaussian-like wet silk profile: luminous pearlescent specular centerline, sheer edges
      let profile = (1.0'f32 - distNorm) * (1.0'f32 - distNorm)
      let alpha = clamp(maxAlpha * profile, 0.0'f32, 0.82'f32)
      if alpha < 0.02'f32: continue
      let specCore = clamp(1.0'f32 - distNorm * 1.9'f32, 0.0'f32, 1.0'f32)
      let cPix = lerpRgb(edgeCol, coreCol, specCore * specCore)
      fb.blendPixel(idx, cPix, alpha)
      if alpha >= 0.32'f32:
        fb.seg[idx] = segId

proc drawFasciaWebTriangle*(
  fb: var FrameBuffer,
  cam: CamParams,
  p0, p1, p2: Vec3,
  u0, v0, u1, v1, u2, v2: float32,
  e0, e1, e2: float32,
  stretch: float32,
  baseCol: Rgb,
  isFatty: bool = false,
  isSerosal: bool = false,
  segId: byte = SegFiber,
) =
  ## AAA procedural stretched-Voronoi cobweb & wet areolar peritoneal fascia rasterizer.
  ## Renders organic elongated polygonal spiderweb filaments, open lacy fenestrations, flared
  ## vessel attachment aprons, traction-driven blanching, wet coaxial specular sheen & capillaries.
  let (su0, sv0, z0) = cam.projectPoint(p0)
  let (su1, sv1, z1) = cam.projectPoint(p1)
  let (su2, sv2, z2) = cam.projectPoint(p2)
  if z0 <= NearPlane or z1 <= NearPlane or z2 <= NearPlane: return

  let area = edgeFn(su0, sv0, su1, sv1, su2, sv2)
  if abs(area) < 1e-5: return
  let invArea = 1.0 / area

  let w = fb.width; let h = fb.height
  let xMin = max(0, int(floor(min3(su0, su1, su2))))
  let xMax = min(w - 1, int(ceil(max3(su0, su1, su2))))
  let yMin = max(0, int(floor(min3(sv0, sv1, sv2))))
  let yMax = min(h - 1, int(ceil(max3(sv0, sv1, sv2))))
  if xMin > xMax or yMin > yMax: return

  let n = normalized(cross(p1 - p0, p2 - p0), vec3(0.0, -1.0, 0.0))
  let cent = (p0 + p1 + p2) * (1.0 / 3.0)
  let toCam = cam.eye - cent
  let distCam = max(0.012, norm(toCam))
  let viewDir = toCam / distCam
  let ndotv = float32(abs(dot(n, viewDir)))
  # Coaxial wet laparoscopic illumination + backlit grazing Fresnel silver-silk rim
  let rim = 1.0'f32 - ndotv
  let atten = float32(clamp(0.095 / (0.040 + 0.55 * distCam + 1.8 * distCam * distCam), 0.52, 1.38))
  let lightBase = clamp((0.46'f32 + 0.44'f32 * ndotv + 0.36'f32 * rim * rim) * atten, 0.35'f32, 1.32'f32)

  let st = clamp(stretch, 0.85'f32, 2.5'f32)
  # Anisotropic tension elongation: cobweb pores elongate along V (traction direction) as stretch rises!
  let vStretch = 1.0'f32 / (0.58'f32 + 0.62'f32 * st)
  let blanch = clamp((st - 1.00'f32) * 0.80'f32, 0.0'f32, 1.0'f32)
  let isLowRes = w <= 96
  let (iz0, iz1, iz2) = (1.0 / z0, 1.0 / z1, 1.0 / z2)

  let strandScaleU = if isSerosal: 5.2'f32 else: 6.0'f32
  let strandScaleV = if isSerosal: 2.6'f32 else: 3.0'f32
  let macroWidth = (if isSerosal: 0.135'f32 elif isFatty: 0.175'f32 else: 0.158'f32) / (0.85'f32 + 0.28'f32 * st)
  let veilGain = (if isSerosal: 0.055'f32 elif isFatty: 0.20'f32 else: 0.22'f32) / (0.78'f32 + 0.42'f32 * st)
  let ivoryHi = rgb(255, 252, 250)
  let fatTint = rgb(232, 188, 178)  # subtle translucent rose-peritoneal contrast tint against golden retroperitoneum
  let capCol = rgb(202, 56, 68)

  for py in yMin .. yMax:
    let yf = float64(py) + 0.5
    let rowBase = py * w
    for px in xMin .. xMax:
      let xf = float64(px) + 0.5
      let s0 = edgeFn(su1, sv1, su2, sv2, xf, yf) * invArea
      if s0 < -1e-5: continue
      let s1 = edgeFn(su2, sv2, su0, sv0, xf, yf) * invArea
      if s1 < -1e-5: continue
      let s2 = 1.0 - s0 - s1
      if s2 < -1e-5: continue

      let invZ = s0 * iz0 + s1 * iz1 + s2 * iz2
      if invZ <= 0.0: continue
      let z = 1.0 / invZ
      let idx = rowBase + px
      if float32(z) >= fb.depth[idx]: continue

      let w0 = float32(s0 * iz0 * z)
      let w1 = float32(s1 * iz1 * z)
      let w2 = 1.0'f32 - w0 - w1
      let uu = u0 * w0 + u1 * w1 + u2 * w2
      let vv = v0 * w0 + v1 * w1 + v2 * w2
      let edgeM = e0 * w0 + e1 * w1 + e2 * w2

      # Organic domain warp eliminates straight grid lines
      let wn1 = vnoise2(uu * 4.6'f32 + 1.3'f32, vv * 3.8'f32 - 2.1'f32) - 0.5'f32
      let wu = uu + wn1 * 0.095'f32
      let wv = vv + wn1 * 0.075'f32

      # Octave 1: Primary stretched Voronoi cobweb strands (polygonal lacy web + concave Y-junctions)
      let (ed1, cid1) = voronoiEdge2D(wu * strandScaleU, wv * strandScaleV * vStretch, fast2x2 = isLowRes)
      let macroStrand = 1.0'f32 - smoothstepf(0.0'f32, macroWidth, ed1)
      # Crisp luminous core right down the spine of each collagen bundle
      let strandCore = 1.0'f32 - smoothstepf(0.0'f32, macroWidth * 0.42'f32, ed1)

      # Octave 2: Fine gossamer "angel-hair" sub-filaments crisscrossing inside macro cobweb holes
      var microStrand = 0.0'f32
      if not isLowRes:
        let (ed2, _) = voronoiEdge2D(wu * 14.2'f32 + 7.3'f32, wv * 7.6'f32 * vStretch - 4.1'f32, fast2x2 = true)
        microStrand = (1.0'f32 - smoothstepf(0.0'f32, 0.115'f32, ed2)) * 0.56'f32

      let webStrand = max(macroStrand, microStrand)

      # Organic fenestrated holes: open airy cobweb windows; denser cells hold whisper-thin wet film
      let cellFilm = smoothstepf(0.42'f32, 0.90'f32, cid1) * veilGain
      # Flared peritoneal attachment apron smoothly merges the cobweb onto both vessel/organ walls
      let endDist = min(vv, 1.0'f32 - vv)
      let apronGain = if isSerosal: 0.22'f32 else: 0.44'f32
      let apron = (1.0'f32 - smoothstepf(0.0'f32, 0.20'f32, endDist)) * (0.68'f32 + 0.32'f32 * (wn1 + 0.5'f32))

      # Ragged lacy free/torn boundary: cobweb threads trail organically to zero with ZERO straight quad seam!
      var edgeFade = 1.0'f32
      if edgeM < 0.99'f32:
        edgeFade = smoothstepf(0.14'f32, 0.72'f32, edgeM + wn1 * 0.42'f32 + macroStrand * 0.34'f32)
        if edgeFade <= 0.02'f32: continue

      let strandGain = if isSerosal: 0.56'f32 elif isFatty: 0.78'f32 else: 0.70'f32
      let alpha = clamp((cellFilm + webStrand * strandGain + apron * apronGain) * edgeFade, 0.0'f32, 0.88'f32)
      if alpha < 0.025'f32: continue

      # Living wet surgical tissue shading: warm pearlescent ivory + traction blanching + capillary streaks + wet glint
      var col = baseCol
      if isFatty:
        col = lerpRgb(col, fatTint, clamp(apron * 0.38'f32 + cellFilm * 1.40'f32, 0.0'f32, 0.45'f32))
      # Subtle living micro-capillaries woven through ~28% of primary fascia bundles
      if cid1 > 0.70'f32 and macroStrand > 0.32'f32:
        col = lerpRgb(col, capCol, (if isFatty: 0.50'f32 else: 0.40'f32) * macroStrand * (1.0'f32 - 0.52'f32 * blanch))
      # Pearlescent silver-white specular highlight & traction blanching along taut collagen spines
      let sheen = clamp(strandCore * (0.48'f32 + 0.40'f32 * blanch) + rim * rim * 0.36'f32, 0.0'f32, 0.94'f32)
      col = lerpRgb(col, ivoryHi, sheen)
      let specBoost = 1.0'f32 + 0.32'f32 * strandCore * (0.55'f32 + 0.45'f32 * ndotv)
      let lit = rgb(
        min(255.0'f32, col.r * lightBase * specBoost),
        min(255.0'f32, col.g * lightBase * specBoost),
        min(255.0'f32, col.b * lightBase * specBoost),
      )

      fb.blendPixel(idx, lit, alpha)
      if alpha >= 0.30'f32:
        fb.seg[idx] = segId

proc drawFasciaWeb*(
  fb: var FrameBuffer,
  cam: CamParams,
  w: FasciaWeb,
  windowCol: Rgb,
  serosalCol: Rgb,
  isFattyWindow: bool = false,
  segId: byte = SegFiber,
) =
  ## Renders the entire elastic cobweb fascia system:
  ##   1. Curved catenary-pinched translucent Voronoi cobweb membrane bays between adjacent intact strands.
  ##   2. Delicate Poisson-thinned translucent wet silk cables along live deformed 4-segment splines.
  ##   3. Viscoelastically recoiling frayed cobweb wisps on freshly severed fibers.
  let nS = min(w.strands.len, 64)
  if nS == 0: return
  let isLowRes = cam.width <= 96

  # Count intact bay neighbors per strand on the stack (zero heap allocs!) so exposed/torn boundaries curve & fray
  var leftConn, rightConn: array[64, bool]
  var archNeighbor: array[64, int32]
  for i in 0 ..< nS: archNeighbor[i] = -1'i32
  for bay in w.bays:
    if bay.sA < 64'i32 and bay.sB < 64'i32 and w.strands[bay.sA].intact and w.strands[bay.sB].intact:
      rightConn[bay.sA] = true
      leftConn[bay.sB] = true
      if archNeighbor[bay.sA] < 0'i32: archNeighbor[bay.sA] = bay.sB
      if archNeighbor[bay.sB] < 0'i32: archNeighbor[bay.sB] = bay.sA

  # 1. Translucent procedural cobweb membrane bays
  for bay in w.bays:
    template stA: FasciaStrand = w.strands[bay.sA]
    template stB: FasciaStrand = w.strands[bay.sB]
    if not (stA.intact and stB.intact): continue

    let isSer = bay.kind != 0'i32
    let col = if isSer: serosalCol else: windowCol
    let stretchAvg = float32(0.5 * (stA.stretch + stB.stretch))
    # Serosal sheets feather softly on all outer edges; window sheets feather on exposed/torn edges
    let edgeA = if (not isSer) and leftConn[bay.sA]: 1.0'f32 else: 0.0'f32
    let edgeB = if (not isSer) and rightConn[bay.sB]: 1.0'f32 else: 0.0'f32

    var ptsA = [stA.pa, stA.q[0], stA.q[1], stA.q[2], stA.pb]
    var ptsB = [stB.pa, stB.q[0], stB.q[1], stB.q[2], stB.pb]

    # Deep concave spiderweb catenary arch on every exposed or torn free boundary!
    if (not isSer) and edgeA < 0.5'f32:
      for r in 1..3:
        let pinch = 0.36 * sin(float64(r) * 0.25 * PI)
        ptsA[r] = ptsA[r] * (1.0 - pinch) + ptsB[r] * pinch
    if (not isSer) and edgeB < 0.5'f32:
      for r in 1..3:
        let pinch = 0.36 * sin(float64(r) * 0.25 * PI)
        ptsB[r] = ptsB[r] * (1.0 - pinch) + ptsA[r] * pinch

    if isLowRes:
      # Fast 2-row curved bay for 64x64/84x84 high-FPS RL training
      const rows = [(0, 2), (2, 4)]
      for (r0, r1) in rows:
        let v0 = float32(r0) * 0.25'f32
        let v1 = float32(r1) * 0.25'f32
        fb.drawFasciaWebTriangle(
          cam, ptsA[r0], ptsB[r0], ptsB[r1],
          bay.u0, v0, bay.u1, v0, bay.u1, v1,
          edgeA, edgeB, edgeB, stretchAvg, col,
          isFatty = (isFattyWindow and not isSer), isSerosal = isSer, segId = segId,
        )
        fb.drawFasciaWebTriangle(
          cam, ptsA[r0], ptsB[r1], ptsA[r1],
          bay.u0, v0, bay.u1, v1, bay.u0, v1,
          edgeA, edgeB, edgeA, stretchAvg, col,
          isFatty = (isFattyWindow and not isSer), isSerosal = isSer, segId = segId,
        )
    else:
      # Full 4-row curved catenary bay following all 3 live interior XPBD nodes!
      for r in 0..3:
        let v0 = float32(r) * 0.25'f32
        let v1 = float32(r + 1) * 0.25'f32
        fb.drawFasciaWebTriangle(
          cam, ptsA[r], ptsB[r], ptsB[r + 1],
          bay.u0, v0, bay.u1, v0, bay.u1, v1,
          edgeA, edgeB, edgeB, stretchAvg, col,
          isFatty = (isFattyWindow and not isSer), isSerosal = isSer, segId = segId,
        )
        fb.drawFasciaWebTriangle(
          cam, ptsA[r], ptsB[r + 1], ptsA[r + 1],
          bay.u0, v0, bay.u1, v1, bay.u0, v1,
          edgeA, edgeB, edgeA, stretchAvg, col,
          isFatty = (isFattyWindow and not isSer), isSerosal = isSer, segId = segId,
        )

  # 2. Delicate Poisson-thinned translucent tension filaments along boundary/isolated strands & serosal fans
  for i in 0 ..< nS:
    template st: FasciaStrand = w.strands[i]
    let isSer = st.kind != 0'i32
    let col = if isSer: serosalCol else: windowCol
    if st.intact:
      let inInterior = leftConn[i] and rightConn[i]
      let isolated = (not leftConn[i]) and (not rightConn[i])
      # Prominent delicate silk cable on free/torn borders & isolated strands; subtle tension fiber inside intact web
      let baseR =
        if isolated: 0.00028
        elif not inInterior: 0.00024
        else: 0.00016
      let alphaS =
        if isolated: 0.62'f32
        elif not inInterior: 0.48'f32
        else: 0.24'f32
      let thin = 1.0 / sqrt(max(0.85, st.stretch))
      let blanch = float32(clamp((st.stretch - 1.0) * 0.85, 0.0, 1.0))
      var pts = [st.pa, st.q[0], st.q[1], st.q[2], st.pb]
      # Match the exact concave spiderweb catenary arch on free/torn boundary edges!
      if (not isSer) and (not inInterior) and (not isolated) and archNeighbor[i] >= 0'i32:
        template nb: FasciaStrand = w.strands[archNeighbor[i]]
        let nbPts = [nb.pa, nb.q[0], nb.q[1], nb.q[2], nb.pb]
        for r in 1..3:
          let pinch = 0.36 * sin(float64(r) * 0.25 * PI)
          pts[r] = pts[r] * (1.0 - pinch) + nbPts[r] * pinch
      # Taper waist thinner in middle, flaring gently onto vessel/organ walls!
      const radMult = [1.45, 0.95, 0.78, 0.95, 1.45]
      for k in 0..3:
        fb.drawGossamerStrand(
          cam, pts[k], pts[k + 1],
          baseR * radMult[k] * thin, baseR * radMult[k + 1] * thin,
          col, alphaS, segId = segId, blanch = blanch,
        )
    elif st.snapped and st.snappedAge < 0.65:
      # Recently torn elastic cobweb wisps recoiling smoothly back onto vessel/organ anchors!
      let fade = float32(clamp(1.0 - st.snappedAge / 0.65, 0.0, 1.0))
      let aWisp = 0.48'f32 * fade * fade
      if aWisp > 0.03'f32:
        fb.drawGossamerStrand(cam, st.pa, st.q[0], 0.00028, 0.00010, col, aWisp, segId = segId, blanch = 0.5'f32)
        fb.drawGossamerStrand(cam, st.pb, st.q[2], 0.00028, 0.00010, col, aWisp, segId = segId, blanch = 0.5'f32)

# Opaque Dissectible Hepatocystic / Mesoappendix Adipose & Visceral Peritoneal Fat Sheath
# Physically occludes underlying vessels (cystic duct & artery / appendiceal base & artery) in
# clinical/randomized mode until the dissector spreads and tears the fascia strands!

proc drawFatVeilTriangle*(
  fb: var FrameBuffer,
  cam: CamParams,
  p0, p1, p2: Vec3,
  u0, v0, u1, v1, u2, v2: float32,
  e0, e1, e2: float32,
  fatCol, peritCol: Rgb,
  opacity: float32,
  segId: byte = SegFiber,
) =
  let (su0, sv0, z0) = cam.projectPoint(p0)
  let (su1, sv1, z1) = cam.projectPoint(p1)
  let (su2, sv2, z2) = cam.projectPoint(p2)
  if z0 <= NearPlane or z1 <= NearPlane or z2 <= NearPlane: return

  let area = edgeFn(su0, sv0, su1, sv1, su2, sv2)
  if abs(area) < 1e-5: return
  let invArea = 1.0 / area

  let w = fb.width; let h = fb.height
  let xMin = max(0, int(floor(min3(su0, su1, su2))))
  let xMax = min(w - 1, int(ceil(max3(su0, su1, su2))))
  let yMin = max(0, int(floor(min3(sv0, sv1, sv2))))
  let yMax = min(h - 1, int(ceil(max3(sv0, sv1, sv2))))
  if xMin > xMax or yMin > yMax: return

  var n = normalized(cross(p1 - p0, p2 - p0), vec3(0.0, -1.0, 0.0))
  let cent = (p0 + p1 + p2) * (1.0 / 3.0)
  let toCam = cam.eye - cent
  let distCam = max(0.012, norm(toCam))
  let viewDir = toCam / distCam
  if dot(n, viewDir) < 0.0: n = -n

  let toLight = cam.lightPos - cent
  let distL = max(0.012, norm(toLight))
  let lDir = toLight / distL
  let ndotv = float32(max(0.0, dot(n, viewDir)))
  let ndotl = float32(max(0.0, dot(n, lDir)))
  let halfV = normalized(lDir + viewDir, n)
  let ndothBase = float32(max(0.0, dot(n, halfV)))
  let atten = float32(clamp(0.105 / (0.042 + 0.58 * distL + 2.0 * distL * distL), 0.45, 1.32))
  let isLowRes = w <= 96
  let (iz0, iz1, iz2) = (1.0 / z0, 1.0 / z1, 1.0 / z2)
  let capCol = rgb(184, 58, 66)

  for py in yMin .. yMax:
    let yf = float64(py) + 0.5
    let rowBase = py * w
    for px in xMin .. xMax:
      let xf = float64(px) + 0.5
      let s0 = edgeFn(su1, sv1, su2, sv2, xf, yf) * invArea
      if s0 < -1e-5: continue
      let s1 = edgeFn(su2, sv2, su0, sv0, xf, yf) * invArea
      if s1 < -1e-5: continue
      let s2 = 1.0 - s0 - s1
      if s2 < -1e-5: continue

      let invZ = s0 * iz0 + s1 * iz1 + s2 * iz2
      if invZ <= 0.0: continue
      let z = 1.0 / invZ
      let idx = rowBase + px
      if float32(z) >= fb.depth[idx]: continue

      let w0 = float32(s0 * iz0 * z)
      let w1 = float32(s1 * iz1 * z)
      let w2 = 1.0'f32 - w0 - w1
      let uu = u0 * w0 + u1 * w1 + u2 * w2
      let vv = v0 * w0 + v1 * w1 + v2 * w2
      let edgeM = e0 * w0 + e1 * w1 + e2 * w2

      # Organic lobulated visceral adipose globules & peritoneal septa
      let nWarp = vnoise2(uu * 5.2'f32 + 2.1'f32, vv * 4.4'f32 - 1.7'f32) - 0.5'f32
      let (edLob, cellId) = voronoiEdge2D((uu + nWarp * 0.08'f32) * 5.8'f32, (vv + nWarp * 0.07'f32) * 4.2'f32, fast2x2 = isLowRes)
      let lobuleMound = smoothstepf(0.03'f32, 0.34'f32, edLob)
      let septum = 1.0'f32 - smoothstepf(0.0'f32, 0.14'f32, edLob)

      # Soft tapered rim on exposed/dissected edges & outer vessel overhang borders
      let endEdge = min(vv, 1.0'f32 - vv)
      let endFade = smoothstepf(0.0'f32, 0.13'f32, endEdge + nWarp * 0.06'f32)
      var sideFade = 1.0'f32
      if edgeM < 0.99'f32:
        sideFade = smoothstepf(0.08'f32, 0.56'f32, edgeM + nWarp * 0.36'f32 + lobuleMound * 0.16'f32)
      let cov = endFade * sideFade
      if cov <= 0.04'f32: continue

      let alpha = clamp(opacity * cov * (0.86'f32 + 0.14'f32 * lobuleMound), 0.0'f32, 1.0'f32)
      if alpha < 0.05'f32: continue

      # Blend golden-ochre adipose globules with translucent pink-tan visceral peritoneum & capillary septa
      let fatMix = clamp(0.45'f32 + 0.45'f32 * lobuleMound + 0.18'f32 * (cellId - 0.5'f32), 0.0'f32, 1.0'f32)
      var col = lerpRgb(peritCol, fatCol, fatMix)
      if septum > 0.15'f32:
        col = lerpRgb(col, capCol, 0.42'f32 * septum * (0.55'f32 + 0.45'f32 * cellId))

      # Wet coaxial mucosal illumination + lobule specular highlights
      let wrapD = clamp(0.32'f32 + 0.68'f32 * ndotl + 0.14'f32 * (lobuleMound - 0.5'f32), 0.22'f32, 1.18'f32)
      let spec = fastSpecPow(clamp(ndothBase + 0.10'f32 * (lobuleMound - 0.4'f32), 0.0'f32, 1.0'f32), 30.0) * (0.34'f32 + 0.18'f32 * lobuleMound)
      let fres = (1.0'f32 - ndotv) * (1.0'f32 - ndotv) * 0.16'f32
      let lit = rgb(
        min(255.0'f32, (col.r * wrapD + 255.0'f32 * spec + 224.0'f32 * fres) * atten),
        min(255.0'f32, (col.g * wrapD + 242.0'f32 * spec + 188.0'f32 * fres) * atten),
        min(255.0'f32, (col.b * wrapD + 228.0'f32 * spec + 172.0'f32 * fres) * atten),
      )

      if alpha >= 0.72'f32:
        # Opaque fatty blanket writes Z-buffer & SegFiber, physically occluding buried vessels!
        fb.writePixel(idx, float32(z), lit, segId)
      else:
        fb.blendPixel(idx, lit, alpha)
        if alpha >= 0.36'f32:
          fb.seg[idx] = segId

proc drawDissectibleFatVeil*(
  fb: var FrameBuffer,
  cam: CamParams,
  w: FasciaWeb,
  fatCol, peritCol, nodeCol: Rgb,
  opacity: float32,
  thicknessM: float32,
  lundNodeRadM: float32 = 0.0'f32,
  anteriorDir: Vec3 = vec3(0.0, -1.0, 0.0),
  segId: byte = SegFiber,
) =
  ## Renders an opaque dissectible hepatocystic / mesoappendix visceral adipose & peritoneal
  ## blanket anchored directly to intact window strands (`kind == 0`). Drapes anteriorly over
  ## both bounding vessels so vessels are concealed until bluntly dissected, plus an optional
  ## Calot's lymph node of Lund lobule over the central intact window strands.
  if opacity <= 0.01'f32 or w.strands.len == 0: return
  let nS = min(w.strands.len, 64)
  let isLowRes = cam.width <= 96
  let thick = float64(max(0.0014'f32, thicknessM))
  let overhang = max(0.0034, thick * 1.45)
  let bd = normalized(anteriorDir, vec3(0.0, -1.0, 0.0))

  var leftConn, rightConn: array[64, bool]
  for bay in w.bays:
    if bay.kind == 0'i32 and bay.sA < 64'i32 and bay.sB < 64'i32 and
       w.strands[bay.sA].intact and w.strands[bay.sB].intact:
      rightConn[bay.sA] = true
      leftConn[bay.sB] = true

  # Build anterior billowing fat blanket across every intact window bay (overhanging both vessels!)
  for bay in w.bays:
    if bay.kind != 0'i32: continue
    template stA: FasciaStrand = w.strands[bay.sA]
    template stB: FasciaStrand = w.strands[bay.sB]
    if not (stA.intact and stB.intact): continue

    let edgeA = if leftConn[bay.sA]: 1.0'f32 else: 0.0'f32
    let edgeB = if rightConn[bay.sB]: 1.0'f32 else: 0.0'f32

    proc buildBlanketSpine(st: FasciaStrand): array[5, Vec3] =
      let span = st.pb - st.pa
      let spanDir = normalized(span, vec3(0.0, 0.0, 1.0))
      # Extend past pa & pb to drape over the anterior walls of both cystic duct & artery / appendiceal vessels
      result[0] = st.pa - spanDir * overhang + bd * (thick * 0.92)
      result[1] = st.q[0] + bd * (thick * 1.18)
      result[2] = st.q[1] + bd * (thick * 1.28)
      result[3] = st.q[2] + bd * (thick * 1.18)
      result[4] = st.pb + spanDir * overhang + bd * (thick * 0.92)

    var ptsA = buildBlanketSpine(stA)
    var ptsB = buildBlanketSpine(stB)
    # Organic retracted curve on dissected / torn boundaries
    if edgeA < 0.5'f32:
      for r in 1..3:
        let pinch = 0.24 * sin(float64(r) * 0.25 * PI)
        ptsA[r] = ptsA[r] * (1.0 - pinch) + ptsB[r] * pinch
    if edgeB < 0.5'f32:
      for r in 1..3:
        let pinch = 0.24 * sin(float64(r) * 0.25 * PI)
        ptsB[r] = ptsB[r] * (1.0 - pinch) + ptsA[r] * pinch

    if isLowRes:
      const rows = [(0, 2), (2, 4)]
      for (r0, r1) in rows:
        let v0 = float32(r0) * 0.25'f32
        let v1 = float32(r1) * 0.25'f32
        fb.drawFatVeilTriangle(
          cam, ptsA[r0], ptsB[r0], ptsB[r1],
          bay.u0, v0, bay.u1, v0, bay.u1, v1,
          edgeA, edgeB, edgeB, fatCol, peritCol, opacity, segId = segId,
        )
        fb.drawFatVeilTriangle(
          cam, ptsA[r0], ptsB[r1], ptsA[r1],
          bay.u0, v0, bay.u1, v1, bay.u0, v1,
          edgeA, edgeB, edgeA, fatCol, peritCol, opacity, segId = segId,
        )
    else:
      for r in 0..3:
        let v0 = float32(r) * 0.25'f32
        let v1 = float32(r + 1) * 0.25'f32
        fb.drawFatVeilTriangle(
          cam, ptsA[r], ptsB[r], ptsB[r + 1],
          bay.u0, v0, bay.u1, v0, bay.u1, v1,
          edgeA, edgeB, edgeB, fatCol, peritCol, opacity, segId = segId,
        )
        fb.drawFatVeilTriangle(
          cam, ptsA[r], ptsB[r + 1], ptsA[r + 1],
          bay.u0, v0, bay.u1, v1, bay.u0, v1,
          edgeA, edgeB, edgeA, fatCol, peritCol, opacity, segId = segId,
        )

  # Optional Calot's lymph node (of Lund) nestled over the central intact hepatocystic strands
  if lundNodeRadM > 0.0005'f32:
    var sumP = Vec3Zero
    var sumSpan = Vec3Zero
    var nIntact = 0
    for i in 0 ..< nS:
      template st: FasciaStrand = w.strands[i]
      if st.kind == 0'i32 and st.intact and st.uCoord >= 0.25'f32 and st.uCoord <= 0.72'f32:
        # Nestled slightly toward the superior/arterial side of Calot's triangle (anatomical location of Lund's node!)
        sumP += st.q[1] * 0.45 + st.q[2] * 0.55
        sumSpan += normalized(st.pb - st.pa, vec3(0.0, 0.0, 1.0))
        inc nIntact
    if nIntact >= 2:
      let invN = 1.0 / float64(nIntact)
      let cent = sumP * invN
      let ax = normalized(cross(bd, sumSpan * invN), vec3(1.0, 0.0, 0.0))
      let rad = float64(lundNodeRadM) * clamp(float64(nIntact) / 4.0, 0.55, 1.0)
      let nodeMat = makeTissueMat(
        nodeCol, specPow = 30.0'f32, specGain = 0.42'f32, fresnel = 0.22'f32,
        texAmp = 0.18'f32, texFreq = 260.0'f32, texKind = tkBowel, bumpAmp = 0.24'f32, sss = 0.46'f32,
      )
      let nCenter = cent + bd * (thick * 1.10)
      # Kidney-bean ovoid lymph node rendered as a smooth short capsule
      fb.drawCapsule(cam, nCenter - ax * (rad * 0.55), nCenter + ax * (rad * 0.55), rad, nodeMat, segId, minPixelRadius = 1.0)

# Physically-based Volumetric Ray-Heightfield Beer-Lambert Surgical Fluid Renderer
# (sub-pixel smooth meniscus intersection against organs/vessels/duodenum/tools, zero floating edges!)

proc drawFluidBasin*(
  fb: var FrameBuffer,
  cam: CamParams,
  b: FluidBasin,
  simTime: float64 = 0.0,
) =
  ## Volumetric screen-space ray-plane/heightfield Beer-Lambert cavity liquid renderer.
  ## Treats the pooled fluid as a single continuous free-surface `z = eta(x, y)` bounded naturally
  ## by the real 3D anatomy (liver, gallbladder, duodenum, vessels, cavity walls, instruments) —
  ## zero floating sheet edges, zero rectangular cutouts, sub-pixel smooth wet menisci!
  if not b.initialized or not b.active: return

  # Weighted mean free-surface elevation + species composition across wet cells (tracks gravity tilt too!)
  var wSum, zWaterAcc, fBAcc, fBiAcc, fSAcc, cxAcc, cyAcc, maxH = 0.0
  var maxWaterZ = -1e9
  for iy in 0 ..< FluidNy:
    let wy = b.cellWorldY(iy)
    let row = iy * FluidNx
    for ix in 0 ..< FluidNx:
      let i = row + ix
      let hi = b.h[i]
      if hi > 0.0003:
        let eta = b.bedZ[i] + b.baseOffset.z + hi
        let wt = hi * hi
        wSum += wt
        zWaterAcc += eta * wt
        cxAcc += b.cellWorldX(ix) * wt
        cyAcc += wy * wt
        fBAcc += b.hBlood[i] * hi
        fBiAcc += b.hBile[i] * hi
        fSAcc += b.hSaline[i] * hi
        if hi > maxH: maxH = hi
        if eta > maxWaterZ: maxWaterZ = eta
  if wSum <= 1e-12 or maxH <= 0.0004: return
  let zWaterMean = zWaterAcc / wSum
  let totSpec = max(1e-12, fBAcc + fBiAcc + fSAcc)
  let globFB = float32(fBAcc / totSpec)
  let globFBi = float32(fBiAcc / totSpec)
  let globFS = float32(fSAcc / totSpec)

  let w = fb.width; let h = fb.height
  let tAnim = float32(simTime * 2.5)
  let zCeil = max(maxWaterZ, zWaterMean) + 0.0012
  let yToolCut = b.baseOffset.y - 0.022 # proximal trocar shaft entering from camera side stays dry

  for py in 0 ..< h:
    let rowBase = py * w
    for px in 0 ..< w:
      let idx = rowBase + px
      let zSceneF = fb.depth[idx]
      if zSceneF <= float32(NearPlane): continue

      let rd = cam.pixelRay(px, py)
      let cosF = max(dot(rd, cam.fwd), 1e-4)
      let tScene = float64(zSceneF) / cosF
      let pScene = cam.eye + rd * tScene

      # Fast early-out for all dry anatomy strictly above the highest liquid surface
      if pScene.z >= zCeil:
        continue

      # Never falsely paint crimson water onto foreground trocar shafts entering from the camera side
      let segCur = fb.seg[idx]
      if (segCur == SegToolLeft or segCur == SegToolRight) and pScene.y < yToolCut:
        continue

      # Intersect downward view ray with the continuous cavity free surface z = eta(x, y)
      var tEnter = NearPlane
      var pHit = pScene
      var etaLoc = zWaterMean
      var fBlood = globFB; var fBile = globFBi; var fSaline = globFS
      var dEdx = 0.0; var dEdy = 0.0

      if rd.z < -1e-4 and cam.eye.z > zWaterMean - 0.003:
        var t = (zWaterMean - cam.eye.z) / rd.z
        if t >= tScene:
          continue
        # 2 gentle damped refinements pull surface ripples & suction drawdown funnels cleanly
        for _ in 0..1:
          if t <= NearPlane: break
          let p = cam.eye + rd * t
          let smp = b.sampleFluidBilinear(p.x, p.y)
          if smp.inBounds and smp.h > 0.0012:
            # Blend smoothly toward local shallow-water wave height only inside interior wet pool
            let wWave = clamp((smp.h - 0.0012) / 0.0030, 0.0, 1.0)
            let targetZ = zWaterMean * (1.0 - wWave) + smp.eta * wWave
            t = clamp(t + (targetZ - p.z) / rd.z * 0.75, NearPlane, tScene)
        if t >= tScene:
          continue
        tEnter = max(NearPlane, t)
        pHit = cam.eye + rd * tEnter
        let smp = b.sampleFluidBilinear(pHit.x, pHit.y)
        if smp.inBounds and smp.h > 0.0006:
          let wMix = clamp((smp.h - 0.0006) / 0.0025, 0.0, 1.0)
          let invH = 1.0 / smp.h
          let lFB = float32(clamp(smp.hBlood * invH, 0.0, 1.0))
          let lFBi = float32(clamp(smp.hBile * invH, 0.0, 1.0))
          let lFS = float32(clamp(smp.hSaline * invH, 0.0, 1.0))
          let wM = float32(wMix)
          fBlood = globFB * (1.0'f32 - wM) + lFB * wM
          fBile = globFBi * (1.0'f32 - wM) + lFBi * wM
          fSaline = globFS * (1.0'f32 - wM) + lFS * wM
          etaLoc = zWaterMean * (1.0 - wMix) + smp.eta * wMix
          dEdx = smp.dEdx * wMix * 0.65
          dEdy = smp.dEdy * wMix * 0.65
      else:
        # Camera below or grazing water surface: submerge directly if scene point lies below zWaterMean
        if pScene.z >= zWaterMean: continue
        tEnter = NearPlane
        pHit = cam.eye + rd * tEnter

      # Exact submergence depth below the free surface right where the ray terminates on solid tissue
      let dzVert = max(0.0, etaLoc - pScene.z)
      if dzVert <= 0.00008: continue
      let rayDist = max(0.0, tScene - tEnter)
      if rayDist <= 1e-5: continue

      # Sub-pixel smooth capillary meniscus fade hugging liver, duodenum, gallbladder, vessels & tools
      let volFade = smoothstepf(0.08'f32, 0.60'f32, float32(b.totalVolMl))
      let meniscusFade = smoothstepf(0.0'f32, 0.0014'f32, float32(dzVert)) * volFade
      if meniscusFade <= 0.01'f32: continue

      # Optical Beer-Lambert ray path length through the submerged liquid column
      let pathM = float32(min(rayDist, max(dzVert * 3.6, 0.0010))) * meniscusFade

      # Living capillary micro-ripples on smooth free-surface normal for wet coaxial specular sheen
      let ripA = vnoise2(float32(pHit.x * 190.0) + tAnim, float32(pHit.y * 190.0) - tAnim * 0.7'f32) - 0.5'f32
      let ripB = vnoise2(float32(pHit.x * 190.0) - tAnim * 0.6'f32 + 5.1'f32, float32(pHit.y * 190.0) + tAnim * 0.9'f32) - 0.5'f32
      let slopeCap = 0.24
      var n = normalized(vec3(
        -clamp(dEdx, -slopeCap, slopeCap) + float64(ripA) * 0.042,
        -clamp(dEdy, -slopeCap, slopeCap) + float64(ripB) * 0.042,
        1.0,
      ))

      let toCam = cam.eye - pHit
      let distCam = max(0.010, norm(toCam))
      let viewDir = toCam / distCam
      if dot(n, viewDir) < 0.0: n = -n

      let toLight = cam.lightPos - pHit
      let distL = max(0.010, norm(toLight))
      let lDir = toLight / distL
      let ndotl = float32(max(0.0, dot(n, lDir)))
      let ndotv = float32(max(0.0, dot(n, viewDir)))
      let halfV = normalized(lDir + viewDir, n)
      let ndoth = float32(max(0.0, dot(n, halfV)))
      let atten = float32(clamp(0.118 / (0.042 + 0.56 * distL + 1.9 * distL * distL), 0.48, 1.38))

      # Beer-Lambert spectral extinction (m^-1):
      #   whole blood -> bright crimson thin rim, opaque dark venous maroon at >=3.5 mm
      #   saline -> optically clear (zero milky backscatter!), dilutes blood to translucent ruby-rose!
      let sigR = fBlood * 290.0'f32 + fBile * 380.0'f32 + fSaline * 12.0'f32
      let sigG = fBlood * 1420.0'f32 + fBile * 240.0'f32 + fSaline * 8.0'f32
      let sigB = fBlood * 1680.0'f32 + fBile * 1250.0'f32 + fSaline * 7.0'f32

      let trR = exp(-sigR * pathM)
      let trG = exp(-sigG * pathM)
      let trB = exp(-sigB * pathM)

      # Only pigment-bearing blood & bile backscatter volume color; clear saline stays crystal transparent!
      let pigSum = fBlood + fBile
      let pigGain = clamp(pigSum * 1.35'f32, 0.0'f32, 1.0'f32)
      let invPig = if pigSum > 1e-4'f32: 1.0'f32 / pigSum else: 0.0'f32
      let pB = fBlood * invPig; let pBi = fBile * invPig
      let bodyR = (pB * 128.0'f32 + pBi * 148.0'f32) * pigGain + (1.0'f32 - pigGain) * 76.0'f32
      let bodyG = (pB * 12.0'f32 + pBi * 158.0'f32) * pigGain + (1.0'f32 - pigGain) * 112.0'f32
      let bodyB = (pB * 16.0'f32 + pBi * 24.0'f32) * pigGain + (1.0'f32 - pigGain) * 126.0'f32
      let wrapD = (0.34'f32 + 0.66'f32 * ndotl) * atten

      # Glossy meniscus Schlick Fresnel + tight coaxial wet specular highlight
      let omv = 1.0'f32 - ndotv
      let fres = (0.032'f32 + 0.36'f32 * omv * omv * omv) * meniscusFade
      let spec = fastSpecPow(float64(ndoth), 96.0) * (0.90'f32 + 0.30'f32 * fSaline) * meniscusFade * atten
      let specR = 255.0'f32 * spec + (190.0'f32 + 42.0'f32 * fSaline) * fres * atten
      let specG = 242.0'f32 * spec + (146.0'f32 + 76.0'f32 * fSaline) * fres * atten
      let specB = 236.0'f32 * spec + (150.0'f32 + 86.0'f32 * fSaline) * fres * atten

      let off = idx * 3
      let bgR = float32(fb.rgb[off + 0])
      let bgG = float32(fb.rgb[off + 1])
      let bgB = float32(fb.rgb[off + 2])

      let outR = bgR * trR + (bodyR * wrapD) * (1.0'f32 - trR) + specR
      let outG = bgG * trG + (bodyG * wrapD) * (1.0'f32 - trG) + specG
      let outB = bgB * trB + (bodyB * wrapD) * (1.0'f32 - trB) + specB

      fb.rgb[off + 0] = toneMapByte(outR)
      fb.rgb[off + 1] = toneMapByte(outG)
      fb.rgb[off + 2] = toneMapByte(outB)

      let optOpacity = (1.0'f32 - (trR + trG + trB) * 0.333333'f32) * meniscusFade
      if optOpacity >= 0.52'f32 and pigSum > 0.22'f32:
        fb.depth[idx] = float32(tEnter * cosF)
        fb.seg[idx] = if fBlood >= fBile: SegBlood else: SegBileEnteric

{.pop.}
