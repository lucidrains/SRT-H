## Shared clinical tissue/instrument appearance & domain randomization (DR) profiles
## for closing the visuomotor sim2real gap across all 5 surgical environments.
##
## Modes:
##   - amTextbook (0): exact legacy high-contrast textbook palette (100% backward compatible)
##   - amClinical (1): realistic overlapping wet porcine/human laparoscopic tissue hues,
##     opaque dissectible hepatocystic/mesoappendix fat sheath + Calot's lymph node of Lund,
##     dark PEEK/titanium EndoWrist shafts (no neon tool collars or grasp highlights),
##     and uniform clinical suture threads (no rainbow positional gradient).
##   - amRandomized (2): amClinical + deterministic per-episode domain randomization over
##     hemoglobin/bile/steatosis/inflammation tints, tissue albedo, wetness/roughness,
##     micro-bump, texture frequency, fat sheath thickness/opacity, and suture/tool patina.
##
## Zero heap allocations in the render hot loop; bit-exact deterministic.

import ./render

const
  AppearanceConfigLen* = 16

type
  AppearanceMode* = enum
    amTextbook = 0
    amClinical = 1
    amRandomized = 2

  AppearanceParams* = object
    mode*: AppearanceMode
    rngSeed*: uint32
    clinicalTools*: bool
    sutureUniform*: bool
    fatVeilOpacity*: float32     # 0.0 (off) .. 1.0 (opaque dissectible Calot/meso fat blanket)
    fatVeilThickness*: float32   # anterior billow overhang in meters (~0.0024 m)
    lundNodeScale*: float32      # Calot's lymph node of Lund scale (0=off, 1=clinical)
    vesselConfuse*: float32      # 0=textbook contrast, 1=overlapping pink/ochre visceral hues
    hueJitter*: float32
    satJitter*: float32
    valJitter*: float32
    wetnessJitter*: float32
    bumpJitter*: float32
    texFreqJitter*: float32
    inflammation*: float32       # 0..1 hyperemic erythema (cholecystitis / appendicitis)
    steatosis*: float32          # 0..1 pale golden hepatic/peritoneal fatty infiltration
    meshContrast*: float32       # 0..1 visibility of mesh orientation stripes

    # Pre-sampled deterministic per-episode appearance multipliers (computed once on config/reset)
    drGlobMul*: Rgb
    drOrgMul*: array[4, Rgb]
    drVesselMul*: array[4, Rgb]
    drSpecMul*: float32
    drSpecPowMul*: float32
    drBumpMul*: float32
    drTexFreqMul*: float32
    drFatOpacity*: float32
    drFatThick*: float32
    drNodeRad*: float32
    drFatCol*: Rgb
    drPeritCol*: Rgb
    drNodeCol*: Rgb
    drToolCollar*: Rgb
    drToolJaw*: Rgb
    drSutureCol*: Rgb
    drSkinTone*: Rgb
    drInflam*: float32
    drSteat*: float32

{.push inline.}

proc nextRand01(st: var uint32): float32 =
  st = st * 1664525'u32 + 1013904223'u32
  float32(st and 0x00FFFFFF'u32) * (1.0'f32 / 16777216.0'f32)

proc randRange(st: var uint32, lo, hi: float32): float32 =
  lo + (hi - lo) * nextRand01(st)

func clampRgb(r, g, b: float32): Rgb =
  rgb(clamp(r, 4.0'f32, 250.0'f32), clamp(g, 4.0'f32, 250.0'f32), clamp(b, 4.0'f32, 250.0'f32))

func mulRgb(c, m: Rgb): Rgb =
  clampRgb(c.r * m.r, c.g * m.g, c.b * m.b)

func adjustSatVal(c: Rgb, satMul, valMul: float32): Rgb =
  let lum = 0.299'f32 * c.r + 0.587'f32 * c.g + 0.114'f32 * c.b
  clampRgb(
    (lum + (c.r - lum) * satMul) * valMul,
    (lum + (c.g - lum) * satMul) * valMul,
    (lum + (c.b - lum) * satMul) * valMul,
  )

{.pop.}

func defaultAppearanceParams*(): AppearanceParams =
  AppearanceParams(
    mode: amTextbook,
    rngSeed: 1337'u32,
    clinicalTools: false,
    sutureUniform: false,
    fatVeilOpacity: 0.0'f32,
    fatVeilThickness: 0.0'f32,
    lundNodeScale: 0.0'f32,
    vesselConfuse: 0.0'f32,
    hueJitter: 0.0'f32,
    satJitter: 0.0'f32,
    valJitter: 0.0'f32,
    wetnessJitter: 0.0'f32,
    bumpJitter: 0.0'f32,
    texFreqJitter: 0.0'f32,
    inflammation: 0.0'f32,
    steatosis: 0.0'f32,
    meshContrast: 1.0'f32,
    drGlobMul: rgb(1.0'f32, 1.0'f32, 1.0'f32),
    drOrgMul: [
      rgb(1.0'f32, 1.0'f32, 1.0'f32), rgb(1.0'f32, 1.0'f32, 1.0'f32),
      rgb(1.0'f32, 1.0'f32, 1.0'f32), rgb(1.0'f32, 1.0'f32, 1.0'f32),
    ],
    drVesselMul: [
      rgb(1.0'f32, 1.0'f32, 1.0'f32), rgb(1.0'f32, 1.0'f32, 1.0'f32),
      rgb(1.0'f32, 1.0'f32, 1.0'f32), rgb(1.0'f32, 1.0'f32, 1.0'f32),
    ],
    drSpecMul: 1.0'f32,
    drSpecPowMul: 1.0'f32,
    drBumpMul: 1.0'f32,
    drTexFreqMul: 1.0'f32,
    drFatOpacity: 0.0'f32,
    drFatThick: 0.0'f32,
    drNodeRad: 0.0'f32,
    drFatCol: rgb(212, 178, 118),
    drPeritCol: rgb(210, 166, 152),
    drNodeCol: rgb(198, 138, 136),
    drToolCollar: rgb(44, 48, 54),
    drToolJaw: rgb(186, 192, 200),
    drSutureCol: rgb(62, 54, 108),
    drSkinTone: rgb(214, 136, 122),
    drInflam: 0.0'f32,
    drSteat: 0.0'f32,
  )

proc resampleAppearanceEpisode*(p: var AppearanceParams) =
  ## Deterministically samples per-episode clinical tissue, pathology, fat veil, and tool appearance.
  p.drGlobMul = rgb(1.0'f32, 1.0'f32, 1.0'f32)
  for k in 0..3:
    p.drOrgMul[k] = rgb(1.0'f32, 1.0'f32, 1.0'f32)
    p.drVesselMul[k] = rgb(1.0'f32, 1.0'f32, 1.0'f32)
  p.drSpecMul = 1.0'f32
  p.drSpecPowMul = 1.0'f32
  p.drBumpMul = 1.0'f32
  p.drTexFreqMul = 1.0'f32
  p.drFatOpacity = p.fatVeilOpacity
  p.drFatThick = p.fatVeilThickness
  p.drNodeRad = 0.0028'f32 * p.lundNodeScale
  p.drFatCol = rgb(212, 174, 112)
  p.drPeritCol = rgb(208, 158, 146)
  p.drNodeCol = rgb(196, 136, 134)
  p.drToolCollar = rgb(42, 46, 52)
  p.drToolJaw = rgb(188, 194, 202)
  p.drSutureCol = rgb(62, 52, 108) # classic undyed/violet Vicryl
  p.drSkinTone = rgb(210, 134, 120)
  p.drInflam = p.inflammation
  p.drSteat = p.steatosis

  if p.mode == amTextbook:
    return

  var st = if p.rngSeed == 0'u32: 1337'u32 else: p.rngSeed
  let drOn = p.mode == amRandomized

  if drOn:
    let hj = p.hueJitter
    let vj = p.valJitter
    p.drGlobMul = rgb(
      clamp(1.0'f32 + randRange(st, -hj, hj) + randRange(st, -vj, vj), 0.72'f32, 1.28'f32),
      clamp(1.0'f32 + randRange(st, -hj * 1.1'f32, hj * 1.1'f32) + randRange(st, -vj, vj), 0.72'f32, 1.28'f32),
      clamp(1.0'f32 + randRange(st, -hj * 1.1'f32, hj * 1.1'f32) + randRange(st, -vj, vj), 0.72'f32, 1.28'f32),
    )
    for k in 0..3:
      p.drOrgMul[k] = rgb(
        clamp(1.0'f32 + randRange(st, -hj, hj), 0.76'f32, 1.26'f32),
        clamp(1.0'f32 + randRange(st, -hj, hj), 0.76'f32, 1.26'f32),
        clamp(1.0'f32 + randRange(st, -hj, hj), 0.76'f32, 1.26'f32),
      )
      p.drVesselMul[k] = rgb(
        clamp(1.0'f32 + randRange(st, -hj * 0.85'f32, hj * 0.85'f32), 0.78'f32, 1.24'f32),
        clamp(1.0'f32 + randRange(st, -hj * 0.85'f32, hj * 0.85'f32), 0.78'f32, 1.24'f32),
        clamp(1.0'f32 + randRange(st, -hj * 0.85'f32, hj * 0.85'f32), 0.78'f32, 1.24'f32),
      )

    p.drSpecMul = clamp(1.0'f32 + randRange(st, -p.wetnessJitter, p.wetnessJitter), 0.60'f32, 1.50'f32)
    p.drSpecPowMul = clamp(1.0'f32 + randRange(st, -p.wetnessJitter * 0.8'f32, p.wetnessJitter * 0.8'f32), 0.65'f32, 1.45'f32)
    p.drBumpMul = clamp(1.0'f32 + randRange(st, -p.bumpJitter, p.bumpJitter), 0.55'f32, 1.55'f32)
    p.drTexFreqMul = clamp(1.0'f32 + randRange(st, -p.texFreqJitter, p.texFreqJitter), 0.75'f32, 1.32'f32)

    p.drInflam = clamp(p.inflammation + randRange(st, -0.25'f32, 0.35'f32), 0.0'f32, 1.0'f32)
    p.drSteat = clamp(p.steatosis + randRange(st, -0.20'f32, 0.35'f32), 0.0'f32, 1.0'f32)

    if p.fatVeilOpacity > 0.01'f32:
      p.drFatOpacity = clamp(p.fatVeilOpacity * randRange(st, 0.80'f32, 1.08'f32), 0.58'f32, 0.99'f32)
      p.drFatThick = max(0.0014'f32, p.fatVeilThickness * randRange(st, 0.82'f32, 1.24'f32))
    if p.lundNodeScale > 0.01'f32:
      p.drNodeRad = 0.0028'f32 * p.lundNodeScale * randRange(st, 0.72'f32, 1.32'f32)

    p.drFatCol = clampRgb(
      212.0'f32 + randRange(st, -16.0'f32, 18.0'f32) + 12.0'f32 * p.drSteat,
      170.0'f32 + randRange(st, -18.0'f32, 16.0'f32) + 10.0'f32 * p.drSteat - 18.0'f32 * p.drInflam,
      108.0'f32 + randRange(st, -16.0'f32, 22.0'f32),
    )
    p.drPeritCol = clampRgb(
      206.0'f32 + randRange(st, -18.0'f32, 18.0'f32),
      152.0'f32 + randRange(st, -20.0'f32, 18.0'f32) - 16.0'f32 * p.drInflam,
      142.0'f32 + randRange(st, -18.0'f32, 18.0'f32),
    )
    p.drNodeCol = clampRgb(
      194.0'f32 + randRange(st, -18.0'f32, 18.0'f32),
      132.0'f32 + randRange(st, -20.0'f32, 18.0'f32) - 14.0'f32 * p.drInflam,
      130.0'f32 + randRange(st, -18.0'f32, 18.0'f32),
    )
    let cTone = randRange(st, 34.0'f32, 58.0'f32)
    p.drToolCollar = rgb(cTone, cTone + 3.0'f32, cTone + 7.0'f32)
    let jTone = randRange(st, 174.0'f32, 206.0'f32)
    p.drToolJaw = rgb(jTone, jTone + 4.0'f32, jTone + 10.0'f32)

    # Realistic clinical suture palette (braided black silk, violet Vicryl, blue Prolene, undyed PDS)
    const sutPal = [
      rgb(46, 48, 56),    # black braided silk
      rgb(72, 54, 118),   # dyed violet Vicryl
      rgb(48, 86, 148),   # blue monofilament Prolene
      rgb(184, 176, 162), # undyed beige Vicryl
    ]
    let sIdx = int(nextRand01(st) * 3.999'f32)
    p.drSutureCol = sutPal[sIdx]

    # Realistic skin / mucosal tissue phantom spectrum across episodes
    const skinPal = [
      rgb(224, 152, 136), # pale porcine / light dermal phantom
      rgb(206, 132, 116), # medium warm dermal
      rgb(174, 108, 92),  # deeper warm skin tone
      rgb(198, 126, 124), # moist mucosal tissue
    ]
    let kIdx = int(nextRand01(st) * 3.999'f32)
    p.drSkinTone = mulRgb(skinPal[kIdx], p.drOrgMul[0])

proc applyAppearanceConfig*(
  p: var AppearanceParams,
  mode: int,
  rngSeed: int,
  cfg: openArray[float64],
) =
  p = defaultAppearanceParams()
  p.mode = AppearanceMode(clamp(mode, 0, 2))
  p.rngSeed = if rngSeed == 0: 1337'u32 else: uint32(rngSeed)
  if cfg.len >= AppearanceConfigLen:
    p.clinicalTools = cfg[0] > 0.5
    p.sutureUniform = cfg[1] > 0.5
    p.fatVeilOpacity = clamp(float32(cfg[2]), 0.0'f32, 1.0'f32)
    p.fatVeilThickness = clamp(float32(cfg[3]), 0.0'f32, 0.006'f32)
    p.lundNodeScale = clamp(float32(cfg[4]), 0.0'f32, 2.0'f32)
    p.vesselConfuse = clamp(float32(cfg[5]), 0.0'f32, 1.0'f32)
    p.hueJitter = clamp(float32(cfg[6]), 0.0'f32, 0.35'f32)
    p.satJitter = clamp(float32(cfg[7]), 0.0'f32, 0.40'f32)
    p.valJitter = clamp(float32(cfg[8]), 0.0'f32, 0.35'f32)
    p.wetnessJitter = clamp(float32(cfg[9]), 0.0'f32, 0.45'f32)
    p.bumpJitter = clamp(float32(cfg[10]), 0.0'f32, 0.45'f32)
    p.texFreqJitter = clamp(float32(cfg[11]), 0.0'f32, 0.35'f32)
    p.inflammation = clamp(float32(cfg[12]), 0.0'f32, 1.0'f32)
    p.steatosis = clamp(float32(cfg[13]), 0.0'f32, 1.0'f32)
    p.meshContrast = clamp(float32(cfg[14]), 0.0'f32, 1.0'f32)
  p.resampleAppearanceEpisode()

# Fast zero-alloc material styling helpers

func isClinical*(p: AppearanceParams): bool {.inline.} =
  p.mode != amTextbook

func styleTissueMat*(
  p: AppearanceParams,
  mat: Material,
  clinicalBase: Rgb,
  slot: int,
  isVessel = false,
  applyInflam = false,
  applySteatosis = false,
): Material {.inline.} =
  ## Leaves `mat` bit-identical in amTextbook; applies realistic clinical palette & DR otherwise.
  result = mat
  if p.mode == amTextbook:
    return
  let mixAmt = if isVessel: clamp(0.25'f32 + 0.75'f32 * p.vesselConfuse, 0.0'f32, 1.0'f32) else: 1.0'f32
  var col = lerpRgb(mat.base, clinicalBase, mixAmt)
  if applySteatosis and p.drSteat > 0.01'f32:
    col = lerpRgb(col, rgb(166, 108, 72), 0.42'f32 * p.drSteat)
  if applyInflam and p.drInflam > 0.01'f32:
    col = lerpRgb(col, rgb(186, 74, 78), 0.36'f32 * p.drInflam)
  let sIdx = clamp(slot, 0, 3)
  let mSlot = if isVessel: p.drVesselMul[sIdx] else: p.drOrgMul[sIdx]
  col = mulRgb(mulRgb(col, mSlot), p.drGlobMul)
  if p.mode == amRandomized and p.satJitter > 0.01'f32:
    let satM = clamp(1.0'f32 + (mSlot.r - mSlot.g) * p.satJitter * 2.2'f32, 0.72'f32, 1.28'f32)
    col = adjustSatVal(col, satM, 1.0'f32)
  result.base = col
  result.specGain = clamp(mat.specGain * p.drSpecMul, 0.10'f32, 0.92'f32)
  result.specPow = clamp(mat.specPow * p.drSpecPowMul, 10.0'f32, 92.0'f32)
  result.bumpAmp = clamp(mat.bumpAmp * p.drBumpMul, 0.0'f32, 0.55'f32)
  result.texFreq = clamp(mat.texFreq * p.drTexFreqMul, 120.0'f32, 460.0'f32)

func styleToolColors*(
  p: AppearanceParams,
  textbookCollar, textbookJaw: Rgb,
  toolVariant = 0,
): (Rgb, Rgb) {.inline.} =
  ## In clinical/randomized mode, replaces neon tool-ID sleeves with realistic black/charcoal PEEK
  ## EndoWrist housings and subtle metallic stainless/titanium finish differences across instruments.
  if not p.clinicalTools:
    return (textbookCollar, textbookJaw)
  let baseC = p.drToolCollar
  let baseJ = p.drToolJaw
  # Subtle realistic finish distinctions (gunmetal dissector, brushed titanium clip/tacker, polished scissors)
  let (cDelta, jDelta) =
    case toolVariant
    of 0: (rgb(0.0'f32, 0.0'f32, 0.0'f32), rgb(0.0'f32, 0.0'f32, 0.0'f32))
    of 1: (rgb(4.0'f32, 4.0'f32, 4.0'f32), rgb(-10.0'f32, -8.0'f32, -6.0'f32))
    of 2: (rgb(8.0'f32, 8.0'f32, 10.0'f32), rgb(10.0'f32, 12.0'f32, 14.0'f32))
    of 3: (rgb(-4.0'f32, -4.0'f32, -2.0'f32), rgb(14.0'f32, 14.0'f32, 16.0'f32))
    else: (rgb(2.0'f32, 2.0'f32, 4.0'f32), rgb(4.0'f32, 6.0'f32, 8.0'f32))
  (
    clampRgb(baseC.r + cDelta.r, baseC.g + cDelta.g, baseC.b + cDelta.b),
    clampRgb(baseJ.r + jDelta.r, baseJ.g + jDelta.g, baseJ.b + jDelta.b),
  )

func styleStripeColor*(p: AppearanceParams, textbookCol: Rgb): Rgb {.inline.} =
  if p.mode == amTextbook: return textbookCol
  let clinicalStripe = rgb(138, 156, 178)
  lerpRgb(clinicalStripe, textbookCol, clamp(p.meshContrast * 0.45'f32, 0.0'f32, 1.0'f32))
