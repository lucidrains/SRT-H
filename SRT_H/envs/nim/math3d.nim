## Pure 3D math, geometry queries, and marshalling helpers for XPBD surgical cores.

import std/math

type
  Vec3* = object
    x*, y*, z*: float64

  Quat* = object
    x*, y*, z*, w*: float64

  Mat3* = object
    c0*, c1*, c2*: Vec3 # column-major

const
  Vec3Zero* = Vec3(x: 0.0, y: 0.0, z: 0.0)
  QuatId* = Quat(x: 0.0, y: 0.0, z: 0.0, w: 1.0)
  Mat3Id* = Mat3(
    c0: Vec3(x: 1.0, y: 0.0, z: 0.0),
    c1: Vec3(x: 0.0, y: 1.0, z: 0.0),
    c2: Vec3(x: 0.0, y: 0.0, z: 1.0),
  )

{.push inline.}

func vec3*(x, y, z: float64): Vec3 = Vec3(x: x, y: y, z: z)
func `+`*(a, b: Vec3): Vec3 = vec3(a.x + b.x, a.y + b.y, a.z + b.z)
func `-`*(a, b: Vec3): Vec3 = vec3(a.x - b.x, a.y - b.y, a.z - b.z)
func `-`*(a: Vec3): Vec3 = vec3(-a.x, -a.y, -a.z)
func `*`*(a: Vec3, s: float64): Vec3 = vec3(a.x * s, a.y * s, a.z * s)
func `*`*(s: float64, a: Vec3): Vec3 = vec3(a.x * s, a.y * s, a.z * s)
func `/`*(a: Vec3, s: float64): Vec3 = (let inv = 1.0 / s; vec3(a.x * inv, a.y * inv, a.z * inv))
func `+=`*(a: var Vec3, b: Vec3) = (a.x += b.x; a.y += b.y; a.z += b.z)
func `-=`*(a: var Vec3, b: Vec3) = (a.x -= b.x; a.y -= b.y; a.z -= b.z)
func `*=`*(a: var Vec3, s: float64) = (a.x *= s; a.y *= s; a.z *= s)

func dot*(a, b: Vec3): float64 = a.x * b.x + a.y * b.y + a.z * b.z
func cross*(a, b: Vec3): Vec3 =
  vec3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x)
func norm2*(a: Vec3): float64 = dot(a, a)
func norm*(a: Vec3): float64 = sqrt(norm2(a))
func normalized*(v: Vec3, fallback = vec3(0.0, 0.0, 1.0)): Vec3 =
  let n = norm(v)
  if n > 1e-12: v / n else: fallback

func min3*(a, b, c: float64): float64 = min(a, min(b, c))
func max3*(a, b, c: float64): float64 = max(a, max(b, c))
func isFinite*(x: float64): bool = classify(x) notin {fcNan, fcInf, fcNegInf}

func qConj*(q: Quat): Quat = Quat(x: -q.x, y: -q.y, z: -q.z, w: q.w)

func qMul*(a, b: Quat): Quat =
  Quat(
    x: a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
    y: a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
    z: a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
    w: a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
  )

func qNorm*(q: Quat): Quat =
  let n = sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w)
  if n < 1e-14: return QuatId
  let inv = 1.0 / n
  Quat(x: q.x * inv, y: q.y * inv, z: q.z * inv, w: q.w * inv)

func qRot*(q: Quat, v: Vec3): Vec3 =
  let u = vec3(q.x, q.y, q.z)
  let t = 2.0 * cross(u, v)
  v + q.w * t + cross(u, t)

func qInvRot*(q: Quat, v: Vec3): Vec3 = qRot(qConj(q), v)

func qAxisZ*(q: Quat): Vec3 =
  vec3(
    2.0 * (q.x * q.z + q.w * q.y),
    2.0 * (q.y * q.z - q.w * q.x),
    1.0 - 2.0 * (q.x * q.x + q.y * q.y),
  )

func qNlerp*(a, b: Quat, t: float64): Quat =
  let d = a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w
  let bb = if d < 0.0: Quat(x: -b.x, y: -b.y, z: -b.z, w: -b.w) else: b
  let s = 1.0 - t
  qNorm(Quat(x: a.x * s + bb.x * t, y: a.y * s + bb.y * t, z: a.z * s + bb.z * t, w: a.w * s + bb.w * t))

func qApplyWorldDtheta*(q: Quat, dtheta: Vec3): Quat =
  let p = qMul(Quat(x: dtheta.x, y: dtheta.y, z: dtheta.z, w: 0.0), q)
  qNorm(Quat(x: q.x + 0.5 * p.x, y: q.y + 0.5 * p.y, z: q.z + 0.5 * p.z, w: q.w + 0.5 * p.w))

func qApplyLocalDtheta*(q: Quat, dtheta: Vec3): Quat =
  let p = qMul(q, Quat(x: dtheta.x, y: dtheta.y, z: dtheta.z, w: 0.0))
  qNorm(Quat(x: q.x + 0.5 * p.x, y: q.y + 0.5 * p.y, z: q.z + 0.5 * p.z, w: q.w + 0.5 * p.w))

func qFromTwoVectors*(a, b: Vec3): Quat =
  let u = normalized(a); let v = normalized(b); let c = dot(u, v)
  if c < -0.999999:
    let ortho = if abs(u.x) < 0.9: vec3(1.0, 0.0, 0.0) else: vec3(0.0, 1.0, 0.0)
    let ax = normalized(cross(u, ortho))
    return Quat(x: ax.x, y: ax.y, z: ax.z, w: 0.0)
  let cr = cross(u, v)
  qNorm(Quat(x: cr.x, y: cr.y, z: cr.z, w: 1.0 + c))

func qAngularVel*(qCurr, qPrev: Quat, invDt: float64): Vec3 =
  let dq = qMul(qCurr, qConj(qPrev))
  let s = if dq.w >= 0.0: 2.0 * invDt else: -2.0 * invDt
  vec3(dq.x * s, dq.y * s, dq.z * s)

func mat3ToQuat*(m: Mat3): Quat =
  ## Converts a right-handed orthonormal column-major Mat3 to a unit Quat (xyzw).
  let
    m00 = m.c0.x
    m01 = m.c1.x
    m02 = m.c2.x
    m10 = m.c0.y
    m11 = m.c1.y
    m12 = m.c2.y
    m20 = m.c0.z
    m21 = m.c1.z
    m22 = m.c2.z
    tr = m00 + m11 + m22
  if tr > 0.0:
    let s = 2.0 * sqrt(tr + 1.0)
    return qNorm(Quat(x: (m21 - m12) / s, y: (m02 - m20) / s, z: (m10 - m01) / s, w: 0.25 * s))
  elif m00 > m11 and m00 > m22:
    let s = 2.0 * sqrt(max(1e-18, 1.0 + m00 - m11 - m22))
    return qNorm(Quat(x: 0.25 * s, y: (m01 + m10) / s, z: (m02 + m20) / s, w: (m21 - m12) / s))
  elif m11 > m22:
    let s = 2.0 * sqrt(max(1e-18, 1.0 + m11 - m00 - m22))
    return qNorm(Quat(x: (m01 + m10) / s, y: 0.25 * s, z: (m12 + m21) / s, w: (m02 - m20) / s))
  else:
    let s = 2.0 * sqrt(max(1e-18, 1.0 + m22 - m00 - m11))
    return qNorm(Quat(x: (m02 + m20) / s, y: (m12 + m21) / s, z: 0.25 * s, w: (m10 - m01) / s))

func mat3*(c0, c1, c2: Vec3): Mat3 = Mat3(c0: c0, c1: c1, c2: c2)
func `*`*(m: Mat3, v: Vec3): Vec3 = m.c0 * v.x + m.c1 * v.y + m.c2 * v.z
func `*`*(a, b: Mat3): Mat3 = mat3(a * b.c0, a * b.c1, a * b.c2)
func transpose*(m: Mat3): Mat3 =
  mat3(vec3(m.c0.x, m.c1.x, m.c2.x), vec3(m.c0.y, m.c1.y, m.c2.y), vec3(m.c0.z, m.c1.z, m.c2.z))
func det*(m: Mat3): float64 = dot(m.c0, cross(m.c1, m.c2))

func inverse*(m: Mat3): Mat3 =
  let r0 = cross(m.c1, m.c2); let r1 = cross(m.c2, m.c0); let r2 = cross(m.c0, m.c1)
  let d = dot(m.c0, r0)
  if abs(d) < 1e-18: return Mat3Id
  let inv = 1.0 / d
  mat3(r0 * inv, r1 * inv, r2 * inv).transpose()

func pointSegDist2*(p, a, b: Vec3): float64 =
  let ab = b - a; let l2 = norm2(ab)
  let u = if l2 > 1e-14: clamp(dot(p - a, ab) / l2, 0.0, 1.0) else: 0.0
  norm2(p - (a + u * ab))

func closestPointsSegments*(p1, q1, p2, q2: Vec3, s, t: var float64, c1, c2: var Vec3) =
  let d1 = q1 - p1; let d2 = q2 - p2; let r = p1 - p2
  let a = dot(d1, d1); let e = dot(d2, d2); let f = dot(d2, r)
  const eps = 1e-12
  if a <= eps and e <= eps:
    s = 0.0; t = 0.0; c1 = p1; c2 = p2
    return
  if a <= eps:
    s = 0.0; t = clamp(f / e, 0.0, 1.0)
  else:
    let c = dot(d1, r)
    if e <= eps:
      t = 0.0; s = clamp(-c / a, 0.0, 1.0)
    else:
      let b = dot(d1, d2); let denom = a * e - b * b
      s = if denom > eps: clamp((b * f - c * e) / denom, 0.0, 1.0) else: 0.0
      t = (b * s + f) / e
      if t < 0.0: (t = 0.0; s = clamp(-c / a, 0.0, 1.0))
      elif t > 1.0: (t = 1.0; s = clamp((b - c) / a, 0.0, 1.0))
  c1 = p1 + d1 * s
  c2 = p2 + d2 * t

func closestPointTriangleBary*(p, a, b, c: Vec3, bw: var array[3, float64]): Vec3 =
  let ab = b - a; let ac = c - a; let ap = p - a
  let d1 = dot(ab, ap); let d2 = dot(ac, ap)
  if d1 <= 0.0 and d2 <= 0.0:
    bw = [1.0, 0.0, 0.0]; return a
  let bp = p - b; let d3 = dot(ab, bp); let d4 = dot(ac, bp)
  if d3 >= 0.0 and d4 <= d3:
    bw = [0.0, 1.0, 0.0]; return b
  let vc = d1 * d4 - d3 * d2
  if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
    let v = d1 / (d1 - d3)
    bw = [1.0 - v, v, 0.0]; return a + ab * v
  let cp = p - c; let d5 = dot(ab, cp); let d6 = dot(ac, cp)
  if d6 >= 0.0 and d5 <= d6:
    bw = [0.0, 0.0, 1.0]; return c
  let vb = d5 * d2 - d1 * d6
  if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
    let w = d2 / (d2 - d6)
    bw = [1.0 - w, 0.0, w]; return a + ac * w
  let va = d3 * d6 - d5 * d4
  if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
    let w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
    bw = [0.0, 1.0 - w, w]; return b + (c - b) * w
  let inv = 1.0 / (va + vb + vc)
  let v = vb * inv; let w = vc * inv
  bw = [1.0 - v - w, v, w]
  a + ab * v + ac * w

func closestPointTriangle*(p, a, b, c: Vec3): Vec3 =
  var bw: array[3, float64]
  closestPointTriangleBary(p, a, b, c, bw)

func closestPointsSegTriangle*(
  p0, p1, a, b, c: Vec3,
  segU: var float64, cSeg, cTri: var Vec3, bw: var array[3, float64]
) =
  ## Exact closest points between line segment (p0, p1) and triangle (a, b, c).
  let d = p1 - p0
  let ab = b - a; let ac = c - a
  let n = cross(ab, ac)
  let n2 = norm2(n)

  # 1. Check direct interior intersection (distance = 0)
  if n2 > 1e-24:
    let denom = dot(d, n)
    if abs(denom) > 1e-14:
      let t = dot(a - p0, n) / denom
      if t >= 0.0 and t <= 1.0:
        let q = p0 + d * t
        let e0 = cross(b - a, q - a)
        let e1 = cross(c - b, q - b)
        let e2 = cross(a - c, q - c)
        if dot(e0, n) >= -1e-16 and dot(e1, n) >= -1e-16 and dot(e2, n) >= -1e-16:
          let invN2 = 1.0 / n2
          let w0 = clamp(dot(e1, n) * invN2, 0.0, 1.0)
          let w1 = clamp(dot(e2, n) * invN2, 0.0, 1.0)
          let w2 = max(0.0, 1.0 - w0 - w1)
          let ws = w0 + w1 + w2
          bw = if ws > 1e-14: [w0 / ws, w1 / ws, w2 / ws] else: [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]
          segU = t; cSeg = q; cTri = q
          return

  # 2. boundary candidates: segment endpoints vs triangle, then segment vs 3 triangle edges
  var bestD2 = 1e30
  var bwCand: array[3, float64]
  template tryCand(uCand: float64, csCand, ctCand: Vec3, bwVal: array[3, float64]) =
    let d2 = norm2(csCand - ctCand)
    if d2 < bestD2:
      bestD2 = d2; segU = uCand; cSeg = csCand; cTri = ctCand; bw = bwVal

  tryCand(0.0, p0, closestPointTriangleBary(p0, a, b, c, bwCand), bwCand)
  tryCand(1.0, p1, closestPointTriangleBary(p1, a, b, c, bwCand), bwCand)

  var s, t: float64; var cs, ct: Vec3
  closestPointsSegments(p0, p1, a, b, s, t, cs, ct); tryCand(s, cs, ct, [1.0 - t, t, 0.0])
  closestPointsSegments(p0, p1, b, c, s, t, cs, ct); tryCand(s, cs, ct, [0.0, 1.0 - t, t])
  closestPointsSegments(p0, p1, c, a, s, t, cs, ct); tryCand(s, cs, ct, [t, 0.0, 1.0 - t])

func tetBarycentric*(p, a, b, c, d: Vec3, w: var array[4, float64]): bool =
  let m = mat3(b - a, c - a, d - a)
  if abs(m.det()) < 1e-18: return false
  let uvw = m.inverse() * (p - a)
  w = [1.0 - uvw.x - uvw.y - uvw.z, uvw.x, uvw.y, uvw.z]
  w[0] >= -1e-5 and w[1] >= -1e-5 and w[2] >= -1e-5 and w[3] >= -1e-5

func triAabbContains*(p, a, b, c: Vec3, pad: float64): bool =
  p.x >= min3(a.x, b.x, c.x) - pad and p.x <= max3(a.x, b.x, c.x) + pad and
  p.y >= min3(a.y, b.y, c.y) - pad and p.y <= max3(a.y, b.y, c.y) + pad and
  p.z >= min3(a.z, b.z, c.z) - pad and p.z <= max3(a.z, b.z, c.z) + pad

func segTriAabbOverlap*(p0, p1, a, b, c: Vec3, pad: float64): bool =
  max(p0.x, p1.x) + pad >= min3(a.x, b.x, c.x) and min(p0.x, p1.x) - pad <= max3(a.x, b.x, c.x) and
  max(p0.y, p1.y) + pad >= min3(a.y, b.y, c.y) and min(p0.y, p1.y) - pad <= max3(a.y, b.y, c.y) and
  max(p0.z, p1.z) + pad >= min3(a.z, b.z, c.z) and min(p0.z, p1.z) - pad <= max3(a.z, b.z, c.z)

{.pop.}

func packVec3s*(xs: openArray[Vec3]): seq[float64] =
  result = newSeqUninit[float64](xs.len * 3)
  for i, v in xs:
    result[3 * i + 0] = v.x
    result[3 * i + 1] = v.y
    result[3 * i + 2] = v.z

template defineHandlePool*(T: typedesc, poolVar, freeVar: untyped) =
  var
    poolVar: seq[T]
    freeVar: seq[int]

  proc allocHandle(obj: T): int =
    if freeVar.len > 0:
      result = freeVar.pop()
      poolVar[result] = obj
    else:
      result = poolVar.len
      poolVar.add(obj)

  proc releaseHandle(h: int) =
    if h >= 0 and h < poolVar.len and not poolVar[h].isNil:
      poolVar[h] = nil
      freeVar.add(h)
