"""World-batched Metal GPU XPBD Suture Rod + Bimanual dVRK Driver Physics Engine.

Simulates N parallel surgical knot-tying worlds directly on Apple Silicon GPU via
`mlx.core.fast.metal_kernel` (1 threadgroup of 32 SIMD lanes per world, all per-world
state resident in on-chip threadgroup SRAM):
  - Inextensible 64-node braided suture rod (even-odd parallel Gauss-Seidel XPBD stretch)
  - 3-color parallel discrete Laplacian curvature bending elasticity
  - 32-lane parallel swept segment-segment broadphase + deterministic serial narrowphase
    with `prevNormal` anti-tunneling protection & exact accumulated Coulomb friction cone
  - Articulated 2-stage bimanual dVRK EndoWrist driver barrels & shafts (smooth two-capsule
    kinematics from `suture_warp.env`), dynamic open/close node grasping, and tool friction
  - Optional per-world cylindrical post (Capstan benchmark / clove hitch / vessel ligation)
    and dermal floor / wound-pad collision with static & dynamic Coulomb friction
"""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from suture_warp.assets import (
    BRIDGE_BOT_Z,
    HOLE_COL_HALF,
    HOLE_DX,
    JAW_PINCH_Z,
    RCM_LEFT,
    RCM_RIGHT,
    SKIN_CENTER,
    SKIN_TOP,
    TUNNEL_FLOOR_Z,
    default,
    exists,
)
from suture_warp.env import dvrk_fk_batch

N_NODES = 64
N_SEGS = N_NODES - 1
N_PAIRS = (N_SEGS - 2) * (N_SEGS - 1) // 2   # j >= i + 2 -> 61 * 62 / 2 = 1891
MAX_CON = 64


@dataclass
class KnotPhysicsConfig:
    dt: float = 1.0 / 60.0
    substeps: int = 16
    solver_iters: int = 4
    gravity_z: float = -1.8
    suture_radius: float = 0.00075
    suture_total_mass: float = 0.0006
    bend_compliance: float = 2.5          # XPBD curvature compliance (flexible Vicryl 2-0 braid)
    damping: float = 5.5
    suture_mu_s: float = 0.48
    suture_mu_d: float = 0.40
    tool_mu_s: float = 0.24
    tool_mu_d: float = 0.18
    tool_radius: float = 0.0023
    floor_z: float = SKIN_TOP
    floor_mu_s: float = 0.35
    floor_mu_d: float = 0.28
    grasp_radius: float = 0.0048
    grasp_close_thresh: float = 0.22
    grasp_open_thresh: float = 0.40


_METAL_HEADER = f"""
#include <metal_stdlib>
using namespace metal;

constant uint KN_N = {N_NODES};
constant uint KN_SEG = {N_SEGS};
constant uint KN_PAIRS = {N_PAIRS};
constant uint KN_MAX_CON = {MAX_CON};

inline float3 load3(const threadgroup float* arr, uint i) {{
    uint b = i * 3u;
    return float3(arr[b], arr[b + 1u], arr[b + 2u]);
}}

inline float3 drv_lerp(const threadgroup float* prev_b, const threadgroup float* cur_b, uint a, uint part, float frac) {{
    uint o = a * 9u + part * 3u;
    float3 p0 = float3(prev_b[o], prev_b[o + 1u], prev_b[o + 2u]);
    float3 p1 = float3(cur_b[o],  cur_b[o + 1u],  cur_b[o + 2u]);
    return p0 + (p1 - p0) * frac;
}}

inline void store3(threadgroup float* arr, uint i, float3 v) {{
    uint b = i * 3u;
    arr[b] = v.x; arr[b + 1u] = v.y; arr[b + 2u] = v.z;
}}

inline void add3(threadgroup float* arr, uint i, float3 dv) {{
    uint b = i * 3u;
    arr[b] += dv.x; arr[b + 1u] += dv.y; arr[b + 2u] += dv.z;
}}

inline void closest_points_segments(
    float3 p1, float3 q1, float3 p2, float3 q2,
    thread float& s, thread float& t, thread float3& c1, thread float3& c2
) {{
    float3 d1 = q1 - p1;
    float3 d2 = q2 - p2;
    float3 r  = p1 - p2;
    float a = dot(d1, d1);
    float e = dot(d2, d2);
    float f = dot(d2, r);
    const float eps = 1e-12f;

    if (a <= eps && e <= eps) {{
        s = 0.0f; t = 0.0f; c1 = p1; c2 = p2; return;
    }}
    if (a <= eps) {{
        s = 0.0f;
        t = clamp(f / max(e, eps), 0.0f, 1.0f);
    }} else {{
        float c = dot(d1, r);
        if (e <= eps) {{
            t = 0.0f;
            s = clamp(-c / max(a, eps), 0.0f, 1.0f);
        }} else {{
            float b = dot(d1, d2);
            float denom = a * e - b * b;
            s = (denom > eps) ? clamp((b * f - c * e) / denom, 0.0f, 1.0f) : 0.0f;
            float tnom = b * s + f;
            if (tnom < 0.0f) {{
                t = 0.0f;
                s = clamp(-c / max(a, eps), 0.0f, 1.0f);
            }} else if (tnom > e) {{
                t = 1.0f;
                s = clamp((b - c) / max(a, eps), 0.0f, 1.0f);
            }} else {{
                t = tnom / e;
            }}
        }}
    }}
    c1 = p1 + d1 * s;
    c2 = p2 + d2 * t;
}}

inline float3 clamp_friction_cone(
    thread float3& lamT,
    float3 relDisp,
    float3 n,
    float wEff,
    float lamN,
    float muS,
    float muD
) {{
    float3 relT = relDisp - dot(relDisp, n) * n;
    float3 dlamTry = -relT / max(wEff, 1e-12f);
    float3 cand = lamT + dlamTry;
    float cNorm = length(cand);
    float maxS = muS * lamN;
    float3 newLamT = cand;
    if (cNorm > maxS && cNorm > 1e-12f) {{
        newLamT = cand * ((muD * lamN) / cNorm);
    }}
    float3 delta = newLamT - lamT;
    lamT = newLamT;
    return delta;
}}

// Decode flat pair index p in [0, KN_PAIRS) into (i, j) with 0 <= i < j - 1 < KN_SEG - 1
inline void decode_pair(uint p, thread uint& out_i, thread uint& out_j) {{
    // Row i has (KN_SEG - 2 - i) pairs, starting from i = 0 (61 pairs) down to i = 60 (1 pair).
    // Invert triangular number: rem = KN_PAIRS - 1 - p, r = floor((sqrt(8*rem + 1) - 1) / 2)
    float rem = float(KN_PAIRS - 1u - p);
    uint r = uint(floor(0.5f * (sqrt(8.0f * rem + 1.0f) - 1.0f)));
    // Safeguard float rounding
    while ((r + 1u) * (r + 2u) / 2u <= uint(KN_PAIRS - 1u - p)) r += 1u;
    while (r * (r + 1u) / 2u > uint(KN_PAIRS - 1u - p)) r -= 1u;
    uint i = (KN_SEG - 3u) - r;
    uint row_start = KN_PAIRS - ((r + 1u) * (r + 2u) / 2u);
    uint j = i + 2u + (p - row_start);
    out_i = i;
    out_j = j;
}}
"""

_METAL_SOURCE = """
    uint w = threadgroup_position_in_grid.x;
    uint lane = thread_position_in_threadgroup.x;
    uint nworld = uint(params[0]);
    if (w >= nworld) return;

    // Unpack global simulation parameters
    uint substeps       = uint(params[1]);
    uint solver_iters   = uint(params[2]);
    float dt            = params[3];
    float grav_z        = params[4];
    float r_sut         = params[5];
    float bend_comp     = params[6];
    float damping       = params[7];
    float mu_s          = params[8];
    float mu_d          = params[9];
    float tool_mu_s     = params[10];
    float tool_mu_d     = params[11];
    float r_tool        = params[12];
    float floor_mu_s    = params[13];
    float floor_mu_d    = params[14];
    float grasp_rad     = params[15];
    float jaw_close_th  = params[16];
    float jaw_open_th   = params[17];

    float h = dt / float(max(substeps, 1u));
    float inv_h = 1.0f / h;
    float inv_h2 = inv_h * inv_h;
    float damp_lin = exp(-damping * h);
    float max_disp = 1.25f * r_sut;
    float two_r = 2.0f * r_sut;
    float broad_margin = two_r + 0.0006f;
    float thresh2 = (two_r + 0.0007f) * (two_r + 0.0007f);

    // Threadgroup SRAM (~13.5 KB total per world)
    threadgroup float tg_pos[KN_N * 3];
    threadgroup float tg_prev[KN_N * 3];
    threadgroup float tg_vel[KN_N * 3];
    threadgroup float tg_inv_m[KN_N];
    threadgroup float tg_rest_l[KN_SEG];
    threadgroup float tg_ext_f[KN_N * 3];

    threadgroup float tg_smin[KN_SEG * 3];
    threadgroup float tg_smax[KN_SEG * 3];

    threadgroup atomic_uint tg_ncon;
    threadgroup uint  tg_con_pack[KN_MAX_CON];
    threadgroup float tg_con_pn[KN_MAX_CON * 3];
    threadgroup uchar tg_con_has_pn[KN_MAX_CON];
    threadgroup float tg_con_lamN[KN_MAX_CON];
    threadgroup float tg_con_lamT[KN_MAX_CON * 3];

    threadgroup float tg_drv_lamN[2 * KN_SEG];
    threadgroup float tg_drv_lamT[2 * KN_SEG * 3];
    threadgroup float tg_cyl_lamN[KN_SEG];
    threadgroup float tg_cyl_lamT[KN_SEG * 3];

    threadgroup int   tg_grasp[2];
    threadgroup uint  tg_tunnels;
    threadgroup float tg_floor_z;
    threadgroup float tg_cyl[8];      // p0.xyz, p1.xyz, radius, active
    threadgroup float tg_derm[7];     // dermal_on, hx, hy, hdx, r_hole, z_bot, z_tun
    threadgroup float tg_drv_prev[2 * 9];  // per arm: back(3), wrist(3), tip(3)
    threadgroup float tg_drv_cur[2 * 9];   // per arm: back(3), wrist(3), tip(3)
    threadgroup float tg_jaw_cmd[2];

    // Load per-world state into threadgroup SRAM (2 nodes per lane)
    uint base_n3 = w * KN_N * 3u;
    uint base_n  = w * KN_N;
    uint base_s  = w * KN_SEG;

    for (uint k = 0u; k < 2u; ++k) {
        uint i = lane + k * 32u;
        if (i < KN_N) {
            uint b = i * 3u;
            tg_pos[b]      = pos_in[base_n3 + b];
            tg_pos[b + 1u] = pos_in[base_n3 + b + 1u];
            tg_pos[b + 2u] = pos_in[base_n3 + b + 2u];
            tg_vel[b]      = vel_in[base_n3 + b];
            tg_vel[b + 1u] = vel_in[base_n3 + b + 1u];
            tg_vel[b + 2u] = vel_in[base_n3 + b + 2u];
            tg_ext_f[b]      = ext_f_in[base_n3 + b];
            tg_ext_f[b + 1u] = ext_f_in[base_n3 + b + 1u];
            tg_ext_f[b + 2u] = ext_f_in[base_n3 + b + 2u];
            tg_inv_m[i] = inv_m_in[base_n + i];
        }
        if (i < KN_SEG) {
            tg_rest_l[i] = rest_l_in[base_s + i];
        }
    }

    if (lane == 0u) {
        tg_grasp[0] = grasp_in[w * 2u + 0u];
        tg_grasp[1] = grasp_in[w * 2u + 1u];
        tg_tunnels = 0u;
        tg_floor_z = aux_in[w * 16u + 0u];
        for (uint c = 0u; c < 8u; ++c) tg_cyl[c] = aux_in[w * 16u + 1u + c];
        for (uint c = 0u; c < 7u; ++c) tg_derm[c] = aux_in[w * 16u + 9u + c];
        tg_jaw_cmd[0] = drv_cur_in[w * 20u + 18u];
        tg_jaw_cmd[1] = drv_cur_in[w * 20u + 19u];
    }
    if (lane < 18u) {
        tg_drv_prev[lane] = drv_prev_in[w * 20u + lane];
        tg_drv_cur[lane]  = drv_cur_in[w * 20u + lane];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float3 cyl_p0 = float3(tg_cyl[0], tg_cyl[1], tg_cyl[2]);
    float3 cyl_p1 = float3(tg_cyl[3], tg_cyl[4], tg_cyl[5]);
    float  cyl_r  = tg_cyl[6];
    bool   cyl_on = (tg_cyl[7] > 0.5f);
    bool   derm_on = (tg_derm[0] > 0.5f);
    float  d_hx    = tg_derm[1];
    float  d_hy    = tg_derm[2];
    float  d_hdx   = tg_derm[3];
    float  d_rhole = tg_derm[4];
    float  d_zbot  = tg_derm[5];
    float  d_ztun  = tg_derm[6];
    float  z_min   = tg_floor_z + r_sut;

    // Substep loop
    for (uint sub = 0u; sub < substeps; ++sub) {
        float frac0 = float(sub) / float(substeps);
        float frac1 = float(sub + 1u) / float(substeps);

        // 1. Symplectic prediction (32 lanes parallel)
        for (uint k = 0u; k < 2u; ++k) {
            uint i = lane + k * 32u;
            if (i < KN_N) {
                float3 p = load3(tg_pos, i);
                store3(tg_prev, i, p);
                float im = tg_inv_m[i];
                if (im > 0.0f) {
                    float3 v = load3(tg_vel, i);
                    float3 ef = load3(tg_ext_f, i);
                    v = (v + (float3(0.0f, 0.0f, grav_z) + ef * im) * h) * damp_lin;
                    float3 dp = v * h;
                    float dlen = length(dp);
                    if (dlen > max_disp) dp *= (max_disp / dlen);
                    store3(tg_pos, i, p + dp);
                    store3(tg_vel, i, v);
                }
            }
        }

        // Zero per-substep capsule friction accumulators
        for (uint k = 0u; k < 2u; ++k) {
            uint s = lane + k * 32u;
            if (s < KN_SEG) {
                tg_drv_lamN[s] = 0.0f;
                tg_drv_lamN[KN_SEG + s] = 0.0f;
                store3(tg_drv_lamT, s, float3(0.0f));
                store3(tg_drv_lamT, KN_SEG + s, float3(0.0f));
                tg_cyl_lamN[s] = 0.0f;
                store3(tg_cyl_lamT, s, float3(0.0f));
            }
        }

        if (lane == 0u) {
            atomic_store_explicit(&tg_ncon, 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Dynamic jaw grasp acquire / release (lane 0)
        if (lane == 0u) {
            for (uint a = 0u; a < 2u; ++a) {
                float jaw = tg_jaw_cmd[a];
                if (jaw > jaw_open_th) {
                    tg_grasp[a] = -1;
                } else if (jaw < jaw_close_th && tg_grasp[a] < 0) {
                    int other = tg_grasp[1u - a];
                    float best_d2 = grasp_rad * grasp_rad;
                    int best_i = -1;
                    float3 tip = drv_lerp(tg_drv_prev, tg_drv_cur, a, 2u, frac1);
                    for (uint i = 0u; i < KN_N; ++i) {
                        if (tg_inv_m[i] <= 0.0f) continue;
                        if (other >= 0 && abs(int(i) - other) <= 1) continue;
                        float3 d = load3(tg_pos, i) - tip;
                        float d2 = dot(d, d);
                        if (d2 < best_d2) {
                            best_d2 = d2;
                            best_i = int(i);
                        }
                    }
                    if (best_i >= 0) tg_grasp[a] = best_i;
                }
            }
        }

        // 3. Swept segment AABBs (32 lanes parallel)
        for (uint k = 0u; k < 2u; ++k) {
            uint i = lane + k * 32u;
            if (i < KN_SEG) {
                float3 a0 = load3(tg_pos, i);
                float3 b0 = load3(tg_pos, i + 1u);
                float3 pa = load3(tg_prev, i);
                float3 pb = load3(tg_prev, i + 1u);
                float3 lo = min(min(a0, b0), min(pa, pb)) - float3(broad_margin);
                float3 hi = max(max(a0, b0), max(pa, pb)) + float3(broad_margin);
                store3(tg_smin, i, lo);
                store3(tg_smax, i, hi);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. 32-lane parallel all-pairs broadphase + swept contact creation
        for (uint p = lane; p < KN_PAIRS; p += 32u) {
            uint i, j;
            decode_pair(p, i, j);
            float3 lo_i = load3(tg_smin, i);
            float3 hi_i = load3(tg_smax, i);
            float3 lo_j = load3(tg_smin, j);
            float3 hi_j = load3(tg_smax, j);
            if (hi_i.x < lo_j.x || hi_j.x < lo_i.x ||
                hi_i.y < lo_j.y || hi_j.y < lo_i.y ||
                hi_i.z < lo_j.z || hi_j.z < lo_i.z) continue;

            float u0, v0, u1, v1;
            float3 c10, c20, c11, c21;
            closest_points_segments(
                load3(tg_prev, i), load3(tg_prev, i + 1u),
                load3(tg_prev, j), load3(tg_prev, j + 1u),
                u0, v0, c10, c20
            );
            float3 d0 = c10 - c20;
            float d0n2 = dot(d0, d0);
            closest_points_segments(
                load3(tg_pos, i), load3(tg_pos, i + 1u),
                load3(tg_pos, j), load3(tg_pos, j + 1u),
                u1, v1, c11, c21
            );
            float3 d1 = c11 - c21;
            if (d0n2 < thresh2 || dot(d1, d1) < thresh2) {
                uint slot = atomic_fetch_add_explicit(&tg_ncon, 1u, memory_order_relaxed);
                if (slot < KN_MAX_CON) {
                    tg_con_pack[slot] = (i << 16u) | j;
                    float d0n = sqrt(d0n2);
                    if (d0n > 1e-8f) {
                        store3(tg_con_pn, slot, d0 / d0n);
                        tg_con_has_pn[slot] = 1u;
                    } else {
                        store3(tg_con_pn, slot, float3(0.0f, 0.0f, 1.0f));
                        tg_con_has_pn[slot] = 0u;
                    }
                    tg_con_lamN[slot] = 0.0f;
                    store3(tg_con_lamT, slot, float3(0.0f));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint ncon = min(atomic_load_explicit(&tg_ncon, memory_order_relaxed), KN_MAX_CON);

        // 5. XPBD solver iterations
        for (uint it = 0u; it < solver_iters; ++it) {
            // 5a. Driver grasp pinning (lane 0)
            if (lane == 0u) {
                for (uint a = 0u; a < 2u; ++a) {
                    int gi = tg_grasp[a];
                    if (gi >= 0 && gi < int(KN_N) && tg_inv_m[uint(gi)] > 0.0f) {
                        float3 tip_a = drv_lerp(tg_drv_prev, tg_drv_cur, a, 2u, frac1);
                        float3 err = tip_a - load3(tg_pos, uint(gi));
                        float dist = length(err);
                        if (dist > 1e-9f) {
                            float im = tg_inv_m[uint(gi)];
                            float dlam = dist / (im + 1e-8f * inv_h2);
                            add3(tg_pos, uint(gi), (im * dlam / dist) * err);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 5b. Even-odd parallel inextensible stretch constraints (4 sweeps = rock-solid <1% stretch!)
            for (uint sw = 0u; sw < 4u; ++sw) {
                uint parity0 = (sw + it) & 1u;
                for (uint p = 0u; p < 2u; ++p) {
                    uint i = 2u * lane + (parity0 ^ p);
                    if (i < KN_SEG) {
                        float w0 = tg_inv_m[i];
                        float w1 = tg_inv_m[i + 1u];
                        float wsum = w0 + w1;
                        if (wsum > 1e-12f) {
                            float3 p0 = load3(tg_pos, i);
                            float3 p1 = load3(tg_pos, i + 1u);
                            float3 diff = p1 - p0;
                            float d = length(diff);
                            if (d > 1e-9f) {
                                float dlam = -(d - tg_rest_l[i]) / wsum;
                                float3 corr = (dlam / d) * diff;
                                if (w0 > 0.0f) store3(tg_pos, i, p0 - w0 * corr);
                                if (w1 > 0.0f) store3(tg_pos, i + 1u, p1 + w1 * corr);
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }

            // 5c. 3-color parallel discrete Laplacian curvature bending elasticity
            if (bend_comp > 0.0f) {
                float alpha_b = bend_comp * inv_h2;
                for (uint c = 0u; c < 3u; ++c) {
                    uint i = 3u * lane + c;
                    if (i + 2u < KN_N) {
                        float w0 = tg_inv_m[i];
                        float w1 = tg_inv_m[i + 1u];
                        float w2 = tg_inv_m[i + 2u];
                        float wsum = 0.25f * w0 + w1 + 0.25f * w2 + alpha_b;
                        if (wsum > 1e-12f) {
                            float3 p0 = load3(tg_pos, i);
                            float3 p1 = load3(tg_pos, i + 1u);
                            float3 p2 = load3(tg_pos, i + 2u);
                            float3 C = p1 - 0.5f * (p0 + p2);
                            float3 dlam = -C / wsum;
                            if (w0 > 0.0f) store3(tg_pos, i,      p0 - (0.5f * w0) * dlam);
                            if (w1 > 0.0f) store3(tg_pos, i + 1u, p1 + w1 * dlam);
                            if (w2 > 0.0f) store3(tg_pos, i + 2u, p2 - (0.5f * w2) * dlam);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }

            // 5d. Swept self-contacts + anti-tunneling + exact Coulomb friction (lane 0, zero race!)
            if (lane == 0u && ncon > 0u) {
                for (uint ci = 0u; ci < ncon; ++ci) {
                    uint pk = tg_con_pack[ci];
                    uint i = pk >> 16u;
                    uint j = pk & 0xFFFFu;
                    float u, v;
                    float3 c1, c2;
                    closest_points_segments(
                        load3(tg_pos, i), load3(tg_pos, i + 1u),
                        load3(tg_pos, j), load3(tg_pos, j + 1u),
                        u, v, c1, c2
                    );
                    float3 dVec = c1 - c2;
                    float dist = length(dVec);
                    float3 pn = load3(tg_con_pn, ci);
                    bool has_pn = (tg_con_has_pn[ci] != 0u);
                    float lamN = tg_con_lamN[ci];

                    float3 n;
                    float pen = 0.0f;
                    if (has_pn && dot(dVec, pn) < 0.0f) {
                        n = pn;
                        pen = two_r + dist;
                        if (it == 0u) tg_tunnels += 1u;
                    } else if (dist < two_r) {
                        n = (dist > 1e-8f) ? (dVec / dist) : (has_pn ? pn : float3(0.0f, 0.0f, 1.0f));
                        pen = two_r - dist;
                    } else if (lamN <= 0.0f) {
                        continue;
                    } else {
                        n = (dist > 1e-8f) ? (dVec / dist) : (has_pn ? pn : float3(0.0f, 0.0f, 1.0f));
                    }

                    float b0 = 1.0f - u, b1 = u, b2 = 1.0f - v, b3 = v;
                    float w0 = tg_inv_m[i], w1 = tg_inv_m[i + 1u];
                    float w2 = tg_inv_m[j], w3 = tg_inv_m[j + 1u];
                    float wEff = max(
                        w0 * b0 * b0 + w1 * b1 * b1 + w2 * b2 * b2 + w3 * b3 * b3,
                        0.5f * max(max(w0 * b0, w1 * b1), max(w2 * b2, w3 * b3))
                    );
                    if (wEff <= 1e-12f) continue;

                    if (pen > 0.0f) {
                        float dlamN = pen / wEff;
                        lamN += dlamN;
                        tg_con_lamN[ci] = lamN;
                        add3(tg_pos, i,      (w0 * b0 * dlamN) * n);
                        add3(tg_pos, i + 1u, (w1 * b1 * dlamN) * n);
                        add3(tg_pos, j,     -(w2 * b2 * dlamN) * n);
                        add3(tg_pos, j + 1u,-(w3 * b3 * dlamN) * n);
                    }

                    if (lamN > 0.0f && mu_s > 0.0f) {
                        float3 cur1 = load3(tg_pos, i) * b0 + load3(tg_pos, i + 1u) * b1;
                        float3 pre1 = load3(tg_prev, i) * b0 + load3(tg_prev, i + 1u) * b1;
                        float3 cur2 = load3(tg_pos, j) * b2 + load3(tg_pos, j + 1u) * b3;
                        float3 pre2 = load3(tg_prev, j) * b2 + load3(tg_prev, j + 1u) * b3;
                        float3 relDisp = (cur1 - pre1) - (cur2 - pre2);
                        float3 lamT = load3(tg_con_lamT, ci);
                        float3 dlamT = clamp_friction_cone(lamT, relDisp, n, wEff, lamN, mu_s, mu_d);
                        store3(tg_con_lamT, ci, lamT);
                        add3(tg_pos, i,      (w0 * b0) * dlamT);
                        add3(tg_pos, i + 1u, (w1 * b1) * dlamT);
                        add3(tg_pos, j,     -(w2 * b2) * dlamT);
                        add3(tg_pos, j + 1u,-(w3 * b3) * dlamT);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 5e. Even-odd parallel driver barrel & shaft capsule projection + optional post
            for (uint parity = 0u; parity < 2u; ++parity) {
                uint i = 2u * lane + parity;
                if (i < KN_SEG) {
                    float w0 = tg_inv_m[i];
                    float w1 = tg_inv_m[i + 1u];

                    // Optional rigid cylindrical post (Capstan / clove hitch / vessel)
                    if (cyl_on && (w0 + w1) > 1e-12f) {
                        float minD = cyl_r + r_sut;
                        float u, v;
                        float3 cSut, cCap;
                        closest_points_segments(load3(tg_pos, i), load3(tg_pos, i + 1u), cyl_p0, cyl_p1, u, v, cSut, cCap);
                        float3 dVec = cSut - cCap;
                        float dist = length(dVec);
                        float lamN = tg_cyl_lamN[i];
                        if (dist < minD || lamN > 0.0f) {
                            float3 n = (dist > 1e-8f) ? (dVec / dist) : float3(0.0f, 0.0f, 1.0f);
                            float b0 = 1.0f - u, b1 = u;
                            float wEff = max(w0 * b0 * b0 + w1 * b1 * b1, 0.5f * max(w0 * b0, w1 * b1));
                            if (wEff > 1e-12f) {
                                if (dist < minD) {
                                    float dlamN = (minD - dist) / wEff;
                                    lamN += dlamN;
                                    tg_cyl_lamN[i] = lamN;
                                    add3(tg_pos, i,      (w0 * b0 * dlamN) * n);
                                    add3(tg_pos, i + 1u, (w1 * b1 * dlamN) * n);
                                }
                                if (lamN > 0.0f && mu_s > 0.0f) {
                                    float3 curP = load3(tg_pos, i) * b0 + load3(tg_pos, i + 1u) * b1;
                                    float3 preP = load3(tg_prev, i) * b0 + load3(tg_prev, i + 1u) * b1;
                                    float3 lamT = load3(tg_cyl_lamT, i);
                                    float3 dlamT = clamp_friction_cone(lamT, curP - preP, n, wEff, lamN, mu_s, mu_d);
                                    store3(tg_cyl_lamT, i, lamT);
                                    add3(tg_pos, i,      (w0 * b0) * dlamT);
                                    add3(tg_pos, i + 1u, (w1 * b1) * dlamT);
                                }
                            }
                        }
                    }

                    // Two bimanual articulated dVRK driver barrels (wrist-to-tip & shaft-to-wrist)
                    for (uint a = 0u; a < 2u; ++a) {
                        int excl = tg_grasp[a];
                        if (excl >= 0 && (abs(int(i) - excl) <= 1 || abs(int(i + 1u) - excl) <= 1)) continue;
                        if ((w0 + w1) <= 1e-12f) continue;

                        float3 bk1 = drv_lerp(tg_drv_prev, tg_drv_cur, a, 0u, frac1);
                        float3 wr1 = drv_lerp(tg_drv_prev, tg_drv_cur, a, 1u, frac1);
                        float3 tp1 = drv_lerp(tg_drv_prev, tg_drv_cur, a, 2u, frac1);
                        float3 bk0 = drv_lerp(tg_drv_prev, tg_drv_cur, a, 0u, frac0);
                        float3 wr0 = drv_lerp(tg_drv_prev, tg_drv_cur, a, 1u, frac0);
                        float3 tp0 = drv_lerp(tg_drv_prev, tg_drv_cur, a, 2u, frac0);

                        float3 v_sh = wr1 - bk1;
                        float3 v_jw = tp1 - wr1;
                        float l_sh = length(v_sh);
                        float l_jw = length(v_jw);
                        bool straight = (l_sh < 1e-5f) || (l_jw < 1e-5f) || (dot(v_sh, v_jw) > 0.92f * l_sh * l_jw);
                        uint n_parts = straight ? 1u : 2u;

                        for (uint seg_part = 0u; seg_part < n_parts; ++seg_part) {
                            float3 capA1 = straight ? bk1 : ((seg_part == 0u) ? wr1 : bk1);
                            float3 capB1 = straight ? tp1 : ((seg_part == 0u) ? tp1 : wr1);
                            float3 capA0 = straight ? bk0 : ((seg_part == 0u) ? wr0 : bk0);
                            float3 capB0 = straight ? tp0 : ((seg_part == 0u) ? tp0 : wr0);
                            // When the EndoWrist jaws are open, the distal 9.5 mm is the open jaw throat
                            // (matching JAW_PINCH_Z), so jaws approach/release suture tips without kickback.
                            if (seg_part == 0u && tg_jaw_cmd[a] > jaw_open_th) {
                                float3 d1 = capB1 - capA1;
                                float l1 = length(d1);
                                if (l1 > 0.016f) capB1 -= d1 * (0.0095f / l1);
                                float3 d0 = capB0 - capA0;
                                float l0 = length(d0);
                                if (l0 > 0.016f) capB0 -= d0 * (0.0095f / l0);
                            }
                            float minD = ((seg_part == 0u) ? r_tool : (r_tool * 1.10f)) + r_sut;

                            float u, v;
                            float3 cSut, cCap;
                            closest_points_segments(load3(tg_pos, i), load3(tg_pos, i + 1u), capA1, capB1, u, v, cSut, cCap);
                            float3 dVec = cSut - cCap;
                            float dist = length(dVec);
                            uint slot = a * KN_SEG + i;
                            float lamN = (seg_part == 0u) ? tg_drv_lamN[slot] : 0.0f;
                            if (dist >= minD && lamN <= 0.0f) continue;

                            float3 n = (dist > 1e-8f) ? (dVec / dist) : float3(0.0f, 0.0f, 1.0f);
                            float b0 = 1.0f - u, b1 = u;
                            float wEff = max(w0 * b0 * b0 + w1 * b1 * b1, 0.5f * max(w0 * b0, w1 * b1));
                            if (wEff <= 1e-12f) continue;

                            if (dist < minD) {
                                float dlamN = (minD - dist) / wEff;
                                lamN += dlamN;
                                if (seg_part == 0u) tg_drv_lamN[slot] = lamN;
                                add3(tg_pos, i,      (w0 * b0 * dlamN) * n);
                                add3(tg_pos, i + 1u, (w1 * b1 * dlamN) * n);
                            }
                            if (seg_part == 0u && lamN > 0.0f && tool_mu_s > 0.0f) {
                                float3 curP = load3(tg_pos, i) * b0 + load3(tg_pos, i + 1u) * b1;
                                float3 preP = load3(tg_prev, i) * b0 + load3(tg_prev, i + 1u) * b1;
                                float3 cCapPrev = mix(capA0, capB0, v);
                                float3 relDisp = (curP - preP) - (cCap - cCapPrev);
                                float3 lamT = load3(tg_drv_lamT, slot);
                                float3 dlamT = clamp_friction_cone(lamT, relDisp, n, wEff, lamN, tool_mu_s, tool_mu_d);
                                store3(tg_drv_lamT, slot, lamT);
                                add3(tg_pos, i,      (w0 * b0) * dlamT);
                                add3(tg_pos, i + 1u, (w1 * b1) * dlamT);
                            }
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // 5f. Porcine dermis two-hole bridge + tunnel (or flat floor) with Coulomb friction
            if (derm_on || it == solver_iters - 1u) {
                float bore_r = max(0.0004f, d_rhole - r_sut);
                float z_ceil = d_zbot - r_sut;
                float z_sub  = d_ztun + r_sut;
                float x_lo   = d_hx - d_hdx - bore_r;
                float x_hi   = d_hx + d_hdx + bore_r;
                for (uint k = 0u; k < 2u; ++k) {
                    uint i = lane + k * 32u;
                    if (i < KN_N && tg_inv_m[i] > 0.0f) {
                        float3 p  = load3(tg_pos, i);
                        float3 pp = load3(tg_prev, i);
                        if (!derm_on) {
                            if (p.z < z_min) {
                                float pen = z_min - p.z;
                                p.z = z_min;
                                float dx = p.x - pp.x, dy = p.y - pp.y;
                                float slip = hypot(dx, dy);
                                if (slip > 1e-9f && floor_mu_s > 0.0f) {
                                    if (slip <= floor_mu_s * pen) {
                                        p.x = pp.x; p.y = pp.y;
                                    } else {
                                        float sc = max(0.0f, 1.0f - (floor_mu_d * pen / slip));
                                        p.x = pp.x + dx * sc;
                                        p.y = pp.y + dy * sc;
                                    }
                                }
                                store3(tg_pos, i, p);
                            }
                        } else {
                            // Classify using pre-substep `pp` so nodes can NEVER slip sideways through solid dermal bridge walls!
                            float pLx = pp.x - (d_hx - d_hdx), pLy = pp.y - d_hy;
                            float pRx = pp.x - (d_hx + d_hdx), pRy = pp.y - d_hy;
                            bool p_in_L = (hypot(pLx, pLy) < d_rhole);
                            bool p_in_R = (hypot(pRx, pRy) < d_rhole);

                            float dLx = p.x - (d_hx - d_hdx), dLy = p.y - d_hy;
                            float dRx = p.x - (d_hx + d_hdx), dRy = p.y - d_hy;
                            float rL = hypot(dLx, dLy);
                            float rR = hypot(dRx, dRy);

                            if (pp.z < d_zbot) {
                                // Subcutaneous tunnel beneath the solid dermal bridge
                                if (p.z < z_sub) p.z = z_sub;
                                float dy = p.y - d_hy;
                                if (abs(dy) > bore_r) p.y = d_hy + copysign(bore_r, dy);
                                p.x = clamp(p.x, x_lo, x_hi);
                                if (!p_in_L && !p_in_R) {
                                    // Strictly beneath solid dermal bridge -> CANNOT rise above z_ceil!
                                    if (p.z > z_ceil) {
                                        float pen = p.z - z_ceil;
                                        p.z = z_ceil;
                                        if (it == solver_iters - 1u && floor_mu_s > 0.0f) {
                                            float dx = p.x - pp.x, dyf = p.y - pp.y;
                                            float slip = hypot(dx, dyf);
                                            if (slip > 1e-9f) {
                                                float sc = (slip <= floor_mu_s * pen) ? 0.0f : max(0.0f, 1.0f - (floor_mu_d * pen / slip));
                                                p.x = pp.x + dx * sc;
                                                p.y = pp.y + dyf * sc;
                                            }
                                        }
                                    }
                                } else if (p.z > z_ceil) {
                                    // Ascending through Hole L or Hole R bore -> strictly confined to circular bore wall!
                                    if (p_in_L && rL > bore_r) {
                                        float sc = bore_r / max(rL, 1e-8f);
                                        p.x = (d_hx - d_hdx) + dLx * sc;
                                        p.y = d_hy + dLy * sc;
                                    } else if (p_in_R && rR > bore_r) {
                                        float sc = bore_r / max(rR, 1e-8f);
                                        p.x = (d_hx + d_hdx) + dRx * sc;
                                        p.y = d_hy + dRy * sc;
                                    }
                                }
                            } else if (pp.z < z_min - 0.0002f && (p_in_L || p_in_R)) {
                                // Inside vertical dermal ostium bore (between z_bot and skin top) -> CANNOT exit sideways into bridge!
                                if (p.z < z_min) {
                                    if (p_in_L && rL > bore_r) {
                                        float sc = bore_r / max(rL, 1e-8f);
                                        p.x = (d_hx - d_hdx) + dLx * sc;
                                        p.y = d_hy + dLy * sc;
                                    } else if (p_in_R && rR > bore_r) {
                                        float sc = bore_r / max(rR, 1e-8f);
                                        p.x = (d_hx + d_hdx) + dRx * sc;
                                        p.y = d_hy + dRy * sc;
                                    }
                                }
                                if (p.z < z_sub) p.z = z_sub;
                            } else if (p.z < z_min) {
                                // Above skin surface: may descend ONLY through Hole L or Hole R ostium
                                bool in_L = (rL < d_rhole);
                                bool in_R = (rR < d_rhole);
                                if (in_L) {
                                    if (rL > bore_r) {
                                        float sc = bore_r / max(rL, 1e-8f);
                                        p.x = (d_hx - d_hdx) + dLx * sc;
                                        p.y = d_hy + dLy * sc;
                                    }
                                    if (p.z < z_sub) p.z = z_sub;
                                } else if (in_R) {
                                    if (rR > bore_r) {
                                        float sc = bore_r / max(rR, 1e-8f);
                                        p.x = (d_hx + d_hdx) + dRx * sc;
                                        p.y = d_hy + dRy * sc;
                                    }
                                    if (p.z < z_sub) p.z = z_sub;
                                } else {
                                    float pen = z_min - p.z;
                                    p.z = z_min;
                                    if (it == solver_iters - 1u && floor_mu_s > 0.0f) {
                                        float dx = p.x - pp.x, dyf = p.y - pp.y;
                                        float slip = hypot(dx, dyf);
                                        if (slip > 1e-9f) {
                                            float sc = (slip <= floor_mu_s * pen) ? 0.0f : max(0.0f, 1.0f - (floor_mu_d * pen / slip));
                                            p.x = pp.x + dx * sc;
                                            p.y = pp.y + dyf * sc;
                                        }
                                    }
                                }
                            }
                            store3(tg_pos, i, p);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // Solid dermal bridge: 3 parallel Y-axis capsules spanning [hx - br_half, hx + br_half] x [z_bot, z_top]
                // Prevents any suture segment from cheese-wire slicing or tunneling upward through the pig-skin bridge!
                if (derm_on) {
                    float br_half = max(0.001f, d_hdx - d_rhole);
                    float br_r    = max(0.0008f, 0.5f * (tg_floor_z - d_zbot));
                    float br_z    = 0.5f * (tg_floor_z + d_zbot);
                    float minD_br = br_r + r_sut;
                    float x_offs[3] = { -max(0.0f, br_half - br_r), 0.0f, max(0.0f, br_half - br_r) };
                    for (uint parity = 0u; parity < 2u; ++parity) {
                        uint i = 2u * lane + parity;
                        if (i < KN_SEG) {
                            float w0 = tg_inv_m[i], w1 = tg_inv_m[i + 1u];
                            if (w0 + w1 > 1e-12f) {
                                for (uint c = 0u; c < 3u; ++c) {
                                    float3 bA = float3(d_hx + x_offs[c], d_hy - 0.036f, br_z);
                                    float3 bB = float3(d_hx + x_offs[c], d_hy + 0.036f, br_z);
                                    float u, v;
                                    float3 cSut, cCap;
                                    closest_points_segments(load3(tg_pos, i), load3(tg_pos, i + 1u), bA, bB, u, v, cSut, cCap);
                                    float3 dVec = cSut - cCap;
                                    float dist = length(dVec);
                                    if (dist < minD_br) {
                                        // Use pre-substep normal if near center to prevent flipping sides through the bridge!
                                        float3 p0p = load3(tg_prev, i), p1p = load3(tg_prev, i + 1u);
                                        float3 preMid = mix(p0p, p1p, u);
                                        float3 preVec = preMid - cCap;
                                        float3 n = (dist > 1e-6f && dot(dVec, preVec) >= 0.0f)
                                            ? (dVec / dist)
                                            : ((length(preVec) > 1e-6f) ? normalize(preVec) : float3(0.0f, 0.0f, -1.0f));
                                        float pen = (dot(dVec, preVec) < 0.0f) ? (minD_br + dist) : (minD_br - dist);
                                        float b0 = 1.0f - u, b1 = u;
                                        float wEff = max(w0 * b0 * b0 + w1 * b1 * b1, 0.5f * max(w0 * b0, w1 * b1));
                                        if (wEff > 1e-12f) {
                                            float dlamN = pen / wEff;
                                            add3(tg_pos, i,      (w0 * b0 * dlamN) * n);
                                            add3(tg_pos, i + 1u, (w1 * b1 * dlamN) * n);
                                        }
                                    }
                                }
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
            }
        }

        // 6. Velocity update (32 lanes parallel)
        for (uint k = 0u; k < 2u; ++k) {
            uint i = lane + k * 32u;
            if (i < KN_N) {
                if (tg_inv_m[i] <= 0.0f) {
                    store3(tg_vel, i, float3(0.0f));
                } else {
                    float3 v = (load3(tg_pos, i) - load3(tg_prev, i)) * inv_h;
                    store3(tg_vel, i, v);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Write final state back to global GPU buffers
    for (uint k = 0u; k < 2u; ++k) {
        uint i = lane + k * 32u;
        if (i < KN_N) {
            uint b = i * 3u;
            pos_out[base_n3 + b]      = tg_pos[b];
            pos_out[base_n3 + b + 1u] = tg_pos[b + 1u];
            pos_out[base_n3 + b + 2u] = tg_pos[b + 2u];
            vel_out[base_n3 + b]      = tg_vel[b];
            vel_out[base_n3 + b + 1u] = tg_vel[b + 1u];
            vel_out[base_n3 + b + 2u] = tg_vel[b + 2u];
        }
    }
    if (lane == 0u) {
        grasp_out[w * 2u + 0u] = tg_grasp[0];
        grasp_out[w * 2u + 1u] = tg_grasp[1];
        tunnels_out[w] = int(tg_tunnels);
    }
"""

_K_SUTURE_STEP = mx.fast.metal_kernel(
    name = 'suture_xpbd_step_v1',
    input_names = [
        'pos_in', 'vel_in', 'inv_m_in', 'rest_l_in', 'ext_f_in',
        'grasp_in', 'drv_prev_in', 'drv_cur_in', 'aux_in', 'params',
    ],
    output_names = ['pos_out', 'vel_out', 'grasp_out', 'tunnels_out'],
    header = _METAL_HEADER,
    source = _METAL_SOURCE,
)


def dvrk_endowrist_barrel_frames_batch(
    q_l6: np.ndarray,
    q_r6: np.ndarray,
    jaw_l: np.ndarray,
    jaw_r: np.ndarray,
    barrel_len: float = 0.110,
) -> np.ndarray:
    """Compute (W, 20) seamless EndoWrist wrapping-barrel frames along each arm's jaw axis `R_jaw[:, 2]`."""
    n = q_l6.shape[0]
    p_l, R_l = dvrk_fk_batch(RCM_LEFT, q_l6)
    p_r, R_r = dvrk_fk_batch(RCM_RIGHT, q_r6)

    back_l = p_l - R_l[:, :, 2] * float(barrel_len)
    back_r = p_r - R_r[:, :, 2] * float(barrel_len)

    jl_norm = np.clip((jaw_l - 0.02) / 0.42, 0.0, 1.0).astype(np.float32)
    jr_norm = np.clip((jaw_r - 0.02) / 0.42, 0.0, 1.0).astype(np.float32)

    out = np.empty((n, 20), dtype = np.float32)
    out[:, 0:3] = out[:, 3:6] = back_l
    out[:, 6:9] = p_l
    out[:, 9:12] = out[:, 12:15] = back_r
    out[:, 15:18] = p_r
    out[:, 18], out[:, 19] = jl_norm, jr_norm
    return out


class BatchedKnotPhysics:
    """World-batched Metal GPU XPBD suture rod engine."""

    def __init__(self, n_envs: int = 256, config: KnotPhysicsConfig | None = None):
        self.n_envs = int(n_envs)
        self.cfg = default(config, KnotPhysicsConfig())

        self.pos = np.zeros((self.n_envs, N_NODES, 3), dtype = np.float32)
        self.vel = np.zeros((self.n_envs, N_NODES, 3), dtype = np.float32)
        self.inv_mass = np.full((self.n_envs, N_NODES), float(N_NODES) / self.cfg.suture_total_mass, dtype = np.float32)
        self.orig_inv_mass = self.inv_mass.copy()
        self.rest_len = np.full((self.n_envs, N_SEGS), 0.0022, dtype = np.float32)
        self.ext_force = np.zeros((self.n_envs, N_NODES, 3), dtype = np.float32)
        self.grasp = np.full((self.n_envs, 2), -1, dtype = np.int32)
        self.drv_prev = np.zeros((self.n_envs, 20), dtype = np.float32)
        self.aux = np.zeros((self.n_envs, 16), dtype = np.float32)
        self.aux[:, 0] = self.cfg.floor_z
        self.tunnels = np.zeros(self.n_envs, dtype = np.int32)

        self._params_mx = self._pack_params()

    def _pack_params(self) -> mx.array:
        c = self.cfg
        return mx.array(np.array([
            float(self.n_envs),
            float(c.substeps),
            float(c.solver_iters),
            float(c.dt),
            float(c.gravity_z),
            float(c.suture_radius),
            float(c.bend_compliance),
            float(c.damping),
            float(c.suture_mu_s),
            float(c.suture_mu_d),
            float(c.tool_mu_s),
            float(c.tool_mu_d),
            float(c.tool_radius),
            float(c.floor_mu_s),
            float(c.floor_mu_d),
            float(c.grasp_radius),
            float(c.grasp_close_thresh),
            float(c.grasp_open_thresh),
        ], dtype = np.float32))

    def set_config(self, cfg: KnotPhysicsConfig):
        self.cfg = cfg
        self.aux[:, 0] = cfg.floor_z
        self._params_mx = self._pack_params()

    def set_suture(
        self,
        world_idx: int | np.ndarray,
        pts: np.ndarray,
        *,
        pinned: np.ndarray | None = None,
        vel: np.ndarray | None = None,
        rest_len: np.ndarray | None = None,
    ):
        pts_f = np.asarray(pts, dtype = np.float32)
        self.pos[world_idx] = pts_f
        self.vel[world_idx] = np.asarray(vel, dtype = np.float32) if exists(vel) else 0.0

        im = np.full(pts_f.shape[:-1], float(N_NODES) / self.cfg.suture_total_mass, dtype = np.float32)
        self.orig_inv_mass[world_idx] = im
        self.inv_mass[world_idx] = np.where(np.asarray(pinned, dtype = bool), 0.0, im) if exists(pinned) else im

        self.rest_len[world_idx] = (
            np.asarray(rest_len, dtype = np.float32)
            if exists(rest_len) else np.maximum(np.linalg.norm(np.diff(pts_f, axis = -2), axis = -1), 1e-4).astype(np.float32)
        )
        self.ext_force[world_idx] = 0.0

    def set_cylinder(
        self,
        world_idx: int | slice | np.ndarray,
        p0: np.ndarray,
        p1: np.ndarray,
        radius: float,
        active: bool = True,
    ):
        arr = np.zeros(8, dtype = np.float32)
        arr[0:3] = p0
        arr[3:6] = p1
        arr[6] = float(radius)
        arr[7] = 1.0 if active else 0.0
        self.aux[world_idx, 1:9] = arr

    def set_dermal_tunnel(
        self,
        world_idx: int | slice | np.ndarray,
        center_xy: np.ndarray | tuple[float, float] = (float(SKIN_CENTER[0]), float(SKIN_CENTER[1])),
        *,
        hole_dx: float = HOLE_DX,
        hole_r: float = HOLE_COL_HALF,
        z_top: float | None = None,
        z_bot: float = BRIDGE_BOT_Z,
        z_tun: float = TUNNEL_FLOOR_Z,
        active: bool = True,
    ):
        """Enable or disable per-world 2-hole porcine dermal bridge & subcutaneous tunnel collision."""
        self.aux[world_idx, 0] = float(default(z_top, self.cfg.floor_z))
        self.aux[world_idx, 9:16] = np.array([
            1.0 if active else 0.0, float(center_xy[0]), float(center_xy[1]),
            float(hole_dx), float(hole_r), float(z_bot), float(z_tun),
        ], dtype = np.float32)

    def set_driver_frames(self, world_idx: int | slice | np.ndarray, frames: np.ndarray, grasp: np.ndarray | None = None):
        self.drv_prev[world_idx] = np.asarray(frames, dtype = np.float32)
        if exists(grasp):
            self.grasp[world_idx] = np.asarray(grasp, dtype = np.int32)

    def step(self, drv_cur: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Step all N worlds one control step (`cfg.substeps` XPBD substeps on Metal GPU)."""
        drv_cur_f = np.ascontiguousarray(drv_cur, dtype = np.float32)
        W = self.n_envs

        pos_out, vel_out, grasp_out, tunnels_out = _K_SUTURE_STEP(
            inputs = [
                mx.array(np.ascontiguousarray(self.pos.reshape(-1))),
                mx.array(np.ascontiguousarray(self.vel.reshape(-1))),
                mx.array(np.ascontiguousarray(self.inv_mass.reshape(-1))),
                mx.array(np.ascontiguousarray(self.rest_len.reshape(-1))),
                mx.array(np.ascontiguousarray(self.ext_force.reshape(-1))),
                mx.array(np.ascontiguousarray(self.grasp.reshape(-1))),
                mx.array(np.ascontiguousarray(self.drv_prev.reshape(-1))),
                mx.array(np.ascontiguousarray(drv_cur_f.reshape(-1))),
                mx.array(np.ascontiguousarray(self.aux.reshape(-1))),
                self._params_mx,
            ],
            grid = (W * 32, 1, 1),
            threadgroup = (32, 1, 1),
            output_shapes = [(W * N_NODES * 3,), (W * N_NODES * 3,), (W * 2,), (W,)],
            output_dtypes = [mx.float32, mx.float32, mx.int32, mx.int32],
        )
        mx.eval(pos_out, vel_out, grasp_out, tunnels_out)

        self.pos = np.asarray(pos_out, dtype = np.float32).reshape(W, N_NODES, 3)
        self.vel = np.asarray(vel_out, dtype = np.float32).reshape(W, N_NODES, 3)
        self.grasp = np.asarray(grasp_out, dtype = np.int32).reshape(W, 2)
        self.tunnels = np.asarray(tunnels_out, dtype = np.int32)
        self.drv_prev = drv_cur_f
        return self.pos, self.vel, self.grasp, self.tunnels


def is_threaded_through_skin_batch(
    pos: np.ndarray,
    center_xy: np.ndarray | tuple[float, float] = (float(SKIN_CENTER[0]), float(SKIN_CENTER[1])),
    *,
    hole_dx: float = HOLE_DX,
    hole_r: float = HOLE_COL_HALF,
    z_bot: float = BRIDGE_BOT_Z,
) -> np.ndarray:
    """Verify per-world that the continuous suture physically passes through both porcine skin holes
    and runs subcutaneously beneath the dermal bridge (`z < z_bot`)."""
    p = np.asarray(pos, dtype = np.float32)
    single = p.ndim == 2
    if single:
        p = p[None]
    W, N, _ = p.shape
    cxy = np.asarray(center_xy, dtype = np.float32)
    if cxy.ndim == 1:
        cxy = np.broadcast_to(cxy[None], (W, 2))
    hx = cxy[:, 0:1]
    hy = cxy[:, 1:2]

    in_sub = (
        (p[:, :, 2] < z_bot)
        & (np.abs(p[:, :, 0] - hx) <= hole_dx + hole_r + 0.001)
        & (np.abs(p[:, :, 1] - hy) <= hole_r + 0.002)
    )
    ok = np.zeros(W, dtype = bool)
    for w in range(W):
        sub_ids = np.flatnonzero(in_sub[w])
        if len(sub_ids) < 2:
            continue
        i0, i1 = int(sub_ids[0]), int(sub_ids[-1])
        if i0 < 1 or i1 > N - 2:
            continue
        sub_x = p[w, sub_ids, 0] - float(hx[w, 0])
        spans_bridge = (float(sub_x.min()) <= -0.45 * hole_dx) and (float(sub_x.max()) >= +0.45 * hole_dx)
        pre_above = bool(np.any(p[w, :i0, 2] >= z_bot))
        post_above = bool(np.any(p[w, i1 + 1:, 2] >= z_bot))
        ok[w] = spans_bridge and pre_above and post_above
    return bool(ok[0]) if single else ok
