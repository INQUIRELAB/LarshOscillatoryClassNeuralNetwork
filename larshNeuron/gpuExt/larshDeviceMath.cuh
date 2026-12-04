// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 The Board of Regents of the University of Oklahoma
// Software copyright license only; no express or implied patent rights granted.
// See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

#pragma once
// Shared __device__ 16nm FinFET compact device and 8-node ODE math.
//
// Unified AMD ROCm (HIP) / NVIDIA CUDA header implementing:
//   - precMode 0: Strict IEEE-754 FP64 (matches ode.py / devices.py)
//   - precMode 1: Unit-scaled mixed precision (FP32 IEEE I-V/C-V in uA/fF/ns
//                 + FP64 RK4 state accumulation)
//   - precMode 2: Unit-scaled mixed precision (FP32 hardware SFU I-V/C-V
//                 in uA/fF/ns + FP64 RK4 state accumulation)
//   - precMode 3: Pure unit-scaled FP32-SFU (FP32 state + FP32 I-V/C-V in
//                 uA/fF/ns, zero FP64 instructions inside the RK4 inner loop)
//
// Compile-time SPARSE_ONLY=1 omits the 8x8 dense C_w stack array (512 B / 256 B
// private scratch frame) to preserve CU wave occupancy.
//
// State vector ordering per neuron (8 nodes):
//   0: v1    - Ring stage 3 out / stage 1 in
//   1: v2    - Ring stage 1 out / stage 2 in
//   2: v3    - Ring stage 2 out / stage 3 in
//   3: vVgnd - Ring virtual ground
//   4: vTail - Series-stacked tail intermediate node (M10-M12, net10)
//   5: vOut  - Output buffer spike node
//   6: vSrc  - Output pull-down mid-node (M7-M8||M9)
//   7: vCap  - DRAM weight capacitor C0

#include <cstdint>

namespace larshGpu {

struct LarshUniformParams64 {
    double pi0, pvth0, pnvt, psigd, pam1, pth, pvds0, pmnvt, pbeta, pinvb, plam, pkap;
    double ni0, nvth0, nnvt, nsigd, ngamb, nam1, nth, nvds0, nmnvt, nbeta, ninvb, nlam, nkap;
    double c00, c01, c02, c03, c05, c06;
    double c11, c12, c13;
    double c22, c23, c25;
    double c33, c44, c47, c55, c66, c77;
    double c_vdd[8];
    double gidl[5];
    double g_leak;
    double c_od;
    double c_tp;
    double c_tn;
    double c_ip;
    double c_in;
    int is_sparse;
    int has_gidl;
};

struct LarshUniformParams32 {
    float pi0_uA, pvth0, inv_pnvt, psigd, pam1, pth, pvds0, pmnvt, pbeta, pinvb, plam, pkap;
    float ni0_uA, nvth0, inv_nnvt, nsigd, ngamb, nam1, nth, nvds0, nmnvt, nbeta, ninvb, nlam, nkap;
    float c00, c01, c02, c03, c05, c06;
    float c11, c12, c13;
    float c22, c23, c25;
    float c33, c44, c47, c55, c66, c77;
    float c_vdd_fF[8];
    float ig0_uA, inv_v_cap_s, id0_uA, inv_v_dg_s, v_dg_ref;
    float g_leak_uA;
    float c_od;
    float c_tp_fF;
    float c_tn_fF;
    float c_ip_fF;
    float c_in_fF;
    int is_sparse;
    int has_gidl;
};

inline LarshUniformParams64 packUniformParams64(
    const double* nmos_p,
    const double* pmos_p,
    const double* c_mat,
    const double* c_vdd,
    const double* gidl_p,
    double vt,
    double g_leak,
    double c_od,
    double c_tp,
    double c_tn,
    double c_ip,
    double c_in,
    int is_sparse,
    int has_gidl
) {
    LarshUniformParams64 p{};
    p.pi0   = pmos_p[0];
    p.pvth0 = pmos_p[1];
    p.pnvt  = pmos_p[2] * vt;
    p.psigd = pmos_p[3];
    p.pam1  = pmos_p[5] - 1.0;
    p.pth   = pmos_p[6];
    p.pvds0 = pmos_p[7];
    p.pmnvt = pmos_p[8] * p.pnvt;
    p.pbeta = pmos_p[9];
    p.pinvb = 1.0 / p.pbeta;
    p.plam  = pmos_p[10];
    p.pkap  = pmos_p[11];

    p.ni0   = nmos_p[0];
    p.nvth0 = nmos_p[1];
    p.nnvt  = nmos_p[2] * vt;
    p.nsigd = nmos_p[3];
    p.ngamb = nmos_p[4];
    p.nam1  = nmos_p[5] - 1.0;
    p.nth   = nmos_p[6];
    p.nvds0 = nmos_p[7];
    p.nmnvt = nmos_p[8] * p.nnvt;
    p.nbeta = nmos_p[9];
    p.ninvb = 1.0 / p.nbeta;
    p.nlam  = nmos_p[10];
    p.nkap  = nmos_p[11];

    if (c_mat != nullptr) {
        p.c00 = c_mat[0 * 8 + 0]; p.c01 = c_mat[0 * 8 + 1]; p.c02 = c_mat[0 * 8 + 2];
        p.c03 = c_mat[0 * 8 + 3]; p.c05 = c_mat[0 * 8 + 5]; p.c06 = c_mat[0 * 8 + 6];
        p.c11 = c_mat[1 * 8 + 1]; p.c12 = c_mat[1 * 8 + 2]; p.c13 = c_mat[1 * 8 + 3];
        p.c22 = c_mat[2 * 8 + 2]; p.c23 = c_mat[2 * 8 + 3]; p.c25 = c_mat[2 * 8 + 5];
        p.c33 = c_mat[3 * 8 + 3]; p.c44 = c_mat[4 * 8 + 4]; p.c47 = c_mat[4 * 8 + 7];
        p.c55 = c_mat[5 * 8 + 5]; p.c66 = c_mat[6 * 8 + 6]; p.c77 = c_mat[7 * 8 + 7];
    }
    if (c_vdd != nullptr) {
        for (int i = 0; i < 8; ++i) p.c_vdd[i] = c_vdd[i];
    }
    if (gidl_p != nullptr) {
        for (int i = 0; i < 5; ++i) p.gidl[i] = gidl_p[i];
    }
    p.g_leak    = g_leak;
    p.c_od      = c_od;
    p.c_tp      = c_tp;
    p.c_tn      = c_tn;
    p.c_ip      = c_ip;
    p.c_in      = c_in;
    p.is_sparse = is_sparse;
    p.has_gidl  = has_gidl;
    return p;
}

inline LarshUniformParams32 packUniformParams32(const LarshUniformParams64& p64) {
    LarshUniformParams32 p{};
    constexpr double I_SCALE = 1.0e6;
    constexpr double C_SCALE = 1.0e15;

    p.pi0_uA   = static_cast<float>(p64.pi0 * I_SCALE);
    p.pvth0    = static_cast<float>(p64.pvth0);
    p.inv_pnvt = static_cast<float>(1.0 / p64.pnvt);
    p.psigd    = static_cast<float>(p64.psigd);
    p.pam1     = static_cast<float>(p64.pam1);
    p.pth      = static_cast<float>(p64.pth);
    p.pvds0    = static_cast<float>(p64.pvds0);
    p.pmnvt    = static_cast<float>(p64.pmnvt);
    p.pbeta    = static_cast<float>(p64.pbeta);
    p.pinvb    = static_cast<float>(p64.pinvb);
    p.plam     = static_cast<float>(p64.plam);
    p.pkap     = static_cast<float>(p64.pkap);

    p.ni0_uA   = static_cast<float>(p64.ni0 * I_SCALE);
    p.nvth0    = static_cast<float>(p64.nvth0);
    p.inv_nnvt = static_cast<float>(1.0 / p64.nnvt);
    p.nsigd    = static_cast<float>(p64.nsigd);
    p.ngamb    = static_cast<float>(p64.ngamb);
    p.nam1     = static_cast<float>(p64.nam1);
    p.nth      = static_cast<float>(p64.nth);
    p.nvds0    = static_cast<float>(p64.nvds0);
    p.nmnvt    = static_cast<float>(p64.nmnvt);
    p.nbeta    = static_cast<float>(p64.nbeta);
    p.ninvb    = static_cast<float>(p64.ninvb);
    p.nlam     = static_cast<float>(p64.nlam);
    p.nkap     = static_cast<float>(p64.nkap);

    p.c00 = static_cast<float>(p64.c00 * C_SCALE);
    p.c01 = static_cast<float>(p64.c01 * C_SCALE);
    p.c02 = static_cast<float>(p64.c02 * C_SCALE);
    p.c03 = static_cast<float>(p64.c03 * C_SCALE);
    p.c05 = static_cast<float>(p64.c05 * C_SCALE);
    p.c06 = static_cast<float>(p64.c06 * C_SCALE);
    p.c11 = static_cast<float>(p64.c11 * C_SCALE);
    p.c12 = static_cast<float>(p64.c12 * C_SCALE);
    p.c13 = static_cast<float>(p64.c13 * C_SCALE);
    p.c22 = static_cast<float>(p64.c22 * C_SCALE);
    p.c23 = static_cast<float>(p64.c23 * C_SCALE);
    p.c25 = static_cast<float>(p64.c25 * C_SCALE);
    p.c33 = static_cast<float>(p64.c33 * C_SCALE);
    p.c44 = static_cast<float>(p64.c44 * C_SCALE);
    p.c47 = static_cast<float>(p64.c47 * C_SCALE);
    p.c55 = static_cast<float>(p64.c55 * C_SCALE);
    p.c66 = static_cast<float>(p64.c66 * C_SCALE);
    p.c77 = static_cast<float>(p64.c77 * C_SCALE);

    for (int i = 0; i < 8; ++i) {
        p.c_vdd_fF[i] = static_cast<float>(p64.c_vdd[i] * C_SCALE);
    }
    p.ig0_uA      = static_cast<float>(p64.gidl[0] * I_SCALE);
    p.inv_v_cap_s = (p64.gidl[1] > 0.0) ? static_cast<float>(1.0 / p64.gidl[1]) : 0.0f;
    p.id0_uA      = static_cast<float>(p64.gidl[2] * I_SCALE);
    p.inv_v_dg_s  = (p64.gidl[3] > 0.0) ? static_cast<float>(1.0 / p64.gidl[3]) : 0.0f;
    p.v_dg_ref    = static_cast<float>(p64.gidl[4]);

    p.g_leak_uA = static_cast<float>(p64.g_leak * I_SCALE);
    p.c_od      = static_cast<float>(p64.c_od);
    p.c_tp_fF   = static_cast<float>(p64.c_tp * C_SCALE);
    p.c_tn_fF   = static_cast<float>(p64.c_tn * C_SCALE);
    p.c_ip_fF   = static_cast<float>(p64.c_ip * C_SCALE);
    p.c_in_fF   = static_cast<float>(p64.c_in * C_SCALE);
    p.is_sparse = p64.is_sparse;
    p.has_gidl  = p64.has_gidl;
    return p;
}

// Strict IEEE-754 FP64 device primitives (precMode == 0)

__device__ __forceinline__ double softplus64(double u) {
    if (u > 30.0) return u;
    if (u < -30.0) return exp(u);
    return log1p(exp(u));
}

__device__ __forceinline__ double invWeight64(double vgs, double vth) {
    double u = (vgs - vth) / 0.08;
    if (u > 30.0) return 1.0;
    if (u < -30.0) return 0.0;
    return 1.0 / (1.0 + exp(-u));
}

__device__ __forceinline__ double nmosIds64(
    double vg, double vd, double vs, const LarshUniformParams64& p
) {
    double vds_signed = vd - vs;
    double vds = sqrt(vds_signed * vds_signed + 1.0e-12);
    double v_lo = 0.5 * (vd + vs - vds);
    double vgs_eff = vg - v_lo;
    double vth = p.nvth0 - p.nsigd * vds + p.ngamb * v_lo;
    double q = softplus64((vgs_eff - vth) / p.nnvt);
    double i_sat = p.ni0 * q * pow(1.0 + p.nkap * q, p.nam1) / (1.0 + p.nth * q);
    double vdsat = p.nvds0 + p.nmnvt * q;
    double x = vds / vdsat;
    double f_sat = (vds_signed / vdsat) / pow(1.0 + pow(x, p.nbeta), p.ninvb);
    return i_sat * f_sat * (1.0 + p.nlam * vds);
}

__device__ __forceinline__ double pmosIsd64(
    double vg, double vd, double vdd, const LarshUniformParams64& p
) {
    double vsd_signed = vdd - vd;
    double vsd = sqrt(vsd_signed * vsd_signed + 1.0e-12);
    double v_hi = 0.5 * (vdd + vd + vsd);
    double vsg_eff = v_hi - vg;
    double vth = p.pvth0 - p.psigd * vsd;
    double q = softplus64((vsg_eff - vth) / p.pnvt);
    double i_sat = p.pi0 * q * pow(1.0 + p.pkap * q, p.pam1) / (1.0 + p.pth * q);
    double vdsat = p.pvds0 + p.pmnvt * q;
    double x = vsd / vdsat;
    double f_sat = (vsd_signed / vdsat) / pow(1.0 + pow(x, p.pbeta), p.pinvb);
    return i_sat * f_sat * (1.0 + p.plam * vsd);
}

__device__ __forceinline__ double m11Gidl64(
    double v_cap, double v_wl, const LarshUniformParams64& p
) {
    if (p.gidl[0] <= 0.0 && p.gidl[2] <= 0.0) return 0.0;
    if (v_cap <= 0.0) return 0.0;
    double x_g = v_cap / p.gidl[1];
    if (x_g > 20.0) x_g = 20.0;
    double i_gate = p.gidl[0] * expm1(x_g);
    double x_d = (v_cap - v_wl - p.gidl[4]) / p.gidl[3];
    if (x_d > 20.0) x_d = 20.0;
    else if (x_d < -30.0) x_d = -30.0;
    double i_gidl = p.gidl[2] * exp(x_d) * (1.0 - exp(-v_cap / 0.05));
    return i_gate + i_gidl;
}

__device__ __forceinline__ void solveExactLarsh8x8_64(
    double c00, double c01, double c02, double c03, double c05, double c06,
    double c11, double c12, double c13,
    double c22, double c23, double c25,
    double c33, double c44, double c47, double c55, double c66, double c77,
    double b0, double b1, double b2, double b3, double b4, double b5, double b6, double b7,
    bool dynamic_dram,
    double out_dy[8]
) {
    double l74 = c47 * (1.0 / c44);
    double a77 = c77 - l74 * c47;
    double r7  = b7 - l74 * b4;
    double x7  = r7 / a77;
    double x4  = (b4 - c47 * x7) / c44;
    out_dy[4] = x4;
    out_dy[7] = dynamic_dram ? x7 : 0.0;

    double inv0 = 1.0 / c00;
    double l10 = c01 * inv0;
    double a11 = c11 - l10 * c01, a12 = c12 - l10 * c02, a13 = c13 - l10 * c03, a15 = -l10 * c05, a16 = -l10 * c06, r1 = b1 - l10 * b0;
    double l20 = c02 * inv0;
    double a21 = c12 - l20 * c01, a22 = c22 - l20 * c02, a23 = c23 - l20 * c03, a25 = c25 - l20 * c05, a26 = -l20 * c06, r2 = b2 - l20 * b0;
    double l30 = c03 * inv0;
    double a31 = c13 - l30 * c01, a32 = c23 - l30 * c02, a33 = c33 - l30 * c03, a35 = -l30 * c05, a36 = -l30 * c06, r3 = b3 - l30 * b0;
    double l50 = c05 * inv0;
    double a51 = -l50 * c01, a52 = c25 - l50 * c02, a53 = -l50 * c03, a55 = c55 - l50 * c05, a56 = -l50 * c06, r5 = b5 - l50 * b0;
    double l60 = c06 * inv0;
    double a61 = -l60 * c01, a62 = -l60 * c02, a63 = -l60 * c03, a65 = -l60 * c05, a66 = c66 - l60 * c06, r6 = b6 - l60 * b0;

    double inv1 = 1.0 / a11;
    double l21 = a21 * inv1;
    a22 -= l21 * a12; a23 -= l21 * a13; a25 -= l21 * a15; a26 -= l21 * a16; r2 -= l21 * r1;
    double l31 = a31 * inv1;
    a32 -= l31 * a12; a33 -= l31 * a13; a35 -= l31 * a15; a36 -= l31 * a16; r3 -= l31 * r1;
    double l51 = a51 * inv1;
    a52 -= l51 * a12; a53 -= l51 * a13; a55 -= l51 * a15; a56 -= l51 * a16; r5 -= l51 * r1;
    double l61 = a61 * inv1;
    a62 -= l61 * a12; a63 -= l61 * a13; a65 -= l61 * a15; a66 -= l61 * a16; r6 -= l61 * r1;

    double inv2 = 1.0 / a22;
    double l32 = a32 * inv2;
    a33 -= l32 * a23; a35 -= l32 * a25; a36 -= l32 * a26; r3 -= l32 * r2;
    double l52 = a52 * inv2;
    a53 -= l52 * a23; a55 -= l52 * a25; a56 -= l52 * a26; r5 -= l52 * r2;
    double l62 = a62 * inv2;
    a63 -= l62 * a23; a65 -= l62 * a25; a66 -= l62 * a26; r6 -= l62 * r2;

    double inv3 = 1.0 / a33;
    double l53 = a53 * inv3;
    a55 -= l53 * a35; a56 -= l53 * a36; r5 -= l53 * r3;
    double l63 = a63 * inv3;
    a65 -= l63 * a35; a66 -= l63 * a36; r6 -= l63 * r3;

    double inv5 = 1.0 / a55;
    double l65 = a65 * inv5;
    a66 -= l65 * a56; r6 -= l65 * r5;

    double x6 = r6 / a66;
    double x5 = (r5 - a56 * x6) / a55;
    double x3 = (r3 - a35 * x5 - a36 * x6) / a33;
    double x2 = (r2 - a23 * x3 - a25 * x5 - a26 * x6) / a22;
    double x1 = (r1 - a12 * x2 - a13 * x3 - a15 * x5 - a16 * x6) / a11;
    double x0 = (b0 - c01 * x1 - c02 * x2 - c03 * x3 - c05 * x5 - c06 * x6) / c00;

    out_dy[0] = x0;
    out_dy[1] = x1;
    out_dy[2] = x2;
    out_dy[3] = x3;
    out_dy[5] = x5;
    out_dy[6] = x6;
}

__device__ __forceinline__ void solveSpd8x8_64(double A[8][8], double b[8], double x[8]) {
    for (int k = 0; k < 8; ++k) {
        double max_v = fabs(A[k][k]);
        int piv = k;
        for (int i = k + 1; i < 8; ++i) {
            double v = fabs(A[i][k]);
            if (v > max_v) { max_v = v; piv = i; }
        }
        if (piv != k) {
            for (int j = k; j < 8; ++j) {
                double tmp = A[k][j]; A[k][j] = A[piv][j]; A[piv][j] = tmp;
            }
            double tb = b[k]; b[k] = b[piv]; b[piv] = tb;
        }
        double akk = A[k][k];
        if (fabs(akk) < 1.0e-35) akk = 1.0e-35;
        double inv_akk = 1.0 / akk;
        for (int i = k + 1; i < 8; ++i) {
            double lik = A[i][k] * inv_akk;
            for (int j = k + 1; j < 8; ++j) A[i][j] -= lik * A[k][j];
            b[i] -= lik * b[k];
        }
    }
    for (int i = 7; i >= 0; --i) {
        double s = b[i];
        for (int j = i + 1; j < 8; ++j) s -= A[i][j] * x[j];
        x[i] = s / A[i][i];
    }
}

template<int SPARSE_ONLY, int DYN_DRAM>
__device__ __forceinline__ double larshRhsUniform64(
    const double y[8],
    double v_stim, double v_bl, double v_wl, double v_bias, double vdd, double dvdd_dt,
    const LarshUniformParams64& p,
    const double* c_mat_full,
    const double* c_inv_full,
    bool dynamic_dram_rt,
    const double mm[8],
    bool has_mm,
    double out_dy[8],
    const double* i_ext = nullptr
) {
    bool dyn_dram = (DYN_DRAM == 1) ? true : ((DYN_DRAM == 0) ? false : dynamic_dram_rt);
    double v1 = y[0], v2 = y[1], v3 = y[2], v_vgnd = y[3];
    double v_tail = y[4], v_out = y[5], v_src = y[6], v_cap = y[7];
    double vs = (v_stim > 0.0) ? v_stim : 0.0;

    double drn = 0.0, drp = 0.0, dm10 = 0.0, dm12 = 0.0;
    double dbuf = 0.0, dm11 = 0.0, s_m10 = 1.0, s_m12 = 1.0;
    if (has_mm) {
        drn = mm[0]; drp = mm[1]; dm10 = mm[2]; dm12 = mm[3];
        dbuf = mm[4]; dm11 = mm[5]; s_m10 = 1.0 + mm[6]; s_m12 = 1.0 + mm[7];
    }

    double i_m0 = pmosIsd64(v1 + drp, v2, vdd, p);
    double i_m3 = pmosIsd64(v2 + drp, v3, vdd, p);
    double i_m4 = pmosIsd64(v3 + drp, v1, vdd, p);
    double i_m6 = pmosIsd64(v3 + dbuf, v_out, vdd, p);

    double i_m1  = nmosIds64(v1 - drn, v2, v_vgnd, p);
    double i_m2  = nmosIds64(v2 - drn, v3, v_vgnd, p);
    double i_m5  = nmosIds64(v3 - drn, v1, v_vgnd, p);
    double i_m7  = nmosIds64(v1 - dbuf, v_out, v_src, p);
    double i_m8  = nmosIds64(v_src - dbuf, v_src, 0.0, p);
    double i_m9  = nmosIds64(v_bias - dbuf, v_src, 0.0, p);
    double i_m10 = nmosIds64(vs - dm10, v_vgnd, v_tail, p) * s_m10;
    double i_m12 = nmosIds64(v_cap - dm12, v_tail, 0.0, p) * s_m12;

    double i_cap = 0.0;
    if (dyn_dram) {
        double i_m11 = nmosIds64(v_wl - dm11, v_bl, v_cap, p);
        i_cap = i_m11 - p.g_leak * v_cap;
        if (p.has_gidl) {
            i_cap -= m11Gidl64(v_cap, v_wl, p);
        }
    }

    double b0 = i_m4 - i_m5;
    double b1 = i_m0 - i_m1;
    double b2 = i_m3 - i_m2;
    double b3 = i_m1 + i_m2 + i_m5 - i_m10;
    double b4 = i_m10 - i_m12;
    double b5 = i_m6 - i_m7;
    double b6 = i_m7 - i_m8 - i_m9;
    double b7 = i_cap;

    if (dvdd_dt != 0.0) {
        b0 += p.c_vdd[0] * dvdd_dt; b1 += p.c_vdd[1] * dvdd_dt;
        b2 += p.c_vdd[2] * dvdd_dt; b3 += p.c_vdd[3] * dvdd_dt;
        b4 += p.c_vdd[4] * dvdd_dt; b5 += p.c_vdd[5] * dvdd_dt;
        b6 += p.c_vdd[6] * dvdd_dt; b7 += p.c_vdd[7] * dvdd_dt;
    }

    if (i_ext != nullptr) {
        b0 += i_ext[0]; b1 += i_ext[1]; b2 += i_ext[2]; b3 += i_ext[3];
        b4 += i_ext[4]; b5 += i_ext[5]; b6 += i_ext[6]; b7 += i_ext[7];
    }

    bool has_dyn_p = (p.c_tp > 0.0) || (p.c_ip > 0.0);
    bool has_dyn_n = (p.c_tn > 0.0) || (p.c_in > 0.0);

    if (has_dyn_p || has_dyn_n) {
        constexpr double inv_vdsat2 = 1.0 / (0.14 * 0.14);
        if constexpr (SPARSE_ONLY == 1) {
            double c00 = p.c00, c01 = p.c01, c02 = p.c02, c03 = p.c03, c05 = p.c05, c06 = p.c06;
            double c11 = p.c11, c12 = p.c12, c13 = p.c13;
            double c22 = p.c22, c23 = p.c23, c25 = p.c25;
            double c33 = p.c33, c44 = p.c44, c47 = p.c47, c55 = p.c55, c66 = p.c66, c77 = p.c77;

            if (has_dyn_p) {
                double f0 = invWeight64(vdd - v1, p.pvth0);
                double f3 = invWeight64(vdd - v2, p.pvth0);
                double f4 = invWeight64(vdd - v3, p.pvth0);
                if (p.c_ip > 0.0) { c00 += p.c_ip * f0; c11 += p.c_ip * f3; c22 += p.c_ip * f4; }
                if (p.c_tp > 0.0) {
                    double dv, dc;
                    dv = vdd - v2;    dc = p.c_tp * f0 / (1.0 + dv * dv * inv_vdsat2); c00 += dc; c11 += dc; c01 -= dc;
                    dv = vdd - v3;    dc = p.c_tp * f3 / (1.0 + dv * dv * inv_vdsat2); c11 += dc; c22 += dc; c12 -= dc;
                    dv = vdd - v1;    dc = p.c_tp * f4 / (1.0 + dv * dv * inv_vdsat2); c22 += dc; c00 += dc; c02 -= dc;
                    dv = vdd - v_out; dc = p.c_tp * f4 / (1.0 + dv * dv * inv_vdsat2); c22 += dc; c55 += dc; c25 -= dc;
                }
            }
            if (has_dyn_n) {
                double f1 = invWeight64(v1 - v_vgnd, p.nvth0);
                double f2 = invWeight64(v2 - v_vgnd, p.nvth0);
                double f5 = invWeight64(v3 - v_vgnd, p.nvth0);
                if (p.c_in > 0.0) {
                    double di;
                    di = p.c_in * f1; c00 += di; c33 += di; c03 -= di;
                    di = p.c_in * f2; c11 += di; c33 += di; c13 -= di;
                    di = p.c_in * f5; c22 += di; c33 += di; c23 -= di;
                }
                if (p.c_tn > 0.0) {
                    double dv, dc;
                    dv = v2 - v_vgnd; dc = p.c_tn * f1 / (1.0 + dv * dv * inv_vdsat2); c00 += dc; c11 += dc; c01 -= dc;
                    dv = v3 - v_vgnd; dc = p.c_tn * f2 / (1.0 + dv * dv * inv_vdsat2); c11 += dc; c22 += dc; c12 -= dc;
                    dv = v1 - v_vgnd; dc = p.c_tn * f5 / (1.0 + dv * dv * inv_vdsat2); c22 += dc; c00 += dc; c02 -= dc;
                    double f7 = invWeight64(v1 - v_src, p.nvth0);
                    dv = v_out - v_src; dc = p.c_tn * f7 / (1.0 + dv * dv * inv_vdsat2); c00 += dc; c55 += dc; c05 -= dc;
                }
            }
            solveExactLarsh8x8_64(
                c00, c01, c02, c03, c05, c06, c11, c12, c13, c22, c23, c25,
                c33, c44, c47, c55, c66, c77,
                b0, b1, b2, b3, b4, b5, b6, b7, dyn_dram, out_dy
            );
        } else {
            double C_w[8][8];
            for (int r = 0; r < 8; ++r) {
                for (int c = 0; c < 8; ++c) C_w[r][c] = c_mat_full[r * 8 + c];
            }
            if (has_dyn_p) {
                double f0 = invWeight64(vdd - v1, p.pvth0);
                double f3 = invWeight64(vdd - v2, p.pvth0);
                double f4 = invWeight64(vdd - v3, p.pvth0);
                if (p.c_ip > 0.0) { C_w[0][0] += p.c_ip * f0; C_w[1][1] += p.c_ip * f3; C_w[2][2] += p.c_ip * f4; }
                if (p.c_tp > 0.0) {
                    double dv, dc;
                    dv = vdd - v2; dc = p.c_tp * f0 / (1.0 + dv * dv * inv_vdsat2);
                    C_w[0][0] += dc; C_w[1][1] += dc; C_w[0][1] -= dc; C_w[1][0] -= dc;
                    dv = vdd - v3; dc = p.c_tp * f3 / (1.0 + dv * dv * inv_vdsat2);
                    C_w[1][1] += dc; C_w[2][2] += dc; C_w[1][2] -= dc; C_w[2][1] -= dc;
                    dv = vdd - v1; dc = p.c_tp * f4 / (1.0 + dv * dv * inv_vdsat2);
                    C_w[2][2] += dc; C_w[0][0] += dc; C_w[2][0] -= dc; C_w[0][2] -= dc;
                    dv = vdd - v_out; dc = p.c_tp * f4 / (1.0 + dv * dv * inv_vdsat2);
                    C_w[2][2] += dc; C_w[5][5] += dc; C_w[2][5] -= dc; C_w[5][2] -= dc;
                }
            }
            if (has_dyn_n) {
                double f1 = invWeight64(v1 - v_vgnd, p.nvth0);
                double f2 = invWeight64(v2 - v_vgnd, p.nvth0);
                double f5 = invWeight64(v3 - v_vgnd, p.nvth0);
                if (p.c_in > 0.0) {
                    double di;
                    di = p.c_in * f1; C_w[0][0] += di; C_w[3][3] += di; C_w[0][3] -= di; C_w[3][0] -= di;
                    di = p.c_in * f2; C_w[1][1] += di; C_w[3][3] += di; C_w[1][3] -= di; C_w[3][1] -= di;
                    di = p.c_in * f5; C_w[2][2] += di; C_w[3][3] += di; C_w[2][3] -= di; C_w[3][2] -= di;
                }
                if (p.c_tn > 0.0) {
                    double dv, dc;
                    dv = v2 - v_vgnd; dc = p.c_tn * f1 / (1.0 + dv * dv * inv_vdsat2);
                    C_w[0][0] += dc; C_w[1][1] += dc; C_w[0][1] -= dc; C_w[1][0] -= dc;
                    dv = v3 - v_vgnd; dc = p.c_tn * f2 / (1.0 + dv * dv * inv_vdsat2);
                    C_w[1][1] += dc; C_w[2][2] += dc; C_w[1][2] -= dc; C_w[2][1] -= dc;
                    dv = v1 - v_vgnd; dc = p.c_tn * f5 / (1.0 + dv * dv * inv_vdsat2);
                    C_w[2][2] += dc; C_w[0][0] += dc; C_w[2][0] -= dc; C_w[0][2] -= dc;
                    double f7 = invWeight64(v1 - v_src, p.nvth0);
                    dv = v_out - v_src; dc = p.c_tn * f7 / (1.0 + dv * dv * inv_vdsat2);
                    C_w[0][0] += dc; C_w[5][5] += dc; C_w[0][5] -= dc; C_w[5][0] -= dc;
                }
            }
            double bv[8] = {b0, b1, b2, b3, b4, b5, b6, b7};
            solveSpd8x8_64(C_w, bv, out_dy);
            if (!dyn_dram) out_dy[7] = 0.0;
        }
    } else {
        for (int r = 0; r < 8; ++r) {
            const double* row = c_inv_full + r * 8;
            double val = row[0]*b0 + row[1]*b1 + row[2]*b2 + row[3]*b3
                       + row[4]*b4 + row[5]*b5 + row[6]*b6 + row[7]*b7;
            out_dy[r] = (r == 7 && !dyn_dram) ? 0.0 : val;
        }
    }

    if (p.c_od != 0.0) {
        double vdd_safe = (vdd > 0.20) ? vdd : 0.20;
        double vdd_wt = (vdd - 0.50) / 0.40;
        if (vdd_wt < 0.0) vdd_wt = 0.0;
        else if (vdd_wt > 1.5) vdd_wt = 1.5;
        double factor = 1.0 + p.c_od * (0.38 - v_vgnd / vdd_safe) * vdd_wt;
        if (factor < 0.78) factor = 0.78;
        else if (factor > 1.25) factor = 1.25;
        double inv_od = 1.0 / factor;
        out_dy[0] *= inv_od; out_dy[1] *= inv_od; out_dy[2] *= inv_od;
    }

    return i_m0 + i_m3 + i_m4 + i_m6;
}

// Unit-scaled FP32 device primitives (uA / fF / ns -> dV/dt in V/ns)
//   FAST_SFU == 0 -> IEEE powf/expf/log1pf
//   FAST_SFU == 1 -> Hardware SFU __expf / __logf

template<int FAST_SFU>
__device__ __forceinline__ float posPow32(float base, float exponent) {
    if constexpr (FAST_SFU) {
        return __expf(exponent * __logf(base));
    } else {
        return powf(base, exponent);
    }
}

template<int FAST_SFU>
__device__ __forceinline__ float softplus32(float u) {
    if (u > 30.0f) return u;
    if constexpr (FAST_SFU) {
        if (u < -30.0f) return __expf(u);
        return log1pf(__expf(u));
    } else {
        if (u < -30.0f) return expf(u);
        return log1pf(expf(u));
    }
}

template<int FAST_SFU>
__device__ __forceinline__ float invWeight32(float vgs, float vth) {
    float u = (vgs - vth) * 12.5f;
    if (u > 30.0f) return 1.0f;
    if (u < -30.0f) return 0.0f;
    if constexpr (FAST_SFU) {
        return 1.0f / (1.0f + __expf(-u));
    } else {
        return 1.0f / (1.0f + expf(-u));
    }
}

template<int FAST_SFU>
__device__ __forceinline__ float nmosIds32Ua(
    float vg, float vd, float vs, const LarshUniformParams32& p
) {
    float vds_signed = vd - vs;
    float vds = sqrtf(vds_signed * vds_signed + 1.0e-12f);
    float v_lo = 0.5f * (vd + vs - vds);
    float vgs_eff = vg - v_lo;
    float vth = p.nvth0 - p.nsigd * vds + p.ngamb * v_lo;
    float q = softplus32<FAST_SFU>((vgs_eff - vth) * p.inv_nnvt);
    float i_sat = p.ni0_uA * q * posPow32<FAST_SFU>(1.0f + p.nkap * q, p.nam1) / (1.0f + p.nth * q);
    float inv_vdsat = 1.0f / (p.nvds0 + p.nmnvt * q);
    float x = vds * inv_vdsat;
    float f_sat = (vds_signed * inv_vdsat) / posPow32<FAST_SFU>(1.0f + posPow32<FAST_SFU>(x, p.nbeta), p.ninvb);
    return i_sat * f_sat * (1.0f + p.nlam * vds);
}

template<int FAST_SFU>
__device__ __forceinline__ float pmosIsd32Ua(
    float vg, float vd, float vdd, const LarshUniformParams32& p
) {
    float vsd_signed = vdd - vd;
    float vsd = sqrtf(vsd_signed * vsd_signed + 1.0e-12f);
    float v_hi = 0.5f * (vdd + vd + vsd);
    float vsg_eff = v_hi - vg;
    float vth = p.pvth0 - p.psigd * vsd;
    float q = softplus32<FAST_SFU>((vsg_eff - vth) * p.inv_pnvt);
    float i_sat = p.pi0_uA * q * posPow32<FAST_SFU>(1.0f + p.pkap * q, p.pam1) / (1.0f + p.pth * q);
    float inv_vdsat = 1.0f / (p.pvds0 + p.pmnvt * q);
    float x = vsd * inv_vdsat;
    float f_sat = (vsd_signed * inv_vdsat) / posPow32<FAST_SFU>(1.0f + posPow32<FAST_SFU>(x, p.pbeta), p.pinvb);
    return i_sat * f_sat * (1.0f + p.plam * vsd);
}

template<int FAST_SFU>
__device__ __forceinline__ float m11Gidl32Ua(
    float v_cap, float v_wl, const LarshUniformParams32& p
) {
    if (p.ig0_uA <= 0.0f && p.id0_uA <= 0.0f) return 0.0f;
    if (v_cap <= 0.0f) return 0.0f;
    float x_g = v_cap * p.inv_v_cap_s;
    if (x_g > 20.0f) x_g = 20.0f;
    float i_gate = p.ig0_uA * expm1f(x_g);
    float x_d = (v_cap - v_wl - p.v_dg_ref) * p.inv_v_dg_s;
    if (x_d > 20.0f) x_d = 20.0f;
    else if (x_d < -30.0f) x_d = -30.0f;
    float e1 = FAST_SFU ? __expf(x_d) : expf(x_d);
    float e2 = FAST_SFU ? __expf(-v_cap * 20.0f) : expf(-v_cap * 20.0f);
    return i_gate + p.id0_uA * e1 * (1.0f - e2);
}

__device__ __forceinline__ void solveExactLarsh8x8_32(
    float c00, float c01, float c02, float c03, float c05, float c06,
    float c11, float c12, float c13,
    float c22, float c23, float c25,
    float c33, float c44, float c47, float c55, float c66, float c77,
    float b0, float b1, float b2, float b3, float b4, float b5, float b6, float b7,
    bool dynamic_dram,
    float out_dy[8]
) {
    float inv4 = 1.0f / c44;
    float l74 = c47 * inv4;
    float a77 = c77 - l74 * c47;
    float r7  = b7 - l74 * b4;
    float x7  = r7 / a77;
    float x4  = (b4 - c47 * x7) * inv4;
    out_dy[4] = x4;
    out_dy[7] = dynamic_dram ? x7 : 0.0f;

    float inv0 = 1.0f / c00;
    float l10 = c01 * inv0;
    float a11 = c11 - l10 * c01, a12 = c12 - l10 * c02, a13 = c13 - l10 * c03, a15 = -l10 * c05, a16 = -l10 * c06, r1 = b1 - l10 * b0;
    float l20 = c02 * inv0;
    float a21 = c12 - l20 * c01, a22 = c22 - l20 * c02, a23 = c23 - l20 * c03, a25 = c25 - l20 * c05, a26 = -l20 * c06, r2 = b2 - l20 * b0;
    float l30 = c03 * inv0;
    float a31 = c13 - l30 * c01, a32 = c23 - l30 * c02, a33 = c33 - l30 * c03, a35 = -l30 * c05, a36 = -l30 * c06, r3 = b3 - l30 * b0;
    float l50 = c05 * inv0;
    float a51 = -l50 * c01, a52 = c25 - l50 * c02, a53 = -l50 * c03, a55 = c55 - l50 * c05, a56 = -l50 * c06, r5 = b5 - l50 * b0;
    float l60 = c06 * inv0;
    float a61 = -l60 * c01, a62 = -l60 * c02, a63 = -l60 * c03, a65 = -l60 * c05, a66 = c66 - l60 * c06, r6 = b6 - l60 * b0;

    float inv1 = 1.0f / a11;
    float l21 = a21 * inv1;
    a22 -= l21 * a12; a23 -= l21 * a13; a25 -= l21 * a15; a26 -= l21 * a16; r2 -= l21 * r1;
    float l31 = a31 * inv1;
    a32 -= l31 * a12; a33 -= l31 * a13; a35 -= l31 * a15; a36 -= l31 * a16; r3 -= l31 * r1;
    float l51 = a51 * inv1;
    a52 -= l51 * a12; a53 -= l51 * a13; a55 -= l51 * a15; a56 -= l51 * a16; r5 -= l51 * r1;
    float l61 = a61 * inv1;
    a62 -= l61 * a12; a63 -= l61 * a13; a65 -= l61 * a15; a66 -= l61 * a16; r6 -= l61 * r1;

    float inv2 = 1.0f / a22;
    float l32 = a32 * inv2;
    a33 -= l32 * a23; a35 -= l32 * a25; a36 -= l32 * a26; r3 -= l32 * r2;
    float l52 = a52 * inv2;
    a53 -= l52 * a23; a55 -= l52 * a25; a56 -= l52 * a26; r5 -= l52 * r2;
    float l62 = a62 * inv2;
    a63 -= l62 * a23; a65 -= l62 * a25; a66 -= l62 * a26; r6 -= l62 * r2;

    float inv3 = 1.0f / a33;
    float l53 = a53 * inv3;
    a55 -= l53 * a35; a56 -= l53 * a36; r5 -= l53 * r3;
    float l63 = a63 * inv3;
    a65 -= l63 * a35; a66 -= l63 * a36; r6 -= l63 * r3;

    float inv5 = 1.0f / a55;
    float l65 = a65 * inv5;
    a66 -= l65 * a56; r6 -= l65 * r5;

    float x6 = r6 / a66;
    float x5 = (r5 - a56 * x6) * inv5;
    float x3 = (r3 - a35 * x5 - a36 * x6) * inv3;
    float x2 = (r2 - a23 * x3 - a25 * x5 - a26 * x6) * inv2;
    float x1 = (r1 - a12 * x2 - a13 * x3 - a15 * x5 - a16 * x6) * inv1;
    float x0 = (b0 - c01 * x1 - c02 * x2 - c03 * x3 - c05 * x5 - c06 * x6) * inv0;

    out_dy[0] = x0;
    out_dy[1] = x1;
    out_dy[2] = x2;
    out_dy[3] = x3;
    out_dy[5] = x5;
    out_dy[6] = x6;
}

__device__ __forceinline__ void solveSpd8x8_32(float A[8][8], float b[8], float x[8]) {
    for (int k = 0; k < 8; ++k) {
        float max_v = fabsf(A[k][k]);
        int piv = k;
        for (int i = k + 1; i < 8; ++i) {
            float v = fabsf(A[i][k]);
            if (v > max_v) { max_v = v; piv = i; }
        }
        if (piv != k) {
            for (int j = k; j < 8; ++j) {
                float tmp = A[k][j]; A[k][j] = A[piv][j]; A[piv][j] = tmp;
            }
            float tb = b[k]; b[k] = b[piv]; b[piv] = tb;
        }
        float akk = A[k][k];
        if (fabsf(akk) < 1.0e-20f) akk = 1.0e-20f;
        float inv_akk = 1.0f / akk;
        for (int i = k + 1; i < 8; ++i) {
            float lik = A[i][k] * inv_akk;
            for (int j = k + 1; j < 8; ++j) A[i][j] -= lik * A[k][j];
            b[i] -= lik * b[k];
        }
    }
    for (int i = 7; i >= 0; --i) {
        float s = b[i];
        for (int j = i + 1; j < 8; ++j) s -= A[i][j] * x[j];
        x[i] = s / A[i][i];
    }
}

template<int FAST_SFU, int SPARSE_ONLY, int DYN_DRAM>
__device__ __forceinline__ float larshRhsUniform32Vns(
    const float y[8],
    float v_stim, float v_bl, float v_wl, float v_bias, float vdd, float dvdd_dt_Vns,
    const LarshUniformParams32& p,
    const double* c_mat_full,
    const double* c_inv_full,
    bool dynamic_dram_rt,
    const float mm[8],
    bool has_mm,
    float out_dy_Vns[8],
    const float* i_ext_uA = nullptr
) {
    bool dyn_dram = (DYN_DRAM == 1) ? true : ((DYN_DRAM == 0) ? false : dynamic_dram_rt);
    float v1 = y[0], v2 = y[1], v3 = y[2], v_vgnd = y[3];
    float v_tail = y[4], v_out = y[5], v_src = y[6], v_cap = y[7];
    float vs = (v_stim > 0.0f) ? v_stim : 0.0f;

    float drn = 0.0f, drp = 0.0f, dm10 = 0.0f, dm12 = 0.0f;
    float dbuf = 0.0f, dm11 = 0.0f, s_m10 = 1.0f, s_m12 = 1.0f;
    if (has_mm) {
        drn = mm[0]; drp = mm[1]; dm10 = mm[2]; dm12 = mm[3];
        dbuf = mm[4]; dm11 = mm[5]; s_m10 = 1.0f + mm[6]; s_m12 = 1.0f + mm[7];
    }

    float i_m0 = pmosIsd32Ua<FAST_SFU>(v1 + drp, v2, vdd, p);
    float i_m3 = pmosIsd32Ua<FAST_SFU>(v2 + drp, v3, vdd, p);
    float i_m4 = pmosIsd32Ua<FAST_SFU>(v3 + drp, v1, vdd, p);
    float i_m6 = pmosIsd32Ua<FAST_SFU>(v3 + dbuf, v_out, vdd, p);

    float i_m1  = nmosIds32Ua<FAST_SFU>(v1 - drn, v2, v_vgnd, p);
    float i_m2  = nmosIds32Ua<FAST_SFU>(v2 - drn, v3, v_vgnd, p);
    float i_m5  = nmosIds32Ua<FAST_SFU>(v3 - drn, v1, v_vgnd, p);
    float i_m7  = nmosIds32Ua<FAST_SFU>(v1 - dbuf, v_out, v_src, p);
    float i_m8  = nmosIds32Ua<FAST_SFU>(v_src - dbuf, v_src, 0.0f, p);
    float i_m9  = nmosIds32Ua<FAST_SFU>(v_bias - dbuf, v_src, 0.0f, p);
    float i_m10 = nmosIds32Ua<FAST_SFU>(vs - dm10, v_vgnd, v_tail, p) * s_m10;
    float i_m12 = nmosIds32Ua<FAST_SFU>(v_cap - dm12, v_tail, 0.0f, p) * s_m12;

    float i_cap = 0.0f;
    if (dyn_dram) {
        float i_m11 = nmosIds32Ua<FAST_SFU>(v_wl - dm11, v_bl, v_cap, p);
        i_cap = i_m11 - p.g_leak_uA * v_cap;
        if (p.has_gidl) {
            i_cap -= m11Gidl32Ua<FAST_SFU>(v_cap, v_wl, p);
        }
    }

    float b0 = i_m4 - i_m5;
    float b1 = i_m0 - i_m1;
    float b2 = i_m3 - i_m2;
    float b3 = i_m1 + i_m2 + i_m5 - i_m10;
    float b4 = i_m10 - i_m12;
    float b5 = i_m6 - i_m7;
    float b6 = i_m7 - i_m8 - i_m9;
    float b7 = i_cap;

    if (dvdd_dt_Vns != 0.0f) {
        b0 += p.c_vdd_fF[0] * dvdd_dt_Vns; b1 += p.c_vdd_fF[1] * dvdd_dt_Vns;
        b2 += p.c_vdd_fF[2] * dvdd_dt_Vns; b3 += p.c_vdd_fF[3] * dvdd_dt_Vns;
        b4 += p.c_vdd_fF[4] * dvdd_dt_Vns; b5 += p.c_vdd_fF[5] * dvdd_dt_Vns;
        b6 += p.c_vdd_fF[6] * dvdd_dt_Vns; b7 += p.c_vdd_fF[7] * dvdd_dt_Vns;
    }

    if (i_ext_uA != nullptr) {
        b0 += i_ext_uA[0]; b1 += i_ext_uA[1]; b2 += i_ext_uA[2]; b3 += i_ext_uA[3];
        b4 += i_ext_uA[4]; b5 += i_ext_uA[5]; b6 += i_ext_uA[6]; b7 += i_ext_uA[7];
    }

    bool has_dyn_p = (p.c_tp_fF > 0.0f) || (p.c_ip_fF > 0.0f);
    bool has_dyn_n = (p.c_tn_fF > 0.0f) || (p.c_in_fF > 0.0f);

    if (has_dyn_p || has_dyn_n) {
        constexpr float inv_vdsat2 = 1.0f / (0.14f * 0.14f);
        if constexpr (SPARSE_ONLY == 1) {
            float c00 = p.c00, c01 = p.c01, c02 = p.c02, c03 = p.c03, c05 = p.c05, c06 = p.c06;
            float c11 = p.c11, c12 = p.c12, c13 = p.c13;
            float c22 = p.c22, c23 = p.c23, c25 = p.c25;
            float c33 = p.c33, c44 = p.c44, c47 = p.c47, c55 = p.c55, c66 = p.c66, c77 = p.c77;

            if (has_dyn_p) {
                float f0 = invWeight32<FAST_SFU>(vdd - v1, p.pvth0);
                float f3 = invWeight32<FAST_SFU>(vdd - v2, p.pvth0);
                float f4 = invWeight32<FAST_SFU>(vdd - v3, p.pvth0);
                if (p.c_ip_fF > 0.0f) { c00 += p.c_ip_fF * f0; c11 += p.c_ip_fF * f3; c22 += p.c_ip_fF * f4; }
                if (p.c_tp_fF > 0.0f) {
                    float dv, dc;
                    dv = vdd - v2;    dc = p.c_tp_fF * f0 / (1.0f + dv * dv * inv_vdsat2); c00 += dc; c11 += dc; c01 -= dc;
                    dv = vdd - v3;    dc = p.c_tp_fF * f3 / (1.0f + dv * dv * inv_vdsat2); c11 += dc; c22 += dc; c12 -= dc;
                    dv = vdd - v1;    dc = p.c_tp_fF * f4 / (1.0f + dv * dv * inv_vdsat2); c22 += dc; c00 += dc; c02 -= dc;
                    dv = vdd - v_out; dc = p.c_tp_fF * f4 / (1.0f + dv * dv * inv_vdsat2); c22 += dc; c55 += dc; c25 -= dc;
                }
            }
            if (has_dyn_n) {
                float f1 = invWeight32<FAST_SFU>(v1 - v_vgnd, p.nvth0);
                float f2 = invWeight32<FAST_SFU>(v2 - v_vgnd, p.nvth0);
                float f5 = invWeight32<FAST_SFU>(v3 - v_vgnd, p.nvth0);
                if (p.c_in_fF > 0.0f) {
                    float di;
                    di = p.c_in_fF * f1; c00 += di; c33 += di; c03 -= di;
                    di = p.c_in_fF * f2; c11 += di; c33 += di; c13 -= di;
                    di = p.c_in_fF * f5; c22 += di; c33 += di; c23 -= di;
                }
                if (p.c_tn_fF > 0.0f) {
                    float dv, dc;
                    dv = v2 - v_vgnd; dc = p.c_tn_fF * f1 / (1.0f + dv * dv * inv_vdsat2); c00 += dc; c11 += dc; c01 -= dc;
                    dv = v3 - v_vgnd; dc = p.c_tn_fF * f2 / (1.0f + dv * dv * inv_vdsat2); c11 += dc; c22 += dc; c12 -= dc;
                    dv = v1 - v_vgnd; dc = p.c_tn_fF * f5 / (1.0f + dv * dv * inv_vdsat2); c22 += dc; c00 += dc; c02 -= dc;
                    float f7 = invWeight32<FAST_SFU>(v1 - v_src, p.nvth0);
                    dv = v_out - v_src; dc = p.c_tn_fF * f7 / (1.0f + dv * dv * inv_vdsat2); c00 += dc; c55 += dc; c05 -= dc;
                }
            }
            solveExactLarsh8x8_32(
                c00, c01, c02, c03, c05, c06, c11, c12, c13, c22, c23, c25,
                c33, c44, c47, c55, c66, c77,
                b0, b1, b2, b3, b4, b5, b6, b7, dyn_dram, out_dy_Vns
            );
        } else {
            float C_w[8][8];
            for (int r = 0; r < 8; ++r) {
                for (int c = 0; c < 8; ++c) C_w[r][c] = static_cast<float>(c_mat_full[r * 8 + c] * 1.0e15);
            }
            if (has_dyn_p) {
                float f0 = invWeight32<FAST_SFU>(vdd - v1, p.pvth0);
                float f3 = invWeight32<FAST_SFU>(vdd - v2, p.pvth0);
                float f4 = invWeight32<FAST_SFU>(vdd - v3, p.pvth0);
                if (p.c_ip_fF > 0.0f) { C_w[0][0] += p.c_ip_fF * f0; C_w[1][1] += p.c_ip_fF * f3; C_w[2][2] += p.c_ip_fF * f4; }
                if (p.c_tp_fF > 0.0f) {
                    float dv, dc;
                    dv = vdd - v2; dc = p.c_tp_fF * f0 / (1.0f + dv * dv * inv_vdsat2);
                    C_w[0][0] += dc; C_w[1][1] += dc; C_w[0][1] -= dc; C_w[1][0] -= dc;
                    dv = vdd - v3; dc = p.c_tp_fF * f3 / (1.0f + dv * dv * inv_vdsat2);
                    C_w[1][1] += dc; C_w[2][2] += dc; C_w[1][2] -= dc; C_w[2][1] -= dc;
                    dv = vdd - v1; dc = p.c_tp_fF * f4 / (1.0f + dv * dv * inv_vdsat2);
                    C_w[2][2] += dc; C_w[0][0] += dc; C_w[2][0] -= dc; C_w[0][2] -= dc;
                    dv = vdd - v_out; dc = p.c_tp_fF * f4 / (1.0f + dv * dv * inv_vdsat2);
                    C_w[2][2] += dc; C_w[5][5] += dc; C_w[2][5] -= dc; C_w[5][2] -= dc;
                }
            }
            if (has_dyn_n) {
                float f1 = invWeight32<FAST_SFU>(v1 - v_vgnd, p.nvth0);
                float f2 = invWeight32<FAST_SFU>(v2 - v_vgnd, p.nvth0);
                float f5 = invWeight32<FAST_SFU>(v3 - v_vgnd, p.nvth0);
                if (p.c_in_fF > 0.0f) {
                    float di;
                    di = p.c_in_fF * f1; C_w[0][0] += di; C_w[3][3] += di; C_w[0][3] -= di; C_w[3][0] -= di;
                    di = p.c_in_fF * f2; C_w[1][1] += di; C_w[3][3] += di; C_w[1][3] -= di; C_w[3][1] -= di;
                    di = p.c_in_fF * f5; C_w[2][2] += di; C_w[3][3] += di; C_w[2][3] -= di; C_w[3][2] -= di;
                }
                if (p.c_tn_fF > 0.0f) {
                    float dv, dc;
                    dv = v2 - v_vgnd; dc = p.c_tn_fF * f1 / (1.0f + dv * dv * inv_vdsat2);
                    C_w[0][0] += dc; C_w[1][1] += dc; C_w[0][1] -= dc; C_w[1][0] -= dc;
                    dv = v3 - v_vgnd; dc = p.c_tn_fF * f2 / (1.0f + dv * dv * inv_vdsat2);
                    C_w[1][1] += dc; C_w[2][2] += dc; C_w[1][2] -= dc; C_w[2][1] -= dc;
                    dv = v1 - v_vgnd; dc = p.c_tn_fF * f5 / (1.0f + dv * dv * inv_vdsat2);
                    C_w[2][2] += dc; C_w[0][0] += dc; C_w[2][0] -= dc; C_w[0][2] -= dc;
                    float f7 = invWeight32<FAST_SFU>(v1 - v_src, p.nvth0);
                    dv = v_out - v_src; dc = p.c_tn_fF * f7 / (1.0f + dv * dv * inv_vdsat2);
                    C_w[0][0] += dc; C_w[5][5] += dc; C_w[0][5] -= dc; C_w[5][0] -= dc;
                }
            }
            float bv[8] = {b0, b1, b2, b3, b4, b5, b6, b7};
            solveSpd8x8_32(C_w, bv, out_dy_Vns);
            if (!dyn_dram) out_dy_Vns[7] = 0.0f;
        }
    } else {
        for (int r = 0; r < 8; ++r) {
            const double* row = c_inv_full + r * 8;
            float val = static_cast<float>(row[0] * 1.0e-15) * b0
                      + static_cast<float>(row[1] * 1.0e-15) * b1
                      + static_cast<float>(row[2] * 1.0e-15) * b2
                      + static_cast<float>(row[3] * 1.0e-15) * b3
                      + static_cast<float>(row[4] * 1.0e-15) * b4
                      + static_cast<float>(row[5] * 1.0e-15) * b5
                      + static_cast<float>(row[6] * 1.0e-15) * b6
                      + static_cast<float>(row[7] * 1.0e-15) * b7;
            out_dy_Vns[r] = (r == 7 && !dyn_dram) ? 0.0f : val;
        }
    }

    if (p.c_od != 0.0f) {
        float vdd_safe = (vdd > 0.20f) ? vdd : 0.20f;
        float vdd_wt = (vdd - 0.50f) * 2.5f;
        if (vdd_wt < 0.0f) vdd_wt = 0.0f;
        else if (vdd_wt > 1.5f) vdd_wt = 1.5f;
        float factor = 1.0f + p.c_od * (0.38f - v_vgnd / vdd_safe) * vdd_wt;
        if (factor < 0.78f) factor = 0.78f;
        else if (factor > 1.25f) factor = 1.25f;
        float inv_od = 1.0f / factor;
        out_dy_Vns[0] *= inv_od; out_dy_Vns[1] *= inv_od; out_dy_Vns[2] *= inv_od;
    }

    return i_m0 + i_m3 + i_m4 + i_m6;
}

// 8x8 pivoted LU and TR-BDF2 Newton helpers

constexpr double trbdf2Gamma = 0.58578643762690495;   // 2 - sqrt(2)
constexpr double trbdf2A     = 0.29289321881345248;   // 0.5 * gamma
constexpr double trbdf2Cg    = 1.20710678118654752;   // 1 / (gamma * (2 - gamma))
constexpr double trbdf2Cn    = -0.20710678118654752;  // -((1 - gamma)^2) / (gamma * (2 - gamma))

__device__ __forceinline__ void luFactor8x8_64(double A[8][8], int piv[8]) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) piv[i] = i;
    for (int k = 0; k < 8; ++k) {
        double max_v = fabs(A[k][k]);
        int max_r = k;
        for (int i = k + 1; i < 8; ++i) {
            double v = fabs(A[i][k]);
            if (v > max_v) { max_v = v; max_r = i; }
        }
        if (max_r != k) {
            int tp = piv[k]; piv[k] = piv[max_r]; piv[max_r] = tp;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                double tmp = A[k][j]; A[k][j] = A[max_r][j]; A[max_r][j] = tmp;
            }
        }
        double akk = A[k][k];
        if (fabs(akk) < 1.0e-30) { akk = 1.0e-30; A[k][k] = akk; }
        double inv_akk = 1.0 / akk;
        for (int i = k + 1; i < 8; ++i) {
            double lik = A[i][k] * inv_akk;
            A[i][k] = lik;
            for (int j = k + 1; j < 8; ++j) {
                A[i][j] -= lik * A[k][j];
            }
        }
    }
}

__device__ __forceinline__ void luSolve8x8_64(
    const double LU[8][8], const int piv[8], const double b[8], double x[8]
) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) x[i] = b[piv[i]];
    for (int i = 1; i < 8; ++i) {
        double s = x[i];
        for (int j = 0; j < i; ++j) s -= LU[i][j] * x[j];
        x[i] = s;
    }
    for (int i = 7; i >= 0; --i) {
        double s = x[i];
        for (int j = i + 1; j < 8; ++j) s -= LU[i][j] * x[j];
        x[i] = s / LU[i][i];
    }
}

__device__ __forceinline__ void luFactor8x8_32(float A[8][8], int piv[8]) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) piv[i] = i;
    for (int k = 0; k < 8; ++k) {
        float max_v = fabsf(A[k][k]);
        int max_r = k;
        for (int i = k + 1; i < 8; ++i) {
            float v = fabsf(A[i][k]);
            if (v > max_v) { max_v = v; max_r = i; }
        }
        if (max_r != k) {
            int tp = piv[k]; piv[k] = piv[max_r]; piv[max_r] = tp;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float tmp = A[k][j]; A[k][j] = A[max_r][j]; A[max_r][j] = tmp;
            }
        }
        float akk = A[k][k];
        if (fabsf(akk) < 1.0e-20f) akk = 1.0e-20f;
        float inv_akk = 1.0f / akk;
        A[k][k] = inv_akk;  // store reciprocal diagonal so lu_solve_8x8_32 uses zero divisions
        for (int i = k + 1; i < 8; ++i) {
            float lik = A[i][k] * inv_akk;
            A[i][k] = lik;
            for (int j = k + 1; j < 8; ++j) {
                A[i][j] -= lik * A[k][j];
            }
        }
    }
}

__device__ __forceinline__ void luSolve8x8_32To64(
    const float LU[8][8], const int piv[8], const double b[8], double x_out[8]
) {
    float x[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) x[i] = static_cast<float>(b[piv[i]]);
    for (int i = 1; i < 8; ++i) {
        float s = x[i];
        for (int j = 0; j < i; ++j) s -= LU[i][j] * x[j];
        x[i] = s;
    }
    for (int i = 7; i >= 0; --i) {
        float s = x[i];
        for (int j = i + 1; j < 8; ++j) s -= LU[i][j] * x[j];
        x[i] = s * LU[i][i];
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) x_out[i] = static_cast<double>(x[i]);
}

template<int PM> struct Trbdf2MatType { using type = float; };
template<> struct Trbdf2MatType<0> { using type = double; };

template<int PREC_MODE, int SPARSE_ONLY>
__device__ __forceinline__ double evalRhsTrbdf2Dispatch(
    const double y[8],
    double v_stim, double v_bl, double v_wl, double v_bias, double vdd, double dvdd_dt,
    const LarshUniformParams64& p64,
    const LarshUniformParams32& p32,
    const double* cm_i, const double* ci_i,
    bool dyn_dram,
    const double mm64[8], const float mm32[8], bool mm_flag,
    const double* i_ext64,
    double out_f[8]
) {
    if constexpr (PREC_MODE == 0) {
        return larshRhsUniform64<SPARSE_ONLY, -1>(
            y, v_stim, v_bl, v_wl, v_bias, vdd, dvdd_dt,
            p64, cm_i, ci_i, dyn_dram, mm64, mm_flag, out_f, i_ext64
        );
    } else {
        constexpr int FAST_SFU = (PREC_MODE >= 2) ? 1 : 0;
        float yf[8], kf[8], ie_f[8];
        #pragma unroll
        for (int s = 0; s < 8; ++s) yf[s] = static_cast<float>(y[s]);
        const float* ie_ptr = nullptr;
        if (i_ext64 != nullptr) {
            #pragma unroll
            for (int s = 0; s < 8; ++s) ie_f[s] = static_cast<float>(i_ext64[s] * 1.0e6);
            ie_ptr = ie_f;
        }
        float iv_uA = larshRhsUniform32Vns<FAST_SFU, SPARSE_ONLY, -1>(
            yf, static_cast<float>(v_stim), static_cast<float>(v_bl), static_cast<float>(v_wl),
            static_cast<float>(v_bias), static_cast<float>(vdd), static_cast<float>(dvdd_dt * 1.0e-9),
            p32, cm_i, ci_i, dyn_dram, mm32, mm_flag, kf, ie_ptr
        );
        #pragma unroll
        for (int s = 0; s < 8; ++s) out_f[s] = static_cast<double>(kf[s]) * 1.0e9;
        return static_cast<double>(iv_uA) * 1.0e-6;
    }
}

template<int PREC_MODE, int SPARSE_ONLY, typename MatT>
__device__ __forceinline__ void buildAndFactorMTrbdf2(
    const double y[8],
    const double f0[8],
    double adt,
    double v_stim, double v_bl, double v_wl, double v_bias, double vdd, double dvdd_dt,
    const LarshUniformParams64& p64,
    const LarshUniformParams32& p32,
    const double* cm_i, const double* ci_i,
    bool dyn_dram,
    const double mm64[8], const float mm32[8], bool mm_flag,
    const double* i_ext0,
    const double* g_self,
    MatT M[8][8],
    int piv[8]
) {
    int n_cols = dyn_dram ? 8 : 7;
    if constexpr (PREC_MODE == 0) {
        constexpr double eps = 1.0e-6;
        constexpr double inv_eps = 1.0 / eps;
        double yp[8], fp[8], iep[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            yp[r] = y[r];
            if (i_ext0 != nullptr) iep[r] = i_ext0[r];
            #pragma unroll
            for (int c = 0; c < 8; ++c) M[r][c] = (r == c) ? 1.0 : 0.0;
        }
        for (int c = 0; c < n_cols; ++c) {
            double orig = yp[c];
            yp[c] = orig + eps;
            const double* ie_arg = nullptr;
            if (i_ext0 != nullptr) {
                iep[c] = i_ext0[c] - g_self[c] * eps;
                ie_arg = iep;
            }
            larshRhsUniform64<SPARSE_ONLY, -1>(
                yp, v_stim, v_bl, v_wl, v_bias, vdd, dvdd_dt,
                p64, cm_i, ci_i, dyn_dram, mm64, mm_flag, fp, ie_arg
            );
            yp[c] = orig;
            if (i_ext0 != nullptr) iep[c] = i_ext0[c];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                M[r][c] -= adt * (fp[r] - f0[r]) * inv_eps;
            }
        }
        luFactor8x8_64(M, piv);
    } else {
        // Pure FP32-SFU Jacobian + FP32 LU preconditioner (256B stack, 0 FP64 ops)
        constexpr int FAST_SFU = (PREC_MODE >= 2) ? 1 : 0;
        constexpr float eps_f = 2.0e-4f;
        float scale = static_cast<float>(adt * 1.0e9) * (1.0f / eps_f);
        float vs_f = static_cast<float>(v_stim);
        float vb_f = static_cast<float>(v_bl);
        float vw_f = static_cast<float>(v_wl);
        float vbi_f = static_cast<float>(v_bias);
        float vd_f = static_cast<float>(vdd);
        float dvd_f = static_cast<float>(dvdd_dt * 1.0e-9);
        float yp[8], f0_f[8], fp[8], iep[8], gs_uA[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            yp[r] = static_cast<float>(y[r]);
            f0_f[r] = static_cast<float>(f0[r] * 1.0e-9);
            if (i_ext0 != nullptr) {
                iep[r] = static_cast<float>(i_ext0[r] * 1.0e6);
                gs_uA[r] = static_cast<float>(g_self[r] * 1.0e6 * static_cast<double>(eps_f));
            }
            #pragma unroll
            for (int c = 0; c < 8; ++c) M[r][c] = (r == c) ? 1.0f : 0.0f;
        }
        for (int c = 0; c < n_cols; ++c) {
            float orig = yp[c];
            yp[c] = orig + eps_f;
            const float* ie_arg = nullptr;
            if (i_ext0 != nullptr) {
                iep[c] -= gs_uA[c];
                ie_arg = iep;
            }
            larshRhsUniform32Vns<FAST_SFU, SPARSE_ONLY, -1>(
                yp, vs_f, vb_f, vw_f, vbi_f, vd_f, dvd_f,
                p32, cm_i, ci_i, dyn_dram, mm32, mm_flag, fp, ie_arg
            );
            yp[c] = orig;
            if (i_ext0 != nullptr) iep[c] += gs_uA[c];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                M[r][c] -= scale * (fp[r] - f0_f[r]);
            }
        }
        luFactor8x8_32(M, piv);
    }
}

template<int PREC_MODE, typename MatT>
__device__ __forceinline__ void luSolveTrbdf2Dispatch(
    const MatT LU[8][8], const int piv[8], const double b[8], double x[8]
) {
    if constexpr (PREC_MODE == 0) {
        luSolve8x8_64(LU, piv, b, x);
    } else {
        luSolve8x8_32To64(LU, piv, b, x);
    }
}

}  // namespace larshGpu
