// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 The Board of Regents of the University of Oklahoma
// Software copyright license only; no express or implied patent rights granted.
// See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

// Unified AMD ROCm (HIP) / NVIDIA CUDA GPU kernels for the 8-node Larsh Neuron ODE engine.
// Key design features:
//   - Compile-time SPARSE_ONLY=1 omits the 8x8 C_w stack frame (512 B / 256 B)
//   - Split FP64 and FP32 kernels avoid unused parameter structs and mismatch arrays
//   - Low-storage RK4 accumulator (k[8] + acc[8]) halves stage VGPR footprint
//   - precMode 3: pure unit-scaled FP32-SFU inner loop (zero FP64 ops per step)
//   - Shared-memory Wave32 FP64 Cholesky OLS kernel (olsIfBatchKernel)
//     reduces Mod-6 PCIe D2H traffic to 16 bytes/cell

#include <cstdlib>
#include <cstdint>
#ifdef _MSC_VER
#include <crtdbg.h>
#include <corecrt_search.h>
#include <xtr1common>
#endif
#include <type_traits>
#include <utility>
#include <limits>

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#ifdef _MSC_VER
#pragma push_macro("__clang__")
#undef __clang__
#pragma push_macro("_M_CEE")
#define _M_CEE 1
#include <cmath>
#include <math.h>
#pragma pop_macro("_M_CEE")
#pragma pop_macro("__clang__")
#include <__clang_hip_runtime_wrapper.h>
#else
#include <cmath>
#include <math.h>
#endif
#include <hip/hip_runtime.h>
#define LARSH_USE_HIP 1
#else
#include <cmath>
#include <math.h>
#include <cuda_runtime.h>
#define LARSH_USE_HIP 0
#endif

#include "larshDeviceMath.cuh"

namespace {

using namespace larshGpu;

#if LARSH_USE_HIP
#define LARSH_LAUNCH_KERNEL(kernel_expr, grid_dim, block_dim, stream_val, ...) \
    hipLaunchKernelGGL(HIP_KERNEL_NAME(kernel_expr), grid_dim, block_dim, 0, stream_val, __VA_ARGS__)
#define LARSH_LAUNCH_KERNEL_SMEM(kernel_expr, grid_dim, block_dim, smem_b, stream_val, ...) \
    hipLaunchKernelGGL(HIP_KERNEL_NAME(kernel_expr), grid_dim, block_dim, smem_b, stream_val, __VA_ARGS__)
#else
#define LARSH_LAUNCH_KERNEL(kernel_expr, grid_dim, block_dim, stream_val, ...) \
    kernel_expr<<<grid_dim, block_dim, 0, stream_val>>>(__VA_ARGS__)
#define LARSH_LAUNCH_KERNEL_SMEM(kernel_expr, grid_dim, block_dim, smem_b, stream_val, ...) \
    kernel_expr<<<grid_dim, block_dim, smem_b, stream_val>>>(__VA_ARGS__)
#endif

// Mod-6 RK4 kernel: strict IEEE-754 FP64 (low-storage sparse)

template<int SPARSE_ONLY>
__global__ void rk4Mod6Fp64Kernel(
    int cell_offset,
    int chunk_N,
    int B,
    int M,
    int n_sgn,
    int differential_26t,
    int step_start,
    int step_end,
    int n_steps,
    int n_rec,
    int stride,
    int win_i0,
    int win_i1,
    const double* __restrict__ t_grid,
    const double* __restrict__ st_delta,
    const double* __restrict__ bl_mat,
    double v_dc,
    double v_wl,
    double vbias,
    double vdd,
    LarshUniformParams64 p64,
    const double* __restrict__ c_mat_full,
    const double* __restrict__ c_inv_full,
    const double* __restrict__ mm_arr,
    int mm_rows,
    int has_mm,
    double* __restrict__ Y_state,
    double* __restrict__ iv_sum_state,
    double* __restrict__ v_out_win,
    double* __restrict__ iv_mean_out
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= chunk_N) return;

    int g_idx = cell_offset + tid;
    int sgn_i = g_idx % n_sgn;
    int tmp   = g_idx / n_sgn;
    int m_idx = tmp % M;
    int b_idx = tmp / M;
    double sgn = (sgn_i == 0) ? 1.0 : -1.0;

    double mm64[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    bool mm_flag = (has_mm != 0);
    if (mm_flag) {
        int mm_row = (differential_26t && mm_rows >= 2 * M)
            ? (2 * m_idx + sgn_i)
            : (m_idx % mm_rows);
        const double* mr = mm_arr + static_cast<size_t>(mm_row) * 8;
        #pragma unroll
        for (int s = 0; s < 8; ++s) mm64[s] = mr[s];
    }

    double y[8];
    double iv_sum;
    if (step_start == 0) {
        y[0] = vdd;
        y[1] = vdd;
        double v3_init = vdd - 0.28;
        y[2] = (v3_init > 0.0) ? v3_init : 0.0;
        y[3] = 0.84 * vdd;
        y[4] = 0.0; y[5] = 0.0; y[6] = 0.0; y[7] = 0.0;
        iv_sum = 0.0;
    } else {
        #pragma unroll
        for (int s = 0; s < 8; ++s) y[s] = Y_state[static_cast<size_t>(s) * chunk_N + tid];
        iv_sum = iv_sum_state[tid];
    }

    int n_win = win_i1 - win_i0;
    double s0 = v_dc + sgn * st_delta[static_cast<size_t>(step_start) * B + b_idx];
    double b0 = bl_mat[static_cast<size_t>(step_start) * M + m_idx];

    for (int step = step_start; step < step_end; ++step) {
        double dt  = t_grid[step + 1] - t_grid[step];
        double hdt = 0.5 * dt;
        double s1  = v_dc + sgn * st_delta[static_cast<size_t>(step + 1) * B + b_idx];
        double b1  = bl_mat[static_cast<size_t>(step + 1) * M + m_idx];
        double sm  = 0.5 * (s0 + s1);
        double bm  = 0.5 * (b0 + b1);

        double yt[8], k[8], acc[8];
        double iv = larshRhsUniform64<SPARSE_ONLY, 1>(
            y, (s0 > 0.0) ? s0 : 0.0, b0, v_wl, vbias, vdd, 0.0,
            p64, c_mat_full, c_inv_full, true, mm64, mm_flag, k
        );
        if ((step % stride) == 0) {
            int rec_idx = step / stride;
            if (rec_idx >= win_i0 && rec_idx < win_i1) {
                v_out_win[static_cast<size_t>(rec_idx - win_i0) * chunk_N + tid] = y[5];
                iv_sum += iv;
            }
        }
        #pragma unroll
        for (int s = 0; s < 8; ++s) { acc[s] = k[s]; yt[s] = y[s] + hdt * k[s]; }

        double sm_c = (sm > 0.0) ? sm : 0.0;
        larshRhsUniform64<SPARSE_ONLY, 1>(
            yt, sm_c, bm, v_wl, vbias, vdd, 0.0, p64, c_mat_full, c_inv_full, true, mm64, mm_flag, k
        );
        #pragma unroll
        for (int s = 0; s < 8; ++s) { acc[s] += 2.0 * k[s]; yt[s] = y[s] + hdt * k[s]; }

        larshRhsUniform64<SPARSE_ONLY, 1>(
            yt, sm_c, bm, v_wl, vbias, vdd, 0.0, p64, c_mat_full, c_inv_full, true, mm64, mm_flag, k
        );
        #pragma unroll
        for (int s = 0; s < 8; ++s) { acc[s] += 2.0 * k[s]; yt[s] = y[s] + dt * k[s]; }

        larshRhsUniform64<SPARSE_ONLY, 1>(
            yt, (s1 > 0.0) ? s1 : 0.0, b1, v_wl, vbias, vdd, 0.0, p64, c_mat_full, c_inv_full, true, mm64, mm_flag, k
        );
        double c6 = dt / 6.0;
        #pragma unroll
        for (int s = 0; s < 8; ++s) y[s] += c6 * (acc[s] + k[s]);

        s0 = s1;
        b0 = b1;
    }

    if (step_end == n_steps - 1) {
        int final_rec_idx = (n_steps >= 2) ? ((n_steps - 2) / stride + 1) : 0;
        if (final_rec_idx < n_rec) {
            double k[8];
            double iv = larshRhsUniform64<SPARSE_ONLY, 1>(
                y, (s0 > 0.0) ? s0 : 0.0, b0, v_wl, vbias, vdd, 0.0,
                p64, c_mat_full, c_inv_full, true, mm64, mm_flag, k
            );
            if (final_rec_idx >= win_i0 && final_rec_idx < win_i1) {
                v_out_win[static_cast<size_t>(final_rec_idx - win_i0) * chunk_N + tid] = y[5];
                iv_sum += iv;
            }
        }
        iv_mean_out[tid] = (n_win > 0) ? (iv_sum / static_cast<double>(n_win)) : 0.0;
    } else {
        #pragma unroll
        for (int s = 0; s < 8; ++s) Y_state[static_cast<size_t>(s) * chunk_N + tid] = y[s];
        iv_sum_state[tid] = iv_sum;
    }
}

// Mod-6 RK4 kernel: unit-scaled FP32 (precMode 1, 2, 3)
//   PURE_FP32_STATE == 0: FP64 state accumulation (precMode 1, 2)
//   PURE_FP32_STATE == 1: Pure FP32 inner loop with zero FP64 ops per step (precMode 3)

template<int FAST_SFU, int PURE_FP32_STATE, int SPARSE_ONLY>
__global__ void rk4Mod6Fp32Kernel(
    int cell_offset,
    int chunk_N,
    int B,
    int M,
    int n_sgn,
    int differential_26t,
    int step_start,
    int step_end,
    int n_steps,
    int n_rec,
    int stride,
    int win_i0,
    int win_i1,
    const double* __restrict__ t_grid,
    const float* __restrict__ dt_ns_f32,   // [n_steps - 1] precomputed (t[i+1]-t[i])*1e9
    const float* __restrict__ st_delta_f32,
    const float* __restrict__ bl_mat_f32,
    float v_dc_f,
    float v_wl_f,
    float vbias_f,
    float vdd_f,
    LarshUniformParams32 p32,
    const double* __restrict__ c_mat_full,
    const double* __restrict__ c_inv_full,
    const double* __restrict__ mm_arr,
    int mm_rows,
    int has_mm,
    double* __restrict__ Y_state,
    double* __restrict__ iv_sum_state,
    double* __restrict__ v_out_win,
    double* __restrict__ iv_mean_out
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= chunk_N) return;

    int g_idx = cell_offset + tid;
    int sgn_i = g_idx % n_sgn;
    int tmp   = g_idx / n_sgn;
    int m_idx = tmp % M;
    int b_idx = tmp / M;
    float sgn_f = (sgn_i == 0) ? 1.0f : -1.0f;

    float mm32[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    bool mm_flag = (has_mm != 0);
    if (mm_flag) {
        int mm_row = (differential_26t && mm_rows >= 2 * M)
            ? (2 * m_idx + sgn_i)
            : (m_idx % mm_rows);
        const double* mr = mm_arr + static_cast<size_t>(mm_row) * 8;
        #pragma unroll
        for (int s = 0; s < 8; ++s) mm32[s] = static_cast<float>(mr[s]);
    }

    int n_win = win_i1 - win_i0;
    float s0 = v_dc_f + sgn_f * st_delta_f32[static_cast<size_t>(step_start) * B + b_idx];
    float b0 = bl_mat_f32[static_cast<size_t>(step_start) * M + m_idx];

    if constexpr (PURE_FP32_STATE == 1) {
        // Pure FP32 state path: avoids FP64 instructions inside the inner loop.
        float y[8];
        float iv_sum_uA;
        if (step_start == 0) {
            y[0] = vdd_f;
            y[1] = vdd_f;
            float v3_init = vdd_f - 0.28f;
            y[2] = (v3_init > 0.0f) ? v3_init : 0.0f;
            y[3] = 0.84f * vdd_f;
            y[4] = 0.0f; y[5] = 0.0f; y[6] = 0.0f; y[7] = 0.0f;
            iv_sum_uA = 0.0f;
        } else {
            #pragma unroll
            for (int s = 0; s < 8; ++s) y[s] = static_cast<float>(Y_state[static_cast<size_t>(s) * chunk_N + tid]);
            iv_sum_uA = static_cast<float>(iv_sum_state[tid] * 1.0e6);
        }

        for (int step = step_start; step < step_end; ++step) {
            float dt_ns  = dt_ns_f32[step];
            float hdt_ns = 0.5f * dt_ns;
            float s1 = v_dc_f + sgn_f * st_delta_f32[static_cast<size_t>(step + 1) * B + b_idx];
            float b1 = bl_mat_f32[static_cast<size_t>(step + 1) * M + m_idx];
            float sm = 0.5f * (s0 + s1);
            float bm = 0.5f * (b0 + b1);

            float yt[8], k[8], acc[8];
            float iv_uA = larshRhsUniform32Vns<FAST_SFU, SPARSE_ONLY, 1>(
                y, (s0 > 0.0f) ? s0 : 0.0f, b0, v_wl_f, vbias_f, vdd_f, 0.0f,
                p32, c_mat_full, c_inv_full, true, mm32, mm_flag, k
            );
            if ((step % stride) == 0) {
                int rec_idx = step / stride;
                if (rec_idx >= win_i0 && rec_idx < win_i1) {
                    v_out_win[static_cast<size_t>(rec_idx - win_i0) * chunk_N + tid] = static_cast<double>(y[5]);
                    iv_sum_uA += iv_uA;
                }
            }
            #pragma unroll
            for (int s = 0; s < 8; ++s) { acc[s] = k[s]; yt[s] = y[s] + hdt_ns * k[s]; }

            float sm_c = (sm > 0.0f) ? sm : 0.0f;
            larshRhsUniform32Vns<FAST_SFU, SPARSE_ONLY, 1>(
                yt, sm_c, bm, v_wl_f, vbias_f, vdd_f, 0.0f, p32, c_mat_full, c_inv_full, true, mm32, mm_flag, k
            );
            #pragma unroll
            for (int s = 0; s < 8; ++s) { acc[s] += 2.0f * k[s]; yt[s] = y[s] + hdt_ns * k[s]; }

            larshRhsUniform32Vns<FAST_SFU, SPARSE_ONLY, 1>(
                yt, sm_c, bm, v_wl_f, vbias_f, vdd_f, 0.0f, p32, c_mat_full, c_inv_full, true, mm32, mm_flag, k
            );
            #pragma unroll
            for (int s = 0; s < 8; ++s) { acc[s] += 2.0f * k[s]; yt[s] = y[s] + dt_ns * k[s]; }

            larshRhsUniform32Vns<FAST_SFU, SPARSE_ONLY, 1>(
                yt, (s1 > 0.0f) ? s1 : 0.0f, b1, v_wl_f, vbias_f, vdd_f, 0.0f, p32, c_mat_full, c_inv_full, true, mm32, mm_flag, k
            );
            float c6 = dt_ns * (1.0f / 6.0f);
            #pragma unroll
            for (int s = 0; s < 8; ++s) y[s] += c6 * (acc[s] + k[s]);

            s0 = s1;
            b0 = b1;
        }

        if (step_end == n_steps - 1) {
            int final_rec_idx = (n_steps >= 2) ? ((n_steps - 2) / stride + 1) : 0;
            if (final_rec_idx < n_rec) {
                float k[8];
                float iv_uA = larshRhsUniform32Vns<FAST_SFU, SPARSE_ONLY, 1>(
                    y, (s0 > 0.0f) ? s0 : 0.0f, b0, v_wl_f, vbias_f, vdd_f, 0.0f,
                    p32, c_mat_full, c_inv_full, true, mm32, mm_flag, k
                );
                if (final_rec_idx >= win_i0 && final_rec_idx < win_i1) {
                    v_out_win[static_cast<size_t>(final_rec_idx - win_i0) * chunk_N + tid] = static_cast<double>(y[5]);
                    iv_sum_uA += iv_uA;
                }
            }
            iv_mean_out[tid] = (n_win > 0) ? (static_cast<double>(iv_sum_uA) * 1.0e-6 / static_cast<double>(n_win)) : 0.0;
        } else {
            #pragma unroll
            for (int s = 0; s < 8; ++s) Y_state[static_cast<size_t>(s) * chunk_N + tid] = static_cast<double>(y[s]);
            iv_sum_state[tid] = static_cast<double>(iv_sum_uA) * 1.0e-6;
        }
    } else {
        // Mixed precision: FP32 I-V/C-V + FP64 state accumulator
        double y[8];
        double iv_sum;
        if (step_start == 0) {
            double vdd_d = static_cast<double>(vdd_f);
            y[0] = vdd_d; y[1] = vdd_d;
            double v3_init = vdd_d - 0.28;
            y[2] = (v3_init > 0.0) ? v3_init : 0.0;
            y[3] = 0.84 * vdd_d;
            y[4] = 0.0; y[5] = 0.0; y[6] = 0.0; y[7] = 0.0;
            iv_sum = 0.0;
        } else {
            #pragma unroll
            for (int s = 0; s < 8; ++s) y[s] = Y_state[static_cast<size_t>(s) * chunk_N + tid];
            iv_sum = iv_sum_state[tid];
        }

        for (int step = step_start; step < step_end; ++step) {
            double dt_ns  = (t_grid[step + 1] - t_grid[step]) * 1.0e9;
            double hdt_ns = 0.5 * dt_ns;
            float s1 = v_dc_f + sgn_f * st_delta_f32[static_cast<size_t>(step + 1) * B + b_idx];
            float b1 = bl_mat_f32[static_cast<size_t>(step + 1) * M + m_idx];
            float sm = 0.5f * (s0 + s1);
            float bm = 0.5f * (b0 + b1);

            float yt[8], k[8], acc[8];
            #pragma unroll
            for (int s = 0; s < 8; ++s) yt[s] = static_cast<float>(y[s]);
            float iv_uA = larshRhsUniform32Vns<FAST_SFU, SPARSE_ONLY, 1>(
                yt, (s0 > 0.0f) ? s0 : 0.0f, b0, v_wl_f, vbias_f, vdd_f, 0.0f,
                p32, c_mat_full, c_inv_full, true, mm32, mm_flag, k
            );
            if ((step % stride) == 0) {
                int rec_idx = step / stride;
                if (rec_idx >= win_i0 && rec_idx < win_i1) {
                    v_out_win[static_cast<size_t>(rec_idx - win_i0) * chunk_N + tid] = y[5];
                    iv_sum += static_cast<double>(iv_uA) * 1.0e-6;
                }
            }
            #pragma unroll
            for (int s = 0; s < 8; ++s) { acc[s] = k[s]; yt[s] = static_cast<float>(y[s] + hdt_ns * static_cast<double>(k[s])); }

            float sm_c = (sm > 0.0f) ? sm : 0.0f;
            larshRhsUniform32Vns<FAST_SFU, SPARSE_ONLY, 1>(
                yt, sm_c, bm, v_wl_f, vbias_f, vdd_f, 0.0f, p32, c_mat_full, c_inv_full, true, mm32, mm_flag, k
            );
            #pragma unroll
            for (int s = 0; s < 8; ++s) { acc[s] += 2.0f * k[s]; yt[s] = static_cast<float>(y[s] + hdt_ns * static_cast<double>(k[s])); }

            larshRhsUniform32Vns<FAST_SFU, SPARSE_ONLY, 1>(
                yt, sm_c, bm, v_wl_f, vbias_f, vdd_f, 0.0f, p32, c_mat_full, c_inv_full, true, mm32, mm_flag, k
            );
            #pragma unroll
            for (int s = 0; s < 8; ++s) { acc[s] += 2.0f * k[s]; yt[s] = static_cast<float>(y[s] + dt_ns * static_cast<double>(k[s])); }

            larshRhsUniform32Vns<FAST_SFU, SPARSE_ONLY, 1>(
                yt, (s1 > 0.0f) ? s1 : 0.0f, b1, v_wl_f, vbias_f, vdd_f, 0.0f, p32, c_mat_full, c_inv_full, true, mm32, mm_flag, k
            );
            double c6_ns = dt_ns / 6.0;
            #pragma unroll
            for (int s = 0; s < 8; ++s) y[s] += c6_ns * static_cast<double>(acc[s] + k[s]);

            s0 = s1;
            b0 = b1;
        }

        if (step_end == n_steps - 1) {
            int final_rec_idx = (n_steps >= 2) ? ((n_steps - 2) / stride + 1) : 0;
            if (final_rec_idx < n_rec) {
                float yt[8], k[8];
                #pragma unroll
                for (int s = 0; s < 8; ++s) yt[s] = static_cast<float>(y[s]);
                float iv_uA = larshRhsUniform32Vns<FAST_SFU, SPARSE_ONLY, 1>(
                    yt, (s0 > 0.0f) ? s0 : 0.0f, b0, v_wl_f, vbias_f, vdd_f, 0.0f,
                    p32, c_mat_full, c_inv_full, true, mm32, mm_flag, k
                );
                if (final_rec_idx >= win_i0 && final_rec_idx < win_i1) {
                    v_out_win[static_cast<size_t>(final_rec_idx - win_i0) * chunk_N + tid] = y[5];
                    iv_sum += static_cast<double>(iv_uA) * 1.0e-6;
                }
            }
            iv_mean_out[tid] = (n_win > 0) ? (iv_sum / static_cast<double>(n_win)) : 0.0;
        } else {
            #pragma unroll
            for (int s = 0; s < 8; ++s) Y_state[static_cast<size_t>(s) * chunk_N + tid] = y[s];
            iv_sum_state[tid] = iv_sum;
        }
    }
}

// FM-rate constant-DC RK4 kernels (split FP64 vs FP32, low-storage sparse)

template<int SPARSE_ONLY>
__global__ void rk4FmRateFp64Kernel(
    int cell_offset, int chunk_N, int n_cols,
    int step_start, int step_end, int n_steps, int n_rec, int stride,
    int win_i0, int win_i1, int pow_i0, int pow_i1,
    const double* __restrict__ t_grid,
    const double* __restrict__ vs_arr,
    double v_dram, double vbias, double vdd,
    LarshUniformParams64 p64,
    const double* __restrict__ c_mat_full,
    const double* __restrict__ c_inv_full,
    const double* __restrict__ mm_arr, int mm_rows, int has_mm,
    double* __restrict__ Y_state,
    double* __restrict__ iv_sum_state,
    double* __restrict__ v_out_win,
    double* __restrict__ iv_mean_out
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= chunk_N) return;

    int g_idx = cell_offset + tid;
    double vs = vs_arr[tid];
    double vs_c = (vs > 0.0) ? vs : 0.0;

    double mm64[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    bool mm_flag = (has_mm != 0);
    if (mm_flag) {
        int mm_row = (g_idx % n_cols) % mm_rows;
        const double* mr = mm_arr + static_cast<size_t>(mm_row) * 8;
        #pragma unroll
        for (int s = 0; s < 8; ++s) mm64[s] = mr[s];
    }

    double y[8];
    double iv_sum;
    if (step_start == 0) {
        y[0] = vdd; y[1] = vdd;
        double v3_init = vdd - 0.28;
        y[2] = (v3_init > 0.0) ? v3_init : 0.0;
        y[3] = 0.84 * vdd;
        y[4] = 0.0; y[5] = 0.0; y[6] = 0.0; y[7] = v_dram;
        iv_sum = 0.0;
    } else {
        #pragma unroll
        for (int s = 0; s < 8; ++s) y[s] = Y_state[static_cast<size_t>(s) * chunk_N + tid];
        iv_sum = iv_sum_state[tid];
    }

    int n_pow = pow_i1 - pow_i0;
    p64.has_gidl = 0;

    for (int step = step_start; step < step_end; ++step) {
        double dt = t_grid[step + 1] - t_grid[step];
        double hdt = 0.5 * dt;
        double yt[8], k[8], acc[8];
        double iv = larshRhsUniform64<SPARSE_ONLY, 0>(y, vs_c, v_dram, 0.0, vbias, vdd, 0.0, p64, c_mat_full, c_inv_full, false, mm64, mm_flag, k);
        if ((step % stride) == 0) {
            int rec_idx = step / stride;
            if (rec_idx >= pow_i0 && rec_idx < pow_i1) iv_sum += iv;
            if (rec_idx >= win_i0 && rec_idx < win_i1) v_out_win[static_cast<size_t>(rec_idx - win_i0) * chunk_N + tid] = y[5];
        }
        #pragma unroll
        for (int s = 0; s < 8; ++s) { acc[s] = k[s]; yt[s] = y[s] + hdt * k[s]; }
        larshRhsUniform64<SPARSE_ONLY, 0>(yt, vs_c, v_dram, 0.0, vbias, vdd, 0.0, p64, c_mat_full, c_inv_full, false, mm64, mm_flag, k);
        #pragma unroll
        for (int s = 0; s < 8; ++s) { acc[s] += 2.0 * k[s]; yt[s] = y[s] + hdt * k[s]; }
        larshRhsUniform64<SPARSE_ONLY, 0>(yt, vs_c, v_dram, 0.0, vbias, vdd, 0.0, p64, c_mat_full, c_inv_full, false, mm64, mm_flag, k);
        #pragma unroll
        for (int s = 0; s < 8; ++s) { acc[s] += 2.0 * k[s]; yt[s] = y[s] + dt * k[s]; }
        larshRhsUniform64<SPARSE_ONLY, 0>(yt, vs_c, v_dram, 0.0, vbias, vdd, 0.0, p64, c_mat_full, c_inv_full, false, mm64, mm_flag, k);
        double c6 = dt / 6.0;
        #pragma unroll
        for (int s = 0; s < 8; ++s) y[s] += c6 * (acc[s] + k[s]);
    }

    if (step_end == n_steps - 1) {
        int final_rec_idx = (n_steps >= 2) ? ((n_steps - 2) / stride + 1) : 0;
        if (final_rec_idx < n_rec) {
            double k[8];
            double iv = larshRhsUniform64<SPARSE_ONLY, 0>(y, vs_c, v_dram, 0.0, vbias, vdd, 0.0, p64, c_mat_full, c_inv_full, false, mm64, mm_flag, k);
            if (final_rec_idx >= pow_i0 && final_rec_idx < pow_i1) iv_sum += iv;
            if (final_rec_idx >= win_i0 && final_rec_idx < win_i1) v_out_win[static_cast<size_t>(final_rec_idx - win_i0) * chunk_N + tid] = y[5];
        }
        iv_mean_out[tid] = (n_pow > 0) ? (iv_sum / static_cast<double>(n_pow)) : 0.0;
    } else {
        #pragma unroll
        for (int s = 0; s < 8; ++s) Y_state[static_cast<size_t>(s) * chunk_N + tid] = y[s];
        iv_sum_state[tid] = iv_sum;
    }
}

template<int FAST_SFU, int PURE_FP32_STATE, int SPARSE_ONLY>
__global__ void rk4FmRateFp32Kernel(
    int cell_offset, int chunk_N, int n_cols,
    int step_start, int step_end, int n_steps, int n_rec, int stride,
    int win_i0, int win_i1, int pow_i0, int pow_i1,
    const double* __restrict__ t_grid,
    const float* __restrict__ dt_ns_f32,
    const double* __restrict__ vs_arr,
    float v_dram_f, float vbias_f, float vdd_f,
    LarshUniformParams32 p32,
    const double* __restrict__ c_mat_full,
    const double* __restrict__ c_inv_full,
    const double* __restrict__ mm_arr, int mm_rows, int has_mm,
    double* __restrict__ Y_state,
    double* __restrict__ iv_sum_state,
    double* __restrict__ v_out_win,
    double* __restrict__ iv_mean_out
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= chunk_N) return;

    int g_idx = cell_offset + tid;
    float vs_f = static_cast<float>(vs_arr[tid]);
    if (vs_f < 0.0f) vs_f = 0.0f;

    float mm32[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    bool mm_flag = (has_mm != 0);
    if (mm_flag) {
        int mm_row = (g_idx % n_cols) % mm_rows;
        const double* mr = mm_arr + static_cast<size_t>(mm_row) * 8;
        #pragma unroll
        for (int s = 0; s < 8; ++s) mm32[s] = static_cast<float>(mr[s]);
    }

    int n_pow = pow_i1 - pow_i0;
    p32.has_gidl = 0;

    if constexpr (PURE_FP32_STATE == 1) {
        float y[8];
        float iv_sum_uA;
        if (step_start == 0) {
            y[0] = vdd_f; y[1] = vdd_f;
            float v3_init = vdd_f - 0.28f;
            y[2] = (v3_init > 0.0f) ? v3_init : 0.0f;
            y[3] = 0.84f * vdd_f;
            y[4] = 0.0f; y[5] = 0.0f; y[6] = 0.0f; y[7] = v_dram_f;
            iv_sum_uA = 0.0f;
        } else {
            #pragma unroll
            for (int s = 0; s < 8; ++s) y[s] = static_cast<float>(Y_state[static_cast<size_t>(s) * chunk_N + tid]);
            iv_sum_uA = static_cast<float>(iv_sum_state[tid] * 1.0e6);
        }

        for (int step = step_start; step < step_end; ++step) {
            float dt_ns = dt_ns_f32[step];
            float hdt_ns = 0.5f * dt_ns;
            float yt[8], k[8], acc[8];
            float iv_uA = larshRhsUniform32Vns<FAST_SFU, SPARSE_ONLY, 0>(y, vs_f, v_dram_f, 0.0f, vbias_f, vdd_f, 0.0f, p32, c_mat_full, c_inv_full, false, mm32, mm_flag, k);
            if ((step % stride) == 0) {
                int rec_idx = step / stride;
                if (rec_idx >= pow_i0 && rec_idx < pow_i1) iv_sum_uA += iv_uA;
                if (rec_idx >= win_i0 && rec_idx < win_i1) v_out_win[static_cast<size_t>(rec_idx - win_i0) * chunk_N + tid] = static_cast<double>(y[5]);
            }
            #pragma unroll
            for (int s = 0; s < 8; ++s) { acc[s] = k[s]; yt[s] = y[s] + hdt_ns * k[s]; }
            larshRhsUniform32Vns<FAST_SFU, SPARSE_ONLY, 0>(yt, vs_f, v_dram_f, 0.0f, vbias_f, vdd_f, 0.0f, p32, c_mat_full, c_inv_full, false, mm32, mm_flag, k);
            #pragma unroll
            for (int s = 0; s < 8; ++s) { acc[s] += 2.0f * k[s]; yt[s] = y[s] + hdt_ns * k[s]; }
            larshRhsUniform32Vns<FAST_SFU, SPARSE_ONLY, 0>(yt, vs_f, v_dram_f, 0.0f, vbias_f, vdd_f, 0.0f, p32, c_mat_full, c_inv_full, false, mm32, mm_flag, k);
            #pragma unroll
            for (int s = 0; s < 8; ++s) { acc[s] += 2.0f * k[s]; yt[s] = y[s] + dt_ns * k[s]; }
            larshRhsUniform32Vns<FAST_SFU, SPARSE_ONLY, 0>(yt, vs_f, v_dram_f, 0.0f, vbias_f, vdd_f, 0.0f, p32, c_mat_full, c_inv_full, false, mm32, mm_flag, k);
            float c6 = dt_ns * (1.0f / 6.0f);
            #pragma unroll
            for (int s = 0; s < 8; ++s) y[s] += c6 * (acc[s] + k[s]);
        }

        if (step_end == n_steps - 1) {
            int final_rec_idx = (n_steps >= 2) ? ((n_steps - 2) / stride + 1) : 0;
            if (final_rec_idx < n_rec) {
                float k[8];
                float iv_uA = larshRhsUniform32Vns<FAST_SFU, SPARSE_ONLY, 0>(y, vs_f, v_dram_f, 0.0f, vbias_f, vdd_f, 0.0f, p32, c_mat_full, c_inv_full, false, mm32, mm_flag, k);
                if (final_rec_idx >= pow_i0 && final_rec_idx < pow_i1) iv_sum_uA += iv_uA;
                if (final_rec_idx >= win_i0 && final_rec_idx < win_i1) v_out_win[static_cast<size_t>(final_rec_idx - win_i0) * chunk_N + tid] = static_cast<double>(y[5]);
            }
            iv_mean_out[tid] = (n_pow > 0) ? (static_cast<double>(iv_sum_uA) * 1.0e-6 / static_cast<double>(n_pow)) : 0.0;
        } else {
            #pragma unroll
            for (int s = 0; s < 8; ++s) Y_state[static_cast<size_t>(s) * chunk_N + tid] = static_cast<double>(y[s]);
            iv_sum_state[tid] = static_cast<double>(iv_sum_uA) * 1.0e-6;
        }
    } else {
        double y[8];
        double iv_sum;
        if (step_start == 0) {
            double vdd_d = static_cast<double>(vdd_f);
            y[0] = vdd_d; y[1] = vdd_d;
            double v3_init = vdd_d - 0.28;
            y[2] = (v3_init > 0.0) ? v3_init : 0.0;
            y[3] = 0.84 * vdd_d;
            y[4] = 0.0; y[5] = 0.0; y[6] = 0.0; y[7] = static_cast<double>(v_dram_f);
            iv_sum = 0.0;
        } else {
            #pragma unroll
            for (int s = 0; s < 8; ++s) y[s] = Y_state[static_cast<size_t>(s) * chunk_N + tid];
            iv_sum = iv_sum_state[tid];
        }

        for (int step = step_start; step < step_end; ++step) {
            double dt_ns = (t_grid[step + 1] - t_grid[step]) * 1.0e9;
            double hdt_ns = 0.5 * dt_ns;
            float yt[8], k[8], acc[8];
            #pragma unroll
            for (int s = 0; s < 8; ++s) yt[s] = static_cast<float>(y[s]);
            float iv_uA = larshRhsUniform32Vns<FAST_SFU, SPARSE_ONLY, 0>(yt, vs_f, v_dram_f, 0.0f, vbias_f, vdd_f, 0.0f, p32, c_mat_full, c_inv_full, false, mm32, mm_flag, k);
            if ((step % stride) == 0) {
                int rec_idx = step / stride;
                if (rec_idx >= pow_i0 && rec_idx < pow_i1) iv_sum += static_cast<double>(iv_uA) * 1.0e-6;
                if (rec_idx >= win_i0 && rec_idx < win_i1) v_out_win[static_cast<size_t>(rec_idx - win_i0) * chunk_N + tid] = y[5];
            }
            #pragma unroll
            for (int s = 0; s < 8; ++s) { acc[s] = k[s]; yt[s] = static_cast<float>(y[s] + hdt_ns * static_cast<double>(k[s])); }
            larshRhsUniform32Vns<FAST_SFU, SPARSE_ONLY, 0>(yt, vs_f, v_dram_f, 0.0f, vbias_f, vdd_f, 0.0f, p32, c_mat_full, c_inv_full, false, mm32, mm_flag, k);
            #pragma unroll
            for (int s = 0; s < 8; ++s) { acc[s] += 2.0f * k[s]; yt[s] = static_cast<float>(y[s] + hdt_ns * static_cast<double>(k[s])); }
            larshRhsUniform32Vns<FAST_SFU, SPARSE_ONLY, 0>(yt, vs_f, v_dram_f, 0.0f, vbias_f, vdd_f, 0.0f, p32, c_mat_full, c_inv_full, false, mm32, mm_flag, k);
            #pragma unroll
            for (int s = 0; s < 8; ++s) { acc[s] += 2.0f * k[s]; yt[s] = static_cast<float>(y[s] + dt_ns * static_cast<double>(k[s])); }
            larshRhsUniform32Vns<FAST_SFU, SPARSE_ONLY, 0>(yt, vs_f, v_dram_f, 0.0f, vbias_f, vdd_f, 0.0f, p32, c_mat_full, c_inv_full, false, mm32, mm_flag, k);
            double c6_ns = dt_ns / 6.0;
            #pragma unroll
            for (int s = 0; s < 8; ++s) y[s] += c6_ns * static_cast<double>(acc[s] + k[s]);
        }

        if (step_end == n_steps - 1) {
            int final_rec_idx = (n_steps >= 2) ? ((n_steps - 2) / stride + 1) : 0;
            if (final_rec_idx < n_rec) {
                float yt[8], k[8];
                #pragma unroll
                for (int s = 0; s < 8; ++s) yt[s] = static_cast<float>(y[s]);
                float iv_uA = larshRhsUniform32Vns<FAST_SFU, SPARSE_ONLY, 0>(yt, vs_f, v_dram_f, 0.0f, vbias_f, vdd_f, 0.0f, p32, c_mat_full, c_inv_full, false, mm32, mm_flag, k);
                if (final_rec_idx >= pow_i0 && final_rec_idx < pow_i1) iv_sum += static_cast<double>(iv_uA) * 1.0e-6;
                if (final_rec_idx >= win_i0 && final_rec_idx < win_i1) v_out_win[static_cast<size_t>(final_rec_idx - win_i0) * chunk_N + tid] = y[5];
            }
            iv_mean_out[tid] = (n_pow > 0) ? (iv_sum / static_cast<double>(n_pow)) : 0.0;
        } else {
            #pragma unroll
            for (int s = 0; s < 8; ++s) Y_state[static_cast<size_t>(s) * chunk_N + tid] = y[s];
            iv_sum_state[tid] = iv_sum;
        }
    }
}

// General independent-batch RK4 kernel (Circuit.simulate / simulateBatch)

template<int PREC_MODE, int SPARSE_ONLY>
__global__ void rk4IndependentChunkKernel(
    int N, int step_start, int step_end, int n_steps, int n_rec, int record_stride,
    int dynamic_dram, int uniform_cmat,
    const double* __restrict__ y0_soa,
    const double* __restrict__ t_grid,
    const double* __restrict__ ext_stim_t,
    const double* __restrict__ v_bl_t,
    const double* __restrict__ v_wl_t,
    const double* __restrict__ v_bias_t,
    const double* __restrict__ vdd_t,
    const double* __restrict__ dvdd_dt_t,
    LarshUniformParams64 p64_in,
    LarshUniformParams32 p32_in,
    const double* __restrict__ c_mat_batch,
    const double* __restrict__ c_inv_batch,
    const double* __restrict__ c_vdd_batch,
    const uint8_t* __restrict__ is_sparse_b,
    const double* __restrict__ mm_arr,
    int has_mm,
    double* __restrict__ Y_state,
    double* __restrict__ Y_rec_soa,
    double* __restrict__ I_rec
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N) return;

    const double* cm_i = c_mat_batch + static_cast<size_t>(tid) * 64;
    const double* ci_i = c_inv_batch + static_cast<size_t>(tid) * 64;
    bool dyn_dram = (dynamic_dram != 0);
    bool mm_flag = (has_mm != 0);

    size_t idx0 = static_cast<size_t>(step_start) * N + tid;
    double s0 = ext_stim_t[idx0], b0 = v_bl_t[idx0], w0 = v_wl_t[idx0];
    double vb0 = v_bias_t[idx0], vd0 = vdd_t[idx0], dvd0 = dvdd_dt_t[idx0];

    if constexpr (PREC_MODE == 0) {
        LarshUniformParams64 p64 = p64_in;
        if (!uniform_cmat) {
            const double* cv_i = c_vdd_batch + static_cast<size_t>(tid) * 8;
            p64.is_sparse = static_cast<int>(is_sparse_b[tid]);
            if (p64.is_sparse) {
                p64.c00 = cm_i[0];  p64.c01 = cm_i[1];  p64.c02 = cm_i[2];  p64.c03 = cm_i[3];
                p64.c05 = cm_i[5];  p64.c06 = cm_i[6];  p64.c11 = cm_i[9];  p64.c12 = cm_i[10];
                p64.c13 = cm_i[11]; p64.c22 = cm_i[18]; p64.c23 = cm_i[19]; p64.c25 = cm_i[21];
                p64.c33 = cm_i[27]; p64.c44 = cm_i[36]; p64.c47 = cm_i[39]; p64.c55 = cm_i[45];
                p64.c66 = cm_i[54]; p64.c77 = cm_i[63];
            }
            #pragma unroll
            for (int s = 0; s < 8; ++s) p64.c_vdd[s] = cv_i[s];
        }
        double mm64[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        if (mm_flag) {
            const double* mr = mm_arr + static_cast<size_t>(tid) * 8;
            #pragma unroll
            for (int s = 0; s < 8; ++s) mm64[s] = mr[s];
        }
        double y[8];
        const double* src_y = (step_start == 0) ? y0_soa : Y_state;
        #pragma unroll
        for (int s = 0; s < 8; ++s) y[s] = src_y[static_cast<size_t>(s) * N + tid];

        for (int step = step_start; step < step_end; ++step) {
            double dt = t_grid[step + 1] - t_grid[step];
            double hdt = 0.5 * dt;
            size_t idx1 = static_cast<size_t>(step + 1) * N + tid;
            double s1 = ext_stim_t[idx1], b1 = v_bl_t[idx1], w1 = v_wl_t[idx1];
            double vb1 = v_bias_t[idx1], vd1 = vdd_t[idx1], dvd1 = dvdd_dt_t[idx1];
            double sm = 0.5 * (s0 + s1), bm = 0.5 * (b0 + b1), wm = 0.5 * (w0 + w1);
            double vbm = 0.5 * (vb0 + vb1), vdm = 0.5 * (vd0 + vd1), dvdm = 0.5 * (dvd0 + dvd1);

            double yt[8], k[8], acc[8];
            double iv = larshRhsUniform64<SPARSE_ONLY, -1>(y, (s0 > 0.0) ? s0 : 0.0, b0, w0, vb0, vd0, dvd0, p64, cm_i, ci_i, dyn_dram, mm64, mm_flag, k);
            if ((step % record_stride) == 0) {
                int rec_idx = step / record_stride;
                I_rec[static_cast<size_t>(rec_idx) * N + tid] = iv;
                #pragma unroll
                for (int s = 0; s < 8; ++s) Y_rec_soa[(static_cast<size_t>(rec_idx) * 8 + s) * N + tid] = y[s];
            }
            #pragma unroll
            for (int s = 0; s < 8; ++s) { acc[s] = k[s]; yt[s] = y[s] + hdt * k[s]; }
            double sm_c = (sm > 0.0) ? sm : 0.0;
            larshRhsUniform64<SPARSE_ONLY, -1>(yt, sm_c, bm, wm, vbm, vdm, dvdm, p64, cm_i, ci_i, dyn_dram, mm64, mm_flag, k);
            #pragma unroll
            for (int s = 0; s < 8; ++s) { acc[s] += 2.0 * k[s]; yt[s] = y[s] + hdt * k[s]; }
            larshRhsUniform64<SPARSE_ONLY, -1>(yt, sm_c, bm, wm, vbm, vdm, dvdm, p64, cm_i, ci_i, dyn_dram, mm64, mm_flag, k);
            #pragma unroll
            for (int s = 0; s < 8; ++s) { acc[s] += 2.0 * k[s]; yt[s] = y[s] + dt * k[s]; }
            larshRhsUniform64<SPARSE_ONLY, -1>(yt, (s1 > 0.0) ? s1 : 0.0, b1, w1, vb1, vd1, dvd1, p64, cm_i, ci_i, dyn_dram, mm64, mm_flag, k);
            double c6 = dt / 6.0;
            #pragma unroll
            for (int s = 0; s < 8; ++s) y[s] += c6 * (acc[s] + k[s]);
            s0 = s1; b0 = b1; w0 = w1; vb0 = vb1; vd0 = vd1; dvd0 = dvd1;
        }
        if (step_end == n_steps - 1) {
            int final_rec_idx = (n_steps >= 2) ? ((n_steps - 2) / record_stride + 1) : 0;
            if (final_rec_idx < n_rec) {
                double k[8];
                double iv = larshRhsUniform64<SPARSE_ONLY, -1>(y, (s0 > 0.0) ? s0 : 0.0, b0, w0, vb0, vd0, dvd0, p64, cm_i, ci_i, dyn_dram, mm64, mm_flag, k);
                I_rec[static_cast<size_t>(final_rec_idx) * N + tid] = iv;
                #pragma unroll
                for (int s = 0; s < 8; ++s) Y_rec_soa[(static_cast<size_t>(final_rec_idx) * 8 + s) * N + tid] = y[s];
            }
        } else {
            #pragma unroll
            for (int s = 0; s < 8; ++s) Y_state[static_cast<size_t>(s) * N + tid] = y[s];
        }
    } else {
        constexpr int FAST_SFU = (PREC_MODE >= 2) ? 1 : 0;
        LarshUniformParams32 p32 = p32_in;
        if (!uniform_cmat) {
            const double* cv_i = c_vdd_batch + static_cast<size_t>(tid) * 8;
            p32.is_sparse = static_cast<int>(is_sparse_b[tid]);
            if (p32.is_sparse) {
                constexpr double CS = 1.0e15;
                p32.c00 = static_cast<float>(cm_i[0]*CS);  p32.c01 = static_cast<float>(cm_i[1]*CS);
                p32.c02 = static_cast<float>(cm_i[2]*CS);  p32.c03 = static_cast<float>(cm_i[3]*CS);
                p32.c05 = static_cast<float>(cm_i[5]*CS);  p32.c06 = static_cast<float>(cm_i[6]*CS);
                p32.c11 = static_cast<float>(cm_i[9]*CS);  p32.c12 = static_cast<float>(cm_i[10]*CS);
                p32.c13 = static_cast<float>(cm_i[11]*CS); p32.c22 = static_cast<float>(cm_i[18]*CS);
                p32.c23 = static_cast<float>(cm_i[19]*CS); p32.c25 = static_cast<float>(cm_i[21]*CS);
                p32.c33 = static_cast<float>(cm_i[27]*CS); p32.c44 = static_cast<float>(cm_i[36]*CS);
                p32.c47 = static_cast<float>(cm_i[39]*CS); p32.c55 = static_cast<float>(cm_i[45]*CS);
                p32.c66 = static_cast<float>(cm_i[54]*CS); p32.c77 = static_cast<float>(cm_i[63]*CS);
            }
            #pragma unroll
            for (int s = 0; s < 8; ++s) p32.c_vdd_fF[s] = static_cast<float>(cv_i[s] * 1.0e15);
        }
        float mm32[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (mm_flag) {
            const double* mr = mm_arr + static_cast<size_t>(tid) * 8;
            #pragma unroll
            for (int s = 0; s < 8; ++s) mm32[s] = static_cast<float>(mr[s]);
        }
        float y[8];
        const double* src_y = (step_start == 0) ? y0_soa : Y_state;
        #pragma unroll
        for (int s = 0; s < 8; ++s) y[s] = static_cast<float>(src_y[static_cast<size_t>(s) * N + tid]);

        float s0f = static_cast<float>(s0), b0f = static_cast<float>(b0), w0f = static_cast<float>(w0);
        float vb0f = static_cast<float>(vb0), vd0f = static_cast<float>(vd0), dvd0f = static_cast<float>(dvd0 * 1.0e-9);

        for (int step = step_start; step < step_end; ++step) {
            float dt_ns = static_cast<float>((t_grid[step + 1] - t_grid[step]) * 1.0e9);
            float hdt_ns = 0.5f * dt_ns;
            size_t idx1 = static_cast<size_t>(step + 1) * N + tid;
            float s1f = static_cast<float>(ext_stim_t[idx1]), b1f = static_cast<float>(v_bl_t[idx1]), w1f = static_cast<float>(v_wl_t[idx1]);
            float vb1f = static_cast<float>(v_bias_t[idx1]), vd1f = static_cast<float>(vdd_t[idx1]), dvd1f = static_cast<float>(dvdd_dt_t[idx1] * 1.0e-9);
            float smf = 0.5f * (s0f + s1f), bmf = 0.5f * (b0f + b1f), wmf = 0.5f * (w0f + w1f);
            float vbmf = 0.5f * (vb0f + vb1f), vdmf = 0.5f * (vd0f + vd1f), dvdmf = 0.5f * (dvd0f + dvd1f);

            float yt[8], k[8], acc[8];
            float iv_uA = larshRhsUniform32Vns<FAST_SFU, SPARSE_ONLY, -1>(y, (s0f > 0.0f) ? s0f : 0.0f, b0f, w0f, vb0f, vd0f, dvd0f, p32, cm_i, ci_i, dyn_dram, mm32, mm_flag, k);
            if ((step % record_stride) == 0) {
                int rec_idx = step / record_stride;
                I_rec[static_cast<size_t>(rec_idx) * N + tid] = static_cast<double>(iv_uA) * 1.0e-6;
                #pragma unroll
                for (int s = 0; s < 8; ++s) Y_rec_soa[(static_cast<size_t>(rec_idx) * 8 + s) * N + tid] = static_cast<double>(y[s]);
            }
            #pragma unroll
            for (int s = 0; s < 8; ++s) { acc[s] = k[s]; yt[s] = y[s] + hdt_ns * k[s]; }
            float sm_c = (smf > 0.0f) ? smf : 0.0f;
            larshRhsUniform32Vns<FAST_SFU, SPARSE_ONLY, -1>(yt, sm_c, bmf, wmf, vbmf, vdmf, dvdmf, p32, cm_i, ci_i, dyn_dram, mm32, mm_flag, k);
            #pragma unroll
            for (int s = 0; s < 8; ++s) { acc[s] += 2.0f * k[s]; yt[s] = y[s] + hdt_ns * k[s]; }
            larshRhsUniform32Vns<FAST_SFU, SPARSE_ONLY, -1>(yt, sm_c, bmf, wmf, vbmf, vdmf, dvdmf, p32, cm_i, ci_i, dyn_dram, mm32, mm_flag, k);
            #pragma unroll
            for (int s = 0; s < 8; ++s) { acc[s] += 2.0f * k[s]; yt[s] = y[s] + dt_ns * k[s]; }
            larshRhsUniform32Vns<FAST_SFU, SPARSE_ONLY, -1>(yt, (s1f > 0.0f) ? s1f : 0.0f, b1f, w1f, vb1f, vd1f, dvd1f, p32, cm_i, ci_i, dyn_dram, mm32, mm_flag, k);
            float c6 = dt_ns * (1.0f / 6.0f);
            #pragma unroll
            for (int s = 0; s < 8; ++s) y[s] += c6 * (acc[s] + k[s]);
            s0f = s1f; b0f = b1f; w0f = w1f; vb0f = vb1f; vd0f = vd1f; dvd0f = dvd1f;
        }
        if (step_end == n_steps - 1) {
            int final_rec_idx = (n_steps >= 2) ? ((n_steps - 2) / record_stride + 1) : 0;
            if (final_rec_idx < n_rec) {
                float k[8];
                float iv_uA = larshRhsUniform32Vns<FAST_SFU, SPARSE_ONLY, -1>(y, (s0f > 0.0f) ? s0f : 0.0f, b0f, w0f, vb0f, vd0f, dvd0f, p32, cm_i, ci_i, dyn_dram, mm32, mm_flag, k);
                I_rec[static_cast<size_t>(final_rec_idx) * N + tid] = static_cast<double>(iv_uA) * 1.0e-6;
                #pragma unroll
                for (int s = 0; s < 8; ++s) Y_rec_soa[(static_cast<size_t>(final_rec_idx) * 8 + s) * N + tid] = static_cast<double>(y[s]);
            }
        } else {
            #pragma unroll
            for (int s = 0; s < 8; ++s) Y_state[static_cast<size_t>(s) * N + tid] = static_cast<double>(y[s]);
        }
    }
}

// Streaming O(1)-register on-GPU cycle extractor (matches CPU Numba)

__global__ void extractCyclesBatchKernel(
    int chunk_N, int n_win, int max_cyc, int mean_only,
    double hyst_frac, double min_swing,
    const double* __restrict__ t_win,
    const double* __restrict__ v_out_win,
    double* __restrict__ t_mid_out,
    double* __restrict__ f_inst_out,
    int64_t* __restrict__ n_cyc_out,
    double* __restrict__ f_mean_out
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= chunk_N) return;

    if (n_win < 20) {
        n_cyc_out[tid] = 0;
        f_mean_out[tid] = 0.0;
        return;
    }

    double v0 = v_out_win[tid];
    double vmin = v0, vmax = v0;
    for (int i = 1; i < n_win; ++i) {
        double vi = v_out_win[static_cast<size_t>(i) * chunk_N + tid];
        if (vi < vmin) vmin = vi;
        if (vi > vmax) vmax = vi;
    }

    double swing_tot = vmax - vmin;
    if (swing_tot < min_swing) {
        n_cyc_out[tid] = 0;
        f_mean_out[tid] = 0.0;
        return;
    }

    double hyst = hyst_frac * swing_tot;
    if (hyst < 0.015) hyst = 0.015;
    double half_min_swing = min_swing * 0.5;

    int state = 0;
    double cmax_v = v0, cmin_v = v0;
    int cmax_i = 0, cmin_i = 0;

    bool has_valley = false;
    int last_vi_idx = 0;
    bool has_prev_tr = false;
    double prev_tr = 0.0;
    int n_v = 0;
    double f_sum = 0.0;
    size_t row_base = static_cast<size_t>(tid) * static_cast<size_t>(max_cyc);

    auto handle_peak = [&](int pi_idx) {
        if (!has_valley) return;
        double vp = v_out_win[static_cast<size_t>(pi_idx) * chunk_N + tid];
        double vv = v_out_win[static_cast<size_t>(last_vi_idx) * chunk_N + tid];
        double amp = vp - vv;
        if (amp >= half_min_swing) {
            double mid = 0.5 * (vp + vv);
            double tr = t_win[last_vi_idx];
            double vk0 = vv;
            for (int k = last_vi_idx; k < pi_idx; ++k) {
                double vk1 = v_out_win[static_cast<size_t>(k + 1) * chunk_N + tid];
                if (vk0 <= mid && vk1 >= mid) {
                    double dv = vk1 - vk0;
                    double frac = (dv > 1.0e-12) ? ((mid - vk0) / dv) : 0.5;
                    tr = t_win[k] + frac * (t_win[k + 1] - t_win[k]);
                    break;
                }
                vk0 = vk1;
            }
            if (has_prev_tr) {
                double dt_isi = tr - prev_tr;
                if (dt_isi > 1.0e-13) {
                    double fi = 1.0e-9 / dt_isi;
                    if (!mean_only && n_v < max_cyc) {
                        t_mid_out[row_base + n_v] = 0.5 * (prev_tr + tr);
                        f_inst_out[row_base + n_v] = fi;
                    }
                    f_sum += fi;
                    ++n_v;
                }
            }
            prev_tr = tr;
            has_prev_tr = true;
        }
        has_valley = false;
    };

    for (int i = 1; i < n_win; ++i) {
        double vi = v_out_win[static_cast<size_t>(i) * chunk_N + tid];
        if (state == 0) {
            if (vi > cmax_v) { cmax_v = vi; cmax_i = i; }
            if (vi < cmin_v) { cmin_v = vi; cmin_i = i; }
            if (cmax_v - vi >= hyst) {
                handle_peak(cmax_i);
                state = -1; cmin_v = vi; cmin_i = i;
            } else if (vi - cmin_v >= hyst) {
                has_valley = true; last_vi_idx = cmin_i;
                state = 1; cmax_v = vi; cmax_i = i;
            }
        } else if (state == 1) {
            if (vi >= cmax_v) { cmax_v = vi; cmax_i = i; }
            else if (cmax_v - vi >= hyst) {
                handle_peak(cmax_i);
                state = -1; cmin_v = vi; cmin_i = i;
            }
        } else {
            if (vi <= cmin_v) { cmin_v = vi; cmin_i = i; }
            else if (vi - cmin_v >= hyst) {
                has_valley = true; last_vi_idx = cmin_i;
                state = 1; cmax_v = vi; cmax_i = i;
            }
        }
    }

    int n_out = (!mean_only && n_v > max_cyc) ? max_cyc : n_v;
    n_cyc_out[tid] = static_cast<int64_t>(n_out);
    f_mean_out[tid] = (n_v > 0) ? (f_sum / static_cast<double>(n_v)) : 0.0;
}

// Shared-memory Wave32 FP64 multi-tone Cholesky OLS kernel (1 block = 1 cell)
// Reduces Mod-6 D2H transfer to 16 bytes/cell.

constexpr int maxOlsTones = 20;
constexpr int maxOlsP = 1 + 2 * maxOlsTones;  // 41

__global__ void olsIfBatchKernel(
    int chunk_N,
    int max_cyc,
    int n_tones,
    const double* __restrict__ freqs,      // [n_tones]
    const double* __restrict__ t_mid,      // [chunk_N, max_cyc]
    const double* __restrict__ f_inst,     // [chunk_N, max_cyc]
    const int64_t* __restrict__ n_cyc,     // [chunk_N]
    double* __restrict__ raw_if_out,       // [chunk_N]
    uint8_t* __restrict__ ok_out           // [chunk_N]: 1 = solved, 0 = needs CPU lstsq fallback
) {
    int cell = blockIdx.x;
    if (cell >= chunk_N) return;

    int lane = threadIdx.x;  // 0..31
    int p = 1 + 2 * n_tones;
    int nc = static_cast<int>(n_cyc[cell]);
    int min_cyc = 2 * n_tones + 2;

    if (nc < min_cyc || n_tones > maxOlsTones) {
        if (lane == 0) {
            raw_if_out[cell] = 0.0;
            ok_out[cell] = (nc < min_cyc) ? 1 : 0;
        }
        return;
    }

    __shared__ double G[maxOlsP][maxOlsP];
    __shared__ double rhs[maxOlsP];
    __shared__ double x_row[maxOlsP];
    __shared__ double s_freqs[maxOlsTones];
    __shared__ int s_ok;

    if (lane < n_tones) s_freqs[lane] = freqs[lane];
    for (int r = lane; r < p; r += 32) {
        rhs[r] = 0.0;
        for (int c = 0; c <= r; ++c) G[r][c] = 0.0;
    }
    if (lane == 0) s_ok = 1;
    __syncthreads();

    constexpr double TWO_PI = 6.283185307179586476925286766559;
    size_t base = static_cast<size_t>(cell) * static_cast<size_t>(max_cyc);

    for (int i = 0; i < nc; ++i) {
        double ti = t_mid[base + i];
        double fi = f_inst[base + i];
        if (lane == 0) x_row[0] = 1.0;
        if (lane < n_tones) {
            double ang = TWO_PI * (ti * s_freqs[lane]);
            double sv, cv;
            sincos(ang, &sv, &cv);
            x_row[1 + 2 * lane] = cv;
            x_row[2 + 2 * lane] = sv;
        }
        __syncthreads();

        for (int r = lane; r < p; r += 32) {
            double xr = x_row[r];
            rhs[r] += xr * fi;
            for (int c = 0; c <= r; ++c) {
                G[r][c] += xr * x_row[c];
            }
        }
        __syncthreads();
    }

    // In-place lower-triangular Cholesky factorization G = L L^T
    for (int j = 0; j < p; ++j) {
        if (lane == 0) {
            double s = G[j][j];
            for (int k = 0; k < j; ++k) s -= G[j][k] * G[j][k];
            if (!(s > 1.0e-14)) {
                s_ok = 0;
            } else {
                G[j][j] = sqrt(s);
            }
        }
        __syncthreads();
        if (!s_ok) break;
        double inv_ljj = 1.0 / G[j][j];
        for (int i = j + 1 + lane; i < p; i += 32) {
            double s = G[i][j];
            for (int k = 0; k < j; ++k) s -= G[i][k] * G[j][k];
            G[i][j] = s * inv_ljj;
        }
        __syncthreads();
    }

    if (lane == 0) {
        if (!s_ok) {
            raw_if_out[cell] = 0.0;
            ok_out[cell] = 0;
            return;
        }
        // Forward substitution L z = rhs
        for (int i = 0; i < p; ++i) {
            double s = rhs[i];
            for (int k = 0; k < i; ++k) s -= G[i][k] * rhs[k];
            rhs[i] = s / G[i][i];
        }
        // Backward substitution L^T beta = z
        for (int i = p - 1; i >= 0; --i) {
            double s = rhs[i];
            for (int k = i + 1; k < p; ++k) s -= G[k][i] * rhs[k];
            rhs[i] = s / G[i][i];
        }
        raw_if_out[cell] = rhs[1];
        ok_out[cell] = 1;
    }
}

// Independent-batch TR-BDF2 kernel (TDR-chunkable, FP64 or mixed FP32-SFU)

template<int PREC_MODE, int SPARSE_ONLY>
__global__ void trbdf2IndependentChunkKernel(
    int N, int step_start, int step_end, int n_steps, int n_rec, int record_stride,
    int dynamic_dram, int uniform_cmat,
    const double* __restrict__ y0_soa,
    const double* __restrict__ t_grid,
    const double* __restrict__ ext_stim_t,
    const double* __restrict__ v_bl_t,
    const double* __restrict__ v_wl_t,
    const double* __restrict__ v_bias_t,
    const double* __restrict__ vdd_t,
    const double* __restrict__ dvdd_dt_t,
    LarshUniformParams64 p64_in,
    LarshUniformParams32 p32_in,
    const double* __restrict__ c_mat_batch,
    const double* __restrict__ c_inv_batch,
    const double* __restrict__ c_vdd_batch,
    const uint8_t* __restrict__ is_sparse_b,
    const double* __restrict__ mm_arr,
    int has_mm,
    double* __restrict__ Y_state,
    double* __restrict__ Y_rec_soa,
    double* __restrict__ I_rec
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N) return;

    const double* cm_i = c_mat_batch + static_cast<size_t>(tid) * 64;
    const double* ci_i = c_inv_batch + static_cast<size_t>(tid) * 64;
    LarshUniformParams64 p64 = p64_in;
    LarshUniformParams32 p32 = p32_in;
    if (!uniform_cmat) {
        const double* cv_i = c_vdd_batch + static_cast<size_t>(tid) * 8;
        int sp_i = static_cast<int>(is_sparse_b[tid]);
        p64.is_sparse = sp_i; p32.is_sparse = sp_i;
        if (sp_i) {
            p64.c00 = cm_i[0];  p64.c01 = cm_i[1];  p64.c02 = cm_i[2];  p64.c03 = cm_i[3];
            p64.c05 = cm_i[5];  p64.c06 = cm_i[6];  p64.c11 = cm_i[9];  p64.c12 = cm_i[10];
            p64.c13 = cm_i[11]; p64.c22 = cm_i[18]; p64.c23 = cm_i[19]; p64.c25 = cm_i[21];
            p64.c33 = cm_i[27]; p64.c44 = cm_i[36]; p64.c47 = cm_i[39]; p64.c55 = cm_i[45];
            p64.c66 = cm_i[54]; p64.c77 = cm_i[63];
            if constexpr (PREC_MODE != 0) {
                constexpr double CS = 1.0e15;
                p32.c00 = static_cast<float>(p64.c00*CS); p32.c01 = static_cast<float>(p64.c01*CS);
                p32.c02 = static_cast<float>(p64.c02*CS); p32.c03 = static_cast<float>(p64.c03*CS);
                p32.c05 = static_cast<float>(p64.c05*CS); p32.c06 = static_cast<float>(p64.c06*CS);
                p32.c11 = static_cast<float>(p64.c11*CS); p32.c12 = static_cast<float>(p64.c12*CS);
                p32.c13 = static_cast<float>(p64.c13*CS); p32.c22 = static_cast<float>(p64.c22*CS);
                p32.c23 = static_cast<float>(p64.c23*CS); p32.c25 = static_cast<float>(p64.c25*CS);
                p32.c33 = static_cast<float>(p64.c33*CS); p32.c44 = static_cast<float>(p64.c44*CS);
                p32.c47 = static_cast<float>(p64.c47*CS); p32.c55 = static_cast<float>(p64.c55*CS);
                p32.c66 = static_cast<float>(p64.c66*CS); p32.c77 = static_cast<float>(p64.c77*CS);
            }
        }
        #pragma unroll
        for (int s = 0; s < 8; ++s) { p64.c_vdd[s] = cv_i[s]; p32.c_vdd_fF[s] = static_cast<float>(cv_i[s] * 1.0e15); }
    }

    double mm64[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    float  mm32[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    bool mm_flag = (has_mm != 0);
    if (mm_flag) {
        const double* mr = mm_arr + static_cast<size_t>(tid) * 8;
        #pragma unroll
        for (int s = 0; s < 8; ++s) { mm64[s] = mr[s]; mm32[s] = static_cast<float>(mr[s]); }
    }

    double y[8];
    const double* src_y = (step_start == 0) ? y0_soa : Y_state;
    #pragma unroll
    for (int s = 0; s < 8; ++s) y[s] = src_y[static_cast<size_t>(s) * N + tid];

    bool dyn_dram = (dynamic_dram != 0);
    constexpr double NEWTON_TOL = (PREC_MODE == 0) ? 1.0e-10 : 1.0e-6;
    size_t idx0 = static_cast<size_t>(step_start) * N + tid;
    double s0 = ext_stim_t[idx0], b0 = v_bl_t[idx0], w0 = v_wl_t[idx0];
    double vb0 = v_bias_t[idx0], vd0 = vdd_t[idx0], dvd0 = dvdd_dt_t[idx0];

    using MatT = typename Trbdf2MatType<PREC_MODE>::type;
    MatT M[8][8];
    int piv[8];

    for (int step = step_start; step < step_end; ++step) {
        double dt = t_grid[step + 1] - t_grid[step];
        double adt = trbdf2A * dt;
        size_t idx1 = static_cast<size_t>(step + 1) * N + tid;
        double s1 = ext_stim_t[idx1], b1 = v_bl_t[idx1], w1 = v_wl_t[idx1];
        double vb1 = v_bias_t[idx1], vd1 = vdd_t[idx1], dvd1 = dvdd_dt_t[idx1];

        double sg = s0 + trbdf2Gamma * (s1 - s0);
        double bg = b0 + trbdf2Gamma * (b1 - b0);
        double wg = w0 + trbdf2Gamma * (w1 - w0);
        double vbg = vb0 + trbdf2Gamma * (vb1 - vb0);
        double vdg = vd0 + trbdf2Gamma * (vd1 - vd0);
        double dvdg = dvd0 + trbdf2Gamma * (dvd1 - dvd0);

        double f_n[8], f_p[8], rhs[8], y_g[8], res[8], dx[8];
        double iv = evalRhsTrbdf2Dispatch<PREC_MODE, SPARSE_ONLY>(
            y, (s0 > 0.0) ? s0 : 0.0, b0, w0, vb0, vd0, dvd0,
            p64, p32, cm_i, ci_i, dyn_dram, mm64, mm32, mm_flag, nullptr, f_n
        );
        if ((step % record_stride) == 0) {
            int rec_idx = step / record_stride;
            I_rec[static_cast<size_t>(rec_idx) * N + tid] = iv;
            #pragma unroll
            for (int s = 0; s < 8; ++s) Y_rec_soa[(static_cast<size_t>(rec_idx) * 8 + s) * N + tid] = y[s];
        }

        buildAndFactorMTrbdf2<PREC_MODE, SPARSE_ONLY>(
            y, f_n, adt, (s0 > 0.0) ? s0 : 0.0, b0, w0, vb0, vd0, dvd0,
            p64, p32, cm_i, ci_i, dyn_dram, mm64, mm32, mm_flag, nullptr, nullptr, M, piv
        );

        // Stage 1: Trapezoidal to t + gamma*dt
        #pragma unroll
        for (int r = 0; r < 8; ++r) { rhs[r] = y[r] + adt * f_n[r]; y_g[r] = y[r]; }
        double sg_c = (sg > 0.0) ? sg : 0.0;
        for (int it = 0; it < 10; ++it) {
            evalRhsTrbdf2Dispatch<PREC_MODE, SPARSE_ONLY>(
                y_g, sg_c, bg, wg, vbg, vdg, dvdg,
                p64, p32, cm_i, ci_i, dyn_dram, mm64, mm32, mm_flag, nullptr, f_p
            );
            #pragma unroll
            for (int r = 0; r < 8; ++r) res[r] = y_g[r] - adt * f_p[r] - rhs[r];
            luSolveTrbdf2Dispatch<PREC_MODE>(M, piv, res, dx);
            double max_dx = 0.0;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                y_g[r] -= dx[r];
                double adx = fabs(dx[r]);
                if (adx > max_dx) max_dx = adx;
            }
            if (max_dx < NEWTON_TOL) break;
            if (it == 2 && max_dx > 1.0e-5) {
                evalRhsTrbdf2Dispatch<PREC_MODE, SPARSE_ONLY>(
                    y_g, sg_c, bg, wg, vbg, vdg, dvdg,
                    p64, p32, cm_i, ci_i, dyn_dram, mm64, mm32, mm_flag, nullptr, f_p
                );
                buildAndFactorMTrbdf2<PREC_MODE, SPARSE_ONLY>(
                    y_g, f_p, adt, sg_c, bg, wg, vbg, vdg, dvdg,
                    p64, p32, cm_i, ci_i, dyn_dram, mm64, mm32, mm_flag, nullptr, nullptr, M, piv
                );
            }
        }

        // Stage 2: BDF2 to t + dt
        #pragma unroll
        for (int r = 0; r < 8; ++r) { rhs[r] = trbdf2Cg * y_g[r] + trbdf2Cn * y[r]; y[r] = y_g[r]; }
        double s1_c = (s1 > 0.0) ? s1 : 0.0;
        for (int it = 0; it < 10; ++it) {
            evalRhsTrbdf2Dispatch<PREC_MODE, SPARSE_ONLY>(
                y, s1_c, b1, w1, vb1, vd1, dvd1,
                p64, p32, cm_i, ci_i, dyn_dram, mm64, mm32, mm_flag, nullptr, f_p
            );
            #pragma unroll
            for (int r = 0; r < 8; ++r) res[r] = y[r] - adt * f_p[r] - rhs[r];
            luSolveTrbdf2Dispatch<PREC_MODE>(M, piv, res, dx);
            double max_dx = 0.0;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                y[r] -= dx[r];
                double adx = fabs(dx[r]);
                if (adx > max_dx) max_dx = adx;
            }
            if (max_dx < NEWTON_TOL) break;
            if (it == 2 && max_dx > 1.0e-5) {
                evalRhsTrbdf2Dispatch<PREC_MODE, SPARSE_ONLY>(
                    y, s1_c, b1, w1, vb1, vd1, dvd1,
                    p64, p32, cm_i, ci_i, dyn_dram, mm64, mm32, mm_flag, nullptr, f_p
                );
                buildAndFactorMTrbdf2<PREC_MODE, SPARSE_ONLY>(
                    y, f_p, adt, s1_c, b1, w1, vb1, vd1, dvd1,
                    p64, p32, cm_i, ci_i, dyn_dram, mm64, mm32, mm_flag, nullptr, nullptr, M, piv
                );
            }
        }

        // Exact Sheu-Hu charge-conservation step for M11 wordline fall
        if (dyn_dram && w1 < w0) {
            double v_pinch = y[7] + p64.nvth0;
            if (v_pinch < 0.36) v_pinch = 0.36;
            if (0.5 * (w0 + w1) < v_pinch) {
                double q_inj = 4.55e-17 - 3.25e-17 * y[7];
                if (q_inj < 1.0e-17) q_inj = 1.0e-17;
                y[7] += (q_inj / (v_pinch * cm_i[63])) * (w1 - w0);
            }
        }

        s0 = s1; b0 = b1; w0 = w1; vb0 = vb1; vd0 = vd1; dvd0 = dvd1;
    }

    if (step_end == n_steps - 1) {
        int final_rec_idx = (n_steps >= 2) ? ((n_steps - 2) / record_stride + 1) : 0;
        if (final_rec_idx < n_rec) {
            double f_n[8];
            double iv = evalRhsTrbdf2Dispatch<PREC_MODE, SPARSE_ONLY>(
                y, (s0 > 0.0) ? s0 : 0.0, b0, w0, vb0, vd0, dvd0,
                p64, p32, cm_i, ci_i, dyn_dram, mm64, mm32, mm_flag, nullptr, f_n
            );
            I_rec[static_cast<size_t>(final_rec_idx) * N + tid] = iv;
            #pragma unroll
            for (int s = 0; s < 8; ++s) Y_rec_soa[(static_cast<size_t>(final_rec_idx) * 8 + s) * N + tid] = y[s];
        }
    } else {
        #pragma unroll
        for (int s = 0; s < 8; ++s) Y_state[static_cast<size_t>(s) * N + tid] = y[s];
    }
}

// Coupled multi-neuron replicas TR-BDF2 kernel (1 block = 1 replica)
// Supports non-bus circuits (Ising MRF, OIM-EP, Jeffress-STDP) with
// deterministic per-neuron incident AC coupler and synapse CSR lists.

template<int PREC_MODE, int SPARSE_ONLY>
__global__ void trbdf2CoupledReplicasKernel(
    int B, int K, int m_ac, int n_ac_ext,
    int step_start, int step_end, int n_steps, int n_rec, int record_stride,
    int dynamic_dram, int uniform_cmat,
    const double* __restrict__ y0_all,          // [B, K, 8]
    const double* __restrict__ t_grid,          // [n_steps]
    const double* __restrict__ ext_stim_all,    // [B, n_steps, K]
    const double* __restrict__ v_bl_all,        // [B, n_steps, K]
    const double* __restrict__ v_wl_all,        // [B, n_steps, K]
    const double* __restrict__ v_bias_all,      // [B, n_steps, K]
    const double* __restrict__ vdd_all,         // [B, n_steps, K]
    const double* __restrict__ dvdd_dt_all,     // [B, n_steps, K]
    LarshUniformParams64 p64_in,
    LarshUniformParams32 p32_in,
    const double* __restrict__ c_mat_all,       // [B, K, 8, 8]
    const double* __restrict__ c_inv_all,       // [B, K, 8, 8]
    const double* __restrict__ c_vdd_all,       // [B, K, 8]
    const double* __restrict__ mm_all,          // [B, K, 8]
    int has_mm,
    // AC couplers (shared topology, per-replica conductance & external waveforms)
    const int32_t* __restrict__ ac_a_n,         // [m_ac]
    const int32_t* __restrict__ ac_a_s,         // [m_ac]
    const int32_t* __restrict__ ac_b_n,         // [m_ac]
    const int32_t* __restrict__ ac_b_s,         // [m_ac]
    const double* __restrict__ ac_g_all,        // [B, m_ac]
    const double* __restrict__ ac_inv_c,        // [m_ac]
    const double* __restrict__ ac_vc0_all,      // [B, m_ac]
    const double* __restrict__ ac_ext_all,      // [B, n_steps, n_ac_ext]
    // Precomputed deterministic per-neuron incident coupler CSR
    const int32_t* __restrict__ ac_inc_off,     // [K + 1]
    const int32_t* __restrict__ ac_inc_k,       // [E_inc]
    const int32_t* __restrict__ ac_inc_net,     // [E_inc]
    const int32_t* __restrict__ ac_inc_sgn,     // [E_inc] (-1 or +1)
    const double* __restrict__ g_self_all,      // [B, K, 8]
    // Precomputed incoming synapse CSR
    const int32_t* __restrict__ syn_in_off,     // [K + 1]
    const int32_t* __restrict__ syn_in_src,     // [E_syn]
    const double* __restrict__ syn_in_w,        // [E_syn]
    int has_syn,
    // Persistent TDR state & recorded outputs
    double* __restrict__ Y_state_all,           // [B, K, 8]
    double* __restrict__ vc_state_all,          // [B, m_ac]
    double* __restrict__ Y_rec_all,             // [B, n_rec, K, 8]
    double* __restrict__ I_rec_all              // [B, n_rec, K]
) {
    int rep = blockIdx.x;
    int i   = threadIdx.x;
    if (rep >= B || i >= K) return;

    extern __shared__ double smem[];
    double* s_Y     = smem;                     // [K * 8]
    double* s_vc    = s_Y + 8 * K;              // [m_ac]
    double* s_vc_g  = s_vc + m_ac;              // [m_ac]
    double* s_rhsc  = s_vc_g + m_ac;            // [m_ac]
    double* s_dvc   = s_rhsc + m_ac;            // [m_ac]
    double* s_maxdx = s_dvc + m_ac;             // [K]

    size_t rep_K_base = static_cast<size_t>(rep) * K;
    size_t rep_tK_base = static_cast<size_t>(rep) * n_steps * K;
    size_t rep_recK_base = static_cast<size_t>(rep) * n_rec * K;

    const double* cm_i = c_mat_all + (rep_K_base + i) * 64;
    const double* ci_i = c_inv_all + (rep_K_base + i) * 64;
    const double* ac_g_rep = ac_g_all + static_cast<size_t>(rep) * m_ac;
    const double* ac_ext_rep = ac_ext_all + static_cast<size_t>(rep) * n_steps * n_ac_ext;

    LarshUniformParams64 p64 = p64_in;
    LarshUniformParams32 p32 = p32_in;
    if (!uniform_cmat) {
        const double* cv_i = c_vdd_all + (rep_K_base + i) * 8;
        p64.c00 = cm_i[0];  p64.c01 = cm_i[1];  p64.c02 = cm_i[2];  p64.c03 = cm_i[3];
        p64.c05 = cm_i[5];  p64.c06 = cm_i[6];  p64.c11 = cm_i[9];  p64.c12 = cm_i[10];
        p64.c13 = cm_i[11]; p64.c22 = cm_i[18]; p64.c23 = cm_i[19]; p64.c25 = cm_i[21];
        p64.c33 = cm_i[27]; p64.c44 = cm_i[36]; p64.c47 = cm_i[39]; p64.c55 = cm_i[45];
        p64.c66 = cm_i[54]; p64.c77 = cm_i[63];
        if constexpr (PREC_MODE != 0) {
            constexpr double CS = 1.0e15;
            p32.c00 = static_cast<float>(p64.c00*CS); p32.c01 = static_cast<float>(p64.c01*CS);
            p32.c02 = static_cast<float>(p64.c02*CS); p32.c03 = static_cast<float>(p64.c03*CS);
            p32.c05 = static_cast<float>(p64.c05*CS); p32.c06 = static_cast<float>(p64.c06*CS);
            p32.c11 = static_cast<float>(p64.c11*CS); p32.c12 = static_cast<float>(p64.c12*CS);
            p32.c13 = static_cast<float>(p64.c13*CS); p32.c22 = static_cast<float>(p64.c22*CS);
            p32.c23 = static_cast<float>(p64.c23*CS); p32.c25 = static_cast<float>(p64.c25*CS);
            p32.c33 = static_cast<float>(p64.c33*CS); p32.c44 = static_cast<float>(p64.c44*CS);
            p32.c47 = static_cast<float>(p64.c47*CS); p32.c55 = static_cast<float>(p64.c55*CS);
            p32.c66 = static_cast<float>(p64.c66*CS); p32.c77 = static_cast<float>(p64.c77*CS);
        }
        #pragma unroll
        for (int s = 0; s < 8; ++s) { p64.c_vdd[s] = cv_i[s]; p32.c_vdd_fF[s] = static_cast<float>(cv_i[s] * 1.0e15); }
    }

    double mm64[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    float  mm32[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    bool mm_flag = (has_mm != 0);
    if (mm_flag) {
        const double* mr = mm_all + (rep_K_base + i) * 8;
        #pragma unroll
        for (int s = 0; s < 8; ++s) { mm64[s] = mr[s]; mm32[s] = static_cast<float>(mr[s]); }
    }

    double g_self[8];
    const double* gs_ptr = g_self_all + (rep_K_base + i) * 8;
    #pragma unroll
    for (int s = 0; s < 8; ++s) g_self[s] = gs_ptr[s];

    int inc_start = ac_inc_off[i];
    int inc_end   = ac_inc_off[i + 1];
    int syn_start = has_syn ? syn_in_off[i] : 0;
    int syn_end   = has_syn ? syn_in_off[i + 1] : 0;

    // Load initial or persisted state into registers + shared memory
    double y[8];
    const double* src_Y = (step_start == 0) ? y0_all : Y_state_all;
    const double* y_src_i = src_Y + (rep_K_base + i) * 8;
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        y[s] = y_src_i[s];
        s_Y[i * 8 + s] = y[s];
    }
    const double* src_vc = (step_start == 0) ? ac_vc0_all : vc_state_all;
    for (int k = i; k < m_ac; k += K) {
        s_vc[k] = src_vc[static_cast<size_t>(rep) * m_ac + k];
    }
    __syncthreads();

    bool dyn_dram = (dynamic_dram != 0);
    bool has_ac = (m_ac > 0);
    constexpr double NEWTON_TOL = (PREC_MODE == 0) ? 1.0e-10 : 1.0e-6;

    using MatT = typename Trbdf2MatType<PREC_MODE>::type;
    MatT M[8][8];
    int piv[8];

    auto eval_ac_and_syn = [&](
        const double* cur_vc,
        const double* ext0, const double* ext1, double g_frac,
        double base_stim,
        double out_i_ext[8],
        double& out_vstim,
        bool write_dvc
    ) {
        double vs = base_stim;
        if (has_syn) {
            for (int e = syn_start; e < syn_end; ++e) {
                vs += syn_in_w[e] * s_Y[syn_in_src[e] * 8 + 5];
            }
        }
        out_vstim = (vs > 0.0) ? vs : 0.0;

        #pragma unroll
        for (int s = 0; s < 8; ++s) out_i_ext[s] = 0.0;

        if (has_ac) {
            for (int e = inc_start; e < inc_end; ++e) {
                int k = ac_inc_k[e];
                int an = ac_a_n[k], as = ac_a_s[k], bn = ac_b_n[k], bs = ac_b_s[k];
                double va = (an >= 0) ? s_Y[an * 8 + as] : (g_frac == 0.0 ? ext0[as] : (ext0[as] + g_frac * (ext1[as] - ext0[as])));
                double vb = (bn >= 0) ? s_Y[bn * 8 + bs] : (g_frac == 0.0 ? ext0[bs] : (ext0[bs] + g_frac * (ext1[bs] - ext0[bs])));
                double ik = ac_g_rep[k] * (va - vb - cur_vc[k]);
                out_i_ext[ac_inc_net[e]] += static_cast<double>(ac_inc_sgn[e]) * ik;
            }
            if (write_dvc) {
                for (int k = i; k < m_ac; k += K) {
                    int an = ac_a_n[k], as = ac_a_s[k], bn = ac_b_n[k], bs = ac_b_s[k];
                    double va = (an >= 0) ? s_Y[an * 8 + as] : (g_frac == 0.0 ? ext0[as] : (ext0[as] + g_frac * (ext1[as] - ext0[as])));
                    double vb = (bn >= 0) ? s_Y[bn * 8 + bs] : (g_frac == 0.0 ? ext0[bs] : (ext0[bs] + g_frac * (ext1[bs] - ext0[bs])));
                    double ik = ac_g_rep[k] * (va - vb - cur_vc[k]);
                    s_dvc[k] = ik * ac_inv_c[k];
                }
            }
        }
    };

    for (int step = step_start; step < step_end; ++step) {
        double dt = t_grid[step + 1] - t_grid[step];
        double adt = trbdf2A * dt;

        size_t o0 = rep_tK_base + static_cast<size_t>(step) * K + i;
        size_t o1 = rep_tK_base + static_cast<size_t>(step + 1) * K + i;
        double s0 = ext_stim_all[o0], b0 = v_bl_all[o0], w0 = v_wl_all[o0];
        double vb0 = v_bias_all[o0], vd0 = vdd_all[o0], dvd0 = dvdd_dt_all[o0];
        double s1 = ext_stim_all[o1], b1 = v_bl_all[o1], w1 = v_wl_all[o1];
        double vb1 = v_bias_all[o1], vd1 = vdd_all[o1], dvd1 = dvdd_dt_all[o1];

        const double* ac_e0 = (n_ac_ext > 0) ? (ac_ext_rep + static_cast<size_t>(step) * n_ac_ext) : nullptr;
        const double* ac_e1 = (n_ac_ext > 0) ? (ac_ext_rep + static_cast<size_t>(step + 1) * n_ac_ext) : nullptr;

        double i_ext0[8], vs0 = 0.0, f_n[8];
        eval_ac_and_syn(s_vc, ac_e0, ac_e1, 0.0, s0, i_ext0, vs0, true);

        double iv = evalRhsTrbdf2Dispatch<PREC_MODE, SPARSE_ONLY>(
            y, vs0, b0, w0, vb0, vd0, dvd0,
            p64, p32, cm_i, ci_i, dyn_dram, mm64, mm32, mm_flag, has_ac ? i_ext0 : nullptr, f_n
        );
        if ((step % record_stride) == 0) {
            int rec_idx = step / record_stride;
            I_rec_all[rep_recK_base + static_cast<size_t>(rec_idx) * K + i] = iv;
            double* ydst = Y_rec_all + (rep_recK_base + static_cast<size_t>(rec_idx) * K + i) * 8;
            #pragma unroll
            for (int s = 0; s < 8; ++s) ydst[s] = y[s];
        }

        buildAndFactorMTrbdf2<PREC_MODE, SPARSE_ONLY>(
            y, f_n, adt, vs0, b0, w0, vb0, vd0, dvd0,
            p64, p32, cm_i, ci_i, dyn_dram, mm64, mm32, mm_flag,
            has_ac ? i_ext0 : nullptr, has_ac ? g_self : nullptr, M, piv
        );

        double rhs[8], y_g[8];
        #pragma unroll
        for (int s = 0; s < 8; ++s) { rhs[s] = y[s] + adt * f_n[s]; y_g[s] = y[s]; }
        __syncthreads();
        for (int k = i; k < m_ac; k += K) {
            s_rhsc[k] = s_vc[k] + adt * s_dvc[k];
            s_vc_g[k] = s_vc[k];
        }
        __syncthreads();

        double sg = s0 + trbdf2Gamma * (s1 - s0);
        double bg = b0 + trbdf2Gamma * (b1 - b0);
        double wg = w0 + trbdf2Gamma * (w1 - w0);
        double vbg = vb0 + trbdf2Gamma * (vb1 - vb0);
        double vdg = vd0 + trbdf2Gamma * (vd1 - vd0);
        double dvdg = dvd0 + trbdf2Gamma * (dvd1 - dvd0);

        // Stage 1 Newton
        for (int it = 0; it < 12; ++it) {
            double i_ext_t[8], vs_cur = 0.0, f_t[8], res[8], dx[8];
            eval_ac_and_syn(s_vc_g, ac_e0, ac_e1, trbdf2Gamma, sg, i_ext_t, vs_cur, true);
            evalRhsTrbdf2Dispatch<PREC_MODE, SPARSE_ONLY>(
                y_g, vs_cur, bg, wg, vbg, vdg, dvdg,
                p64, p32, cm_i, ci_i, dyn_dram, mm64, mm32, mm_flag, has_ac ? i_ext_t : nullptr, f_t
            );
            #pragma unroll
            for (int s = 0; s < 8; ++s) res[s] = y_g[s] - adt * f_t[s] - rhs[s];
            luSolveTrbdf2Dispatch<PREC_MODE>(M, piv, res, dx);
            double local_max = 0.0;
            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                double d_step = dx[s];
                if (d_step > 0.25) d_step = 0.25;
                else if (d_step < -0.25) d_step = -0.25;
                y_g[s] -= d_step;
                double adx = fabs(d_step);
                if (adx > local_max) local_max = adx;
            }
            __syncthreads();
            #pragma unroll
            for (int s = 0; s < 8; ++s) s_Y[i * 8 + s] = y_g[s];
            for (int k = i; k < m_ac; k += K) {
                if (ac_inv_c[k] > 0.0) {
                    double rc_k = s_vc_g[k] - adt * s_dvc[k] - s_rhsc[k];
                    double dc_k = rc_k / (1.0 + adt * ac_g_rep[k] * ac_inv_c[k]);
                    s_vc_g[k] -= dc_k;
                    double adx = fabs(dc_k);
                    if (adx > local_max) local_max = adx;
                }
            }
            s_maxdx[i] = local_max;
            __syncthreads();
            if (i == 0) {
                double m = 0.0;
                for (int j = 0; j < K; ++j) if (s_maxdx[j] > m) m = s_maxdx[j];
                s_maxdx[0] = m;
            }
            __syncthreads();
            if (s_maxdx[0] < NEWTON_TOL) break;
        }

        // Stage 2 BDF2
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            rhs[s] = trbdf2Cg * y_g[s] + trbdf2Cn * y[s];
            y[s] = y_g[s];
        }
        for (int k = i; k < m_ac; k += K) {
            s_rhsc[k] = trbdf2Cg * s_vc_g[k] + trbdf2Cn * s_vc[k];
            s_vc[k] = s_vc_g[k];
        }
        __syncthreads();

        for (int it = 0; it < 12; ++it) {
            double i_ext_t[8], vs_cur = 0.0, f_t[8], res[8], dx[8];
            eval_ac_and_syn(s_vc, ac_e1, ac_e1, 0.0, s1, i_ext_t, vs_cur, true);
            evalRhsTrbdf2Dispatch<PREC_MODE, SPARSE_ONLY>(
                y, vs_cur, b1, w1, vb1, vd1, dvd1,
                p64, p32, cm_i, ci_i, dyn_dram, mm64, mm32, mm_flag, has_ac ? i_ext_t : nullptr, f_t
            );
            #pragma unroll
            for (int s = 0; s < 8; ++s) res[s] = y[s] - adt * f_t[s] - rhs[s];
            luSolveTrbdf2Dispatch<PREC_MODE>(M, piv, res, dx);
            double local_max = 0.0;
            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                double d_step = dx[s];
                if (d_step > 0.25) d_step = 0.25;
                else if (d_step < -0.25) d_step = -0.25;
                y[s] -= d_step;
                double adx = fabs(d_step);
                if (adx > local_max) local_max = adx;
            }
            __syncthreads();
            #pragma unroll
            for (int s = 0; s < 8; ++s) s_Y[i * 8 + s] = y[s];
            for (int k = i; k < m_ac; k += K) {
                if (ac_inv_c[k] > 0.0) {
                    double rc_k = s_vc[k] - adt * s_dvc[k] - s_rhsc[k];
                    double dc_k = rc_k / (1.0 + adt * ac_g_rep[k] * ac_inv_c[k]);
                    s_vc[k] -= dc_k;
                    double adx = fabs(dc_k);
                    if (adx > local_max) local_max = adx;
                }
            }
            s_maxdx[i] = local_max;
            __syncthreads();
            if (i == 0) {
                double m = 0.0;
                for (int j = 0; j < K; ++j) if (s_maxdx[j] > m) m = s_maxdx[j];
                s_maxdx[0] = m;
            }
            __syncthreads();
            if (s_maxdx[0] < NEWTON_TOL) break;
        }

        // Exact Sheu-Hu charge injection for M11 wordline fall
        if (dyn_dram) {
            if (w1 < w0) {
                double v_pinch = y[7] + p64.nvth0;
                if (v_pinch < 0.36) v_pinch = 0.36;
                if (0.5 * (w0 + w1) < v_pinch) {
                    double q_inj = 4.55e-17 - 3.25e-17 * y[7];
                    if (q_inj < 1.0e-17) q_inj = 1.0e-17;
                    y[7] += (q_inj / (v_pinch * cm_i[63])) * (w1 - w0);
                    s_Y[i * 8 + 7] = y[7];
                }
            }
            __syncthreads();
        }
    }

    if (step_end == n_steps - 1) {
        int final_rec_idx = (n_steps >= 2) ? ((n_steps - 2) / record_stride + 1) : 0;
        if (final_rec_idx < n_rec) {
            size_t o_last = rep_tK_base + static_cast<size_t>(n_steps - 1) * K + i;
            const double* ac_el = (n_ac_ext > 0) ? (ac_ext_rep + static_cast<size_t>(n_steps - 1) * n_ac_ext) : nullptr;
            double i_ext_f[8], vs_f = 0.0, f_f[8];
            eval_ac_and_syn(s_vc, ac_el, ac_el, 0.0, ext_stim_all[o_last], i_ext_f, vs_f, false);
            double iv = evalRhsTrbdf2Dispatch<PREC_MODE, SPARSE_ONLY>(
                y, vs_f, v_bl_all[o_last], v_wl_all[o_last], v_bias_all[o_last],
                vdd_all[o_last], dvdd_dt_all[o_last],
                p64, p32, cm_i, ci_i, dyn_dram, mm64, mm32, mm_flag, has_ac ? i_ext_f : nullptr, f_f
            );
            I_rec_all[rep_recK_base + static_cast<size_t>(final_rec_idx) * K + i] = iv;
            double* ydst = Y_rec_all + (rep_recK_base + static_cast<size_t>(final_rec_idx) * K + i) * 8;
            #pragma unroll
            for (int s = 0; s < 8; ++s) ydst[s] = y[s];
        }
    } else {
        double* yst = Y_state_all + (rep_K_base + i) * 8;
        #pragma unroll
        for (int s = 0; s < 8; ++s) yst[s] = y[s];
        for (int k = i; k < m_ac; k += K) vc_state_all[static_cast<size_t>(rep) * m_ac + k] = s_vc[k];
    }
}

inline int setDeviceAndCheckErr(int dev_idx) {
#if LARSH_USE_HIP
    return static_cast<int>(hipSetDevice(dev_idx));
#else
    return static_cast<int>(cudaSetDevice(dev_idx));
#endif
}

inline int getLastGpuErr() {
#if LARSH_USE_HIP
    return static_cast<int>(hipGetLastError());
#else
    return static_cast<int>(cudaGetLastError());
#endif
}

}  // namespace

// C-ABI launch wrappers

extern "C" {

int launchRk4Mod6Chunk(
    int dev_idx, int prec_mode, int block_size,
    int cell_offset, int chunk_N, int B, int M, int n_sgn, int differential_26t,
    int step_start, int step_end, int n_steps, int n_rec, int stride, int win_i0, int win_i1,
    const double* t_grid, const float* dt_ns_f32,
    const double* st_delta_f64, const double* bl_mat_f64,
    const float* st_delta_f32, const float* bl_mat_f32,
    double v_dc, double v_wl, double vbias, double vdd,
    const double* nmos_p_host, const double* pmos_p_host,
    const double* c_mat_host, const double* c_vdd_host, const double* gidl_p_host,
    double vt, double g_leak, double c_od, double c_tp, double c_tn, double c_ip, double c_in,
    int is_sparse, int has_gidl,
    const double* c_mat_dev, const double* c_inv_dev,
    const double* mm_arr_dev, int mm_rows, int has_mm,
    double* Y_state_dev, double* iv_sum_state_dev,
    double* v_out_win_dev, double* iv_mean_out_dev,
    void* stream_ptr
) {
    if (chunk_N <= 0 || step_end <= step_start) return 0;
    int err = setDeviceAndCheckErr(dev_idx);
    if (err != 0) return err;

    LarshUniformParams64 p64 = packUniformParams64(
        nmos_p_host, pmos_p_host, c_mat_host, c_vdd_host, gidl_p_host,
        vt, g_leak, c_od, c_tp, c_tn, c_ip, c_in, is_sparse, has_gidl
    );
    int bsz = (block_size > 0) ? block_size : ((prec_mode == 0) ? 64 : 128);
    dim3 block(bsz);
    dim3 grid((chunk_N + bsz - 1) / bsz);

#if LARSH_USE_HIP
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
#else
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
#endif

    if (prec_mode == 0) {
        if (is_sparse) {
            LARSH_LAUNCH_KERNEL(
                rk4Mod6Fp64Kernel<1>, grid, block, stream,
                cell_offset, chunk_N, B, M, n_sgn, differential_26t,
                step_start, step_end, n_steps, n_rec, stride, win_i0, win_i1,
                t_grid, st_delta_f64, bl_mat_f64, v_dc, v_wl, vbias, vdd,
                p64, c_mat_dev, c_inv_dev, mm_arr_dev, mm_rows, has_mm,
                Y_state_dev, iv_sum_state_dev, v_out_win_dev, iv_mean_out_dev
            );
        } else {
            LARSH_LAUNCH_KERNEL(
                rk4Mod6Fp64Kernel<0>, grid, block, stream,
                cell_offset, chunk_N, B, M, n_sgn, differential_26t,
                step_start, step_end, n_steps, n_rec, stride, win_i0, win_i1,
                t_grid, st_delta_f64, bl_mat_f64, v_dc, v_wl, vbias, vdd,
                p64, c_mat_dev, c_inv_dev, mm_arr_dev, mm_rows, has_mm,
                Y_state_dev, iv_sum_state_dev, v_out_win_dev, iv_mean_out_dev
            );
        }
    } else {
        LarshUniformParams32 p32 = packUniformParams32(p64);
        float v_dc_f = static_cast<float>(v_dc), v_wl_f = static_cast<float>(v_wl);
        float vb_f = static_cast<float>(vbias), vdd_f = static_cast<float>(vdd);
        if (prec_mode == 1) {
            if (is_sparse) {
                LARSH_LAUNCH_KERNEL(
                    (rk4Mod6Fp32Kernel<0, 0, 1>), grid, block, stream,
                    cell_offset, chunk_N, B, M, n_sgn, differential_26t,
                    step_start, step_end, n_steps, n_rec, stride, win_i0, win_i1,
                    t_grid, dt_ns_f32, st_delta_f32, bl_mat_f32, v_dc_f, v_wl_f, vb_f, vdd_f,
                    p32, c_mat_dev, c_inv_dev, mm_arr_dev, mm_rows, has_mm,
                    Y_state_dev, iv_sum_state_dev, v_out_win_dev, iv_mean_out_dev
                );
            } else {
                LARSH_LAUNCH_KERNEL(
                    (rk4Mod6Fp32Kernel<0, 0, 0>), grid, block, stream,
                    cell_offset, chunk_N, B, M, n_sgn, differential_26t,
                    step_start, step_end, n_steps, n_rec, stride, win_i0, win_i1,
                    t_grid, dt_ns_f32, st_delta_f32, bl_mat_f32, v_dc_f, v_wl_f, vb_f, vdd_f,
                    p32, c_mat_dev, c_inv_dev, mm_arr_dev, mm_rows, has_mm,
                    Y_state_dev, iv_sum_state_dev, v_out_win_dev, iv_mean_out_dev
                );
            }
        } else if (prec_mode == 2) {
            if (is_sparse) {
                LARSH_LAUNCH_KERNEL(
                    (rk4Mod6Fp32Kernel<1, 0, 1>), grid, block, stream,
                    cell_offset, chunk_N, B, M, n_sgn, differential_26t,
                    step_start, step_end, n_steps, n_rec, stride, win_i0, win_i1,
                    t_grid, dt_ns_f32, st_delta_f32, bl_mat_f32, v_dc_f, v_wl_f, vb_f, vdd_f,
                    p32, c_mat_dev, c_inv_dev, mm_arr_dev, mm_rows, has_mm,
                    Y_state_dev, iv_sum_state_dev, v_out_win_dev, iv_mean_out_dev
                );
            } else {
                LARSH_LAUNCH_KERNEL(
                    (rk4Mod6Fp32Kernel<1, 0, 0>), grid, block, stream,
                    cell_offset, chunk_N, B, M, n_sgn, differential_26t,
                    step_start, step_end, n_steps, n_rec, stride, win_i0, win_i1,
                    t_grid, dt_ns_f32, st_delta_f32, bl_mat_f32, v_dc_f, v_wl_f, vb_f, vdd_f,
                    p32, c_mat_dev, c_inv_dev, mm_arr_dev, mm_rows, has_mm,
                    Y_state_dev, iv_sum_state_dev, v_out_win_dev, iv_mean_out_dev
                );
            }
        } else {
            // PREC_MODE 3: Pure Unit-Scaled FP32-SFU (zero FP64 ops inside RK4 loop)
            if (is_sparse) {
                LARSH_LAUNCH_KERNEL(
                    (rk4Mod6Fp32Kernel<1, 1, 1>), grid, block, stream,
                    cell_offset, chunk_N, B, M, n_sgn, differential_26t,
                    step_start, step_end, n_steps, n_rec, stride, win_i0, win_i1,
                    t_grid, dt_ns_f32, st_delta_f32, bl_mat_f32, v_dc_f, v_wl_f, vb_f, vdd_f,
                    p32, c_mat_dev, c_inv_dev, mm_arr_dev, mm_rows, has_mm,
                    Y_state_dev, iv_sum_state_dev, v_out_win_dev, iv_mean_out_dev
                );
            } else {
                LARSH_LAUNCH_KERNEL(
                    (rk4Mod6Fp32Kernel<1, 1, 0>), grid, block, stream,
                    cell_offset, chunk_N, B, M, n_sgn, differential_26t,
                    step_start, step_end, n_steps, n_rec, stride, win_i0, win_i1,
                    t_grid, dt_ns_f32, st_delta_f32, bl_mat_f32, v_dc_f, v_wl_f, vb_f, vdd_f,
                    p32, c_mat_dev, c_inv_dev, mm_arr_dev, mm_rows, has_mm,
                    Y_state_dev, iv_sum_state_dev, v_out_win_dev, iv_mean_out_dev
                );
            }
        }
    }
    return getLastGpuErr();
}

int launchRk4FmRateChunk(
    int dev_idx, int prec_mode, int block_size,
    int cell_offset, int chunk_N, int n_cols,
    int step_start, int step_end, int n_steps, int n_rec, int stride,
    int win_i0, int win_i1, int pow_i0, int pow_i1,
    const double* t_grid, const float* dt_ns_f32, const double* vs_arr,
    double v_dram, double vbias, double vdd,
    const double* nmos_p_host, const double* pmos_p_host,
    const double* c_mat_host, const double* c_vdd_host,
    double vt, double g_leak, double c_od, double c_tp, double c_tn, double c_ip, double c_in,
    int is_sparse,
    const double* c_mat_dev, const double* c_inv_dev,
    const double* mm_arr_dev, int mm_rows, int has_mm,
    double* Y_state_dev, double* iv_sum_state_dev,
    double* v_out_win_dev, double* iv_mean_out_dev,
    void* stream_ptr
) {
    if (chunk_N <= 0 || step_end <= step_start) return 0;
    int err = setDeviceAndCheckErr(dev_idx);
    if (err != 0) return err;

    double z5[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
    LarshUniformParams64 p64 = packUniformParams64(
        nmos_p_host, pmos_p_host, c_mat_host, c_vdd_host, z5,
        vt, g_leak, c_od, c_tp, c_tn, c_ip, c_in, is_sparse, 0
    );
    int bsz = (block_size > 0) ? block_size : ((prec_mode == 0) ? 64 : 128);
    dim3 block(bsz);
    dim3 grid((chunk_N + bsz - 1) / bsz);

#if LARSH_USE_HIP
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
#else
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
#endif

    if (prec_mode == 0) {
        if (is_sparse) {
            LARSH_LAUNCH_KERNEL(
                rk4FmRateFp64Kernel<1>, grid, block, stream,
                cell_offset, chunk_N, n_cols, step_start, step_end, n_steps, n_rec,
                stride, win_i0, win_i1, pow_i0, pow_i1, t_grid, vs_arr, v_dram, vbias, vdd,
                p64, c_mat_dev, c_inv_dev, mm_arr_dev, mm_rows, has_mm,
                Y_state_dev, iv_sum_state_dev, v_out_win_dev, iv_mean_out_dev
            );
        } else {
            LARSH_LAUNCH_KERNEL(
                rk4FmRateFp64Kernel<0>, grid, block, stream,
                cell_offset, chunk_N, n_cols, step_start, step_end, n_steps, n_rec,
                stride, win_i0, win_i1, pow_i0, pow_i1, t_grid, vs_arr, v_dram, vbias, vdd,
                p64, c_mat_dev, c_inv_dev, mm_arr_dev, mm_rows, has_mm,
                Y_state_dev, iv_sum_state_dev, v_out_win_dev, iv_mean_out_dev
            );
        }
    } else {
        LarshUniformParams32 p32 = packUniformParams32(p64);
        float vd_f = static_cast<float>(v_dram), vb_f = static_cast<float>(vbias), vdd_f = static_cast<float>(vdd);
        if (prec_mode == 1) {
            LARSH_LAUNCH_KERNEL(
                (rk4FmRateFp32Kernel<0, 0, 1>), grid, block, stream,
                cell_offset, chunk_N, n_cols, step_start, step_end, n_steps, n_rec,
                stride, win_i0, win_i1, pow_i0, pow_i1, t_grid, dt_ns_f32, vs_arr, vd_f, vb_f, vdd_f,
                p32, c_mat_dev, c_inv_dev, mm_arr_dev, mm_rows, has_mm,
                Y_state_dev, iv_sum_state_dev, v_out_win_dev, iv_mean_out_dev
            );
        } else if (prec_mode == 2) {
            LARSH_LAUNCH_KERNEL(
                (rk4FmRateFp32Kernel<1, 0, 1>), grid, block, stream,
                cell_offset, chunk_N, n_cols, step_start, step_end, n_steps, n_rec,
                stride, win_i0, win_i1, pow_i0, pow_i1, t_grid, dt_ns_f32, vs_arr, vd_f, vb_f, vdd_f,
                p32, c_mat_dev, c_inv_dev, mm_arr_dev, mm_rows, has_mm,
                Y_state_dev, iv_sum_state_dev, v_out_win_dev, iv_mean_out_dev
            );
        } else {
            LARSH_LAUNCH_KERNEL(
                (rk4FmRateFp32Kernel<1, 1, 1>), grid, block, stream,
                cell_offset, chunk_N, n_cols, step_start, step_end, n_steps, n_rec,
                stride, win_i0, win_i1, pow_i0, pow_i1, t_grid, dt_ns_f32, vs_arr, vd_f, vb_f, vdd_f,
                p32, c_mat_dev, c_inv_dev, mm_arr_dev, mm_rows, has_mm,
                Y_state_dev, iv_sum_state_dev, v_out_win_dev, iv_mean_out_dev
            );
        }
    }
    return getLastGpuErr();
}

int launchRk4IndependentChunk(
    int dev_idx, int prec_mode, int block_size,
    int N, int step_start, int step_end, int n_steps, int n_rec, int record_stride,
    int dynamic_dram, int uniform_cmat,
    const double* y0_soa_dev, const double* t_grid_dev,
    const double* ext_stim_dev, const double* v_bl_dev, const double* v_wl_dev,
    const double* v_bias_dev, const double* vdd_dev, const double* dvdd_dt_dev,
    const double* nmos_p_host, const double* pmos_p_host,
    const double* c_mat0_host, const double* c_vdd0_host, const double* gidl_p_host,
    double vt, double g_leak, double c_od, double c_tp, double c_tn, double c_ip, double c_in,
    int is_sparse0, int has_gidl,
    const double* c_mat_batch_dev, const double* c_inv_batch_dev,
    const double* c_vdd_batch_dev, const uint8_t* is_sparse_batch_dev,
    const double* mm_arr_dev, int has_mm,
    double* Y_state_dev, double* Y_rec_soa_dev, double* I_rec_dev,
    void* stream_ptr
) {
    if (N <= 0 || step_end <= step_start) return 0;
    int err = setDeviceAndCheckErr(dev_idx);
    if (err != 0) return err;

    LarshUniformParams64 p64 = packUniformParams64(
        nmos_p_host, pmos_p_host, c_mat0_host, c_vdd0_host, gidl_p_host,
        vt, g_leak, c_od, c_tp, c_tn, c_ip, c_in, is_sparse0, has_gidl
    );
    LarshUniformParams32 p32 = packUniformParams32(p64);

    int bsz = (block_size > 0) ? block_size : ((prec_mode == 0) ? 64 : 128);
    dim3 block(bsz);
    dim3 grid((N + bsz - 1) / bsz);

#if LARSH_USE_HIP
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
#else
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
#endif

    bool sp_only = (uniform_cmat != 0 && is_sparse0 != 0);
    if (prec_mode == 0) {
        if (sp_only) {
            LARSH_LAUNCH_KERNEL((rk4IndependentChunkKernel<0, 1>), grid, block, stream,
                N, step_start, step_end, n_steps, n_rec, record_stride, dynamic_dram, uniform_cmat,
                y0_soa_dev, t_grid_dev, ext_stim_dev, v_bl_dev, v_wl_dev, v_bias_dev, vdd_dev, dvdd_dt_dev,
                p64, p32, c_mat_batch_dev, c_inv_batch_dev, c_vdd_batch_dev, is_sparse_batch_dev,
                mm_arr_dev, has_mm, Y_state_dev, Y_rec_soa_dev, I_rec_dev);
        } else {
            LARSH_LAUNCH_KERNEL((rk4IndependentChunkKernel<0, 0>), grid, block, stream,
                N, step_start, step_end, n_steps, n_rec, record_stride, dynamic_dram, uniform_cmat,
                y0_soa_dev, t_grid_dev, ext_stim_dev, v_bl_dev, v_wl_dev, v_bias_dev, vdd_dev, dvdd_dt_dev,
                p64, p32, c_mat_batch_dev, c_inv_batch_dev, c_vdd_batch_dev, is_sparse_batch_dev,
                mm_arr_dev, has_mm, Y_state_dev, Y_rec_soa_dev, I_rec_dev);
        }
    } else if (prec_mode == 1) {
        if (sp_only) {
            LARSH_LAUNCH_KERNEL((rk4IndependentChunkKernel<1, 1>), grid, block, stream,
                N, step_start, step_end, n_steps, n_rec, record_stride, dynamic_dram, uniform_cmat,
                y0_soa_dev, t_grid_dev, ext_stim_dev, v_bl_dev, v_wl_dev, v_bias_dev, vdd_dev, dvdd_dt_dev,
                p64, p32, c_mat_batch_dev, c_inv_batch_dev, c_vdd_batch_dev, is_sparse_batch_dev,
                mm_arr_dev, has_mm, Y_state_dev, Y_rec_soa_dev, I_rec_dev);
        } else {
            LARSH_LAUNCH_KERNEL((rk4IndependentChunkKernel<1, 0>), grid, block, stream,
                N, step_start, step_end, n_steps, n_rec, record_stride, dynamic_dram, uniform_cmat,
                y0_soa_dev, t_grid_dev, ext_stim_dev, v_bl_dev, v_wl_dev, v_bias_dev, vdd_dev, dvdd_dt_dev,
                p64, p32, c_mat_batch_dev, c_inv_batch_dev, c_vdd_batch_dev, is_sparse_batch_dev,
                mm_arr_dev, has_mm, Y_state_dev, Y_rec_soa_dev, I_rec_dev);
        }
    } else {
        if (sp_only) {
            LARSH_LAUNCH_KERNEL((rk4IndependentChunkKernel<2, 1>), grid, block, stream,
                N, step_start, step_end, n_steps, n_rec, record_stride, dynamic_dram, uniform_cmat,
                y0_soa_dev, t_grid_dev, ext_stim_dev, v_bl_dev, v_wl_dev, v_bias_dev, vdd_dev, dvdd_dt_dev,
                p64, p32, c_mat_batch_dev, c_inv_batch_dev, c_vdd_batch_dev, is_sparse_batch_dev,
                mm_arr_dev, has_mm, Y_state_dev, Y_rec_soa_dev, I_rec_dev);
        } else {
            LARSH_LAUNCH_KERNEL((rk4IndependentChunkKernel<2, 0>), grid, block, stream,
                N, step_start, step_end, n_steps, n_rec, record_stride, dynamic_dram, uniform_cmat,
                y0_soa_dev, t_grid_dev, ext_stim_dev, v_bl_dev, v_wl_dev, v_bias_dev, vdd_dev, dvdd_dt_dev,
                p64, p32, c_mat_batch_dev, c_inv_batch_dev, c_vdd_batch_dev, is_sparse_batch_dev,
                mm_arr_dev, has_mm, Y_state_dev, Y_rec_soa_dev, I_rec_dev);
        }
    }
    return getLastGpuErr();
}

int launchExtractCyclesBatch(
    int dev_idx, int chunk_N, int n_win, int max_cyc, int mean_only,
    double hyst_frac, double min_swing,
    const double* t_win_dev, const double* v_out_win_dev,
    double* t_mid_out_dev, double* f_inst_out_dev,
    int64_t* n_cyc_out_dev, double* f_mean_out_dev,
    void* stream_ptr
) {
    if (chunk_N <= 0) return 0;
    int err = setDeviceAndCheckErr(dev_idx);
    if (err != 0) return err;

    dim3 block(128);
    dim3 grid((chunk_N + 127) / 128);
#if LARSH_USE_HIP
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    hipLaunchKernelGGL(extractCyclesBatchKernel, grid, block, 0, stream,
        chunk_N, n_win, max_cyc, mean_only, hyst_frac, min_swing,
        t_win_dev, v_out_win_dev, t_mid_out_dev, f_inst_out_dev, n_cyc_out_dev, f_mean_out_dev);
#else
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    extractCyclesBatchKernel<<<grid, block, 0, stream>>>(
        chunk_N, n_win, max_cyc, mean_only, hyst_frac, min_swing,
        t_win_dev, v_out_win_dev, t_mid_out_dev, f_inst_out_dev, n_cyc_out_dev, f_mean_out_dev);
#endif
    return getLastGpuErr();
}

int launchOlsIfBatch(
    int dev_idx, int chunk_N, int max_cyc, int n_tones,
    const double* freqs_dev,
    const double* t_mid_dev,
    const double* f_inst_dev,
    const int64_t* n_cyc_dev,
    double* raw_if_out_dev,
    uint8_t* ok_out_dev,
    void* stream_ptr
) {
    if (chunk_N <= 0) return 0;
    int err = setDeviceAndCheckErr(dev_idx);
    if (err != 0) return err;

    dim3 block(32);
    dim3 grid(chunk_N);
#if LARSH_USE_HIP
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    hipLaunchKernelGGL(olsIfBatchKernel, grid, block, 0, stream,
        chunk_N, max_cyc, n_tones, freqs_dev, t_mid_dev, f_inst_dev, n_cyc_dev, raw_if_out_dev, ok_out_dev);
#else
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    olsIfBatchKernel<<<grid, block, 0, stream>>>(
        chunk_N, max_cyc, n_tones, freqs_dev, t_mid_dev, f_inst_dev, n_cyc_dev, raw_if_out_dev, ok_out_dev);
#endif
    return getLastGpuErr();
}

int launchTrbdf2IndependentChunk(
    int dev_idx, int prec_mode, int block_size,
    int N, int step_start, int step_end, int n_steps, int n_rec, int record_stride,
    int dynamic_dram, int uniform_cmat,
    const double* y0_soa_dev, const double* t_grid_dev,
    const double* ext_stim_dev, const double* v_bl_dev, const double* v_wl_dev,
    const double* v_bias_dev, const double* vdd_dev, const double* dvdd_dt_dev,
    const double* nmos_p_host, const double* pmos_p_host,
    const double* c_mat0_host, const double* c_vdd0_host, const double* gidl_p_host,
    double vt, double g_leak, double c_od, double c_tp, double c_tn, double c_ip, double c_in,
    int is_sparse0, int has_gidl,
    const double* c_mat_batch_dev, const double* c_inv_batch_dev,
    const double* c_vdd_batch_dev, const uint8_t* is_sparse_batch_dev,
    const double* mm_arr_dev, int has_mm,
    double* Y_state_dev, double* Y_rec_soa_dev, double* I_rec_dev,
    void* stream_ptr
) {
    if (N <= 0 || step_end <= step_start) return 0;
    int err = setDeviceAndCheckErr(dev_idx);
    if (err != 0) return err;

    LarshUniformParams64 p64 = packUniformParams64(
        nmos_p_host, pmos_p_host, c_mat0_host, c_vdd0_host, gidl_p_host,
        vt, g_leak, c_od, c_tp, c_tn, c_ip, c_in, is_sparse0, has_gidl
    );
    LarshUniformParams32 p32 = packUniformParams32(p64);

    int bsz = (block_size > 0) ? block_size : 64;
    dim3 block(bsz);
    dim3 grid((N + bsz - 1) / bsz);
#if LARSH_USE_HIP
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
#else
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
#endif

    bool sp_only = (uniform_cmat != 0 && is_sparse0 != 0);
    if (prec_mode == 0) {
        if (sp_only) {
            LARSH_LAUNCH_KERNEL((trbdf2IndependentChunkKernel<0, 1>), grid, block, stream,
                N, step_start, step_end, n_steps, n_rec, record_stride, dynamic_dram, uniform_cmat,
                y0_soa_dev, t_grid_dev, ext_stim_dev, v_bl_dev, v_wl_dev, v_bias_dev, vdd_dev, dvdd_dt_dev,
                p64, p32, c_mat_batch_dev, c_inv_batch_dev, c_vdd_batch_dev, is_sparse_batch_dev,
                mm_arr_dev, has_mm, Y_state_dev, Y_rec_soa_dev, I_rec_dev);
        } else {
            LARSH_LAUNCH_KERNEL((trbdf2IndependentChunkKernel<0, 0>), grid, block, stream,
                N, step_start, step_end, n_steps, n_rec, record_stride, dynamic_dram, uniform_cmat,
                y0_soa_dev, t_grid_dev, ext_stim_dev, v_bl_dev, v_wl_dev, v_bias_dev, vdd_dev, dvdd_dt_dev,
                p64, p32, c_mat_batch_dev, c_inv_batch_dev, c_vdd_batch_dev, is_sparse_batch_dev,
                mm_arr_dev, has_mm, Y_state_dev, Y_rec_soa_dev, I_rec_dev);
        }
    } else {
        if (sp_only) {
            LARSH_LAUNCH_KERNEL((trbdf2IndependentChunkKernel<2, 1>), grid, block, stream,
                N, step_start, step_end, n_steps, n_rec, record_stride, dynamic_dram, uniform_cmat,
                y0_soa_dev, t_grid_dev, ext_stim_dev, v_bl_dev, v_wl_dev, v_bias_dev, vdd_dev, dvdd_dt_dev,
                p64, p32, c_mat_batch_dev, c_inv_batch_dev, c_vdd_batch_dev, is_sparse_batch_dev,
                mm_arr_dev, has_mm, Y_state_dev, Y_rec_soa_dev, I_rec_dev);
        } else {
            LARSH_LAUNCH_KERNEL((trbdf2IndependentChunkKernel<2, 0>), grid, block, stream,
                N, step_start, step_end, n_steps, n_rec, record_stride, dynamic_dram, uniform_cmat,
                y0_soa_dev, t_grid_dev, ext_stim_dev, v_bl_dev, v_wl_dev, v_bias_dev, vdd_dev, dvdd_dt_dev,
                p64, p32, c_mat_batch_dev, c_inv_batch_dev, c_vdd_batch_dev, is_sparse_batch_dev,
                mm_arr_dev, has_mm, Y_state_dev, Y_rec_soa_dev, I_rec_dev);
        }
    }
    return getLastGpuErr();
}

int launchTrbdf2CoupledReplicasChunk(
    int dev_idx, int prec_mode,
    int B, int K, int m_ac, int n_ac_ext,
    int step_start, int step_end, int n_steps, int n_rec, int record_stride,
    int dynamic_dram, int uniform_cmat,
    const double* y0_all_dev, const double* t_grid_dev,
    const double* ext_stim_all_dev, const double* v_bl_all_dev, const double* v_wl_all_dev,
    const double* v_bias_all_dev, const double* vdd_all_dev, const double* dvdd_dt_all_dev,
    const double* nmos_p_host, const double* pmos_p_host,
    const double* c_mat0_host, const double* c_vdd0_host, const double* gidl_p_host,
    double vt, double g_leak, double c_od, double c_tp, double c_tn, double c_ip, double c_in,
    int is_sparse0, int has_gidl,
    const double* c_mat_all_dev, const double* c_inv_all_dev, const double* c_vdd_all_dev,
    const double* mm_all_dev, int has_mm,
    const int32_t* ac_a_n_dev, const int32_t* ac_a_s_dev,
    const int32_t* ac_b_n_dev, const int32_t* ac_b_s_dev,
    const double* ac_g_all_dev, const double* ac_inv_c_dev,
    const double* ac_vc0_all_dev, const double* ac_ext_all_dev,
    const int32_t* ac_inc_off_dev, const int32_t* ac_inc_k_dev,
    const int32_t* ac_inc_net_dev, const int32_t* ac_inc_sgn_dev,
    const double* g_self_all_dev,
    const int32_t* syn_in_off_dev, const int32_t* syn_in_src_dev,
    const double* syn_in_w_dev, int has_syn,
    double* Y_state_all_dev, double* vc_state_all_dev,
    double* Y_rec_all_dev, double* I_rec_all_dev,
    void* stream_ptr
) {
    if (B <= 0 || K <= 0 || step_end <= step_start) return 0;
    int err = setDeviceAndCheckErr(dev_idx);
    if (err != 0) return err;

    LarshUniformParams64 p64 = packUniformParams64(
        nmos_p_host, pmos_p_host, c_mat0_host, c_vdd0_host, gidl_p_host,
        vt, g_leak, c_od, c_tp, c_tn, c_ip, c_in, is_sparse0, has_gidl
    );
    LarshUniformParams32 p32 = packUniformParams32(p64);

    dim3 block(K);
    dim3 grid(B);
    size_t smem_bytes = static_cast<size_t>(9 * K + 4 * m_ac) * sizeof(double);
#if LARSH_USE_HIP
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
#else
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
#endif

    if (prec_mode == 0) {
        if (is_sparse0) {
            LARSH_LAUNCH_KERNEL_SMEM((trbdf2CoupledReplicasKernel<0, 1>), grid, block, smem_bytes, stream,
                B, K, m_ac, n_ac_ext, step_start, step_end, n_steps, n_rec, record_stride, dynamic_dram, uniform_cmat,
                y0_all_dev, t_grid_dev, ext_stim_all_dev, v_bl_all_dev, v_wl_all_dev, v_bias_all_dev, vdd_all_dev, dvdd_dt_all_dev,
                p64, p32, c_mat_all_dev, c_inv_all_dev, c_vdd_all_dev, mm_all_dev, has_mm,
                ac_a_n_dev, ac_a_s_dev, ac_b_n_dev, ac_b_s_dev, ac_g_all_dev, ac_inv_c_dev, ac_vc0_all_dev, ac_ext_all_dev,
                ac_inc_off_dev, ac_inc_k_dev, ac_inc_net_dev, ac_inc_sgn_dev, g_self_all_dev,
                syn_in_off_dev, syn_in_src_dev, syn_in_w_dev, has_syn,
                Y_state_all_dev, vc_state_all_dev, Y_rec_all_dev, I_rec_all_dev);
        } else {
            LARSH_LAUNCH_KERNEL_SMEM((trbdf2CoupledReplicasKernel<0, 0>), grid, block, smem_bytes, stream,
                B, K, m_ac, n_ac_ext, step_start, step_end, n_steps, n_rec, record_stride, dynamic_dram, uniform_cmat,
                y0_all_dev, t_grid_dev, ext_stim_all_dev, v_bl_all_dev, v_wl_all_dev, v_bias_all_dev, vdd_all_dev, dvdd_dt_all_dev,
                p64, p32, c_mat_all_dev, c_inv_all_dev, c_vdd_all_dev, mm_all_dev, has_mm,
                ac_a_n_dev, ac_a_s_dev, ac_b_n_dev, ac_b_s_dev, ac_g_all_dev, ac_inv_c_dev, ac_vc0_all_dev, ac_ext_all_dev,
                ac_inc_off_dev, ac_inc_k_dev, ac_inc_net_dev, ac_inc_sgn_dev, g_self_all_dev,
                syn_in_off_dev, syn_in_src_dev, syn_in_w_dev, has_syn,
                Y_state_all_dev, vc_state_all_dev, Y_rec_all_dev, I_rec_all_dev);
        }
    } else {
        if (is_sparse0) {
            LARSH_LAUNCH_KERNEL_SMEM((trbdf2CoupledReplicasKernel<2, 1>), grid, block, smem_bytes, stream,
                B, K, m_ac, n_ac_ext, step_start, step_end, n_steps, n_rec, record_stride, dynamic_dram, uniform_cmat,
                y0_all_dev, t_grid_dev, ext_stim_all_dev, v_bl_all_dev, v_wl_all_dev, v_bias_all_dev, vdd_all_dev, dvdd_dt_all_dev,
                p64, p32, c_mat_all_dev, c_inv_all_dev, c_vdd_all_dev, mm_all_dev, has_mm,
                ac_a_n_dev, ac_a_s_dev, ac_b_n_dev, ac_b_s_dev, ac_g_all_dev, ac_inv_c_dev, ac_vc0_all_dev, ac_ext_all_dev,
                ac_inc_off_dev, ac_inc_k_dev, ac_inc_net_dev, ac_inc_sgn_dev, g_self_all_dev,
                syn_in_off_dev, syn_in_src_dev, syn_in_w_dev, has_syn,
                Y_state_all_dev, vc_state_all_dev, Y_rec_all_dev, I_rec_all_dev);
        } else {
            LARSH_LAUNCH_KERNEL_SMEM((trbdf2CoupledReplicasKernel<2, 0>), grid, block, smem_bytes, stream,
                B, K, m_ac, n_ac_ext, step_start, step_end, n_steps, n_rec, record_stride, dynamic_dram, uniform_cmat,
                y0_all_dev, t_grid_dev, ext_stim_all_dev, v_bl_all_dev, v_wl_all_dev, v_bias_all_dev, vdd_all_dev, dvdd_dt_all_dev,
                p64, p32, c_mat_all_dev, c_inv_all_dev, c_vdd_all_dev, mm_all_dev, has_mm,
                ac_a_n_dev, ac_a_s_dev, ac_b_n_dev, ac_b_s_dev, ac_g_all_dev, ac_inv_c_dev, ac_vc0_all_dev, ac_ext_all_dev,
                ac_inc_off_dev, ac_inc_k_dev, ac_inc_net_dev, ac_inc_sgn_dev, g_self_all_dev,
                syn_in_off_dev, syn_in_src_dev, syn_in_w_dev, has_syn,
                Y_state_all_dev, vc_state_all_dev, Y_rec_all_dev, I_rec_all_dev);
        }
    }
    return getLastGpuErr();
}

}  // extern "C"
