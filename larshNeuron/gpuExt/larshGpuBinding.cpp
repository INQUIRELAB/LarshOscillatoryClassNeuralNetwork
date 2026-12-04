// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 The Board of Regents of the University of Oklahoma
// Software copyright license only; no express or implied patent rights granted.
// See LICENSE and PATENT_NOTICE.md (OU Docket No. OU 2026-050).

// PyTorch / pybind11 C++ extension bindings for _larshGpuExt.

#include <torch/extension.h>
#include <cstdint>

#define CHECK_GPU_DOUBLE(x) \
    TORCH_CHECK((x).is_cuda(), #x " must be on a CUDA/ROCm GPU device"); \
    TORCH_CHECK((x).is_contiguous(), #x " must be contiguous"); \
    TORCH_CHECK((x).scalar_type() == torch::kFloat64, #x " must be float64")

#define CHECK_GPU_FLOAT(x) \
    TORCH_CHECK((x).is_cuda(), #x " must be on a CUDA/ROCm GPU device"); \
    TORCH_CHECK((x).is_contiguous(), #x " must be contiguous"); \
    TORCH_CHECK((x).scalar_type() == torch::kFloat32, #x " must be float32")

#define CHECK_GPU_INT32(x) \
    TORCH_CHECK((x).is_cuda(), #x " must be on a CUDA/ROCm GPU device"); \
    TORCH_CHECK((x).is_contiguous(), #x " must be contiguous"); \
    TORCH_CHECK((x).scalar_type() == torch::kInt32, #x " must be int32")

#define CHECK_GPU_INT64(x) \
    TORCH_CHECK((x).is_cuda(), #x " must be on a CUDA/ROCm GPU device"); \
    TORCH_CHECK((x).is_contiguous(), #x " must be contiguous"); \
    TORCH_CHECK((x).scalar_type() == torch::kInt64, #x " must be int64")

#define CHECK_GPU_UINT8(x) \
    TORCH_CHECK((x).is_cuda(), #x " must be on a CUDA/ROCm GPU device"); \
    TORCH_CHECK((x).is_contiguous(), #x " must be contiguous"); \
    TORCH_CHECK((x).scalar_type() == torch::kUInt8, #x " must be uint8")

#define CHECK_CPU_DOUBLE(x) \
    TORCH_CHECK(!(x).is_cuda(), #x " must be a CPU host tensor"); \
    TORCH_CHECK((x).is_contiguous(), #x " must be contiguous"); \
    TORCH_CHECK((x).scalar_type() == torch::kFloat64, #x " must be float64")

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
);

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
);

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
);

int launchExtractCyclesBatch(
    int dev_idx, int chunk_N, int n_win, int max_cyc, int mean_only,
    double hyst_frac, double min_swing,
    const double* t_win_dev, const double* v_out_win_dev,
    double* t_mid_out_dev, double* f_inst_out_dev,
    int64_t* n_cyc_out_dev, double* f_mean_out_dev,
    void* stream_ptr
);

int launchOlsIfBatch(
    int dev_idx, int chunk_N, int max_cyc, int n_tones,
    const double* freqs_dev, const double* t_mid_dev,
    const double* f_inst_dev, const int64_t* n_cyc_dev,
    double* raw_if_out_dev, uint8_t* ok_out_dev,
    void* stream_ptr
);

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
);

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
);

}  // extern "C"

namespace {

void runRk4Mod6Chunk(
    int prec_mode, int block_size,
    int cell_offset, int chunk_N, int B, int M, int n_sgn, bool differential_26t,
    int step_start, int step_end, int n_steps, int n_rec, int stride, int win_i0, int win_i1,
    torch::Tensor t_grid, torch::Tensor dt_ns_f32,
    torch::Tensor st_delta_f64, torch::Tensor bl_mat_f64,
    torch::Tensor st_delta_f32, torch::Tensor bl_mat_f32,
    double v_dc, double v_wl, double vbias, double vdd,
    torch::Tensor nmos_p_cpu, torch::Tensor pmos_p_cpu,
    torch::Tensor c_mat_cpu, torch::Tensor c_vdd_cpu, torch::Tensor gidl_p_cpu,
    double vt, double g_leak, double c_od, double c_tp, double c_tn, double c_ip, double c_in,
    bool is_sparse, bool has_gidl,
    torch::Tensor c_mat_dev, torch::Tensor c_inv_dev,
    torch::Tensor mm_arr_dev, bool has_mm,
    torch::Tensor Y_state_dev, torch::Tensor iv_sum_state_dev,
    torch::Tensor v_out_win_dev, torch::Tensor iv_mean_out_dev,
    int64_t stream_ptr
) {
    CHECK_GPU_DOUBLE(t_grid);
    CHECK_GPU_FLOAT(dt_ns_f32);
    if (prec_mode == 0) {
        CHECK_GPU_DOUBLE(st_delta_f64);
        CHECK_GPU_DOUBLE(bl_mat_f64);
    } else {
        CHECK_GPU_FLOAT(st_delta_f32);
        CHECK_GPU_FLOAT(bl_mat_f32);
    }
    CHECK_CPU_DOUBLE(nmos_p_cpu);
    CHECK_CPU_DOUBLE(pmos_p_cpu);
    CHECK_CPU_DOUBLE(c_mat_cpu);
    CHECK_CPU_DOUBLE(c_vdd_cpu);
    CHECK_CPU_DOUBLE(gidl_p_cpu);
    CHECK_GPU_DOUBLE(c_mat_dev);
    CHECK_GPU_DOUBLE(c_inv_dev);
    CHECK_GPU_DOUBLE(mm_arr_dev);
    CHECK_GPU_DOUBLE(Y_state_dev);
    CHECK_GPU_DOUBLE(iv_sum_state_dev);
    CHECK_GPU_DOUBLE(v_out_win_dev);
    CHECK_GPU_DOUBLE(iv_mean_out_dev);

    int dev_idx = static_cast<int>(t_grid.get_device());
    int mm_rows = static_cast<int>(mm_arr_dev.size(0));

    int err = launchRk4Mod6Chunk(
        dev_idx, prec_mode, block_size,
        cell_offset, chunk_N, B, M, n_sgn, differential_26t ? 1 : 0,
        step_start, step_end, n_steps, n_rec, stride, win_i0, win_i1,
        t_grid.data_ptr<double>(), dt_ns_f32.data_ptr<float>(),
        (prec_mode == 0) ? st_delta_f64.data_ptr<double>() : nullptr,
        (prec_mode == 0) ? bl_mat_f64.data_ptr<double>() : nullptr,
        (prec_mode != 0) ? st_delta_f32.data_ptr<float>() : nullptr,
        (prec_mode != 0) ? bl_mat_f32.data_ptr<float>() : nullptr,
        v_dc, v_wl, vbias, vdd,
        nmos_p_cpu.data_ptr<double>(), pmos_p_cpu.data_ptr<double>(),
        c_mat_cpu.data_ptr<double>(), c_vdd_cpu.data_ptr<double>(), gidl_p_cpu.data_ptr<double>(),
        vt, g_leak, c_od, c_tp, c_tn, c_ip, c_in,
        is_sparse ? 1 : 0, has_gidl ? 1 : 0,
        c_mat_dev.data_ptr<double>(), c_inv_dev.data_ptr<double>(),
        mm_arr_dev.data_ptr<double>(), mm_rows, has_mm ? 1 : 0,
        Y_state_dev.data_ptr<double>(), iv_sum_state_dev.data_ptr<double>(),
        v_out_win_dev.data_ptr<double>(), iv_mean_out_dev.data_ptr<double>(),
        reinterpret_cast<void*>(static_cast<uintptr_t>(stream_ptr))
    );
    TORCH_CHECK(err == 0, "Larsh GPU runRk4Mod6Chunk launch failed with runtime error code ", err);
}

void runRk4FmRateChunk(
    int prec_mode, int block_size,
    int cell_offset, int chunk_N, int n_cols,
    int step_start, int step_end, int n_steps, int n_rec, int stride,
    int win_i0, int win_i1, int pow_i0, int pow_i1,
    torch::Tensor t_grid, torch::Tensor dt_ns_f32, torch::Tensor vs_arr,
    double v_dram, double vbias, double vdd,
    torch::Tensor nmos_p_cpu, torch::Tensor pmos_p_cpu,
    torch::Tensor c_mat_cpu, torch::Tensor c_vdd_cpu,
    double vt, double g_leak, double c_od, double c_tp, double c_tn, double c_ip, double c_in,
    bool is_sparse,
    torch::Tensor c_mat_dev, torch::Tensor c_inv_dev,
    torch::Tensor mm_arr_dev, bool has_mm,
    torch::Tensor Y_state_dev, torch::Tensor iv_sum_state_dev,
    torch::Tensor v_out_win_dev, torch::Tensor iv_mean_out_dev,
    int64_t stream_ptr
) {
    CHECK_GPU_DOUBLE(t_grid);
    CHECK_GPU_FLOAT(dt_ns_f32);
    CHECK_GPU_DOUBLE(vs_arr);
    CHECK_CPU_DOUBLE(nmos_p_cpu);
    CHECK_CPU_DOUBLE(pmos_p_cpu);
    CHECK_CPU_DOUBLE(c_mat_cpu);
    CHECK_CPU_DOUBLE(c_vdd_cpu);
    CHECK_GPU_DOUBLE(c_mat_dev);
    CHECK_GPU_DOUBLE(c_inv_dev);
    CHECK_GPU_DOUBLE(mm_arr_dev);
    CHECK_GPU_DOUBLE(Y_state_dev);
    CHECK_GPU_DOUBLE(iv_sum_state_dev);
    CHECK_GPU_DOUBLE(v_out_win_dev);
    CHECK_GPU_DOUBLE(iv_mean_out_dev);

    int dev_idx = static_cast<int>(t_grid.get_device());
    int mm_rows = static_cast<int>(mm_arr_dev.size(0));

    int err = launchRk4FmRateChunk(
        dev_idx, prec_mode, block_size,
        cell_offset, chunk_N, n_cols, step_start, step_end, n_steps, n_rec, stride,
        win_i0, win_i1, pow_i0, pow_i1,
        t_grid.data_ptr<double>(), dt_ns_f32.data_ptr<float>(), vs_arr.data_ptr<double>(),
        v_dram, vbias, vdd,
        nmos_p_cpu.data_ptr<double>(), pmos_p_cpu.data_ptr<double>(),
        c_mat_cpu.data_ptr<double>(), c_vdd_cpu.data_ptr<double>(),
        vt, g_leak, c_od, c_tp, c_tn, c_ip, c_in,
        is_sparse ? 1 : 0,
        c_mat_dev.data_ptr<double>(), c_inv_dev.data_ptr<double>(),
        mm_arr_dev.data_ptr<double>(), mm_rows, has_mm ? 1 : 0,
        Y_state_dev.data_ptr<double>(), iv_sum_state_dev.data_ptr<double>(),
        v_out_win_dev.data_ptr<double>(), iv_mean_out_dev.data_ptr<double>(),
        reinterpret_cast<void*>(static_cast<uintptr_t>(stream_ptr))
    );
    TORCH_CHECK(err == 0, "Larsh GPU runRk4FmRateChunk launch failed with runtime error code ", err);
}

void runRk4IndependentChunk(
    int prec_mode, int block_size,
    int N, int step_start, int step_end, int n_steps, int n_rec, int record_stride,
    bool dynamic_dram, bool uniform_cmat,
    torch::Tensor y0_soa_dev, torch::Tensor t_grid_dev,
    torch::Tensor ext_stim_dev, torch::Tensor v_bl_dev, torch::Tensor v_wl_dev,
    torch::Tensor v_bias_dev, torch::Tensor vdd_dev, torch::Tensor dvdd_dt_dev,
    torch::Tensor nmos_p_cpu, torch::Tensor pmos_p_cpu,
    torch::Tensor c_mat0_cpu, torch::Tensor c_vdd0_cpu, torch::Tensor gidl_p_cpu,
    double vt, double g_leak, double c_od, double c_tp, double c_tn, double c_ip, double c_in,
    bool is_sparse0, bool has_gidl,
    torch::Tensor c_mat_batch_dev, torch::Tensor c_inv_batch_dev,
    torch::Tensor c_vdd_batch_dev, torch::Tensor is_sparse_batch_dev,
    torch::Tensor mm_arr_dev, bool has_mm,
    torch::Tensor Y_state_dev, torch::Tensor Y_rec_soa_dev, torch::Tensor I_rec_dev,
    int64_t stream_ptr
) {
    CHECK_GPU_DOUBLE(y0_soa_dev);
    CHECK_GPU_DOUBLE(t_grid_dev);
    CHECK_GPU_DOUBLE(ext_stim_dev);
    CHECK_GPU_DOUBLE(v_bl_dev);
    CHECK_GPU_DOUBLE(v_wl_dev);
    CHECK_GPU_DOUBLE(v_bias_dev);
    CHECK_GPU_DOUBLE(vdd_dev);
    CHECK_GPU_DOUBLE(dvdd_dt_dev);
    CHECK_CPU_DOUBLE(nmos_p_cpu);
    CHECK_CPU_DOUBLE(pmos_p_cpu);
    CHECK_CPU_DOUBLE(c_mat0_cpu);
    CHECK_CPU_DOUBLE(c_vdd0_cpu);
    CHECK_CPU_DOUBLE(gidl_p_cpu);
    CHECK_GPU_DOUBLE(c_mat_batch_dev);
    CHECK_GPU_DOUBLE(c_inv_batch_dev);
    CHECK_GPU_DOUBLE(c_vdd_batch_dev);
    CHECK_GPU_UINT8(is_sparse_batch_dev);
    CHECK_GPU_DOUBLE(mm_arr_dev);
    CHECK_GPU_DOUBLE(Y_state_dev);
    CHECK_GPU_DOUBLE(Y_rec_soa_dev);
    CHECK_GPU_DOUBLE(I_rec_dev);

    int dev_idx = static_cast<int>(t_grid_dev.get_device());
    int err = launchRk4IndependentChunk(
        dev_idx, prec_mode, block_size,
        N, step_start, step_end, n_steps, n_rec, record_stride,
        dynamic_dram ? 1 : 0, uniform_cmat ? 1 : 0,
        y0_soa_dev.data_ptr<double>(), t_grid_dev.data_ptr<double>(),
        ext_stim_dev.data_ptr<double>(), v_bl_dev.data_ptr<double>(), v_wl_dev.data_ptr<double>(),
        v_bias_dev.data_ptr<double>(), vdd_dev.data_ptr<double>(), dvdd_dt_dev.data_ptr<double>(),
        nmos_p_cpu.data_ptr<double>(), pmos_p_cpu.data_ptr<double>(),
        c_mat0_cpu.data_ptr<double>(), c_vdd0_cpu.data_ptr<double>(), gidl_p_cpu.data_ptr<double>(),
        vt, g_leak, c_od, c_tp, c_tn, c_ip, c_in,
        is_sparse0 ? 1 : 0, has_gidl ? 1 : 0,
        c_mat_batch_dev.data_ptr<double>(), c_inv_batch_dev.data_ptr<double>(),
        c_vdd_batch_dev.data_ptr<double>(), is_sparse_batch_dev.data_ptr<uint8_t>(),
        mm_arr_dev.data_ptr<double>(), has_mm ? 1 : 0,
        Y_state_dev.data_ptr<double>(), Y_rec_soa_dev.data_ptr<double>(), I_rec_dev.data_ptr<double>(),
        reinterpret_cast<void*>(static_cast<uintptr_t>(stream_ptr))
    );
    TORCH_CHECK(err == 0, "Larsh GPU runRk4IndependentChunk launch failed with runtime error code ", err);
}

void runExtractCyclesBatch(
    int chunk_N, int n_win, int max_cyc, bool mean_only,
    double hyst_frac, double min_swing,
    torch::Tensor t_win_dev, torch::Tensor v_out_win_dev,
    torch::Tensor t_mid_out_dev, torch::Tensor f_inst_out_dev,
    torch::Tensor n_cyc_out_dev, torch::Tensor f_mean_out_dev,
    int64_t stream_ptr
) {
    CHECK_GPU_DOUBLE(t_win_dev);
    CHECK_GPU_DOUBLE(v_out_win_dev);
    CHECK_GPU_INT64(n_cyc_out_dev);
    CHECK_GPU_DOUBLE(f_mean_out_dev);
    double* t_mid_ptr = nullptr;
    double* f_inst_ptr = nullptr;
    if (!mean_only) {
        CHECK_GPU_DOUBLE(t_mid_out_dev);
        CHECK_GPU_DOUBLE(f_inst_out_dev);
        t_mid_ptr = t_mid_out_dev.data_ptr<double>();
        f_inst_ptr = f_inst_out_dev.data_ptr<double>();
    }

    int dev_idx = static_cast<int>(t_win_dev.get_device());
    int err = launchExtractCyclesBatch(
        dev_idx, chunk_N, n_win, max_cyc, mean_only ? 1 : 0,
        hyst_frac, min_swing,
        t_win_dev.data_ptr<double>(), v_out_win_dev.data_ptr<double>(),
        t_mid_ptr, f_inst_ptr,
        n_cyc_out_dev.data_ptr<int64_t>(), f_mean_out_dev.data_ptr<double>(),
        reinterpret_cast<void*>(static_cast<uintptr_t>(stream_ptr))
    );
    TORCH_CHECK(err == 0, "Larsh GPU runExtractCyclesBatch launch failed with runtime error code ", err);
}

void runOlsIfBatch(
    int chunk_N, int max_cyc, int n_tones,
    torch::Tensor freqs_dev,
    torch::Tensor t_mid_dev,
    torch::Tensor f_inst_dev,
    torch::Tensor n_cyc_dev,
    torch::Tensor raw_if_out_dev,
    torch::Tensor ok_out_dev,
    int64_t stream_ptr
) {
    CHECK_GPU_DOUBLE(freqs_dev);
    CHECK_GPU_DOUBLE(t_mid_dev);
    CHECK_GPU_DOUBLE(f_inst_dev);
    CHECK_GPU_INT64(n_cyc_dev);
    CHECK_GPU_DOUBLE(raw_if_out_dev);
    CHECK_GPU_UINT8(ok_out_dev);

    int dev_idx = static_cast<int>(t_mid_dev.get_device());
    int err = launchOlsIfBatch(
        dev_idx, chunk_N, max_cyc, n_tones,
        freqs_dev.data_ptr<double>(), t_mid_dev.data_ptr<double>(),
        f_inst_dev.data_ptr<double>(), n_cyc_dev.data_ptr<int64_t>(),
        raw_if_out_dev.data_ptr<double>(), ok_out_dev.data_ptr<uint8_t>(),
        reinterpret_cast<void*>(static_cast<uintptr_t>(stream_ptr))
    );
    TORCH_CHECK(err == 0, "Larsh GPU runOlsIfBatch launch failed with runtime error code ", err);
}

void runTrbdf2IndependentChunk(
    int prec_mode, int block_size,
    int N, int step_start, int step_end, int n_steps, int n_rec, int record_stride,
    bool dynamic_dram, bool uniform_cmat,
    torch::Tensor y0_soa_dev, torch::Tensor t_grid_dev,
    torch::Tensor ext_stim_dev, torch::Tensor v_bl_dev, torch::Tensor v_wl_dev,
    torch::Tensor v_bias_dev, torch::Tensor vdd_dev, torch::Tensor dvdd_dt_dev,
    torch::Tensor nmos_p_cpu, torch::Tensor pmos_p_cpu,
    torch::Tensor c_mat0_cpu, torch::Tensor c_vdd0_cpu, torch::Tensor gidl_p_cpu,
    double vt, double g_leak, double c_od, double c_tp, double c_tn, double c_ip, double c_in,
    bool is_sparse0, bool has_gidl,
    torch::Tensor c_mat_batch_dev, torch::Tensor c_inv_batch_dev,
    torch::Tensor c_vdd_batch_dev, torch::Tensor is_sparse_batch_dev,
    torch::Tensor mm_arr_dev, bool has_mm,
    torch::Tensor Y_state_dev, torch::Tensor Y_rec_soa_dev, torch::Tensor I_rec_dev,
    int64_t stream_ptr
) {
    CHECK_GPU_DOUBLE(y0_soa_dev);
    CHECK_GPU_DOUBLE(t_grid_dev);
    CHECK_GPU_DOUBLE(ext_stim_dev);
    CHECK_GPU_DOUBLE(v_bl_dev);
    CHECK_GPU_DOUBLE(v_wl_dev);
    CHECK_GPU_DOUBLE(v_bias_dev);
    CHECK_GPU_DOUBLE(vdd_dev);
    CHECK_GPU_DOUBLE(dvdd_dt_dev);
    CHECK_CPU_DOUBLE(nmos_p_cpu);
    CHECK_CPU_DOUBLE(pmos_p_cpu);
    CHECK_CPU_DOUBLE(c_mat0_cpu);
    CHECK_CPU_DOUBLE(c_vdd0_cpu);
    CHECK_CPU_DOUBLE(gidl_p_cpu);
    CHECK_GPU_DOUBLE(c_mat_batch_dev);
    CHECK_GPU_DOUBLE(c_inv_batch_dev);
    CHECK_GPU_DOUBLE(c_vdd_batch_dev);
    CHECK_GPU_UINT8(is_sparse_batch_dev);
    CHECK_GPU_DOUBLE(mm_arr_dev);
    CHECK_GPU_DOUBLE(Y_state_dev);
    CHECK_GPU_DOUBLE(Y_rec_soa_dev);
    CHECK_GPU_DOUBLE(I_rec_dev);

    int dev_idx = static_cast<int>(t_grid_dev.get_device());
    int err = launchTrbdf2IndependentChunk(
        dev_idx, prec_mode, block_size,
        N, step_start, step_end, n_steps, n_rec, record_stride,
        dynamic_dram ? 1 : 0, uniform_cmat ? 1 : 0,
        y0_soa_dev.data_ptr<double>(), t_grid_dev.data_ptr<double>(),
        ext_stim_dev.data_ptr<double>(), v_bl_dev.data_ptr<double>(), v_wl_dev.data_ptr<double>(),
        v_bias_dev.data_ptr<double>(), vdd_dev.data_ptr<double>(), dvdd_dt_dev.data_ptr<double>(),
        nmos_p_cpu.data_ptr<double>(), pmos_p_cpu.data_ptr<double>(),
        c_mat0_cpu.data_ptr<double>(), c_vdd0_cpu.data_ptr<double>(), gidl_p_cpu.data_ptr<double>(),
        vt, g_leak, c_od, c_tp, c_tn, c_ip, c_in,
        is_sparse0 ? 1 : 0, has_gidl ? 1 : 0,
        c_mat_batch_dev.data_ptr<double>(), c_inv_batch_dev.data_ptr<double>(),
        c_vdd_batch_dev.data_ptr<double>(), is_sparse_batch_dev.data_ptr<uint8_t>(),
        mm_arr_dev.data_ptr<double>(), has_mm ? 1 : 0,
        Y_state_dev.data_ptr<double>(), Y_rec_soa_dev.data_ptr<double>(), I_rec_dev.data_ptr<double>(),
        reinterpret_cast<void*>(static_cast<uintptr_t>(stream_ptr))
    );
    TORCH_CHECK(err == 0, "Larsh GPU runTrbdf2IndependentChunk launch failed with runtime error code ", err);
}

void runTrbdf2CoupledReplicasChunk(
    int prec_mode,
    int B, int K, int m_ac, int n_ac_ext,
    int step_start, int step_end, int n_steps, int n_rec, int record_stride,
    bool dynamic_dram, bool uniform_cmat,
    torch::Tensor y0_all_dev, torch::Tensor t_grid_dev,
    torch::Tensor ext_stim_all_dev, torch::Tensor v_bl_all_dev, torch::Tensor v_wl_all_dev,
    torch::Tensor v_bias_all_dev, torch::Tensor vdd_all_dev, torch::Tensor dvdd_dt_all_dev,
    torch::Tensor nmos_p_cpu, torch::Tensor pmos_p_cpu,
    torch::Tensor c_mat0_cpu, torch::Tensor c_vdd0_cpu, torch::Tensor gidl_p_cpu,
    double vt, double g_leak, double c_od, double c_tp, double c_tn, double c_ip, double c_in,
    bool is_sparse0, bool has_gidl,
    torch::Tensor c_mat_all_dev, torch::Tensor c_inv_all_dev, torch::Tensor c_vdd_all_dev,
    torch::Tensor mm_all_dev, bool has_mm,
    torch::Tensor ac_a_n_dev, torch::Tensor ac_a_s_dev,
    torch::Tensor ac_b_n_dev, torch::Tensor ac_b_s_dev,
    torch::Tensor ac_g_all_dev, torch::Tensor ac_inv_c_dev,
    torch::Tensor ac_vc0_all_dev, torch::Tensor ac_ext_all_dev,
    torch::Tensor ac_inc_off_dev, torch::Tensor ac_inc_k_dev,
    torch::Tensor ac_inc_net_dev, torch::Tensor ac_inc_sgn_dev,
    torch::Tensor g_self_all_dev,
    torch::Tensor syn_in_off_dev, torch::Tensor syn_in_src_dev,
    torch::Tensor syn_in_w_dev, bool has_syn,
    torch::Tensor Y_state_all_dev, torch::Tensor vc_state_all_dev,
    torch::Tensor Y_rec_all_dev, torch::Tensor I_rec_all_dev,
    int64_t stream_ptr
) {
    CHECK_GPU_DOUBLE(y0_all_dev);
    CHECK_GPU_DOUBLE(t_grid_dev);
    CHECK_GPU_DOUBLE(ext_stim_all_dev);
    CHECK_GPU_DOUBLE(v_bl_all_dev);
    CHECK_GPU_DOUBLE(v_wl_all_dev);
    CHECK_GPU_DOUBLE(v_bias_all_dev);
    CHECK_GPU_DOUBLE(vdd_all_dev);
    CHECK_GPU_DOUBLE(dvdd_dt_all_dev);
    CHECK_CPU_DOUBLE(nmos_p_cpu);
    CHECK_CPU_DOUBLE(pmos_p_cpu);
    CHECK_CPU_DOUBLE(c_mat0_cpu);
    CHECK_CPU_DOUBLE(c_vdd0_cpu);
    CHECK_CPU_DOUBLE(gidl_p_cpu);
    CHECK_GPU_DOUBLE(c_mat_all_dev);
    CHECK_GPU_DOUBLE(c_inv_all_dev);
    CHECK_GPU_DOUBLE(c_vdd_all_dev);
    CHECK_GPU_DOUBLE(mm_all_dev);
    CHECK_GPU_INT32(ac_a_n_dev);
    CHECK_GPU_INT32(ac_a_s_dev);
    CHECK_GPU_INT32(ac_b_n_dev);
    CHECK_GPU_INT32(ac_b_s_dev);
    CHECK_GPU_DOUBLE(ac_g_all_dev);
    CHECK_GPU_DOUBLE(ac_inv_c_dev);
    CHECK_GPU_DOUBLE(ac_vc0_all_dev);
    CHECK_GPU_DOUBLE(ac_ext_all_dev);
    CHECK_GPU_INT32(ac_inc_off_dev);
    CHECK_GPU_INT32(ac_inc_k_dev);
    CHECK_GPU_INT32(ac_inc_net_dev);
    CHECK_GPU_INT32(ac_inc_sgn_dev);
    CHECK_GPU_DOUBLE(g_self_all_dev);
    CHECK_GPU_INT32(syn_in_off_dev);
    CHECK_GPU_INT32(syn_in_src_dev);
    CHECK_GPU_DOUBLE(syn_in_w_dev);
    CHECK_GPU_DOUBLE(Y_state_all_dev);
    CHECK_GPU_DOUBLE(vc_state_all_dev);
    CHECK_GPU_DOUBLE(Y_rec_all_dev);
    CHECK_GPU_DOUBLE(I_rec_all_dev);

    int dev_idx = static_cast<int>(t_grid_dev.get_device());
    int err = launchTrbdf2CoupledReplicasChunk(
        dev_idx, prec_mode, B, K, m_ac, n_ac_ext,
        step_start, step_end, n_steps, n_rec, record_stride,
        dynamic_dram ? 1 : 0, uniform_cmat ? 1 : 0,
        y0_all_dev.data_ptr<double>(), t_grid_dev.data_ptr<double>(),
        ext_stim_all_dev.data_ptr<double>(), v_bl_all_dev.data_ptr<double>(), v_wl_all_dev.data_ptr<double>(),
        v_bias_all_dev.data_ptr<double>(), vdd_all_dev.data_ptr<double>(), dvdd_dt_all_dev.data_ptr<double>(),
        nmos_p_cpu.data_ptr<double>(), pmos_p_cpu.data_ptr<double>(),
        c_mat0_cpu.data_ptr<double>(), c_vdd0_cpu.data_ptr<double>(), gidl_p_cpu.data_ptr<double>(),
        vt, g_leak, c_od, c_tp, c_tn, c_ip, c_in,
        is_sparse0 ? 1 : 0, has_gidl ? 1 : 0,
        c_mat_all_dev.data_ptr<double>(), c_inv_all_dev.data_ptr<double>(), c_vdd_all_dev.data_ptr<double>(),
        mm_all_dev.data_ptr<double>(), has_mm ? 1 : 0,
        ac_a_n_dev.data_ptr<int32_t>(), ac_a_s_dev.data_ptr<int32_t>(),
        ac_b_n_dev.data_ptr<int32_t>(), ac_b_s_dev.data_ptr<int32_t>(),
        ac_g_all_dev.data_ptr<double>(), ac_inv_c_dev.data_ptr<double>(),
        ac_vc0_all_dev.data_ptr<double>(), ac_ext_all_dev.data_ptr<double>(),
        ac_inc_off_dev.data_ptr<int32_t>(), ac_inc_k_dev.data_ptr<int32_t>(),
        ac_inc_net_dev.data_ptr<int32_t>(), ac_inc_sgn_dev.data_ptr<int32_t>(),
        g_self_all_dev.data_ptr<double>(),
        syn_in_off_dev.data_ptr<int32_t>(), syn_in_src_dev.data_ptr<int32_t>(),
        syn_in_w_dev.data_ptr<double>(), has_syn ? 1 : 0,
        Y_state_all_dev.data_ptr<double>(), vc_state_all_dev.data_ptr<double>(),
        Y_rec_all_dev.data_ptr<double>(), I_rec_all_dev.data_ptr<double>(),
        reinterpret_cast<void*>(static_cast<uintptr_t>(stream_ptr))
    );
    TORCH_CHECK(err == 0, "Larsh GPU runTrbdf2CoupledReplicasChunk launch failed with runtime error code ", err);
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("runRk4Mod6Chunk", &runRk4Mod6Chunk, "Run TDR-chunked Larsh Mod-6 RK4 batch on GPU.");
    m.def("runRk4FmRateChunk", &runRk4FmRateChunk, "Run TDR-chunked Larsh FM-rate RK4 batch on GPU.");
    m.def("runRk4IndependentChunk", &runRk4IndependentChunk, "Run TDR-chunked general independent Larsh RK4 batch on GPU.");
    m.def("runExtractCyclesBatch", &runExtractCyclesBatch, "Run streaming O(1)-register cycle extraction on GPU.");
    m.def("runOlsIfBatch", &runOlsIfBatch, "Run shared-memory Wave32 FP64 multi-tone Cholesky OLS on GPU.");
    m.def("runTrbdf2IndependentChunk", &runTrbdf2IndependentChunk, "Run TDR-chunked independent Larsh TR-BDF2 batch on GPU.");
    m.def("runTrbdf2CoupledReplicasChunk", &runTrbdf2CoupledReplicasChunk, "Run TDR-chunked coupled multi-neuron Larsh TR-BDF2 replicas on GPU.");
}
