// Pure C++ PyTorch Extension loading SM 6.1 CUBIN via CUDA Driver API (libcuda.so.1).
// Completely bypasses nvcc / PyTorch CUDA header version mismatches.

#include <torch/extension.h>
#include <cuda.h>
#include <algorithm>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>
#include <fstream>

#define CHECK_CU(call) do { \
    CUresult err = (call); \
    if (err != CUDA_SUCCESS) { \
        const char* errStr = nullptr; \
        cuGetErrorString(err, &errStr); \
        throw std::runtime_error(std::string("CUDA Driver error: ") + (errStr ? errStr : "unknown")); \
    } \
} while (0)

namespace {
std::once_flag g_init_flag;
CUmodule g_module = nullptr;
CUfunction g_fn_gemv_f16_w4_shmem = nullptr;
CUfunction g_fn_gemv_f16_w8_shmem = nullptr;
CUfunction g_fn_gemv_f16_w4_ldg = nullptr;
CUfunction g_fn_gemv_f16_w8_ldg = nullptr;
CUfunction g_fn_gemv_f16_2r_w4_ldg = nullptr;
CUfunction g_fn_gemv_f16_2r_w8_ldg = nullptr;
CUfunction g_fn_gemv_f16_2warp_r4 = nullptr;
CUfunction g_fn_gemv_f32_w4 = nullptr;
CUfunction g_fn_dequant_f16 = nullptr;
CUfunction g_fn_door3_c2_t1_split = nullptr;
CUfunction g_fn_door3_c2_t1_merge = nullptr;
CUfunction g_fn_door1_clamp_f16 = nullptr;
CUfunction g_fn_rms_norm_f16 = nullptr;
CUfunction g_fn_add_rms_norm_f16 = nullptr;
CUfunction g_fn_vec_add_f16 = nullptr;
CUfunction g_fn_fused_j_swiglu_mul_f16 = nullptr;
CUfunction g_fn_fused_rope_store_t1 = nullptr;
CUfunction g_fn_fused_local_gqa_t1 = nullptr;
CUfunction g_fn_door3_c2_t1_merge_combine_f16 = nullptr;

void load_cubin_once(const std::string& cubin_path) {
    std::ifstream f(cubin_path, std::ios::binary | std::ios::ate);
    if (!f.is_open()) {
        throw std::runtime_error("Cannot open cubin: " + cubin_path);
    }
    std::streamsize sz = f.tellg();
    f.seekg(0, std::ios::beg);
    std::vector<char> buf(sz);
    if (!f.read(buf.data(), sz)) {
        throw std::runtime_error("Failed reading cubin: " + cubin_path);
    }
    CHECK_CU(cuModuleLoadData(&g_module, buf.data()));
    CHECK_CU(cuModuleGetFunction(&g_fn_gemv_f16_w4_shmem, g_module, "w4a16_gemv_f16_w4_shmem"));
    CHECK_CU(cuModuleGetFunction(&g_fn_gemv_f16_w8_shmem, g_module, "w4a16_gemv_f16_w8_shmem"));
    CHECK_CU(cuModuleGetFunction(&g_fn_gemv_f16_w4_ldg, g_module, "w4a16_gemv_f16_w4_ldg"));
    CHECK_CU(cuModuleGetFunction(&g_fn_gemv_f16_w8_ldg, g_module, "w4a16_gemv_f16_w8_ldg"));
    CHECK_CU(cuModuleGetFunction(&g_fn_gemv_f16_2r_w4_ldg, g_module, "w4a16_gemv_f16_2r_w4_ldg"));
    CHECK_CU(cuModuleGetFunction(&g_fn_gemv_f16_2r_w8_ldg, g_module, "w4a16_gemv_f16_2r_w8_ldg"));
    CHECK_CU(cuModuleGetFunction(&g_fn_gemv_f16_2warp_r4, g_module, "w4a16_gemv_f16_2warp_r4"));
    CHECK_CU(cuModuleGetFunction(&g_fn_gemv_f32_w4, g_module, "w4a16_gemv_f32_w4"));
    CHECK_CU(cuModuleGetFunction(&g_fn_dequant_f16, g_module, "w4a16_dequant_f16"));
    CHECK_CU(cuModuleGetFunction(&g_fn_door3_c2_t1_split, g_module, "door3_c2_readout_t1_split"));
    CHECK_CU(cuModuleGetFunction(&g_fn_door3_c2_t1_merge, g_module, "door3_c2_readout_t1_merge"));
    CHECK_CU(cuModuleGetFunction(&g_fn_door1_clamp_f16, g_module, "door1_clamp_f16"));
    CHECK_CU(cuModuleGetFunction(&g_fn_rms_norm_f16, g_module, "rms_norm_f16"));
    CHECK_CU(cuModuleGetFunction(&g_fn_add_rms_norm_f16, g_module, "add_rms_norm_f16"));
    CHECK_CU(cuModuleGetFunction(&g_fn_vec_add_f16, g_module, "vec_add_f16"));
    CHECK_CU(cuModuleGetFunction(&g_fn_fused_j_swiglu_mul_f16, g_module, "fused_j_swiglu_mul_f16"));
    CHECK_CU(cuModuleGetFunction(&g_fn_fused_rope_store_t1, g_module, "fused_rope_and_store_t1"));
    CHECK_CU(cuModuleGetFunction(&g_fn_fused_local_gqa_t1, g_module, "fused_local_gqa_t1"));
    CHECK_CU(cuModuleGetFunction(&g_fn_door3_c2_t1_merge_combine_f16, g_module, "door3_c2_readout_t1_merge_combine_f16"));
}
} // namespace

void init_module(const std::string& cubin_path) {
    std::call_once(g_init_flag, [&]() { load_cubin_once(cubin_path); });
}

void gemv_f16(
    torch::Tensor x,
    c10::optional<torch::Tensor> col_scale,
    torch::Tensor qweight,
    torch::Tensor scales,
    torch::Tensor biases,
    torch::Tensor y_out,
    int64_t variant,
    int64_t stream_ptr
) {
    const int M = static_cast<int>(qweight.size(0));
    const int K = static_cast<int>(x.numel());
    void* x_ptr = x.data_ptr();
    void* cs_ptr = col_scale.has_value() ? col_scale.value().data_ptr() : nullptr;
    int has_cs = col_scale.has_value() ? 1 : 0;
    void* qw_ptr = qweight.data_ptr();
    void* sc_ptr = scales.data_ptr();
    void* bi_ptr = biases.data_ptr();
    void* y_ptr = y_out.data_ptr();

    CUfunction fn = nullptr;
    int grid_x = 1;
    int block_x = 128;

    // Empirically tuned SM 6.1 auto-dispatch (task-1063 roofline winners):
    //   - Small M <= 1536 & K <= 4096 (k/v_proj 1024x4096): w8_shmem (v1, 16.7us)
    //   - All larger shapes (4096x4096, 14336x4096, 4096x14336, 128256x4096): 2r_w4_ldg (v5, 259-332 GB/s)
    int v = static_cast<int>(variant);
    if (v < 0) {
        if (K <= 4096 && M <= 1536) {
            v = 1;  // w8_shmem
        } else {
            v = 5;  // 2r_w4_ldg
        }
    }

    if (v == 0) {
        fn = g_fn_gemv_f16_w4_shmem; grid_x = (M + 3) / 4; block_x = 128;
    } else if (v == 1) {
        fn = g_fn_gemv_f16_w8_shmem; grid_x = (M + 7) / 8; block_x = 256;
    } else if (v == 2) {
        fn = g_fn_gemv_f16_w4_ldg;   grid_x = (M + 3) / 4; block_x = 128;
    } else if (v == 3) {
        fn = g_fn_gemv_f16_w8_ldg;   grid_x = (M + 7) / 8; block_x = 256;
    } else if (v == 4) {
        fn = g_fn_gemv_f16_2warp_r4; grid_x = (M + 3) / 4; block_x = 256;
    } else if (v == 5) {
        fn = g_fn_gemv_f16_2r_w4_ldg; grid_x = (M + 7) / 8; block_x = 128;
    } else {
        fn = g_fn_gemv_f16_2r_w8_ldg; grid_x = (M + 15) / 16; block_x = 256;
    }

    void* params[] = {
        &x_ptr, &cs_ptr, &qw_ptr, &sc_ptr, &bi_ptr, &y_ptr,
        const_cast<int*>(&M), const_cast<int*>(&K), &has_cs
    };
    CHECK_CU(cuLaunchKernel(
        fn, grid_x, 1, 1, block_x, 1, 1, 0,
        reinterpret_cast<CUstream>(stream_ptr), params, nullptr
    ));
}

void gemv_f32(
    torch::Tensor x,
    c10::optional<torch::Tensor> col_scale,
    torch::Tensor qweight,
    torch::Tensor scales,
    torch::Tensor biases,
    torch::Tensor y_out,
    int64_t stream_ptr
) {
    const int M = static_cast<int>(qweight.size(0));
    const int K = static_cast<int>(x.numel());
    void* x_ptr = x.data_ptr();
    void* cs_ptr = col_scale.has_value() ? col_scale.value().data_ptr() : nullptr;
    int has_cs = col_scale.has_value() ? 1 : 0;
    void* qw_ptr = qweight.data_ptr();
    void* sc_ptr = scales.data_ptr();
    void* bi_ptr = biases.data_ptr();
    void* y_ptr = y_out.data_ptr();
    int grid_x = (M + 3) / 4;
    void* params[] = {
        &x_ptr, &cs_ptr, &qw_ptr, &sc_ptr, &bi_ptr, &y_ptr,
        const_cast<int*>(&M), const_cast<int*>(&K), &has_cs
    };
    CHECK_CU(cuLaunchKernel(
        g_fn_gemv_f32_w4, grid_x, 1, 1, 128, 1, 1, 0,
        reinterpret_cast<CUstream>(stream_ptr), params, nullptr
    ));
}

void dequant_f16(
    torch::Tensor qweight,
    torch::Tensor scales,
    torch::Tensor biases,
    torch::Tensor w_out,
    int64_t stream_ptr
) {
    const int M = static_cast<int>(qweight.size(0));
    const int K = static_cast<int>(w_out.size(1));
    void* qw_ptr = qweight.data_ptr();
    void* sc_ptr = scales.data_ptr();
    void* bi_ptr = biases.data_ptr();
    void* wo_ptr = w_out.data_ptr();
    int grid_x = (M + 7) / 8;
    void* params[] = {&qw_ptr, &sc_ptr, &bi_ptr, &wo_ptr, const_cast<int*>(&M), const_cast<int*>(&K)};
    CHECK_CU(cuLaunchKernel(
        g_fn_dequant_f16, grid_x, 1, 1, 256, 1, 1, 0,
        reinterpret_cast<CUstream>(stream_ptr), params, nullptr
    ));
}

void door3_c2_readout_t1(
    torch::Tensor q_f16,
    torch::Tensor c2_k_f16,
    torch::Tensor c2_v_f16,
    c10::optional<torch::Tensor> c2_sal,
    c10::optional<torch::Tensor> krein_theta,
    torch::Tensor attn_c2_out,
    torch::Tensor lse_c2_out,
    int64_t stream_ptr
) {
    const int num_heads = static_cast<int>(q_f16.size(1));
    const int num_kv = static_cast<int>(c2_k_f16.size(1));
    const int S = static_cast<int>(c2_k_f16.size(2));
    const int n_rep = num_heads / num_kv;
    const int n_splits = (S >= 4096) ? 16 : ((S >= 512) ? 8 : ((S >= 128) ? 4 : 1));

    auto opts = q_f16.options().dtype(torch::kFloat32);
    auto part_o = torch::empty({num_heads, n_splits, 128}, opts);
    auto part_ml = torch::empty({num_heads, n_splits, 2}, opts);

    void* q_ptr = q_f16.data_ptr();
    void* k_ptr = c2_k_f16.data_ptr();
    void* v_ptr = c2_v_f16.data_ptr();
    void* sal_ptr = c2_sal.has_value() ? c2_sal.value().data_ptr() : nullptr;
    void* th_ptr = krein_theta.has_value() ? krein_theta.value().data_ptr() : nullptr;
    void* po_ptr = part_o.data_ptr();
    void* pml_ptr = part_ml.data_ptr();
    int has_th = krein_theta.has_value() ? 1 : 0;
    int has_sal = c2_sal.has_value() ? 1 : 0;
    void* ao_ptr = attn_c2_out.data_ptr();
    void* lo_ptr = lse_c2_out.data_ptr();

    CUstream cu_st = reinterpret_cast<CUstream>(stream_ptr);
    void* params1[] = {
        &q_ptr, &k_ptr, &v_ptr, &sal_ptr, &th_ptr, &po_ptr, &pml_ptr,
        const_cast<int*>(&S), const_cast<int*>(&n_rep), const_cast<int*>(&n_splits), &has_th, &has_sal
    };
    CHECK_CU(cuLaunchKernel(
        g_fn_door3_c2_t1_split, num_heads * n_splits, 1, 1, 128, 1, 1, 0, cu_st, params1, nullptr
    ));
    void* params2[] = {&po_ptr, &pml_ptr, &ao_ptr, &lo_ptr, const_cast<int*>(&n_splits)};
    CHECK_CU(cuLaunchKernel(
        g_fn_door3_c2_t1_merge, num_heads, 1, 1, 128, 1, 1, 0, cu_st, params2, nullptr
    ));
}

struct ProjSpec {
    torch::Tensor qw_t, sc_t, bi_t;
    c10::optional<torch::Tensor> cs_t;
    void* qw = nullptr;
    void* sc = nullptr;
    void* bi = nullptr;
    void* cs = nullptr;
    int has_cs = 0;
    int M = 0;
    int K = 0;

    static ProjSpec from_tensors(
        torch::Tensor qw_in,
        torch::Tensor sc_in,
        torch::Tensor bi_in,
        c10::optional<torch::Tensor> cs_in,
        int k_dim
    ) {
        ProjSpec p;
        p.qw_t = qw_in.contiguous();
        p.sc_t = sc_in.contiguous();
        p.bi_t = bi_in.contiguous();
        p.cs_t = cs_in.has_value() ? c10::optional<torch::Tensor>(cs_in.value().contiguous()) : c10::nullopt;
        p.qw = p.qw_t.data_ptr();
        p.sc = p.sc_t.data_ptr();
        p.bi = p.bi_t.data_ptr();
        p.has_cs = p.cs_t.has_value() ? 1 : 0;
        p.cs = p.cs_t.has_value() ? p.cs_t.value().data_ptr() : nullptr;
        p.M = static_cast<int>(p.qw_t.size(0));
        p.K = k_dim;
        return p;
    }
};

static inline void launch_raw_gemv_f16(
    void* x_ptr,
    const ProjSpec& p,
    void* y_ptr,
    CUstream cu_st
) {
    CUfunction fn = nullptr;
    int grid_x = 1;
    int block_x = 128;
    if (p.K <= 4096 && p.M <= 1536) {
        fn = g_fn_gemv_f16_w8_shmem;
        grid_x = (p.M + 7) / 8;
        block_x = 256;
    } else {
        fn = g_fn_gemv_f16_2r_w4_ldg;
        grid_x = (p.M + 7) / 8;
        block_x = 128;
    }
    int M_val = p.M;
    int K_val = p.K;
    int has_cs = p.has_cs;
    void* cs_ptr = p.cs;
    void* qw_ptr = p.qw;
    void* sc_ptr = p.sc;
    void* bi_ptr = p.bi;
    void* params[] = {
        &x_ptr, &cs_ptr, &qw_ptr, &sc_ptr, &bi_ptr, &y_ptr,
        &M_val, &K_val, &has_cs
    };
    CHECK_CU(cuLaunchKernel(
        fn, grid_x, 1, 1, block_x, 1, 1, 0, cu_st, params, nullptr
    ));
}

struct LayerRuntime {
    ProjSpec q_proj, k_proj, v_proj, o_proj, f3_gate, f3_up, f3_down;
    c10::optional<torch::Tensor> k_sink_t, v_sink_t, imp_win_t, c2_k_t, c2_v_t;
    torch::Tensor k_win_t, kp_win_t, v_win_t;
    void* k_sink = nullptr;
    void* v_sink = nullptr;
    void* k_win = nullptr;
    void* kp_win = nullptr;
    void* v_win = nullptr;
    void* imp_win = nullptr;
    void* c2_k = nullptr;
    void* c2_v = nullptr;
    int S_c2 = 0;
};

class ThreeDoorCppRunner {
public:
    int H, num_heads, num_kv, head_dim, n_rep, inter, vocab_size;
    int win_size, sink_cap, max_win, use_imp;
    float rms_eps;

    torch::Tensor inv_freq_t;
    void* inv_freq_ptr = nullptr;
    ProjSpec lm_head;

    // Pre-allocated single-token scratch buffers
    torch::Tensor x_work_t, norm_t, q_t, k_pre_t, v_pre_t, o_in_t, delta_t, gate_t, up_t, swi_t;
    torch::Tensor attn_loc_t, lse_loc_t, part_o_t, part_ml_t;
    void* x_work_ptr = nullptr;
    void* norm_ptr = nullptr;
    void* q_ptr = nullptr;
    void* k_pre_ptr = nullptr;
    void* v_pre_ptr = nullptr;
    void* o_in_ptr = nullptr;
    void* delta_ptr = nullptr;
    void* gate_ptr = nullptr;
    void* up_ptr = nullptr;
    void* swi_ptr = nullptr;
    void* attn_loc_ptr = nullptr;
    void* lse_loc_ptr = nullptr;
    void* part_o_ptr = nullptr;
    void* part_ml_ptr = nullptr;

    std::vector<LayerRuntime> layers;

    ThreeDoorCppRunner(
        int H_, int num_heads_, int num_kv_, int head_dim_, int inter_, int vocab_size_,
        int win_size_, int sink_cap_, int max_win_, int use_imp_, float rms_eps_,
        torch::Tensor inv_freq_in,
        torch::Tensor lm_qw, torch::Tensor lm_sc, torch::Tensor lm_bi, c10::optional<torch::Tensor> lm_cs
    ) : H(H_), num_heads(num_heads_), num_kv(num_kv_), head_dim(head_dim_),
        n_rep(num_heads_ / num_kv_), inter(inter_), vocab_size(vocab_size_),
        win_size(win_size_), sink_cap(sink_cap_), max_win(max_win_), use_imp(use_imp_), rms_eps(rms_eps_) {
        inv_freq_t = inv_freq_in.to(torch::kFloat32).contiguous();
        inv_freq_ptr = inv_freq_t.data_ptr();
        lm_head = ProjSpec::from_tensors(lm_qw, lm_sc, lm_bi, lm_cs, H);

        auto f16_opts = lm_sc.options().dtype(torch::kFloat16);
        auto f32_opts = lm_sc.options().dtype(torch::kFloat32);
        x_work_t  = torch::empty({H}, f16_opts);
        norm_t    = torch::empty({H}, f16_opts);
        q_t       = torch::empty({num_heads * head_dim}, f16_opts);
        k_pre_t   = torch::empty({num_kv * head_dim}, f16_opts);
        v_pre_t   = torch::empty({num_kv * head_dim}, f16_opts);
        o_in_t    = torch::empty({num_heads * head_dim}, f16_opts);
        delta_t   = torch::empty({H}, f16_opts);
        gate_t    = torch::empty({inter}, f16_opts);
        up_t      = torch::empty({inter}, f16_opts);
        swi_t     = torch::empty({inter}, f16_opts);
        attn_loc_t = torch::empty({num_heads, head_dim}, f32_opts);
        lse_loc_t  = torch::empty({num_heads}, f32_opts);
        part_o_t   = torch::empty({num_heads, 16, head_dim}, f32_opts);
        part_ml_t  = torch::empty({num_heads, 16, 2}, f32_opts);

        x_work_ptr   = x_work_t.data_ptr();
        norm_ptr     = norm_t.data_ptr();
        q_ptr        = q_t.data_ptr();
        k_pre_ptr    = k_pre_t.data_ptr();
        v_pre_ptr    = v_pre_t.data_ptr();
        o_in_ptr     = o_in_t.data_ptr();
        delta_ptr    = delta_t.data_ptr();
        gate_ptr     = gate_t.data_ptr();
        up_ptr       = up_t.data_ptr();
        swi_ptr      = swi_t.data_ptr();
        attn_loc_ptr = attn_loc_t.data_ptr();
        lse_loc_ptr  = lse_loc_t.data_ptr();
        part_o_ptr   = part_o_t.data_ptr();
        part_ml_ptr  = part_ml_t.data_ptr();
    }

    void add_layer(
        torch::Tensor q_qw, torch::Tensor q_sc, torch::Tensor q_bi, c10::optional<torch::Tensor> q_cs,
        torch::Tensor k_qw, torch::Tensor k_sc, torch::Tensor k_bi, c10::optional<torch::Tensor> k_cs,
        torch::Tensor v_qw, torch::Tensor v_sc, torch::Tensor v_bi, c10::optional<torch::Tensor> v_cs,
        torch::Tensor o_qw, torch::Tensor o_sc, torch::Tensor o_bi, c10::optional<torch::Tensor> o_cs,
        torch::Tensor fg_qw, torch::Tensor fg_sc, torch::Tensor fg_bi, c10::optional<torch::Tensor> fg_cs,
        torch::Tensor fu_qw, torch::Tensor fu_sc, torch::Tensor fu_bi, c10::optional<torch::Tensor> fu_cs,
        torch::Tensor fd_qw, torch::Tensor fd_sc, torch::Tensor fd_bi, c10::optional<torch::Tensor> fd_cs,
        c10::optional<torch::Tensor> k_sink_in, c10::optional<torch::Tensor> v_sink_in,
        torch::Tensor k_win_in, torch::Tensor kp_win_in, torch::Tensor v_win_in,
        c10::optional<torch::Tensor> imp_win_in,
        c10::optional<torch::Tensor> c2_k_in, c10::optional<torch::Tensor> c2_v_in
    ) {
        LayerRuntime lr;
        lr.q_proj  = ProjSpec::from_tensors(q_qw, q_sc, q_bi, q_cs, H);
        lr.k_proj  = ProjSpec::from_tensors(k_qw, k_sc, k_bi, k_cs, H);
        lr.v_proj  = ProjSpec::from_tensors(v_qw, v_sc, v_bi, v_cs, H);
        lr.o_proj  = ProjSpec::from_tensors(o_qw, o_sc, o_bi, o_cs, num_heads * head_dim);
        lr.f3_gate = ProjSpec::from_tensors(fg_qw, fg_sc, fg_bi, fg_cs, H);
        lr.f3_up   = ProjSpec::from_tensors(fu_qw, fu_sc, fu_bi, fu_cs, H);
        lr.f3_down = ProjSpec::from_tensors(fd_qw, fd_sc, fd_bi, fd_cs, inter);

        lr.k_sink_t = k_sink_in;
        lr.v_sink_t = v_sink_in;
        lr.k_sink = k_sink_in.has_value() ? k_sink_in.value().data_ptr() : nullptr;
        lr.v_sink = v_sink_in.has_value() ? v_sink_in.value().data_ptr() : nullptr;

        lr.k_win_t = k_win_in;
        lr.kp_win_t = kp_win_in;
        lr.v_win_t = v_win_in;
        lr.k_win = k_win_in.data_ptr();
        lr.kp_win = kp_win_in.data_ptr();
        lr.v_win = v_win_in.data_ptr();

        lr.imp_win_t = imp_win_in;
        lr.imp_win = imp_win_in.has_value() ? imp_win_in.value().data_ptr() : nullptr;

        lr.c2_k_t = c2_k_in;
        lr.c2_v_t = c2_v_in;
        if (c2_k_in.has_value() && c2_v_in.has_value()) {
            lr.c2_k = c2_k_in.value().data_ptr();
            lr.c2_v = c2_v_in.value().data_ptr();
            lr.S_c2 = static_cast<int>(c2_k_in.value().size(2));
        } else {
            lr.c2_k = nullptr;
            lr.c2_v = nullptr;
            lr.S_c2 = 0;
        }
        layers.push_back(std::move(lr));
    }

    void update_layer_c2(
        int layer_idx,
        c10::optional<torch::Tensor> c2_k_in,
        c10::optional<torch::Tensor> c2_v_in
    ) {
        LayerRuntime& lr = layers.at(layer_idx);
        lr.c2_k_t = c2_k_in;
        lr.c2_v_t = c2_v_in;
        if (c2_k_in.has_value() && c2_v_in.has_value()) {
            lr.c2_k = c2_k_in.value().data_ptr();
            lr.c2_v = c2_v_in.value().data_ptr();
            lr.S_c2 = static_cast<int>(c2_k_in.value().size(2));
        } else {
            lr.c2_k = nullptr;
            lr.c2_v = nullptr;
            lr.S_c2 = 0;
        }
    }

    bool extract_c2_anchors_f16(
        const std::vector<int>& anchor_slots,
        torch::Tensor dst_cpu_f16,
        int64_t stream_ptr
    ) {
        CUstream cu_st = reinterpret_cast<CUstream>(stream_ptr);
        uint16_t* dst_ptr = reinterpret_cast<uint16_t*>(dst_cpu_f16.data_ptr());
        const size_t row_stride_f16 = static_cast<size_t>(dst_cpu_f16.size(1));
        bool has_any = false;
        const size_t n_layers = layers.size();
        for (size_t li = 0; li < n_layers; ++li) {
            const LayerRuntime& lr = layers[li];
            uint16_t* row_dst = dst_ptr + li * row_stride_f16;
            if (lr.c2_k != nullptr && lr.c2_v != nullptr && lr.S_c2 > 0) {
                has_any = true;
                int m = anchor_slots[li] % lr.S_c2;
                if (m < 0) m += lr.S_c2;
                const size_t off_bytes = static_cast<size_t>(m) * 128 * 2;
                CHECK_CU(cuMemcpyDtoHAsync(
                    row_dst,
                    reinterpret_cast<CUdeviceptr>(reinterpret_cast<const char*>(lr.c2_k) + off_bytes),
                    48,
                    cu_st
                ));
                CHECK_CU(cuMemcpyDtoHAsync(
                    row_dst + 24,
                    reinterpret_cast<CUdeviceptr>(reinterpret_cast<const char*>(lr.c2_v) + off_bytes),
                    48,
                    cu_st
                ));
            } else {
                std::memset(row_dst, 0, 96);
            }
        }
        if (has_any) {
            CHECK_CU(cuStreamSynchronize(cu_st));
        }
        return has_any;
    }

    bool extract_c2_stripe_f16(
        const std::vector<int>& anchor_slots,
        const std::vector<int>& anchor_heads,
        const std::vector<int>& anchor_dim_offs,
        torch::Tensor dst_cpu_f16,
        int64_t stream_ptr,
        bool sync
    ) {
        CUstream cu_st = reinterpret_cast<CUstream>(stream_ptr);
        uint16_t* dst_ptr = reinterpret_cast<uint16_t*>(dst_cpu_f16.data_ptr());
        const size_t row_stride_f16 = static_cast<size_t>(dst_cpu_f16.size(1));
        bool has_any = false;
        const size_t n_layers = layers.size();
        for (size_t li = 0; li < n_layers; ++li) {
            const LayerRuntime& lr = layers[li];
            uint16_t* row_dst = dst_ptr + li * row_stride_f16;
            if (lr.c2_k != nullptr && lr.c2_v != nullptr && lr.S_c2 > 0) {
                has_any = true;
                int m = anchor_slots[li] % lr.S_c2;
                if (m < 0) m += lr.S_c2;
                int kv_h = anchor_heads[li] % num_kv;
                if (kv_h < 0) kv_h += num_kv;
                int d_off = anchor_dim_offs[li];
                if (d_off < 0 || d_off > 104) d_off = 0;
                const size_t off_bytes = (
                    (static_cast<size_t>(kv_h) * static_cast<size_t>(lr.S_c2) + static_cast<size_t>(m)) * 128
                    + static_cast<size_t>(d_off)
                ) * 2;
                CHECK_CU(cuMemcpyDtoHAsync(
                    row_dst,
                    reinterpret_cast<CUdeviceptr>(reinterpret_cast<const char*>(lr.c2_k) + off_bytes),
                    48,
                    cu_st
                ));
                CHECK_CU(cuMemcpyDtoHAsync(
                    row_dst + 24,
                    reinterpret_cast<CUdeviceptr>(reinterpret_cast<const char*>(lr.c2_v) + off_bytes),
                    48,
                    cu_st
                ));
            } else {
                std::memset(row_dst, 0, 96);
            }
        }
        if (has_any && sync) {
            CHECK_CU(cuStreamSynchronize(cu_st));
        }
        return has_any;
    }

    void step_t1(
        torch::Tensor x_in_f16,
        torch::Tensor logits_out_f16,
        int pos,
        int n_win,
        int pos_win_0,
        bool enable_door1,
        float door1_thresh,
        float door1_median,
        int door1_cayley_mode,
        int64_t stream_ptr
    ) {
        CUstream cu_st = reinterpret_cast<CUstream>(stream_ptr);
        CHECK_CU(cuMemcpyDtoDAsync(
            reinterpret_cast<CUdeviceptr>(x_work_ptr),
            reinterpret_cast<CUdeviceptr>(x_in_f16.data_ptr()),
            static_cast<size_t>(H) * sizeof(uint16_t),
            cu_st
        ));

        if (enable_door1) {
            void* p_d1[] = {&x_work_ptr, &door1_thresh, &door1_median, &door1_cayley_mode, &H};
            CHECK_CU(cuLaunchKernel(g_fn_door1_clamp_f16, 1, 1, 1, 256, 1, 1, 0, cu_st, p_d1, nullptr));
        }

        const int t_buf = n_win + 1;
        const int s_loc_off = 0;
        const int n_att_win = t_buf;
        const int n_sink_now = (sink_cap > 0) ? std::min(sink_cap, pos + 1) : 0;
        const int pos_att_0 = pos_win_0;
        const int n_miss = std::min(n_sink_now, std::max(0, pos_att_0));
        const int grid_h256 = (H + 255) / 256;
        const int grid_inter256 = (inter + 255) / 256;

        for (size_t li = 0; li < layers.size(); ++li) {
            const LayerRuntime& lr = layers[li];

            // 1. Input RMSNorm -> norm_ptr
            void* p_norm1[] = {&x_work_ptr, &norm_ptr, &rms_eps, &H};
            CHECK_CU(cuLaunchKernel(g_fn_rms_norm_f16, 1, 1, 1, 256, 1, 1, 0, cu_st, p_norm1, nullptr));

            // 2. Q, K, V GEMVs
            launch_raw_gemv_f16(norm_ptr, lr.q_proj, q_ptr, cu_st);
            launch_raw_gemv_f16(norm_ptr, lr.k_proj, k_pre_ptr, cu_st);
            launch_raw_gemv_f16(norm_ptr, lr.v_proj, v_pre_ptr, cu_st);

            // 3. Fused RoPE + store into window & sink
            void* ks_ptr = lr.k_sink;
            void* vs_ptr = lr.v_sink;
            void* kw_ptr = lr.k_win;
            void* kpw_ptr = lr.kp_win;
            void* vw_ptr = lr.v_win;
            void* iw_ptr = lr.imp_win;
            int pos_v = pos, nkv_v = num_kv, nw_v = n_win, mw_v = max_win, sc_v = sink_cap, uimp_v = use_imp;
            void* p_rope[] = {
                &q_ptr, &k_pre_ptr, &v_pre_ptr, &inv_freq_ptr,
                &ks_ptr, &vs_ptr, &kw_ptr, &kpw_ptr, &vw_ptr, &iw_ptr,
                &pos_v, &nkv_v, &nw_v, &mw_v, &sc_v, &uimp_v
            };
            CHECK_CU(cuLaunchKernel(g_fn_fused_rope_store_t1, num_heads, 1, 1, 64, 1, 1, 0, cu_st, p_rope, nullptr));

            // 4. Fused Local GQA Attention + imp_win update
            int nrep_v = n_rep, nmiss_v = n_miss, sloff_v = s_loc_off, natt_v = n_att_win;
            void* p_loc[] = {
                &q_ptr, &ks_ptr, &vs_ptr, &kw_ptr, &vw_ptr, &iw_ptr,
                &attn_loc_ptr, &lse_loc_ptr,
                &nrep_v, &mw_v, &sc_v, &nmiss_v, &sloff_v, &natt_v, &uimp_v
            };
            CHECK_CU(cuLaunchKernel(g_fn_fused_local_gqa_t1, num_heads, 1, 1, 128, 1, 1, 0, cu_st, p_loc, nullptr));

            // 5. Door 3 C2 Split-S Online-Softmax + Merge/Combine -> o_in_ptr (exact passthrough)
            int S_c2 = lr.S_c2;
            int n_splits = 0;
            if (S_c2 > 0) {
                n_splits = (S_c2 >= 4096) ? 16 : ((S_c2 >= 512) ? 8 : ((S_c2 >= 128) ? 4 : 1));
                void* ck_ptr = lr.c2_k;
                void* cv_ptr = lr.c2_v;
                void* null_ptr = nullptr;
                int zero_v = 0;
                void* p_d3s[] = {
                    &q_ptr, &ck_ptr, &cv_ptr, &null_ptr, &null_ptr,
                    &part_o_ptr, &part_ml_ptr,
                    &S_c2, &nrep_v, &n_splits, &zero_v, &zero_v
                };
                CHECK_CU(cuLaunchKernel(g_fn_door3_c2_t1_split, num_heads * n_splits, 1, 1, 128, 1, 1, 0, cu_st, p_d3s, nullptr));
            }
            void* p_d3m[] = {&part_o_ptr, &part_ml_ptr, &attn_loc_ptr, &lse_loc_ptr, &o_in_ptr, &n_splits};
            CHECK_CU(cuLaunchKernel(g_fn_door3_c2_t1_merge_combine_f16, num_heads, 1, 1, 128, 1, 1, 0, cu_st, p_d3m, nullptr));

            // 6. O_proj GEMV -> delta_ptr
            launch_raw_gemv_f16(o_in_ptr, lr.o_proj, delta_ptr, cu_st);

            // 7. Fused Residual Add + Post-Attn RMSNorm -> x_work_ptr += delta_ptr, norm_ptr
            void* p_addn[] = {&x_work_ptr, &delta_ptr, &norm_ptr, &rms_eps, &H};
            CHECK_CU(cuLaunchKernel(g_fn_add_rms_norm_f16, 1, 1, 1, 256, 1, 1, 0, cu_st, p_addn, nullptr));

            // 8. F3 Gate + F3 Up GEMVs + Fused J-SwiGLU*Up + F3 Down GEMV + Residual Add
            launch_raw_gemv_f16(norm_ptr, lr.f3_gate, gate_ptr, cu_st);
            launch_raw_gemv_f16(norm_ptr, lr.f3_up, up_ptr, cu_st);
            void* p_swi[] = {&gate_ptr, &up_ptr, &swi_ptr, &inter};
            CHECK_CU(cuLaunchKernel(g_fn_fused_j_swiglu_mul_f16, grid_inter256, 1, 1, 256, 1, 1, 0, cu_st, p_swi, nullptr));
            launch_raw_gemv_f16(swi_ptr, lr.f3_down, delta_ptr, cu_st);
            void* p_vadd[] = {&x_work_ptr, &delta_ptr, &H};
            CHECK_CU(cuLaunchKernel(g_fn_vec_add_f16, grid_h256, 1, 1, 256, 1, 1, 0, cu_st, p_vadd, nullptr));
        }

        // Final parameter-free RMSNorm + LM Head GEMV -> logits_out_f16
        void* p_fnorm[] = {&x_work_ptr, &norm_ptr, &rms_eps, &H};
        CHECK_CU(cuLaunchKernel(g_fn_rms_norm_f16, 1, 1, 1, 256, 1, 1, 0, cu_st, p_fnorm, nullptr));
        launch_raw_gemv_f16(norm_ptr, lm_head, logits_out_f16.data_ptr(), cu_st);
    }

    std::vector<double> step_t1_profiled(
        torch::Tensor x_in_f16,
        torch::Tensor logits_out_f16,
        int pos,
        int n_win,
        int pos_win_0,
        bool enable_door1,
        float door1_thresh,
        float door1_median,
        int door1_cayley_mode,
        int64_t stream_ptr
    ) {
        CUstream cu_st = reinterpret_cast<CUstream>(stream_ptr);
        double gemv_ms = 0.0, loc_ms = 0.0, d3_ms = 0.0, fused_ms = 0.0;
        CUevent ev_a, ev_b;
        CHECK_CU(cuEventCreate(&ev_a, CU_EVENT_DEFAULT));
        CHECK_CU(cuEventCreate(&ev_b, CU_EVENT_DEFAULT));
        auto elapsed = [&](auto&& fn_call) -> double {
            CHECK_CU(cuEventRecord(ev_a, cu_st));
            fn_call();
            CHECK_CU(cuEventRecord(ev_b, cu_st));
            CHECK_CU(cuEventSynchronize(ev_b));
            float ms = 0.0f;
            CHECK_CU(cuEventElapsedTime(&ms, ev_a, ev_b));
            return static_cast<double>(ms);
        };

        CHECK_CU(cuMemcpyDtoDAsync(
            reinterpret_cast<CUdeviceptr>(x_work_ptr),
            reinterpret_cast<CUdeviceptr>(x_in_f16.data_ptr()),
            static_cast<size_t>(H) * sizeof(uint16_t),
            cu_st
        ));
        if (enable_door1) {
            fused_ms += elapsed([&]() {
                void* p_d1[] = {&x_work_ptr, &door1_thresh, &door1_median, &door1_cayley_mode, &H};
                CHECK_CU(cuLaunchKernel(g_fn_door1_clamp_f16, 1, 1, 1, 256, 1, 1, 0, cu_st, p_d1, nullptr));
            });
        }

        const int t_buf = n_win + 1;
        const int s_loc_off = 0;
        const int n_att_win = t_buf;
        const int n_sink_now = (sink_cap > 0) ? std::min(sink_cap, pos + 1) : 0;
        const int pos_att_0 = pos_win_0;
        const int n_miss = std::min(n_sink_now, std::max(0, pos_att_0));
        const int grid_h256 = (H + 255) / 256;
        const int grid_inter256 = (inter + 255) / 256;

        for (size_t li = 0; li < layers.size(); ++li) {
            const LayerRuntime& lr = layers[li];
            fused_ms += elapsed([&]() {
                void* p_norm1[] = {&x_work_ptr, &norm_ptr, &rms_eps, &H};
                CHECK_CU(cuLaunchKernel(g_fn_rms_norm_f16, 1, 1, 1, 256, 1, 1, 0, cu_st, p_norm1, nullptr));
            });
            gemv_ms += elapsed([&]() {
                launch_raw_gemv_f16(norm_ptr, lr.q_proj, q_ptr, cu_st);
                launch_raw_gemv_f16(norm_ptr, lr.k_proj, k_pre_ptr, cu_st);
                launch_raw_gemv_f16(norm_ptr, lr.v_proj, v_pre_ptr, cu_st);
            });
            void* ks_ptr = lr.k_sink;
            void* vs_ptr = lr.v_sink;
            void* kw_ptr = lr.k_win;
            void* kpw_ptr = lr.kp_win;
            void* vw_ptr = lr.v_win;
            void* iw_ptr = lr.imp_win;
            int pos_v = pos, nkv_v = num_kv, nw_v = n_win, mw_v = max_win, sc_v = sink_cap, uimp_v = use_imp;
            fused_ms += elapsed([&]() {
                void* p_rope[] = {
                    &q_ptr, &k_pre_ptr, &v_pre_ptr, &inv_freq_ptr,
                    &ks_ptr, &vs_ptr, &kw_ptr, &kpw_ptr, &vw_ptr, &iw_ptr,
                    &pos_v, &nkv_v, &nw_v, &mw_v, &sc_v, &uimp_v
                };
                CHECK_CU(cuLaunchKernel(g_fn_fused_rope_store_t1, num_heads, 1, 1, 64, 1, 1, 0, cu_st, p_rope, nullptr));
            });
            int nrep_v = n_rep, nmiss_v = n_miss, sloff_v = s_loc_off, natt_v = n_att_win;
            loc_ms += elapsed([&]() {
                void* p_loc[] = {
                    &q_ptr, &ks_ptr, &vs_ptr, &kw_ptr, &vw_ptr, &iw_ptr,
                    &attn_loc_ptr, &lse_loc_ptr,
                    &nrep_v, &mw_v, &sc_v, &nmiss_v, &sloff_v, &natt_v, &uimp_v
                };
                CHECK_CU(cuLaunchKernel(g_fn_fused_local_gqa_t1, num_heads, 1, 1, 128, 1, 1, 0, cu_st, p_loc, nullptr));
            });
            d3_ms += elapsed([&]() {
                int S_c2 = lr.S_c2;
                int n_splits = 0;
                if (S_c2 > 0) {
                    n_splits = (S_c2 >= 4096) ? 16 : ((S_c2 >= 512) ? 8 : ((S_c2 >= 128) ? 4 : 1));
                    void* ck_ptr = lr.c2_k;
                    void* cv_ptr = lr.c2_v;
                    void* null_ptr = nullptr;
                    int zero_v = 0;
                    void* p_d3s[] = {
                        &q_ptr, &ck_ptr, &cv_ptr, &null_ptr, &null_ptr,
                        &part_o_ptr, &part_ml_ptr,
                        &S_c2, &nrep_v, &n_splits, &zero_v, &zero_v
                    };
                    CHECK_CU(cuLaunchKernel(g_fn_door3_c2_t1_split, num_heads * n_splits, 1, 1, 128, 1, 1, 0, cu_st, p_d3s, nullptr));
                }
                void* p_d3m[] = {&part_o_ptr, &part_ml_ptr, &attn_loc_ptr, &lse_loc_ptr, &o_in_ptr, &n_splits};
                CHECK_CU(cuLaunchKernel(g_fn_door3_c2_t1_merge_combine_f16, num_heads, 1, 1, 128, 1, 1, 0, cu_st, p_d3m, nullptr));
            });
            gemv_ms += elapsed([&]() {
                launch_raw_gemv_f16(o_in_ptr, lr.o_proj, delta_ptr, cu_st);
            });
            fused_ms += elapsed([&]() {
                void* p_addn[] = {&x_work_ptr, &delta_ptr, &norm_ptr, &rms_eps, &H};
                CHECK_CU(cuLaunchKernel(g_fn_add_rms_norm_f16, 1, 1, 1, 256, 1, 1, 0, cu_st, p_addn, nullptr));
            });
            gemv_ms += elapsed([&]() {
                launch_raw_gemv_f16(norm_ptr, lr.f3_gate, gate_ptr, cu_st);
                launch_raw_gemv_f16(norm_ptr, lr.f3_up, up_ptr, cu_st);
            });
            fused_ms += elapsed([&]() {
                void* p_swi[] = {&gate_ptr, &up_ptr, &swi_ptr, &inter};
                CHECK_CU(cuLaunchKernel(g_fn_fused_j_swiglu_mul_f16, grid_inter256, 1, 1, 256, 1, 1, 0, cu_st, p_swi, nullptr));
            });
            gemv_ms += elapsed([&]() {
                launch_raw_gemv_f16(swi_ptr, lr.f3_down, delta_ptr, cu_st);
            });
            fused_ms += elapsed([&]() {
                void* p_vadd[] = {&x_work_ptr, &delta_ptr, &H};
                CHECK_CU(cuLaunchKernel(g_fn_vec_add_f16, grid_h256, 1, 1, 256, 1, 1, 0, cu_st, p_vadd, nullptr));
            });
        }
        fused_ms += elapsed([&]() {
            void* p_fnorm[] = {&x_work_ptr, &norm_ptr, &rms_eps, &H};
            CHECK_CU(cuLaunchKernel(g_fn_rms_norm_f16, 1, 1, 1, 256, 1, 1, 0, cu_st, p_fnorm, nullptr));
        });
        gemv_ms += elapsed([&]() {
            launch_raw_gemv_f16(norm_ptr, lm_head, logits_out_f16.data_ptr(), cu_st);
        });
        CHECK_CU(cuEventDestroy(ev_a));
        CHECK_CU(cuEventDestroy(ev_b));
        return {gemv_ms, loc_ms, d3_ms, fused_ms};
    }
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("init_module", &init_module, "Load SM 6.1 W4A16 cubin");
    m.def("gemv_f16", &gemv_f16, "W4A16 Fused GEMV FP16");
    m.def("gemv_f32", &gemv_f32, "W4A16 Fused GEMV FP32");
    m.def("dequant_f16", &dequant_f16, "W4A16 Coalesced Dequant FP16");
    m.def("door3_c2_readout_t1", &door3_c2_readout_t1, "Fused T=1 Door 3 C2 Online-Softmax Readout");
    py::class_<ThreeDoorCppRunner>(m, "ThreeDoorCppRunner")
        .def(py::init<
            int, int, int, int, int, int,
            int, int, int, int, float,
            torch::Tensor,
            torch::Tensor, torch::Tensor, torch::Tensor, c10::optional<torch::Tensor>
        >())
        .def("add_layer", &ThreeDoorCppRunner::add_layer)
        .def("update_layer_c2", &ThreeDoorCppRunner::update_layer_c2)
        .def("extract_c2_anchors_f16", &ThreeDoorCppRunner::extract_c2_anchors_f16)
        .def("extract_c2_stripe_f16", &ThreeDoorCppRunner::extract_c2_stripe_f16)
        .def("step_t1", &ThreeDoorCppRunner::step_t1)
        .def("step_t1_profiled", &ThreeDoorCppRunner::step_t1_profiled)
        .def_readonly("x_work_t", &ThreeDoorCppRunner::x_work_t)
        .def_readonly("norm_t", &ThreeDoorCppRunner::norm_t)
        .def_readonly("q_t", &ThreeDoorCppRunner::q_t)
        .def_readonly("attn_loc_t", &ThreeDoorCppRunner::attn_loc_t)
        .def_readonly("lse_loc_t", &ThreeDoorCppRunner::lse_loc_t)
        .def_readonly("o_in_t", &ThreeDoorCppRunner::o_in_t)
        .def_readonly("delta_t", &ThreeDoorCppRunner::delta_t);
}
