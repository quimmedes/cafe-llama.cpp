#pragma once

#include "common.cuh"
#include "ggml-backend-impl.h"

// whether a mat-vec node can use the fused MMVQ path
bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor);

// try and fuse nodes starting at node i and return the number of nodes to skip
int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i);

// add alloc deps for the fusions that need their inputs to stay alive (called from graph_optimize)
void ggml_cuda_fusion_add_alloc_deps(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params);

// returns whether the write (out) nodes overwrite the read nodes in operation
// src_may_alias: a src that the fused kernels finish reading before any out node is written
bool ggml_cuda_check_fusion_memory_ranges(const ggml_cgraph * cgraph, int node_idx, int node_count, const int * out_nodes, int out_count,
        bool is_topk_moe = false, const ggml_tensor * src_may_alias = nullptr);
