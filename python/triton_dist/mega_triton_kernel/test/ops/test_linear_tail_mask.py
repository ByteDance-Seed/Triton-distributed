import subprocess

import pytest
import torch
import triton
import triton.language as tl

from triton_dist.mega_triton_kernel.kernels.linear import tile_wise_matmul_compute


@triton.jit
def _linear_tail_launch(a_ptr, b_ptr, c_ptr, M, N, K, BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr,
                        BLOCK_SIZE_K: tl.constexpr):
    tile_id = tl.program_id(0)
    tile_wise_matmul_compute(tile_id, a_ptr, b_ptr, c_ptr, M, N, K, BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, 1)


@pytest.mark.parametrize("M,N,K", [(17, 64, 128), (17, 70, 128), (33, 16, 64), (16, 64, 100)])
def test_linear_tail_tiles_are_masked(M, N, K):
    torch.manual_seed(0)
    BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K = 16, 64, 32
    a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(N, K, device="cuda", dtype=torch.bfloat16)
    c = torch.zeros(M, N, device="cuda", dtype=torch.bfloat16)
    grid = (triton.cdiv(M, BLOCK_SIZE_M) * triton.cdiv(N, BLOCK_SIZE_N),)
    _linear_tail_launch[grid](a, b, c, M, N, K, BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K)
    ref = (a.float() @ b.float().T).to(torch.bfloat16)
    torch.testing.assert_close(c, ref, atol=1e-2, rtol=1e-2)
