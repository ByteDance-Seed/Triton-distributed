import pytest
import torch
import triton
import triton.language as tl

from triton_dist.mega_triton_kernel.kernels.flash_attn import _attn_fwd


@triton.jit
def _launch_flash_attn(q, k, v, out, N, HQ: tl.constexpr, HKV: tl.constexpr,
                       D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, CAUSAL: tl.constexpr):
    _attn_fwd(tl.program_id(0), q, k, v, out, N, HQ, HKV,
              D ** -0.5, 0.0, D, BM, BN, 1, CAUSAL)


def _reference(q, k, v, causal, D):
    hq, hkv = q.shape[2], k.shape[2]
    qf = q.float().permute(0, 2, 1, 3)
    kf = k.float().permute(0, 2, 1, 3).repeat_interleave(hq // hkv, dim=1)
    vf = v.float().permute(0, 2, 1, 3).repeat_interleave(hq // hkv, dim=1)
    scores = (qf @ kf.transpose(-1, -2)) * (D ** -0.5)
    if causal:
        n = q.shape[1]
        scores = scores.masked_fill(~torch.ones(n, n, dtype=torch.bool, device=q.device).tril(), -float("inf"))
    return (torch.softmax(scores, -1) @ vf).permute(0, 2, 1, 3).contiguous()


@pytest.mark.parametrize("n, causal", [(130, False), (300, False), (130, True), (256, False)])
def test_attn_fwd_masks_noncausal_tail_columns(n, causal):
    torch.manual_seed(0)
    batch, hq, hkv, d, bm, bn = 1, 4, 2, 64, 128, 64
    q = torch.randn(batch, n, hq, d, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(batch, n, hkv, d, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    out = torch.empty_like(q)
    tiles = batch * hq * triton.cdiv(n, bm)
    _launch_flash_attn[(tiles,)](q, k, v, out, n, hq, hkv, d, bm, bn, causal)
    torch.testing.assert_close(out.float(), _reference(q, k, v, causal, d), atol=1.5e-2, rtol=1.5e-2)
