################################################################################
#
# Copyright (c) 2025 ByteDance Ltd. and/or its affiliates
#
# Permission is hereby granted, free of charge, to any person obtaining
# a copy of this software and associated documentation files
# (the "Software"), to deal in the Software without restriction,
# including without limitation the rights to use, copy, modify, merge,
# publish, distribute, sublicense, and/or sell copies of the Software,
# and to permit persons to whom the Software is furnished to do so,
# subject to the following conditions:
#
# The above copyright notice and this permission notice shall be
# included in all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
# EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
# MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
# IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
# CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
# TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
# SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
#
################################################################################
import argparse
import os
from functools import partial

import rocshmem4py
import triton
import torch
from hip import hip
import triton.language as tl
import triton_dist
import triton_dist.language as dl
from triton_dist.language.extra import libshmem_device
from triton_dist.profiler_utils import get_torch_prof_ctx, perf_func
from triton_dist.rocshmem import create_tensor, create_tensor_list_intra_node, free_tensor
from triton_dist.utils import (HIP_CHECK, finalize_distributed, initialize_distributed,
                               init_rocshmem_by_torch_process_group, rocshmem_barrier_all_on_stream)

WORLD_SIZE = int(os.environ.get("WORLD_SIZE", 1))
LOCAL_WORLD_SIZE = int(os.environ.get("LOCAL_WORLD_SIZE", 1))
RANK = int(os.environ.get("RANK", 0))
LOCAL_RANK = int(os.environ.get("LOCAL_RANK", 0))


def _free_tensor_sync(tensor: torch.Tensor) -> None:
    torch.cuda.synchronize()
    torch.distributed.barrier()
    free_tensor(tensor)


def test_rocshmem_device():

    @triton_dist.jit
    def _rocshmem_device(comm_buf, ptr):
        mype = dl.rank()
        npes = dl.num_ranks()

        mype = libshmem_device.my_pe()
        npes = libshmem_device.n_pes()
        tl.store(comm_buf, mype)
        comm_buf += 1
        tl.store(comm_buf, npes)

    @triton_dist.jit
    def _rocshmem_put(ptr):
        mype = libshmem_device.my_pe()
        npes = libshmem_device.n_pes()
        peer = (mype + 1) % npes

        libshmem_device.int_p(ptr, mype, peer)

    @triton_dist.jit
    def _rocshmem_get_put_symm_at(local_ptr):
        mype = libshmem_device.my_pe()
        npes = libshmem_device.n_pes()
        pid = tl.program_id(axis=0)
        boffset = pid + tl.arange(0, 4)

        for i in range(1, npes):
            src_rank = (mype + i) % npes
            remote_ptr = dl.symm_at(local_ptr, src_rank)
            rank_offset = src_rank * 4
            val = tl.load(remote_ptr + rank_offset + boffset)
            tl.store(local_ptr + rank_offset + boffset, val)

    print("**test_rocshmem_device start!")

    mype = rocshmem4py.rocshmem_my_pe()
    npes = rocshmem4py.rocshmem_n_pes()
    comm_buf = create_tensor((2, ), torch.int32)

    torch.distributed.barrier()
    _rocshmem_device[(1, )](comm_buf, comm_buf.data_ptr())
    torch.distributed.barrier()
    torch.cuda.synchronize()

    print(f"mype#: {mype} comm_buffs: {comm_buf}")
    try:
        torch.testing.assert_close(comm_buf, torch.tensor([mype, npes], dtype=torch.int32, device="cuda"))
    except Exception as e:
        print(f" _rocshmem_device #{mype} failed")
        raise (e)
    else:
        print(f"✅ _rocshmem_device #{mype} pass")

    put_buf = create_tensor((1, ), torch.int32)
    torch.distributed.barrier()
    _rocshmem_put[(1, )](put_buf)
    torch.distributed.barrier()
    torch.cuda.synchronize()

    print(f"put_buf from pe#{mype}: {put_buf}")

    nelems_per_rank = 4
    n_elements = npes * nelems_per_rank

    put_bufs = create_tensor((n_elements, ), torch.int32)
    ref_tensor = torch.arange(n_elements, dtype=torch.int32).cuda()
    put_bufs[nelems_per_rank * mype:nelems_per_rank * (mype + 1)].copy_(ref_tensor[nelems_per_rank *
                                                                                   mype:nelems_per_rank * (mype + 1)])

    torch.distributed.barrier()
    _rocshmem_get_put_symm_at[(1, )](put_bufs)
    torch.distributed.barrier()
    torch.cuda.synchronize()

    print(f"put_buf remote_ptr from pe#{mype}: {put_bufs}")

    try:
        torch.testing.assert_close(put_bufs, ref_tensor, atol=0, rtol=0)
    except Exception as e:
        print(f"❌ RANK[{mype}] check failed")
        raise e
    else:
        print(f"✅ RANK[{mype}] check passed")

    _free_tensor_sync(comm_buf)
    _free_tensor_sync(put_buf)
    _free_tensor_sync(put_bufs)


def test_triton_jit_without_initialized_shmem():

    @triton_dist.jit
    def _install_global_post_compile_hook(output):
        tl.store(output, 0)

    @triton.jit
    def _plain_triton_kernel(output):
        tl.store(output, 42)

    assert _install_global_post_compile_hook is not None
    output = torch.empty((1, ), dtype=torch.int32, device="cuda")
    _plain_triton_kernel[(1, )](output)
    torch.testing.assert_close(output, torch.tensor([42], dtype=torch.int32, device="cuda"))


def test_rocshmem_basic():

    @triton.jit
    def _rocshmem_basic(comm_buf, mype, npes):
        tl.store(comm_buf, mype)
        comm_buf += 1
        tl.store(comm_buf, npes)

    print("**rocshmem basic start!")

    mype = rocshmem4py.rocshmem_my_pe()
    npes = rocshmem4py.rocshmem_n_pes()

    comm_buf = create_tensor((2, ), torch.int32)

    # torch.distributed.barrier()
    _rocshmem_basic[(1, )](comm_buf, mype, npes)
    # torch.distributed.barrier()
    rocshmem4py.rocshmem_barrier_all_on_stream(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()

    print(f"mype#: {mype} comm_buffs: {comm_buf}")

    try:
        torch.testing.assert_close(comm_buf, torch.tensor([mype, npes], dtype=torch.int32, device="cuda"))
    except Exception as e:
        print(f" _rocshmem_basic #{mype} failed")
        raise (e)
    else:
        print(f"✅ _rocshmem_basic #{mype} pass")

    _free_tensor_sync(comm_buf)


def test_rocshmem_graph_capture_first_launch():

    @triton_dist.jit
    def _rocshmem_graph_kernel(output):
        tl.store(output, libshmem_device.my_pe() + 42)

    mype = rocshmem4py.rocshmem_my_pe()
    output = create_tensor((1, ), torch.int32)
    output.zero_()

    capture_stream = torch.cuda.Stream()
    capture_stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()

    module_init_calls = []
    module_init = rocshmem4py.rocshmem_hipmodule_init

    def tracked_module_init(module, stream):
        module_init_calls.append((module, stream))
        return module_init(module, stream)

    rocshmem4py.rocshmem_hipmodule_init = tracked_module_init
    try:
        with torch.cuda.stream(capture_stream):
            graph.capture_begin()
            _rocshmem_graph_kernel[(1, )](output)
            graph.capture_end()
    finally:
        rocshmem4py.rocshmem_hipmodule_init = module_init

    torch.cuda.current_stream().wait_stream(capture_stream)
    output.zero_()
    graph.replay()
    torch.cuda.synchronize()

    torch.testing.assert_close(output, torch.tensor([mype + 42], dtype=torch.int32, device="cuda"))
    assert len(module_init_calls) == 1
    assert module_init_calls[0][1] == capture_stream.cuda_stream
    print(f"✅ _rocshmem_graph_capture_first_launch #{mype} pass")

    _free_tensor_sync(output)


def test_rocshmem_barrier_default_stream():
    # `stream=None` is the documented default of rocshmem_barrier_all_on_stream
    # (docs/python-api/triton-dist.language.rst) and of the public
    # triton_dist.kernels.amd.common_ops.barrier_all_on_stream wrapper that
    # forwards into it, so the no-argument form must fall back to the current
    # stream instead of raising.
    print("**rocshmem barrier default stream start!")

    mype = rocshmem4py.rocshmem_my_pe()

    rocshmem_barrier_all_on_stream()
    torch.cuda.synchronize()

    print(f"✅ _rocshmem_barrier_default_stream #{mype} pass")


def test_rocshmem_memcpy():
    print("**rocshmem memcpy start!")

    mype = rocshmem4py.rocshmem_my_pe()
    npes = rocshmem4py.rocshmem_n_pes()
    peer = (mype + 1) % npes

    nelems_per_rank = 1024 * 1024

    comm_buffs = create_tensor_list_intra_node([nelems_per_rank], torch.int32)
    comm_buffs[mype].fill_(0)

    torch.cuda.synchronize()

    one = torch.arange(nelems_per_rank, dtype=torch.int32, device=torch.cuda.current_device())
    cur_stream = torch.cuda.current_stream()
    ag_streams = [torch.cuda.Stream(priority=-1) for i in range(npes)]

    torch.cuda.synchronize()
    rocshmem4py.rocshmem_barrier_all_on_stream(cur_stream.cuda_stream)

    with torch.cuda.stream(ag_streams[mype]):
        for i in range(npes):
            remote_rank = (i + mype) % npes
            if remote_rank == i:
                continue
            stream = ag_streams[i]
            dst_ptr = comm_buffs[remote_rank].data_ptr()
            src_ptr = one.data_ptr()
            nbytes = nelems_per_rank * one.element_size()
            cp_res = hip.hipMemcpyAsync(
                dst_ptr,
                src_ptr,
                nbytes,
                hip.hipMemcpyKind.hipMemcpyDeviceToDeviceNoCU,
                stream.cuda_stream,
            )

            HIP_CHECK(cp_res)

    torch.cuda.synchronize()
    rocshmem4py.rocshmem_barrier_all_on_stream(cur_stream.cuda_stream)

    try:
        torch.testing.assert_close(comm_buffs[peer], one)
    except Exception as e:
        print(f" _rocshmem_memcpy #{mype} - Check tensor_list failed")
        raise (e)
    else:
        print(f"✅ _rocshmem_memcpy #{mype} - Check tensor_list pass")

    _free_tensor_sync(comm_buffs[mype])


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", default=False, action="store_true", help="dump torch.profiler.profile")
    parser.add_argument("--warmup", default=5, type=int, help="warmup iterations")
    parser.add_argument("--iters", default=10, type=int, help="perf iterations")

    return parser.parse_args()


if __name__ == "__main__":
    # init
    args = parse_args()
    nbytes = 1024 * 1024 * 4

    TP_GROUP = initialize_distributed(initialize_shmem=False)

    test_triton_jit_without_initialized_shmem()

    init_rocshmem_by_torch_process_group(TP_GROUP)

    test_rocshmem_basic()

    test_rocshmem_barrier_default_stream()

    test_rocshmem_device()

    test_rocshmem_graph_capture_first_launch()

    test_rocshmem_memcpy()

    ctx = get_torch_prof_ctx(args.profile)

    with ctx:
        perf = perf_func(partial(test_rocshmem_memcpy), iters=10, warmup_iters=5)

    torch.cuda.synchronize()
    torch.distributed.barrier()

    print(f"rocSHMEM #{RANK} ", perf)

    finalize_distributed()
