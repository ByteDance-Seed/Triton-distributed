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

# This file mirrors the rocSHMEM C++ put-signal example.
import os
import torch

import triton_dist
import triton.language as tl
import rocshmem4py
from triton_dist.rocshmem import create_tensor, free_tensor
from triton_dist.language.extra.hip.language_extra import __syncthreads, tid
from triton_dist.language.extra import libshmem_device
from triton_dist.utils import finalize_distributed, initialize_distributed, NVSHMEM_SIGNAL_DTYPE


@triton_dist.jit(do_not_specialize=["my_pe", "dst_pe"])
def simple_put_signal_test(data, message, nelem, sig_addr, my_pe, dst_pe):
    pid = tl.program_id(0)
    thread_id = tid(0)

    if thread_id == 0 and pid == 0:
        if my_pe == 0:
            libshmem_device.ulong_put_signal(data, message, nelem, sig_addr, 1, libshmem_device.ROCSHMEM_SIGNAL_SET,
                                             dst_pe)
        else:
            libshmem_device.signal_wait_until(sig_addr, libshmem_device.ROCSHMEM_CMP_EQ, 1)
            libshmem_device.ulong_put_signal(data, data, nelem, sig_addr, 1, libshmem_device.ROCSHMEM_SIGNAL_SET,
                                             dst_pe)

    __syncthreads()


# get all distributed arguments from environment. which is set by torchrun
RANK = int(os.environ.get("RANK", 0))
LOCAL_RANK = int(os.environ.get("LOCAL_RANK", 0))
WORLD_SIZE = int(os.environ.get("WORLD_SIZE", 1))
LOCAL_WORLD_SIZE = int(os.environ.get("LOCAL_WORLD_SIZE", 1))
NNODES = WORLD_SIZE // LOCAL_WORLD_SIZE
TP_GROUP = initialize_distributed()

elems = 256

dst_pe = (RANK + 1) % WORLD_SIZE

message = create_tensor((elems, ), torch.uint64)
data = create_tensor((elems, ), torch.uint64)
sig_addr = create_tensor((1, ), NVSHMEM_SIGNAL_DTYPE)

for i in range(elems):
    message[i] = RANK
    data[i] = RANK

sig_addr.zero_()
torch.cuda.synchronize()

print(RANK, '->', dst_pe)

simple_put_signal_test[(1, )](data, message, elems, sig_addr, RANK, dst_pe)
rocshmem4py.rocshmem_barrier_all()
torch.cuda.synchronize()

passed = torch.count_nonzero(data).item() == 0 and sig_addr.item() == 1

print(data[0], sig_addr)
print("Test pass: ", passed)
assert passed, f"rank {RANK}: expected zero-filled data and signal value 1"

torch.distributed.barrier()

free_tensor(message)
free_tensor(data)
free_tensor(sig_addr)
finalize_distributed()
