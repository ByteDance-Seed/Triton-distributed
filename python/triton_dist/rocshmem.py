################################################################################
#
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
################################################################################
"""PyTorch symmetric-memory helpers backed by the upstream rocshmem4py API."""

from collections.abc import Sequence

import rocshmem4py
import torch
from rocshmem4py.interop import torch as rocshmem_torch


def create_tensor(shape: Sequence[int], dtype: torch.dtype) -> torch.Tensor:
    """Collectively allocate a symmetric PyTorch tensor."""
    return rocshmem_torch.create_tensor(shape, dtype)


def create_tensor_list_intra_node(shape: Sequence[int], dtype: torch.dtype) -> list[torch.Tensor]:
    """Allocate once and return zero-copy views for every PE in the IPC world."""
    tensor = create_tensor(shape, dtype)
    return [rocshmem_torch.get_peer_tensor(tensor, peer) for peer in range(rocshmem4py.rocshmem_n_pes())]


def free_tensor(tensor: torch.Tensor) -> None:
    """Collectively release the locally owned symmetric allocation."""
    rocshmem_torch.free_tensor(tensor)
