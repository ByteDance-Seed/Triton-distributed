# Build Triton-distributed

## The best practice to use Triton-distributed with the Nvidia backend:
- Python >=3.11 (suggest using virtual environment)
- CUDA >=12.4
- Torch >=2.8

We recommend installation in [Nvidia PyTorch container](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/pytorch/tags).

#### if for AMD GPU:
- ROCm 7.14
- Torch with ROCm support



Dependencies with other versions may also work well, but this is not guaranteed. If you find any problem in installing, please tell us in Issues.

### NVIDIA Build Steps
1. Prepare docker container:
    ```sh
    docker run --name triton-dist --ipc=host --network=host --privileged --cap-add=SYS_ADMIN --shm-size=10g --gpus=all -itd nvcr.io/nvidia/pytorch:25.04-py3 /bin/bash
    docker exec -it triton-dist /bin/bash
    ```

2. Clone Triton-distributed to your own path (e.g., `/workspace/Triton-distributed`)
    ```sh
    git clone https://github.com/ByteDance-Seed/Triton-distributed.git
    ```

3. Update submodules
    ```sh
    cd /workspace/Triton-distributed
    git submodule deinit --all -f # deinit previous submodules
    rm -rf 3rdparty/triton # remove previous triton
    git submodule update --init --recursive
    ```

4. Install dependencies (optional for PyTorch container)
    > Note: Not needed for PyTorch container
    ```sh
    # If you are not using PyTorch container
    pip3 install torch==2.8
    pip3 install setuptools==69.0.0 wheel pybind11
    ```

5. Build Triton-distributed

    Then you can build Triton-distributed.

    ```sh
    # Remove triton installed with torch
    pip uninstall triton
    pip uninstall triton_dist # remove previous triton-dist
    # Install dependencies
    pip3 install cuda.core==0.2.0 cuda-python==12.4 nvidia-nvshmem-cu12==3.3.9 Cython==0.29.24 nvshmem4py-cu12==0.1.2
    rm -rf /usr/local/lib/python3.12/dist-packages/triton
    # Install Triton-distributed
    cd /workspace/Triton-distributed
    export USE_TRITON_DISTRIBUTED_AOT=0
    echo 'numpy<2' > /tmp/pip_install_constraint.txt
    MAX_JOBS=126 pip3 install -c /tmp/pip_install_constraint.txt -e python[build,tests,tutorials] --verbose --no-build-isolation --use-pep517
    ```

    We also provide AOT version of Triton-distributed. If you want to use AOT (**Not Recommended**), then
    ```sh
    cd /workspace/Triton-distributed/
    bash ./scripts/gen_aot_code.sh
    export USE_TRITON_DISTRIBUTED_AOT=1
    MAX_JOBS=126 pip3 install -e python --verbose --no-build-isolation --use-pep517
    ```
    (Note: You have to first build non-AOT version before building AOT version, once you build AOT version, you will always build for AOT in future. To unset this, you have to remove your build directory: `python/build`)


### Test NVIDIA Installation

#### Quick Validation Tests
```sh
# Basic distributed wait test
bash ./scripts/launch.sh python/triton_dist/test/nvidia/test_distributed_wait.py --case correctness_tma

# NVSHMEM API test
bash ./scripts/launch.sh python/triton_dist/test/nvidia/test_nvshmem_api.py
```

#### AllGather GEMM Tests
```sh
bash ./scripts/launch.sh python/triton_dist/test/nvidia/test_ag_gemm.py --case check
bash ./scripts/launch.sh --nproc_per_node 2 python/triton_dist/test/nvidia/test_ag_gemm.py --case check
```

#### GEMM ReduceScatter Tests
```sh
bash ./scripts/launch.sh python/triton_dist/test/nvidia/test_gemm_rs.py -M 8192 -N 8192 -K 29568 --check
```

#### AllReduce Tests
```sh
NVSHMEM_DISABLE_CUDA_VMM=1 bash ./scripts/launch.sh python/triton_dist/test/nvidia/test_allreduce.py --method one_shot --stress --iters 2
```

#### Flash Decoding Tests
```sh
bash ./scripts/launch.sh python/triton_dist/test/nvidia/test_decode_attn.py --case perf_8k
bash ./scripts/launch.sh python/triton_dist/test/nvidia/test_sp_decode_attn.py --case correctness
```

#### MoE Tests
```sh
bash ./scripts/launch.sh python/triton_dist/test/nvidia/test_ag_moe.py --M 2048 --iters 10 --warmup_iters 20
bash ./scripts/launch.sh python/triton_dist/test/nvidia/test_moe_reduce_rs.py 8192 2048 1536 32 2
```

#### E2E Tests
```sh
# Dense model
bash ./scripts/launch.sh python/triton_dist/test/nvidia/test_tp_e2e.py --bsz 8 --seq_len 256 --model <model_path> --check --mode ag_rs

# E2E inference
bash ./scripts/launch.sh python/triton_dist/test/nvidia/test_e2e_inference.py --bsz 4096 --gen_len 128 --max_length 150 --model <model_path> --backend triton_dist
```

### Run Unit, E2E, and Tutorial Tests

See [Running Tests](testing.md) for the maintained commands to run each test category.

### Run All The Tutorials
See examples in the `tutorials` directory at the project root.

## To use Triton-distributed with the AMD backend

The supported ROCm 7.14 flow consumes the release SDK artifacts instead of
building rocSHMEM inside this repository. Start from
`rocm/pytorch:rocm7.14_ubuntu26.04_py3.14_pytorch_release_2.12.0`, or an
equivalent environment with a matching PyTorch installation.

### AMD Build Steps

1. Clone the repository and initialize its tracked submodules.

```sh
git clone https://github.com/ByteDance-Seed/Triton-distributed.git
cd Triton-distributed
git submodule update --init --recursive
```

2. Install build dependencies and expand the ROCm 7.14 development SDK.

```sh
apt-get update -y
apt-get install -y \
  autoconf bison clang cmake cython3 flex g++-16 git ibverbs-utils libdw1 libibverbs-dev \
  libopenmpi-dev libpci-dev libtool lld locales ninja-build openmpi-bin

python3 -m pip install \
  --index-url https://repo.amd.com/rocm/whl-multi-arch \
  'rocm[devel]==7.14.0'
rocm-sdk init
python3 -m pip install pybind11
```

The SDK provides the rocSHMEM headers, CMake package, `librocshmem.a`, and
architecture-specific `librocshmem_device_<gfx-arch>.bc`. Triton-distributed
selects device bitcode from the launch device's `gcnArchName`; no architecture
environment variable is required.

3. Build the pinned upstream `rocshmem4py` source against the installed SDK.

```sh
export TRITON_DIST_SHMEM_BACKEND=rocshmem
export ROCSHMEM_BACKEND=IPC
export ROCSHMEM_GPU_TARGETS=gfx942  # optional: restrict the binding to this runner architecture
bash ./shmem/rocshmem_bind/build.sh
```

The source is the `python/rocshmem` sparse path of `ROCm/rocm-systems`, pinned
by the default `ROCSHMEM4PY_REF` in `shmem/rocshmem_bind/build.sh`. Set
`ROCSHMEM4PY_REF` and `ROCSHMEM4PY_REPOSITORY`, or point
`ROCSHMEM4PY_SOURCE_DIR` at an existing checkout, to test another revision.
The script does not build rocSHMEM or device bitcode; it links the binding
against the installed SDK and checks that it loads the same HIP runtime.

4. Build Triton 3.7.1 and the Triton-distributed out-of-tree plugin.

The build keeps Triton's pinned LLVM asset and binds libtriton's internal
references locally. This prevents ROCm PyTorch's LLVM symbols from interposing
while preserving the exported Triton/MLIR/LLVM API required by the plugin.

```sh
export TRITON_BUILD_WITH_CLANG_LLD=TRUE
export TRITON_USE_ASSERT_ENABLED_LLVM=TRUE
export TRITON_BUILD_PROTON=0
MAX_JOBS=64 python3 -m pip install -e python \
  --verbose --no-build-isolation --use-pep517
```

5. Verify the plugin through the current out-of-tree entry points.

```sh
PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}" python3 - <<'PY'
from triton_dist import _plugin

print(_plugin.find_plugin())
print(_plugin.require_ext_module())
PY
```

### Test AMD Installation

```sh
python3 -m pytest -q python/triton_dist/test/amd/test_rocshmem_bitcode_resolver.py
bash ./scripts/launch_amd.sh --nproc_per_node 2 \
  ./python/triton_dist/test/amd/test_rocshmem_api.py
bash ./scripts/launch_amd.sh --nproc_per_node 2 \
  ./python/triton_dist/test/amd/test_distributed-notify-wait.py
bash ./scripts/launch_amd.sh --nproc_per_node 2 \
  ./python/triton_dist/test/amd/test_allgather.py \
  --nbytes_per_rank 1M --iters 2 --warmup_iters 1
```

MORI remains a separate backend and build flow; see its dedicated CI job for
coverage.

## To use Triton-distributed with the Ascend backend

The default (`main`) branch builds as a Triton 3.7 out-of-tree plugin and does
**not** compile the Ascend HIVM path. `triton-ascend` has not rebased onto
Triton 3.7 yet.

- Working Ascend build: check out [`triton-v3.4`](https://github.com/ByteDance-Seed/Triton-distributed/tree/triton-v3.4) and follow the Ascend section in that branch's `docs/build.md`.
- 3.4-era sources on this branch (not wired into the plugin): [`ascend/`](../ascend/README.md).
