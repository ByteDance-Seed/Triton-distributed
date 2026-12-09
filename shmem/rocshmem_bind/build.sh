#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

ROCSHMEM4PY_REF="${ROCSHMEM4PY_REF:-2b4c6f74ebe48c0a718f46b5a0fd2041b2d105fe}"
ROCSHMEM4PY_REPOSITORY="${ROCSHMEM4PY_REPOSITORY:-https://github.com/ROCm/rocm-systems.git}"
ROCSHMEM4PY_REPO_DIR="${ROCSHMEM4PY_REPO_DIR:-${PROJECT_ROOT}/3rdparty/rocm-systems}"
ROCSHMEM4PY_SOURCE_DIR="${ROCSHMEM4PY_SOURCE_DIR:-${ROCSHMEM4PY_REPO_DIR}/python/rocshmem}"

resolve_rocm_root() {
    if [[ -n "${ROCM_PATH:-}" ]]; then
        printf '%s\n' "${ROCM_PATH}"
        return
    fi

    if command -v rocm-sdk >/dev/null 2>&1; then
        rocm-sdk path --root
        return
    fi

    if command -v hipconfig >/dev/null 2>&1; then
        hipconfig -p
        return
    fi

    printf '%s\n' /opt/rocm
}

verify_installed_rocshmem() {
    local rocm_root="$1"
    local missing=0

    for required in \
        "${rocm_root}/lib/cmake/rocshmem/rocshmem-config.cmake" \
        "${rocm_root}/include/rocshmem/rocshmem_config.h" \
        "${rocm_root}/lib/librocshmem.a"; do
        if [[ ! -f "${required}" ]]; then
            printf 'missing installed rocSHMEM artifact: %s\n' "${required}" >&2
            missing=1
        fi
    done

    if ! compgen -G "${rocm_root}/lib/librocshmem_device_*.bc" >/dev/null; then
        printf 'missing installed rocSHMEM device bitcode under %s/lib\n' "${rocm_root}" >&2
        missing=1
    fi

    if ((missing)); then
        cat >&2 <<EOF
Install the matching ROCm development package; do not build rocSHMEM in this repository.
For the ROCm 7.14 wheel image:
  python3 -m pip install --index-url https://repo.amd.com/rocm/whl-multi-arch 'rocm[devel]==7.14.0'
  rocm-sdk init
EOF
        return 1
    fi
}

fetch_rocshmem4py() {
    if [[ -f "${ROCSHMEM4PY_SOURCE_DIR}/pyproject.toml" ]]; then
        if [[ "${ROCSHMEM4PY_SOURCE_DIR}" == "${ROCSHMEM4PY_REPO_DIR}/python/rocshmem" ]]; then
            local actual_ref
            actual_ref="$(git -C "${ROCSHMEM4PY_REPO_DIR}" rev-parse HEAD)"
            if [[ "${actual_ref}" != "${ROCSHMEM4PY_REF}" ]]; then
                printf 'rocshmem4py checkout is at %s; expected %s\n' \
                    "${actual_ref}" "${ROCSHMEM4PY_REF}" >&2
                return 1
            fi
        fi
        return
    fi

    if [[ -e "${ROCSHMEM4PY_REPO_DIR}" ]]; then
        printf 'ROCSHMEM4PY_REPO_DIR exists but does not contain python/rocshmem: %s\n' \
            "${ROCSHMEM4PY_REPO_DIR}" >&2
        return 1
    fi

    git init "${ROCSHMEM4PY_REPO_DIR}"
    git -C "${ROCSHMEM4PY_REPO_DIR}" remote add origin "${ROCSHMEM4PY_REPOSITORY}"
    git -C "${ROCSHMEM4PY_REPO_DIR}" sparse-checkout init --cone
    git -C "${ROCSHMEM4PY_REPO_DIR}" sparse-checkout set python/rocshmem
    git -C "${ROCSHMEM4PY_REPO_DIR}" fetch --filter=blob:none --depth=1 origin "${ROCSHMEM4PY_REF}"
    git -C "${ROCSHMEM4PY_REPO_DIR}" checkout --detach FETCH_HEAD
}

# rocshmem4py must load the HIP/HSA runtime that PyTorch uses. For the ROCm
# wheel SDK that is _rocm_sdk_core, installed next to rocshmem4py in
# site-packages; for a system install it is the prefix's own lib directory.
resolve_runtime_lib_dir() {
    local root
    root="$(realpath "$1")"
    if [[ "$(basename "${root}")" == "_rocm_sdk_devel" && -d "$(dirname "${root}")/_rocm_sdk_core/lib" ]]; then
        printf '%s\n' "$(dirname "${root}")/_rocm_sdk_core/lib"
    else
        printf '%s\n' "${root}/lib"
    fi
}

# CMake only reads LDFLAGS on the first configure, so a cache from an earlier
# build would keep linking with its old runtime search path.
reset_stale_cmake_cache() {
    local cache
    for cache in "${ROCSHMEM4PY_SOURCE_DIR}"/build/temp.*/CMakeCache.txt; do
        [[ -f "${cache}" ]] || continue
        if ! grep -qF -- "-Wl,-rpath,${ROCSHMEM4PY_INSTALL_RPATH}" "${cache}"; then
            printf 'Removing CMake cache built without -rpath,%s: %s\n' "${ROCSHMEM4PY_INSTALL_RPATH}" "${cache}"
            rm -f "${cache}"
        fi
    done
}

ROCM_ROOT="$(resolve_rocm_root)"
if [[ "${1:-}" == "--check-sdk" ]]; then
    verify_installed_rocshmem "${ROCM_ROOT}"
    exit
fi
verify_installed_rocshmem "${ROCM_ROOT}"
fetch_rocshmem4py

RUNTIME_LIB_DIR="$(resolve_runtime_lib_dir "${ROCM_ROOT}")"
if [[ -z "${ROCSHMEM4PY_INSTALL_RPATH:-}" ]]; then
    if [[ "$(basename "$(dirname "${RUNTIME_LIB_DIR}")")" == "_rocm_sdk_core" ]]; then
        ROCSHMEM4PY_INSTALL_RPATH="\$ORIGIN/_rocm_sdk_core/lib"
    else
        ROCSHMEM4PY_INSTALL_RPATH="${RUNTIME_LIB_DIR}"
    fi
fi

printf 'Building rocshmem4py from %s at %s\n' "${ROCSHMEM4PY_SOURCE_DIR}" "${ROCSHMEM4PY_REF}"
printf 'Using installed ROCm/rocSHMEM prefix: %s\n' "${ROCM_ROOT}"
printf 'Expecting HIP/HSA runtime from: %s (RPATH %s)\n' "${RUNTIME_LIB_DIR}" "${ROCSHMEM4PY_INSTALL_RPATH}"

export CMAKE_PREFIX_PATH="${ROCM_ROOT}${CMAKE_PREFIX_PATH:+:${CMAKE_PREFIX_PATH}}"
export LD_LIBRARY_PATH="${ROCM_ROOT}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export ROCM_PATH="${ROCM_ROOT}"
export LDFLAGS="${LDFLAGS:+${LDFLAGS} }-Wl,-rpath,${ROCSHMEM4PY_INSTALL_RPATH}"

reset_stale_cmake_cache
python3 -m pip install --verbose "${ROCSHMEM4PY_SOURCE_DIR}"

env -u LD_LIBRARY_PATH ROCSHMEM4PY_RUNTIME_LIB_DIR="${RUNTIME_LIB_DIR}" python3 - <<'PY'
import os
from pathlib import Path

import rocshmem4py

runtime_lib_dir = Path(os.environ["ROCSHMEM4PY_RUNTIME_LIB_DIR"])
loaded = Path("/proc/self/maps").read_text().splitlines()

for library in ("libamdhip64.so.7", "libhsa-runtime64.so.1"):
    expected = (runtime_lib_dir / library).resolve()
    paths = {
        Path(line.rsplit(maxsplit=1)[-1]).resolve()
        for line in loaded
        if library in line and line.rsplit(maxsplit=1)[-1].startswith("/")
    }
    if not paths:
        raise RuntimeError(f"{library} was not loaded by rocshmem4py")
    wrong_paths = [path for path in paths if path != expected]
    if wrong_paths:
        raise RuntimeError(
            f"{library} did not resolve from {runtime_lib_dir} (expected {expected}): "
            + ", ".join(str(path) for path in wrong_paths)
        )
    print(f"{library} resolved from {expected}")

print(f"installed rocshmem4py {rocshmem4py.__version__}")
print(f"linked rocSHMEM {rocshmem4py.__rocshmem_version__}")
PY
