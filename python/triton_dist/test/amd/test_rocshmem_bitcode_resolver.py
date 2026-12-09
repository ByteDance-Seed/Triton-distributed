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

from pathlib import Path

import pytest

from triton_dist.utils import (
    _get_rocshmem_libdevice,
    _strip_arch_features,
    get_rocm_root,
    get_rocshmem_installed_bitcode_path,
)


@pytest.fixture(autouse=True)
def clear_resolver_caches():
    get_rocm_root.cache_clear()
    get_rocshmem_installed_bitcode_path.cache_clear()
    yield
    get_rocm_root.cache_clear()
    get_rocshmem_installed_bitcode_path.cache_clear()


def test_strip_arch_features():
    assert _strip_arch_features("gfx942") == "gfx942"
    assert _strip_arch_features("gfx942:sramecc+:xnack-") == "gfx942"


def test_rocm_path_has_priority(monkeypatch, tmp_path):
    monkeypatch.setenv("ROCM_PATH", str(tmp_path))
    monkeypatch.setenv("ROCM_HOME", str(tmp_path / "ignored"))
    assert get_rocm_root() == tmp_path.resolve()


def test_repeated_resolve_does_not_restart_rocm_sdk(monkeypatch, tmp_path):
    bitcode_dir = tmp_path / "lib"
    bitcode_dir.mkdir()
    bitcode = bitcode_dir / "librocshmem_device_gfx942.bc"
    bitcode.write_bytes(b"bitcode")
    calls = []

    monkeypatch.delenv("ROCM_PATH", raising=False)
    monkeypatch.delenv("ROCM_HOME", raising=False)
    monkeypatch.setattr(
        "triton_dist.utils.shutil.which",
        lambda command: "/mock/rocm-sdk" if command == "rocm-sdk" else None,
    )

    def fake_check_output(command, text):
        calls.append(tuple(command))
        return str(tmp_path)

    monkeypatch.setattr("triton_dist.utils.subprocess.check_output", fake_check_output)

    assert get_rocshmem_installed_bitcode_path("gfx942") == bitcode
    assert get_rocshmem_installed_bitcode_path("gfx942") == bitcode
    assert calls == [("/mock/rocm-sdk", "path", "--root")]


@pytest.mark.parametrize("relative_dir", (Path("lib"), Path("lib/rocshmem/device")))
def test_installed_bitcode_layouts_and_feature_suffix(tmp_path, relative_dir):
    bitcode_dir = tmp_path / relative_dir
    bitcode_dir.mkdir(parents=True)
    bitcode = bitcode_dir / "librocshmem_device_gfx942.bc"
    bitcode.write_bytes(b"bitcode")

    assert get_rocshmem_installed_bitcode_path("gfx942:sramecc+:xnack-", rocm_root=tmp_path) == bitcode


def test_missing_installed_bitcode_is_actionable(tmp_path):
    with pytest.raises(FileNotFoundError, match="rocm-sdk init"):
        get_rocshmem_installed_bitcode_path("gfx942", rocm_root=tmp_path)


def test_explicit_override(monkeypatch, tmp_path):
    bitcode = tmp_path / "custom.bc"
    bitcode.write_bytes(b"bitcode")
    monkeypatch.setenv("ROCSHMEM_DEVICE_BC_PATH", str(bitcode))

    assert _get_rocshmem_libdevice(arch="gfx942", rocm_root=tmp_path) == bitcode.resolve()


def test_missing_explicit_override_does_not_fall_back(monkeypatch, tmp_path):
    missing = tmp_path / "missing.bc"
    installed = tmp_path / "lib" / "librocshmem_device_gfx942.bc"
    installed.parent.mkdir()
    installed.write_bytes(b"bitcode")
    monkeypatch.setenv("ROCSHMEM_DEVICE_BC_PATH", str(missing))

    with pytest.raises(FileNotFoundError, match="ROCSHMEM_DEVICE_BC_PATH"):
        _get_rocshmem_libdevice(arch="gfx942", rocm_root=tmp_path)
