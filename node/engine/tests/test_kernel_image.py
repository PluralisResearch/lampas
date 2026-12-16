"""Which kernel image of torch's build runs torch's kernels on a GPU (QREPORT-1), the rule a stage refuses a GPU by.

The architectures are those the lock's torch 2.14.1+cu130 carries, as `torch.cuda.get_arch_list()` prints them on an
RTX 4090: `sm_75 sm_80 sm_86 sm_90 sm_100 sm_120`, no `sm_89` and no PTX. CUDA runs an image built for compute
capability X.Y on a device of capability X.Z when Z is at least Y, an arch-specific `sm_XYa` image on X.Y alone, and
PTX only after the driver compiles it.
"""

import pytest

from pluralis.engine.composition_root import kernel_image

BUILT = ("sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120")


@pytest.mark.unit
@pytest.mark.assertion("QREPORT-1")
@pytest.mark.parametrize(
    ("capability", "arch_list", "expected"),
    [
        pytest.param((8, 9), BUILT, "sm_86", id="an-rtx-4090-runs-the-sm_86-image"),
        pytest.param((12, 0), BUILT, "sm_120", id="an-rtx-pro-6000-runs-its-own-image"),
        pytest.param((9, 0), BUILT, "sm_90", id="an-h100-runs-its-own-image"),
        pytest.param((8, 0), ("sm_86", "sm_90"), None, id="an-sm_86-image-does-not-run-on-8.0"),
        pytest.param((7, 0), BUILT, None, id="a-gpu-older-than-every-image"),
        pytest.param((9, 0), ("sm_90a",), "sm_90a", id="an-arch-specific-image-runs-on-its-capability"),
        pytest.param((10, 3), ("sm_100a", "sm_120"), None, id="an-arch-specific-image-runs-nowhere-else"),
        pytest.param((8, 9), ("compute_80",), None, id="ptx-alone-is-refused"),
    ],
)
def test_a_gpu_runs_only_an_image_of_its_major_version_and_no_newer_minor(capability, arch_list, expected):
    """The image torch runs on a GPU is the newest one of its major version and a minor version at most its own, an
    arch-specific one only at its own capability, and none when the build carries only PTX. A rule that took any image
    of the major version would start an 8.0 card on sm_86 code that fails at its first launch, one that took any
    arch-specific image would do the same on 10.3, and one that took PTX would serve code that the driver compiles at
    the first frame and no test ran."""
    assert kernel_image(capability, arch_list) == expected
