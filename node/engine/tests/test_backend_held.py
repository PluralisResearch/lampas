"""The device memory a stage's backend declares beyond its tensors (HELD-1), in the unit lane: one stream's cuBLAS
workspace read from CUBLAS_WORKSPACE_CONFIG as torch reads it, the declaration for each device type and mode, derived
by hand, a device type no backend runs on refused, and the CUDA context a card's run measured, refused for a card no
run measured. The gpu lane holds a real backend to the declaration (`gpu/test_streams.py`)."""

import pytest

from pluralis.engine.backends.memory import (
    UnknownDeviceTypeError,
    WorkspaceConfigError,
    backend_bytes,
    cublas_workspace_bytes,
)
from pluralis.engine.plugins.contexts import UnmeasuredContextError, measured_context
from pluralis.engine.plugins.deepseek_v4.config import FLASH_0731_ID


@pytest.mark.unit
@pytest.mark.assertion("HELD-1")
@pytest.mark.parametrize(
    ("config", "expected"),
    [
        # why: the gpu lane's value, 8 buffers of 4,096 KiB
        pytest.param(":4096:8", 33_554_432, id="the-gpu-lanes-eight-buffers-of-4-mib"),
        # why: torch's default before Hopper, 2 buffers of 4,096 KiB and 8 of 16 KiB, 8,388,608 + 131,072 bytes
        pytest.param(":4096:2:16:8", 8_519_680, id="two-pairs-summed"),
    ],
)
def test_a_streams_workspace_is_every_buffer_of_its_config(config, expected):
    """One stream's workspace is the sum of every `:SIZE:COUNT` pair's COUNT buffers of SIZE KiB. A parse that took
    only the first pair, read SIZE in bytes or MiB, or left COUNT out would size every stage's budget wrong by the
    same factor on each of its streams."""
    assert cublas_workspace_bytes(config) == expected


@pytest.mark.unit
@pytest.mark.assertion("HELD-1")
@pytest.mark.parametrize(
    ("device_type", "side_streams", "expected"),
    [
        # why: 2 threads (the loader and the worker) x 6 streams (default, 2 work, capture, 2 chain) x 33,554,432 bytes
        pytest.param("cuda", True, 402_653_184, id="cuda-with-graphs-two-threads-on-six-streams"),
        # why: 2 threads x 3 streams (default, 2 work) x 33,554,432 bytes
        pytest.param("cuda", False, 201_326_592, id="cuda-without-graphs-two-threads-on-three-streams"),
        pytest.param("cpu", False, 0, id="cpu-no-workspace"),
    ],
)
def test_a_backend_declares_a_workspace_for_every_thread_and_stream_that_can_run_a_product(
    device_type, side_streams, expected
):
    """The declaration counts one workspace for each thread that runs a stage's matrix products on each stream it may
    run them on, and nothing on the CPU. A count that left out the second thread, the capture stream or the chain
    streams would budget a stage below what its process holds, and it would run out of memory on its card; one that
    counted a stream no product runs on, or CUDA streams on the CPU, would refuse a stage memory it has."""
    assert backend_bytes(device_type, side_streams=side_streams, workspace_config=":4096:8") == expected


@pytest.mark.unit
@pytest.mark.assertion("HELD-1")
@pytest.mark.parametrize(
    ("call", "error", "match"),
    [
        pytest.param(
            lambda: cublas_workspace_bytes("4096:8"),
            WorkspaceConfigError,
            r"CUBLAS_WORKSPACE_CONFIG='4096:8' holds no :SIZE:COUNT pair",
            id="a-config-torch-reads-as-its-default",
        ),
        pytest.param(
            lambda: backend_bytes("mps", side_streams=False, workspace_config=":4096:8"),
            UnknownDeviceTypeError,
            r"no stage backend runs on 'mps'",
            id="a-device-type-no-backend-runs-on",
        ),
        pytest.param(
            lambda: measured_context("NVIDIA GeForce RTX 3060", FLASH_0731_ID),
            UnmeasuredContextError,
            r"no run measured the CUDA context of .* on NVIDIA GeForce RTX 3060",
            id="a-card-no-run-measured",
        ),
    ],
)
def test_what_has_no_measured_or_declared_size_is_refused_by_name(call, error, match):
    """A workspace config torch would read as its own default, a device type no backend runs on, and a card whose
    context no run measured are each refused by name; sizing any of them as zero would leave real memory out of a
    stage's budget, and the stage would run out of memory on its card."""
    with pytest.raises(error, match=match):
        call()
