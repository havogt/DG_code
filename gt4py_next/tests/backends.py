import pytest
from gt4py.next.program_processors.runners.dace import run_dace_cpu, run_dace_gpu


def cupy_finds_a_device():
    try:
        import cupy

        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


on_all_backends = pytest.mark.parametrize(
    "backend",
    [
        pytest.param(None, id="embedded"),
        pytest.param(run_dace_cpu, id="dace"),
        pytest.param(
            run_dace_gpu,
            id="dace_gpu",
            marks=[
                pytest.mark.gpu,
                pytest.mark.skipif(not cupy_finds_a_device(), reason="no GPU with cupy"),
            ],
        ),
    ],
)
