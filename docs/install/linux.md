# Installing unigpu on Linux

| Hardware | Backends |
|----------|----------|
| no GPU | `sim`; `opencl` on every core of the CPU (POCL) |
| NVIDIA GPU | `cuda`; `opencl` on the same GPU |
| AMD GPU | `hip` (ROCm); `opencl` on the same GPU |
| Intel GPU, integrated or Arc | `opencl` |

The general steps are explained in [INSTALL.md](../../INSTALL.md). The
commands below are for Debian and Ubuntu; for Fedora, replace
`sudo apt install` by `sudo dnf install`.

## 1. Python and git

```bash
sudo apt install python3 python3-venv python3-pip git
python3 --version        # 3.10 or newer
```

Ubuntu 22.04 provides Python 3.10, Ubuntu 24.04 Python 3.12, Debian 12
Python 3.11: all of them work.

## 2. Code and virtual environment

```bash
git clone https://github.com/laveneau/unigpu.git
cd unigpu
python3 -m venv .venv
source .venv/bin/activate          # again in every new terminal
python -m pip install --upgrade pip
pip install -e .                   # the simulator: enough to start
```

Without git: see
[INSTALL.md](../../INSTALL.md#2-get-the-code).

## 3. Your hardware

### No GPU

```bash
pip install -e ".[opencl-cpu]"     # POCL: OpenCL on every core of the CPU
```

POCL is distributed by pip for x86-64 processors only (`uname -m` prints
`x86_64`). On an ARM machine (`aarch64`: Raspberry Pi, ARM Chromebook or
server), install the POCL of the distribution instead:

```bash
sudo apt install pocl-opencl-icd
pip install -e ".[opencl]"
```

### NVIDIA GPU

1. Install the NVIDIA driver of the distribution (on Ubuntu:
    `sudo ubuntu-drivers install`), then restart. `nvidia-smi` must show the
    GPU and, at the top right, `CUDA Version: 12.0` or newer.
2. Install the CUDA backend:

    ```bash
    pip install -e ".[cuda]"
    ```

    numba-cuda brings the CUDA libraries it needs: there is no CUDA toolkit
    to install. If `nvidia-smi` shows `CUDA Version: 13.0` or newer, the
    `cuda13` option installs those of CUDA 13 instead:
    `pip install -e ".[cuda13]"`. CUDA 13 needs a GPU from the Turing
    generation (GeForce 16 and RTX 20) or newer.

3. Optionally, OpenCL on the same GPU (to compare the backends):

    ```bash
    pip install -e ".[opencl]"
    ```

    The driver provides the OpenCL library (`libnvidia-opencl.so.1`). If no
    "NVIDIA CUDA" OpenCL platform appears, declare it:

    ```bash
    sudo mkdir -p /etc/OpenCL/vendors
    echo libnvidia-opencl.so.1 | sudo tee /etc/OpenCL/vendors/nvidia.icd
    ```

### AMD GPU

1. Install ROCm by following [AMD's guide](https://rocm.docs.amd.com/) (on
    Ubuntu, with `amdgpu-install`). Then give yourself access to the GPU, and
    log out and back in:

    ```bash
    sudo usermod -a -G render,video $LOGNAME
    ```

    `rocminfo` must list the GPU (a `gfx...` name).

2. The HIP backend, compiled by numba-hip:

    ```bash
    pip install -e ".[hip]"
    ```

    numba-hip requires numba < 0.64: give it its own virtual environment if
    another one uses the `cuda` option. It does not provide atomics on arrays,
    dynamic shared memory, `print()` in a kernel nor `float16`; unigpu says so.

    The Python bindings of ROCm must have the version of the installed ROCm
    (`ls /opt/rocm*`). On PyPI, `rocm-bindings-hip` and `rocm-bindings-compiler`
    only exist for ROCm 10.0 (December 2026), the version with which the CI
    compiles the kernels. Older versions of ROCm have not been tried.

    To try the backend on the GPU, from a copy of the repository:

    ```bash
    pip install -e ".[test,hip]"
    python -m unigpu.selftest hip
    UNIGPU_TEST_CUDA=real pytest tests/functional -k "hip:0:0"
    ```

    Because of the limitations above, **8 checks out of 11** must pass in the
    self-test: both `atomic.add` checks and the one on dynamic shared memory
    fail. For the same reason, 10 tests fail, with
    `numba-hip does not support...` in their message: the benchmarks of both
    histograms and of the smoothing, the histograms, the four tests of the
    atomics, dynamic shared memory, and the self-test. Any other failure is a
    problem to report. This list comes from numba's simulator, in the place of
    numba-hip: it remains to be confirmed on an AMD GPU. Without
    `UNIGPU_TEST_CUDA=real`, the tests enable numba's simulator, numba-hip
    refuses to start, and **the AMD GPU is not tested**.

3. OpenCL on the same GPU, which also supports these features: install
    ROCm's OpenCL runtime (`amdgpu-install --usecase=opencl`), then:

    ```bash
    pip install -e ".[opencl]"
    ```

Without ROCm, for instance for integrated Radeon graphics, Mesa's OpenCL
driver can be used: `sudo apt install mesa-opencl-icd`, then run the
programs with `RUSTICL_ENABLE=radeonsi`.

### Intel GPU

```bash
sudo apt install intel-opencl-icd    # Fedora: sudo dnf install intel-compute-runtime
pip install -e ".[opencl]"
```

Many Intel GPUs have no double precision. unigpu then treats Python floats
as `float32`, and `00_discovery.py` shows `float64: no`. Mesa's OpenCL driver
works too: `mesa-opencl-icd`, with `RUSTICL_ENABLE=iris`.

## 4. Check

```bash
python -m unigpu.selftest all
python examples/00_discovery.py
```

Every device must end with `11/11 checks passed`. Optionally, `clinfo`
(`sudo apt install clinfo`) lists the OpenCL platforms that the system sees,
independently of unigpu.

## Problems

| In "Unavailable backends" or in the error | What to do |
|-------------------------------------------|------------|
| `opencl`: PyOpenCL is not installed | `pip install -e ".[opencl]"` (or `[opencl-cpu]`) |
| `opencl`: no OpenCL driver installed | install the OpenCL driver of the hardware (above); each driver puts a file in `/etc/OpenCL/vendors` |
| `unknown target CPU 'generic'`, when a kernel is compiled by the POCL of pip (seen on an AMD EPYC 9V45) | its LLVM (2022) does not know this processor: `pip uninstall pocl-binary-distribution`, then `sudo apt install pocl-opencl-icd` (tried with POCL 6.0, of Debian 13) |
| `cuda`: numba-cuda is not installed | `pip install -e ".[cuda]"`, in the activated environment |
| `cuda`: CUDA unusable, or no GPU detected by the driver | `nvidia-smi` must work: driver missing or too old, or restart needed |
| `hip`: numba-hip is not installed | `pip install -e ".[hip]"`, on a machine with ROCm |
| `hip`: ROCm unusable | `rocminfo` must list the GPU; check the `render` and `video` groups |
| `pip` refuses to install outside an environment (*externally-managed-environment*) | activate the virtual environment first (`source .venv/bin/activate`) |
