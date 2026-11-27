# Testing unigpu on an iPad (M4) and on Google Colab

## In short

| Where                                           | What runs                           | Hardware used           | Status |
|-------------------------------------------------|-------------------------------------|-------------------------|---------------------------------------|
| iPad, **Carnets, Juno**                         | Metal (through rubicon-objc) + simulator | Apple M4 GPU       | **works** (Carnets) |
| iPad, **Code App** (thebaselab)                 | Metal (through rubicon-objc) + simulator | Apple M4 GPU       | **works** |
| iPad, **Pythonista**                            | Metal (through `objc_util`) + simulator | Apple M4 GPU        | not tried yet |
| iPad, **Pyto, a-Shell**                         | Metal (through rubicon-objc) + simulator | Apple M4 GPU       | not tried yet |
| iPad, WebAssembly apps (Pyodios...)             | simulator only                      | CPU                     | no Metal (no access to Objective-C) |
| iPad → Safari → **Google Colab**                | CUDA (+ OpenCL on the NVIDIA GPU)   | NVIDIA GPU (T4...)      | notebooks provided, to run |
| iPad → Safari → **GitHub Codespaces**           | simulator + OpenCL on the CPU, every test | CPU (Linux)       | — |

The steps marked *private repository* are only needed while the
`laveneau/Numba-GPU` repository is private for you (private, or restricted to
an organization): skip them once it is public. The procedures use the default
branch of the repository. For Windows, macOS, Linux and Chromebooks, see
[INSTALL.md](../INSTALL.md).

---

## 1. iPad: get the code

unigpu is written in **pure Python**: there is nothing to compile or to
install. The `unigpu` folder just has to sit next to the script or the
notebook.

1. In Safari, open `github.com/laveneau/Numba-GPU` (*private repository*:
   signed in to GitHub), then **Code → Download ZIP**: the ZIP holds the
   default branch.
2. In the **Files** app, tap the ZIP (*Downloads* folder) to unzip it.
3. Move the folder into the space of the Python app: *Pythonista 3*,
   *Pyto*, *a-Shell*, *Carnets*... (*On My iPad* tab). To update, delete the
   old folder first: a new download is otherwise renamed instead of
   replacing it.

Requirements: Python ≥ 3.9 and NumPy ≥ 1.19 (tested from 1.19 to 2.x). These
apps include NumPy, but their versions vary: check with
`import sys, numpy; print(sys.version, numpy.__version__)`.

The scripts run without installation: `autotest.py` from the root of the
folder, and the examples (`examples/...`) from anywhere, since they add this
folder to the import path themselves. The first line of `gpu.detect()` gives
the version of unigpu (for instance `(unigpu 0.3.0)`): it tells you whether
the latest copy of the code is the one running.

## 2. iPad with Pythonista: Metal without installing anything

Pythonista provides `objc_util`, the bridge to Objective-C that unigpu can
use to drive Metal.

1. Open `autotest.py`, at the root of the folder, then tap ▶.
2. Expected result:
   * in the report of `detect()`, a line
     `Platform metal:0 — Apple Metal (Apple) via objc_util (Pythonista)` and
     the GPU of the iPad;
   * then, for the Apple GPU as for the simulator, a list of `[OK  ]` checks
     ending with `11/11 checks passed`.
3. For the examples, **long-press ▶ → Run with arguments**, for instance
   `examples/03_matrix_multiplication.py` with the argument `metal`.

## 3. iPad with Pyto, a-Shell, Carnets or Juno: Metal through rubicon-objc

These apps do not have `objc_util`. unigpu then goes through
[rubicon-objc](https://github.com/beeware/rubicon-objc), BeeWare's
pure-Python bridge to Objective-C, which works on iPadOS.

* installation: `pip install rubicon-objc`, or `%pip install rubicon-objc`
  in a notebook;
* **a-Shell**: `cd` into the folder, then `python3 autotest.py`;
* **Carnets / Juno**: open `notebooks/ipad.ipynb` and run every cell
  (detection, self-test, timed Metal kernel, generated Metal code). Then,
  `notebooks/examples.ipynb` shows every example and measures it on the
  iPad's GPU for growing sizes (tables and charts).

If rubicon-objc cannot be installed in the app, only the simulator is
detected: the self-test reports it.

If only the simulator is detected, the `metal` line of "Unavailable
backends" gives the reason. Right after `pip install rubicon-objc`, Python
does not always see the folder where pip has just installed the package (it
only discovers it at the next start): unigpu then looks for it in pip's
installation folders itself. One exception: in a notebook where
`gpu.detect()` already ran before the installation, restart the kernel,
because detection happens only once per session.

## 4. iPad with Code App (thebaselab)

[Code App](https://code.thebaselab.com/) ships Python 3.9.2, with which
unigpu works. However, like any iPad app, it cannot install modules that
contain compiled code: **NumPy must be provided by the app**. Check it first
in the terminal (chevron button):

```bash
python -c "import numpy; print(numpy.__version__)"
```

If NumPy is missing, unigpu cannot run in Code App. Use a-Shell, Pyto or
Pythonista instead (sections 2 and 3), or Colab.

**Get the code**, either:

* **with git, in the app** (the `git` command does not exist in Code App's
  terminal, the interface is used instead):
  1. *Private repository* only: *Settings → Version Control →
     Authentication*, your GitHub user name and, as the password, a personal
     access token. The one created for Colab is fine (*Contents: Read-only*
     is enough to clone).
  2. *Source Control* icon of the side bar → *Clone repository* →
     `https://github.com/laveneau/Numba-GPU.git`.
  3. Open the cloned folder as the workspace folder. The default branch is
     checked out directly. To change branch or to update the code, use the
     branch icon at the bottom left.
* **without git**: download the ZIP as in section 1. Then, in Code App's
  explorer, tap the open-folder icon and choose the unzipped folder. Put it
  in *On My iPad* or in iCloud Drive: Code App only opens the other storage
  services file by file.

**Run**: open `autotest.py` and tap ▶ (at the top right), or type in the
terminal, which opens in the workspace folder:

```bash
python autotest.py                         # detection + self-test
python -m unigpu.selftest sim              # self-test of the simulator only
python examples/03_matrix_multiplication.py sim
```

**Metal (the iPad's GPU)**: rubicon-objc is pure Python, hence installable
with `pip install rubicon-objc` (pip chooses the version compatible with
Python 3.9). It needs the `ctypes` module, present in Code App as in
Carnets. Then run `python autotest.py` again: if a `metal:0` platform
appears, Metal works. Otherwise, the `metal` line of "Unavailable backends"
gives the reason (see the end of section 3). The simulator works in any
case.

Code App cannot start subprocesses: the `pytest` suite is not meant for the
iPad. The self-test is its embedded version.

## 5. iPad: the basic version (simulator)

In all these apps, including those based on WebAssembly such as Pyodios,
the simulator works. It needs neither threads nor a compiler:

```python
import unigpu as gpu
gpu.select_device("sim")
```

## 6. Google Colab: NVIDIA GPU (also works from Safari on an iPad)

The [`notebooks/colab_gpu.ipynb`](../notebooks/colab_gpu.ipynb) notebook does
everything. It installs the code, detects the hardware, launches a first
CUDA kernel, enables OpenCL on the NVIDIA GPU, runs the **whole test suite on
the real GPU**, then the examples.

1. *Private repository* only, **GitHub token**: github.com → *Settings →
   Developer settings → Personal access tokens → Fine-grained tokens →
   Generate*. Restrict it to the `Numba-GPU` repository only, with the
   *Contents: Read-only* permission.
2. **Open the notebook in Colab**: *File → Open notebook → GitHub*, then
   choose `laveneau/Numba-GPU`, its default branch and
   `notebooks/colab_gpu.ipynb` (*private repository*: tick *Include private
   repos* and authorize Colab). Another option: upload the notebook file.
3. *Private repository* only, **secret**: 🔑 icon on the left, add
   `GITHUB_TOKEN` (the value of the token) and allow the notebook to access
   it. Without this secret, the notebook clones the repository without a
   token.
4. **GPU**: *Runtime → Change runtime type → GPU T4*.
5. *Runtime → Run all*. If Colab offers to restart the session after the
   installation, accept, then resume at the cell after the installation.

Expected results:
* `gpu.detect()` shows the `cuda:0` platform (Tesla T4). If the NVIDIA ICD
  could be enabled, the T4 also appears in an "NVIDIA CUDA" OpenCL platform.
* The test suite ends with `... passed`. The tests then run on the CUDA GPU
  and, if it is visible, on the OpenCL GPU.

**Every example and performance measurements**: open
`notebooks/examples.ipynb` the same way, with the same secret and a T4 GPU.
It installs what it needs itself. It runs each example, then measures it for
growing sizes, with tables and charts. Finally, it compares CUDA, OpenCL and
the simulator on the same GPU.

Good to know: numba-cuda 0.30 does not work with NumPy ≥ 2.5. The `[cuda]`
installation option therefore requires `numpy<2.5`.

## 7. GitHub Codespaces (from Safari on an iPad): every test without a GPU

On the page of the repository: **Code → Codespaces → Create codespace** on
the branch (there is no GPU: everything else is tested there). Then, in the
terminal:

```bash
pip install -e ".[opencl,test]"     # PyOpenCL ships POCL (OpenCL on the CPU)
pytest -q                           # every test, on the simulator and OpenCL (CPU)
python -m unigpu.selftest all
```

## 8. What to send back

* **iPad**: everything `autotest.py` prints (or the `ipad.ipynb` notebook).
  With Code App, add the result of the NumPy check (section 4).
* **Colab**: the output of `gpu.detect()` and the last 25 lines of `pytest`.

On failure, the self-test prints the error message of each check. For
Metal, the compiler's error comes with the generated code, line by line:
this information is usually enough to fix the problem.

## Known limits of Metal (Mac and iPad)

* no `float64`: use `float32` (the translator says so);
* no `print()` in Metal kernels (use the simulator to debug);
* at most 31 buffers per kernel, each array counting as 1 + ndim.
