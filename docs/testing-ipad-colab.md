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

The code of the `unigpu/unigpu` project of gitlab.xlim.fr is private: the
steps marked *private repository* need an account of gitlab.xlim.fr that is
a member of the project. The procedures use the default branch of the
repository. For Windows, macOS, Linux and Chromebooks, see
[INSTALL.md](../INSTALL.md).

---

## 1. iPad: get the code

unigpu is written in **pure Python**: there is nothing to compile or to
install. The `unigpu` folder just has to sit next to the script or the
notebook.

1. In Safari, open `gitlab.xlim.fr/unigpu/unigpu` (*private repository*:
   signed in to gitlab.xlim.fr), then **Code → Download source code → zip**:
   the ZIP holds the default branch.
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

**Install unigpu** in the terminal: it is pure Python, so pip installs it,
choosing the version compatible with Python 3.9. With rubicon-objc, also
pure Python, for Metal:

```bash
pip install "unigpu[metal-rubicon]"
```

**Get the examples**: in Safari, download
[`examples.zip`](https://unigpu.pages.xlim.fr/unigpu/examples.zip) from the documentation site, then tap
it in the **Files** app to unzip it. In Code App's explorer, tap the
open-folder icon and choose the `examples` folder. Put it in *On My iPad* or
in iCloud Drive: Code App only opens the other storage services file by
file.

**Run**, in the terminal, which opens in the workspace folder:

```bash
python -c "import unigpu; unigpu.detect()"   # detection
python -m unigpu.selftest all                # self-test on every device
python 03_matrix_multiplication.py sim        # an example, on the simulator
```

**Metal (the iPad's GPU)**: rubicon-objc needs the `ctypes` module, present
in Code App as in Carnets. If a `metal:0` platform appears in the detection,
Metal works. Otherwise, the `metal` line of "Unavailable backends" gives the
reason (see the end of section 3). The simulator works in any case.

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
everything. It installs unigpu with pip, detects the hardware, launches a
first CUDA kernel, enables OpenCL on the NVIDIA GPU, runs the self-test on
every device, then the examples, which it fetches from the documentation
site.

1. **Open the notebook in Colab**: download
   [`colab_gpu.ipynb`](../notebooks/colab_gpu.ipynb) from the documentation
   site, then, in Colab, *File → Upload notebook*.
2. **GPU**: *Runtime → Change runtime type → GPU T4*.
3. *Runtime → Run all*. If Colab offers to restart the session after the
   installation, accept, then resume at the cell after the installation.

Expected results:

* `gpu.detect()` shows the `cuda:0` platform (Tesla T4). If the NVIDIA ICD
  could be enabled, the T4 also appears in an "NVIDIA CUDA" OpenCL platform.
* The self-test ends, for each device, with a line such as
  `11/11 checks passed on Tesla T4`.

**Every example and performance measurements**: open
[`examples.ipynb`](../notebooks/examples.ipynb) the same way, with a T4 GPU.
It installs unigpu and fetches the examples itself. It runs each example,
then measures it for growing sizes, with tables and charts. Finally, it
compares CUDA, OpenCL and the simulator on the same GPU.

Good to know: numba-cuda 0.30 does not work with NumPy ≥ 2.5. The `[cuda]`
installation option therefore requires `numpy<2.5`.

## 7. What to send back

* **iPad**: everything `autotest.py` prints (or the `ipad.ipynb` notebook).
  With Code App, the detection and the self-test, and the result of the
  NumPy check (section 4).
* **Colab**: the output of `gpu.detect()` and of the self-test.

On failure, the self-test prints the error message of each check. For
Metal, the compiler's error comes with the generated code, line by line:
this information is usually enough to fix the problem.

## Known limits of Metal (Mac and iPad)

* no `float64`: use `float32` (the translator says so);
* no `print()` in Metal kernels (use the simulator to debug);
* at most 31 buffers per kernel, each array counting as 1 + ndim.
