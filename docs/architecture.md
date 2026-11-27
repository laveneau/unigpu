# Architecture of unigpu

This document describes the organization of the code, the path of a kernel
launch, and how the SOLID and DRY principles are applied. It is also a guide
to **extend** unigpu: add a backend or a primitive.

## Overview

```
                        student's code
          @gpu.jit, gpu.to_device, kernel[grid, block](...)
                               │
          ┌────────────────────┴─────────────────────┐
          │  unigpu.api, unigpu.dispatcher           │  public facade (numba-cuda API)
          └────────────────────┬─────────────────────┘
                               │ depends on abstractions
          ┌────────────────────┴─────────────────────┐
          │  unigpu.core                             │  abstractions and services
          │  Platform, Device, Driver, Buffer,       │
          │  DeviceArray, Stream, Event, Session,    │
          │  LaunchConfig, prepare_arguments         │
          └───────┬───────────────────────┬──────────┘
                  │ implemented by        │
   ┌──────────────┴──────────┐   ┌────────┴──────────────────────────────┐
   │ backends/numba_backend  │   │ backends/translated (template method) │
   │   CUDA  (numba.cuda)    │   │   ├── opencl (PyOpenCL)               │
   │   HIP   (numba.hip)     │   │   └── metal  (PyObjC, rubicon-objc…)  │
   └─────────────────────────┘   └────────┬──────────────────────────────┘
   ┌─────────────────────────┐            │ uses
   │ backends/sim            │   ┌────────┴──────────────────────────────┐
   │   Python simulator      │   │ unigpu.compiler: Python → OpenCL C     │
   └────────┬────────────────┘   │                  and Metal (dialects)  │
            │ runs               └───────────────────────────────────────┘
   ┌────────┴────────────────┐
   │ unigpu.lang             │  kernel language: threadIdx, syncthreads,
   │  (primitives + runtime) │  shared.array, atomic... (numba.cuda names)
   └─────────────────────────┘
```

| Package            | Role                                                                 |
|--------------------|----------------------------------------------------------------------|
| `unigpu.lang`      | Primitives usable in a kernel. They delegate to a `KernelRuntime`.   |
| `unigpu.core`      | Hardware-independent abstractions: platforms, drivers, memory, streams. |
| `unigpu.compiler`  | Translation of a subset of Python to OpenCL C / Metal.               |
| `unigpu.backends`  | Concrete implementations: CUDA, HIP, Metal, OpenCL, simulator.       |
| `unigpu.dispatcher`| `@jit`, configured kernels, `forall`.                                |
| `unigpu.api`       | Public host-side functions (`to_device`, `stream`, `select_device`...). |
| `unigpu.selftest`  | Self-test of the common core on a device, without pytest (iPad, Colab). |
| `unigpu.benchmark` | Benchmarks: durations of the kernel (events), of the transfers and of NumPy by size; table, summary, chart. |

## Path of a launch

`kernel[grid, block, stream, nbytes](a, b)`:

1. `Kernel.__getitem__` creates a validated `LaunchConfig` (`core/launch.py`).
2. `ConfiguredKernel.__call__`:
   * gets the driver of the current device (`Session.driver()`);
   * checks the configuration against the device's limits;
   * prepares the arguments (`core/arguments.py`): automatic transfer of
     NumPy arrays (with a performance warning, as numba does);
   * checks the declared signatures (`@jit("void(float32[:])")`);
   * calls `driver.launch(...)`, then copies the NumPy arrays back.
3. The driver runs:
   * **CUDA / HIP**: `KernelRebinder` replaces `unigpu` by `numba.cuda` (or
     `numba.hip`) in the kernel's globals, then numba compiles. numba only
     types `threadIdx`, `shared`, `atomic`... as attributes of its module:
     imported on their own, they are rewritten as `cuda.shared`... in the
     source. Beforehand, the features that numba-hip lacks are detected
     (`Limitations`);
   * **OpenCL / Metal**: `TranslatingDriver.launch` (template method)
     determines the types, translates and compiles once (cache), binds the
     arguments according to the ABI, then delegates the submission
     (`_enqueue`);
   * **simulator**: `GridExecutor` runs the kernel in Python, block by block.
     Without barriers, the threads run one after the other. With barriers,
     the kernel is rewritten as a generator (`sim/cooperative.py`): each
     `syncthreads()` becomes a `yield`, and the threads advance together from
     barrier to barrier, without system threads. As a last resort (source not
     found), one Python thread is created per GPU thread.

## The translator

```
FunctionSource ──► FunctionTranslator ──► passes until the types reach a fixed point
 (source, AST,        │                         │
  environment)        ├── StatementTranslator ──┤ statements → CodeWriter
                      ├── ExpressionTranslator ─┤ expressions → Expr/ArrayValue/...
                      │     ├── OperatorLowering   (Python semantics of //, %, **)
                      │     └── IntrinsicRegistry  (primitives, math, built-in functions)
                      └── Scope                    (typed variables, arrays)
ProgramBuilder ──► specialized device functions, constants, helper functions
               ──► Dialect (OpenCLDialect / MetalDialect): syntax of the target language
               ──► TranslatedProgram(source, name, ABI slots)
```

* **Type inference**: a function is translated several times until no type
  changes (`s = 0` then `s += a[i]` gives a float). Literals are "weak":
  they take the type of the other operand.
* **ABI** (`compiler/interface.py`): the translator describes each C
  parameter (buffer, dimension, scalar, dynamic shared memory) with a
  `ParamSlot`. The drivers read this description instead of reproducing the
  calling convention.

## SOLID principles

| Principle | How it is applied |
|-----------|-------------------|
| **S**ingle responsibility | One module = one responsibility: `source.py` (reading the code), `scope.py` (symbols), `operators.py` (operators), `statements.py`, `expressions.py`, `program.py` (assembly), `report.py` (output of `detect()`), `arguments.py` (automatic transfers)... |
| **O**pen/closed | Primitives are `Intrinsic` objects registered in an `IntrinsicRegistry`: new ones are added without modifying the translator. Backends are `PlatformProvider`s added to a list (`backends/__init__.py`). The execution strategies of the simulator (`SequentialBlock`, `ThreadedBlock`) are interchangeable. |
| **L**iskov substitution | Every driver honours the `Driver` contract: the functional tests run exactly the same code on the simulator, OpenCL and CUDA. `OpenCLDialect` and `MetalDialect` can replace each other wherever a `Dialect` is expected. |
| **I**nterface segregation | The driver is made of `MemoryManager`, `StreamManager` and `KernelExecutor`; `DeviceArray` only depends on `Buffer`; the compiler only sees `py_func` of a kernel (`KernelSpec` protocol). |
| **D**ependency inversion | The primitives (`lang`) depend on the `KernelRuntime` abstraction, not on the simulator. The session receives its `PlatformRegistry`; the providers receive their import function (`loader`), which makes it possible to test Metal without a Mac and HIP without an AMD GPU (`tests/fakes`). |

## DRY: what is written only once

* the **semantics of atomics** (`lang/stubs.py`, `ATOMIC_UPDATES` table) for
  the simulator, and the **compare-and-swap loop** (`Dialect.atomic_update_helper`)
  for every emulated operation in OpenCL and Metal;
* the **calling convention** of translated kernels (`ParamSlot`);
* the **launch algorithm** of the translated backends (`TranslatingDriver.launch`);
* the **validation** of a configuration (`LaunchConfig.check`) and of the
  signatures (`ConfiguredKernel`), shared by every backend;
* the **index formulas** (`Dialect.global_index`, `linear_thread_index`);
* the **messages without arguments** sent to Objective-C (`objc_send`), which
  work whether the bridge presents them as methods or as properties;
* the **inspection of the bytecode** of kernels (`core/code.py`: names used,
  device functions called), shared by the simulator (barriers) and the numba
  backends (primitives to rewrite, limitations of numba-hip);
* the **rebuilding of a rewritten kernel** (`FunctionSource.rebuild`), used by
  the cooperative simulator and by the CUDA/HIP rebinder;
* the **largest buffer** of a driver (`Device.check_allocation`, OpenCL and Metal);
* the **API documentation** (`docs/api.md`), generated from the docstrings.

## Extending unigpu

### Add a primitive to the translator

```python
from unigpu.compiler.intrinsics import Intrinsic, default_registry
from unigpu.compiler.values import Expr
from unigpu.compiler import types as T

class Rsqrt(Intrinsic):
    def lower(self, site):
        site.expect_arity(1)
        (x,) = site.scalars()
        return Expr(f"rsqrt({x.code})", x.ty)

default_registry().register(my_rsqrt_function, Rsqrt())
```

### Add a backend

1. Write a `PlatformProvider` (discovery), a `Platform`, a `Device` whose
   `create_driver()` returns a `Driver`.
2. For a C-like language, derive `TranslatingDriver` and implement `_build`
   (compilation) and `_enqueue` (submission); write a `Dialect`.
3. Add the provider to `backends/default_providers()`.
4. The functional tests (`tests/functional`) automatically run on the new
   device.

## Tests

| Folder              | Contents |
|---------------------|----------|
| `tests/unit`        | One file per module: types, dialects, operators, statements, primitives, registry, session, memory, streams, simulator, OpenCL, Metal (fake PyObjC and rubicon-objc), numba (numba's simulator and fake modules), benchmarks. |
| `tests/functional`  | The kernels of the course, run on **every** detected device; student-side errors; discovery; examples and their benchmarks; notebooks; `clang` check of the generated OpenCL C and Metal code. |
| `tests/fakes`       | Test doubles: fake platforms, fake `Metal` module and its ctypes skin (rubicon-objc, objc_util), stand-in `<metal_stdlib>` header. |
| `tests/tools`       | `check_cuda_ptx.py`: every kernel of the project (tests, self-test, examples, benchmarks) compiled to PTX by numba-cuda's real compiler, without a GPU; `check_hip_codeobj.py`: the same kernels compiled to AMD GPU code objects by numba-hip and COMGR (Linux with ROCm, no GPU). |

```bash
pytest --cov=unigpu        # 100 % of the lines covered
```
