# Altx-cpp

This project is the C++ implementation of the [Altx](https://github.com/halmosb/altx) Python package. The functionality of the code should be the same; however, this implementation will use many high-performance computing libraries (OpenMP, MPI, HIP) in C++.

The purpose of this document is to plan the development of the code: before the start of the development the development tools (vim, git, Github CI/CI, Google Tests, CMake, Docker) and libraries (OpenMP, MPI, HIP, HDF5) are defined.

## Contents

- [Goal of the code](#goal-of-the-code) -- the algorithm, and the three properties of it that
  drive everything below
- [Structure of the code](#structure-of-the-code) -- two orthogonal axes, the backend seam, the
  directory layout, the parallel decomposition
- [File formats](#file-formats) -- the ALTX file, normative, a contract with the Python
  implementation
- [Docker](#docker) -- the image matrix, tags, Python policy, editor and profiler setup
- [Pre-commit](#pre-commit) -- what is checked where, and how the documentation rules are enforced
- [Github CI/CD](#github-cicd) -- workflows, what runs when, runner constraints
- [High performance computing libraries](#high-performance-computing-libraries) -- HDF5, OpenMP,
  MPI, HIP, LAPACK/BLAS
- [Argument parser](#argument-parser), [Storing tensors](#storing-tensors),
  [Scalar type](#scalar-type)
- [Numerical policy](#numerical-policy-nan-is-not-a-legal-value) -- NaN is not a legal value
- [CMake](#cmake), [Google Tests](#google-tests)
- [Development stages](#development-stages) -- and what is testable without hardware

### The decisions that everything else follows from

If only a few things are read from this document, these are the ones that constrain the rest:

| Decision | Where |
| --- | --- |
| There are two orthogonal axes (backend, distribution), not three versions | [Structure](#two-orthogonal-axes-not-three-versions) |
| The backend is chosen at **run time**, so both live in one binary | [The backend seam](#the-backend-seam) |
| One HDF5 schema for input, model and output, shared with Python | [File formats](#the-altx-file-normative) |
| Laws are replicated, instances are distributed; no per-class communicator | [Parallel decomposition](#parallel-decomposition) |
| NaN is not a legal value anywhere in the pipeline | [Numerical policy](#numerical-policy-nan-is-not-a-legal-value) |
| The eigensolver is hand-written, not LAPACK, and the GPU backend uses no SOLVER library | [LAPACK, BLAS](#the-eigenproblem-lapack-is-the-wrong-tool-at-this-size) |
| Serial and OpenMP must produce **bitwise identical** output | [OpenMP](#the-same-code-should-also-mean-the-same-numbers) |

## Goal of the code
The code should implement the Altx algorithm by first extracting the laws from the training set, then it should transform the transform set.

Stated precisely, so that the rest of this document has something concrete to refer to. The data
is a set of instances, each holding `m` channels of time series. There are two phases.

**Train.** For each `(r, l, k)` triplet, slide a window of length `r` with step `k` over every
channel of every instance. Each window is sub-sampled with stride `step = (r-1)/(2l-2)` and
embedded into a symmetric `l x l` matrix `S`. The eigenvector belonging to the **smallest
absolute** eigenvalue of `S` is a *law*. The laws are collected into `P`, each tagged with the
class label of the instance it came from. A window whose eigendecomposition fails contributes no
law.

**Transform.** For a test instance, build the same windowed embedding and project it onto every
stored law, giving a matrix `M` per channel. Square it, split the law axis by class, and reduce
each class's block to scalars: a quantile along the law axis, then a statistic along the window
axis. The feature vector has length `len(RLK) * noc * n_methods * m`.

Three properties of this shape drive nearly every decision in this document:

- The train phase is a very large number of **independent, tiny** eigenproblems -- which is why it
  parallelises trivially and why LAPACK is the wrong tool for it.
- The transform phase is a **thin-`k` GEMM followed by a selection**, which is bandwidth-bound and
  whose intermediate result must never be fully materialised.
- The two phases share nothing but `P`, which is **small**. That is what allows the laws to be
  replicated across MPI ranks and the whole load-balancing problem to disappear.

## Structure of the code

### Two orthogonal axes, not three versions

The four runtime images listed under [Docker](#docker) are not four implementations of the
algorithm; they are the cells of a 2x2 matrix over two independent axes:

|                                    | no MPI | MPI            |
| ---------------------------------- | ------ | -------------- |
| **CPU** (serial = OpenMP disabled) | yes    | yes            |
| **GPU** (HIP)                      | yes    | yes (later)    |

1. **Compute backend** -- where the arithmetic happens: CPU or HIP device. OpenMP is *not* a
   backend, it is a compile option inside the CPU backend. The `#pragma omp` directives compile
   to nothing when OpenMP is disabled, so the serial and the OpenMP builds share one source file
   with no `#ifdef`s, as required above.
2. **Distribution** -- how the work is split across processes: none or MPI. This is a
   `Communicator` abstraction whose serial implementation is a no-op returning `rank = 0` and
   `size = 1`. The single-process build therefore executes the *same* code path as the MPI build,
   which means the decomposition logic can be tested without `mpirun`.

There is exactly one implementation of the algorithm. An `#ifdef` that selects between algorithm
variants is a design failure, not a build configuration.

### The backend seam

The algorithm has three compute-heavy stages, and these are the virtual boundaries:

| Stage                                          | Work                                              | Cost centre           |
| ---------------------------------------------- | ------------------------------------------------- | --------------------- |
| `extractLaws(train, rlk, windows) -> laws`     | many tiny `l x l` symmetric eigenproblems         | training bottleneck   |
| `project(data, instance, laws) -> M`           | one GEMM per channel                              | transform bottleneck  |
| `extractFeatures(M, classes, methods) -> f`    | square, quantile over the law axis, the statistic | selection over a long axis |

The backend is selected at **runtime** (`--device cpu|gpu`) through an abstract `Backend`
interface with those three methods. The virtual boundary is crossed once per
*(rlk triplet, instance)* -- a few thousand times per run, with millions of floating point
operations behind each call -- so the dispatch cost is unmeasurable. In exchange there is a single
binary per image, the CLI mirrors the `device` parameter of the Python implementation, and an
integration test can push identical input through both backends and diff the result. That
cross-backend diff is the cheapest way to keep the GPU port honest.

Each backend owns its own allocations, and the interface is expressed in terms of buffers that the
backend handed out, with explicit upload and download. No host-device copy may happen between
`extractLaws` and `project`.

Concretely, `extractLaws` and `project` return opaque handles, `LawStore` and `Projection`, which
tell only their shape. `upload(Laws)`, `download(LawStore)` and `download(Projection)` are the only
transfers; `Laws` is the host value, the content of one `/laws/NNN` group. Four consequences:

- **`M` is a handle, not a matrix.** A `Projection` may be lazy, referring to the data and the laws
  it was made from, which must outlive it. `extractFeatures` then runs the
  [row-blocked loop](#the-projection-is-a-thin-k-gemm-and-m-may-not-fit), and `M` is materialised
  only by `download(Projection)`, for `--save-multiplied` and the tests.
- **The laws carry their triplet and classes**, so neither can be passed inconsistently.
- **`extractFeatures` takes the class labels**, which fix the number and the order of the columns.
  They cannot be derived from the laws: a class whose windows all failed would silently shift the
  rest. Such a class is an error, there being no value to compute for it.
- **Every method is `const` and may be called from several threads**, because the transform
  parallelises over instances, outside the backend.

### `LawExtractor` and `Transformer`

The Python `Altx` class is deliberately *not* ported as a single class. In Python, `load()`
constructs an object through `__new__` without a `train_set`, so a later `train()` call fails at
run time. Because the C++ CLI must consume models trained elsewhere -- including models trained by
the Python implementation -- the responsibility is split in two:

- **`LawExtractor`** -- owns the training data, produces the laws.
- **`Transformer`** -- owns the laws and the parameters, consumes the test data. It never holds
  training data.

`altx train` produces a `Transformer`; `altx transform` constructs one directly from the `/laws`
group of an existing ALTX file. The "cannot train after loading" failure mode ceases to exist
instead of being documented.

### Command line interface

```
altx train      --input <in.h5|csv|arff>  --output <out.h5>  -R ... -L ... -K ...
                [--save-laws] [--save-input]
altx transform  --input <in.h5|csv|arff>  --laws-from <run.h5>  --output <out.h5>
                [--extract mean:0.05 ...] [--csv <out.csv>] [--retain laws,data] [--append]
altx run        # train and transform in one process, without an intermediate file
```

There is one file format for all of these, described under [File formats](#file-formats).
`--laws-from` and `--input` may name the same file, since a single ALTX file can carry both the
laws and the data.

### Directory layout

Because the deliverable is a CLI tool and not a library, there is no installed public header set
and therefore no `include/` and `src/` mirror to keep synchronised. Headers live next to their
sources. The code is still built as a static library so that the application and the test binaries
link the same objects, but that library is internal and is never installed.

```
Altx-cpp/
|-- CMakeLists.txt              # options: ALTX_ENABLE_{OPENMP,MPI,HIP,TESTS}, ALTX_SCALAR
|-- CMakePresets.json           # named configurations = the Docker target matrix
|-- cmake/                      # find modules, warnings, sanitizers, coverage, clang-format
|-- src/
|   |-- core/                   # backend agnostic; knows nothing about MPI or HIP
|   |   |-- Tensor.hpp          #   allocator-policy tensor, raw pointer, manual indexing
|   |   |-- RLK.hpp             #   the (r, l, k) triplet and its validation rules
|   |   |-- Parameters.hpp      #   the class holding all program parameters
|   |   |-- Version.hpp.in      #   configure_file: version string and full git hash
|   |   |-- Exceptions.hpp
|   |   `-- Logger.hpp          #   rank-aware output
|   |-- io/
|   |   |-- DataSet.hpp         #   train set, classes, lengths
|   |   |-- Reader.hpp          #   + CsvReader, ArffReader, H5Reader
|   |   |-- Writer.hpp          #   + CsvWriter, H5Writer (serial and parallel: one class)
|   |   `-- AltxFile.hpp        #   read/write the single ALTX file schema specified below
|   |-- backend/
|   |   |-- Backend.hpp         #   the abstract seam
|   |   |-- cpu/CpuBackend.*    #   OpenMP pragmas live here
|   |   |-- cpu/LinAlg.hpp      #   BLAS/LAPACK wrapper, the one templated component
|   |   `-- hip/HipBackend.*    #   compiled by hipcc; rocBLAS / hipBLAS
|   |-- dist/
|   |   |-- Communicator.hpp    #   abstract
|   |   |-- SerialComm.hpp      #   no-op, size = 1, the default
|   |   `-- MpiComm.hpp
|   |-- LawExtractor.{hpp,cpp}  # train
|   `-- Transformer.{hpp,cpp}   # transform
|-- apps/altx_main.cpp          # one main, argparse subcommands
|-- tests/{unit,integration,fixtures}/
|-- benchmarks/                 # the synthetic dataset harness of development stage 3
|-- docker/                     # dev-cpu, dev-gpu, run-{cpu,mpi,hip,mpi-omp}
|-- docs/                       # Doxyfile.in, mainpage.md, DevelopmentEnvironment.md
|-- scripts/                    # gen_reference.py, build_docker_images_locally.sh, checks
|-- external/                   # argparse and HOP, fetched by CMake
`-- .github/workflows/
```

**Invariant:** `src/core/` must not know about MPI or HIP. It compiles identically in all four
configurations. Needing an `#ifdef ALTX_HAS_MPI` inside `core/` is the signal that a
responsibility has been placed in the wrong layer.

### Parallel decomposition

The load balancing concern raised under [MPI](#mpi) is avoidable, and no per-class communicator is
needed:

- **Training** is embarrassingly parallel over *windows* -- `(instance, window)` pairs, each giving
  one law per channel and so one column of `P` -- and the total number of windows is known
  exactly in advance from `train_length` and the `(r, k)` pair. The global window index space can
  therefore be split statically and perfectly evenly. Because the split is not by class, an
  imbalanced class distribution is irrelevant. Each rank ends up owning a slice of the laws, and
  each law carries its class label as data.
- **Transforming** needs all the laws, because the quantile in the feature extraction runs over
  the law axis within one class, and a distributed selection would be painful. The laws are small:
  for `tau = 1000`, `T = 500`, `K = 1`, `l = 4` there are roughly 500k laws, so
  `m * l * n_laws * 8` bytes is about 16 MB. The laws are therefore **allgathered after training
  and replicated**, and the *test instances* are distributed instead. Every rank then computes
  complete, local feature vectors and writes its own rows through parallel HDF5.
- The law storage stays behind a `LawStore` type, so that a distributed implementation can be
  substituted later if a dataset ever makes replication infeasible, without touching the
  algorithm.

## File formats

### The ALTX file (normative)

There is **one** HDF5 schema, not a separate model file and feature file. A single file holds the
parameters, and optionally the laws, the input data, the intermediate multiplied matrices, and the
extracted features. The same schema serves all three roles:

- as the **output** of a run,
- as the **model** for a later run, when it contains the laws,
- as the **input data** for a later run, when it contains the data.

A file produced by one run can therefore be fed straight back into the next, and a single path may
legitimately be given as both the law source and the data source.

The schema is a **bidirectional contract between the C++ and the Python implementation**: C++ must
read files written by Python and write files that Python can read. (The Python reader will be
added later, but files written by C++ must already make it possible.) The layout is therefore
specified normatively here and carries a `format_version` attribute from the first release. Any
change requires a version bump and an entry in this section.

```
/                                       attributes
    format_version    int32             1
    created_by        string            "altx-cpp 0.1.0" | "altx-py 0.4.2"
    git_hash          string            full 40 character hash of the writing implementation
    contents          string            comma separated list of the groups present
/parameters                             ALWAYS -- the full parameter set, see below
    m                 int32             number of channels
    noc               int32             number of unique classes
    class_labels      (noc,)    int32   sorted unique class labels
    rlk               (n_rlk,3) int32   rows are (r, l, k); this dataset defines the ordering
    ...                                 argv, extraction methods and quantiles, device, ...
/laws                                   OPTIONAL -- --save-laws, default ON for `train`
    /000                                attributes: r, l, k, n_laws (int32)
        P             (m, l, n_laws)    float32 | float64
        P_classes     (n_laws,) int32   the class label of each law
    /001                                ...
/data                                   OPTIONAL -- written with --save-input
    /train                              attributes: tau, m, T (int32)
        X             (tau, m, T)       float32 | float64, padded
        lengths       (tau,)    int32
        classes       (tau,)    int32
    /test                               same structure, present when a transform ran
/multiplied                             OPTIONAL -- --save-multiplied, debug aid, see warning
/features                               OPTIONAL -- present when a transform ran
    /000                                attributes: n_instances, n_features
        F             (n_instances, n_features)   float32 | float64, chunked by rows
        classes       (n_instances,)    int32
        columns       (n_features,)     string, the header names
        methods       string            the extraction methods that produced these columns
    /001                                ...
```

**A file is usable as a model if and only if `/laws` is present and complete.** The reader
validates this and fails with a clear message rather than a missing-dataset error. `/parameters`
is the only mandatory group.

`--save-laws` defaults **on** for `altx train`, since the laws are the only product of a training
run, and off for `altx run`. `--save-input` and `--save-multiplied` default off everywhere.

> **Warning:** `/multiplied` holds `nol_tilde * n_laws * m` values *per instance*. For the 500k-law
> example under [Parallel decomposition](#parallel-decomposition) that is gigabytes for a single
> instance. It is a debugging aid for small inputs; a plain flag is accepted for now, but writing
> it on a real dataset will fill the disk.

Rules:

1. **The law groups are indexed (`000`, `001`, ...), not named after their triplet.** HDF5
   iterates group members alphabetically by default, so a name such as `r10_l6_k1` would sort
   before `r5_l3_k1` and silently permute the feature vector columns. The `rlk` dataset is the
   authoritative ordering; the group names are only slots. Group `NNN` corresponds to row `NNN` of
   `rlk`.
2. **`P` is stored as `(m, l, n_laws)`**, that is, with the channel index outermost. This differs
   from the `(l, n_laws, m)` layout of the Python implementation, and the difference is a
   performance decision rather than a cosmetic one. The projection is, for each channel `j`,
   `data[:, :, j] @ P[:, :, j]`. In a row-major `(l, n_laws, m)` array that submatrix has row
   stride `n_laws * m` and column stride `m`; neither is unit, so it cannot be passed to a BLAS
   `gemm` without a copy. In `(m, l, n_laws)` each channel's laws form a contiguous `l x n_laws`
   matrix with `ldb = n_laws`, which feeds `gemm` directly, and on the GPU it becomes a single
   strided batched GEMM with `batch = m` and clean strides. The same principle -- **channel index
   outermost** -- applies to the internal layout of the embedded data, because every stage of the
   algorithm is independent per channel. On the Python side the conversion is one
   `P.permute(2, 0, 1).contiguous()` at save time.
3. **The dtype is a property of the dataset, and the reader converts.** A `double` build must be
   able to read a `float32` file written by torch, and vice versa. Passing the in-memory scalar
   type to `H5Dread` makes HDF5 perform the conversion, so no special handling is required. This
   is one of the reasons the scalar type can be a typedef rather than a template parameter.
4. **Only valid laws are stored.** The Python implementation uses `NaN` in a float
   `P_classes` tensor as an "unfilled" sentinel and compacts at the end of `_get_P`; only the
   compacted result reaches the file, and in the file `P_classes` is an integer dataset.
5. **Integer widths are pinned to `int32`** so that the file does not depend on whether numpy chose
   `int32` or `int64` on the writing platform.
6. **Strings are variable-length UTF-8**, which is what `h5py` produces and consumes naturally.
7. **Endianness** is written as native little-endian; HDF5 converts on read, so no byte swapping
   is needed in either implementation.
8. **`/laws` and `/parameters` are contiguous; `/data` and `/features` are chunked**, the latter
   by instance rows, so that MPI ranks can write their own rows collectively. Compression is
   available on `/data`, but note that collective writes to a compressed dataset are restricted in
   HDF5, so compression and parallel output are not freely combinable.
9. **All ranks must agree on which optional groups exist**, because dataset creation in parallel
   HDF5 is a collective operation. The set of groups is derived from the parameters, which every
   rank has, so this is satisfied by construction.
10. **Instances are padded, never ragged.** `/data/*/X` is a padded `(tau, m, T)` dataset with a
    companion `lengths` vector, matching the `train_length` and `test_length` semantics of the
    Python implementation.

A note for whoever modifies the Python implementation: `P[:, mask, :]` produces a non-contiguous
view, so it needs `.contiguous()` (which the permute in rule 2 provides anyway) before `h5py`
writes it.

The extraction methods and their quantiles are recorded under `/parameters` as **provenance**, so
that a feature header can be reconstructed from the file alone. They remain overridable on the
`transform` command line; the recorded values are not binding.

### Consistency checks on read

Because one file can now carry laws, data and parameters that were written at different times, the
reader validates their mutual agreement before doing any work, and reports which two things
disagree:

- `m` of `/laws` matches `m` of `/data` and of `/parameters`;
- every `n_laws` and `l` matches the corresponding row of `/parameters/rlk`;
- every value in `P_classes` appears in `class_labels`;
- each `(r, l, k)` still satisfies `(r - 1) % (2*l - 2) == 0`;
- `format_version` is supported.

### Writing: new file by default, append by request

Reading a file and writing into it in place is possible in HDF5 but risks corrupting the source,
and is worse under MPI. The default is therefore to **open the input read-only and always write a
new output file**, copying forward whatever the user asks to retain (`--retain laws,data`).

The `save_file_mode` of the Python implementation maps onto this as follows:

| Python mode       | ALTX file equivalent                                              |
| ----------------- | ----------------------------------------------------------------- |
| `New file`        | the default: a fresh output file                                   |
| `Append instance` | extend the row axis of an existing `/features/NNN` (needs `--append`) |
| `Append feature`  | add a **new** `/features/NNN` group                                |

Making "append feature" a new indexed group rather than an extension of the column axis avoids a
dataset that must be extendible in two dimensions, and it preserves which extraction methods
produced which columns -- information the Python CSV path loses. Consumers that want the Python
behaviour concatenate the groups in index order.

## Docker
The docker images should be build using GIthub CI/CD and should be stored in Github Docker Register.

There should be different images for the different version of the code.
There should be 2 different images: for development and for running.
There should 2 development packages:
- CPU only: OpenMP, MPI, BLAS, LAPACK, HDF5, debuggers, profilers.
- GPU: OpenMP, MPI, BLAS, LAPACK, HDF5, debuggers, profilers.

### Image matrix

A runtime image is defined by the **shared libraries it must carry**, not by the build flags of
the binary inside it. This collapses the originally planned four runtime images:

- "Serial / OpenMP" and "OpenMP / MPI" and "MPI" do not need three images. Serial and OpenMP have
  identical runtime dependencies (`libgomp` is present either way), and the two MPI variants
  differ from each other only in a compile flag.
- Therefore: **serial and OpenMP ship as two binaries in one image**, which is also what
  development stage 4 needs, since an honest serial-versus-OpenMP profiling comparison requires a
  genuinely non-OpenMP binary rather than `OMP_NUM_THREADS=1`.

The resulting set is three runtime images and two development images:

| Image           | Runtime libraries                                   | Binaries                     |
| --------------- | --------------------------------------------------- | ---------------------------- |
| `runtime-cpu`   | OpenBLAS, LAPACK, serial HDF5, libgomp              | `altx-serial`, `altx-omp`    |
| `runtime-cpu-mpi` | + OpenMPI, parallel HDF5                          | `altx-mpi`, `altx-omp-mpi`   |
| `runtime-gpu`   | + ROCm runtime, rocBLAS, rocSOLVER                  | `altx-hip`, `altx-hip-mpi`   |
| `dev-cpu`       | everything above minus ROCm, plus the toolchain      | --                           |
| `dev-gpu`       | `dev-cpu` plus the ROCm SDK and `hipcc`             | --                           |

MPI is kept in its own image because it is the dependency with a **host compatibility
constraint** -- clusters frequently require the container MPI to match the site MPI -- so it is
the one that will need rebuilding per deployment. The GPU image absorbs its MPI variant instead of
splitting further, because `libmpi` is negligible next to a multi-gigabyte ROCm layer.

**Not all five images are built at once.** There is no target cluster yet, and the first milestone
is a working serial and OpenMP version, so the order is:

1. `dev-cpu` and `runtime-cpu` -- everything needed for stages 1 to 4. **Both enabled**:
   `runtime-cpu` joined the matrix with the first `CMakeLists.txt`, since that is the point at
   which it has something to compile. It ships `altx-serial` and `altx-omp`, built with
   `ALTX_ENABLE_TESTS=OFF`: the tests belong to `build-test.yml`, which runs them across the
   preset matrix in `dev-cpu`, and nothing they produce reaches a release image.
2. `runtime-cpu-mpi` -- when stage 5 starts. Since the MPI flavour of a future cluster is unknown,
   this image is built against the distribution OpenMPI and treated as **provisional**; the MPI
   flavour stays a base-image `ARG` precisely so it can be re-pointed later without touching
   anything else.
3. `dev-gpu` and `runtime-gpu` -- when stage 6 starts, and only if AMD hardware is available.

Writing the full matrix down now is still worthwhile, because it is what keeps the CMake options
orthogonal. Building it all now is not.

Note that the binary names describe the **build configuration**, not the device: because the
backend is selected at run time, `altx-hip` also runs on the CPU with `--device cpu`. That is
exactly what makes the cross-backend diff test possible.

### Build structure

```
base-cpu   (runtime libraries only, pinned by digest)
 |-- dev-cpu       (+ compilers, CMake, gdb, Score-P, vim/clangd, doxygen, lcov, python)
 |    `-- dev-gpu  (+ ROCm SDK, hipcc)
 `-- runtime-*     (multi-stage: FROM dev-* AS builder, then COPY --from into base)
```

The runtime images are produced by **compiling inside the development image and copying the
binaries into the base image**. This is the point of the layering: it makes "builds in the dev
container" and "builds in CI" the same statement by construction, rather than two things that
drift apart.

```
docker/
|-- base.Dockerfile       # ARG FLAVOR=cpu|gpu
|-- dev.Dockerfile
|-- runtime.Dockerfile    # multi-stage
|-- vim/                  # vimrc, pinned vim-plug list, clangd config
`-- scripts/              # entrypoints, MPI wrapper
```

The same images are built locally by `scripts/build_docker_images_locally.sh`, so that the CI
workflow is a second consumer of the Dockerfiles rather than the only one. It builds the same
three-layer chain in the same order, with the same build arguments, and can run a smoke check on
each result -- catching "works in CI only" before it becomes a debugging session in Actions.

Base images are pinned by **digest**, but individual apt package versions are not: Ubuntu drops
old versions from the archive, so pinning them turns every base refresh into a maintenance task
for very little additional reproducibility. Both Dockerfiles therefore run `apt-get upgrade`, so
that a digest-pinned base does not freeze months of unapplied security fixes into the image.

**That upgrade needs a cache buster to mean anything**, which is not obvious and cost a red CI run
to discover. An `apt-get upgrade` is only ever as fresh as the layer it lives in, and that layer's
cache key is its own instruction text plus the parent image -- neither of which changes when a
security update lands in the archive. buildx reuses the layer, and the image keeps the package set
it had on the day that layer was *first* built, however often it is rebuilt afterwards. The
instructions that usually change are further down the file (`docker/vim/vimrc` is copied in near
the bottom of `dev.Dockerfile`), so the apt layers are almost always a cache hit and the upgrade
almost always a no-op. A dev-cpu rebuilt on 2026-09-07 shipped `linux-libc-dev 6.8.0-137.137` from
a layer built on 2026-08-16 and failed the Trivy gate on two kernel CVEs the archive had by then
fixed twice over.

`ARG APT_SNAPSHOT=<date>`, referenced in the apt `RUN`, closes it. Bumping the date invalidates
that layer and everything after it, and -- because `scripts/ci/images.py` hashes the Dockerfile
byte for byte -- also changes the image's content hash, so CI rebuilds rather than re-scanning the
published image. It lives in the Dockerfile rather than in `images.yaml`'s `build_args` for the
reason `images.yaml` already gives for the apt package list itself: the Dockerfile is hashed byte
for byte, so a literal there is already covered, and putting it in `build_args` would need the same
value kept in sync in two places and taught to `scripts/build_docker_images_locally.sh`, which
passes its build arguments by hand.

This gives the Trivy gate a feedback loop rather than a suppression list: a gate failure on a fixed
CVE in an apt package means the archive is ahead of the image, and the bump is the answer.
`.trivyignore` stays for fixes that are not ours to make.

### Presets map one-to-one onto images

`CMakePresets.json` and the image matrix are one artifact. Every preset names the image it is
built in, so a configuration that CI builds is always a configuration a developer can reproduce.

| Preset                | Image             | OPENMP | MPI | HIP | Build type          |
| --------------------- | ----------------- | ------ | --- | --- | ------------------- |
| `cpu-serial-release`  | `runtime-cpu`     | OFF    | OFF | OFF | Release             |
| `cpu-omp-release`     | `runtime-cpu`     | ON     | OFF | OFF | Release             |
| `cpu-mpi-release`     | `runtime-cpu-mpi` | OFF    | ON  | OFF | Release             |
| `cpu-omp-mpi-release` | `runtime-cpu-mpi` | ON     | ON  | OFF | Release             |
| `gpu-hip-release`     | `runtime-gpu`     | ON     | OFF | ON  | Release             |
| `gpu-hip-mpi-release` | `runtime-gpu`     | ON     | ON  | ON  | Release             |
| `*-debug`             | `dev-*`           | as above     |     |     | Debug + sanitizers  |
| `coverage`            | `dev-cpu`         | ON     | OFF | OFF | Debug + gcov        |
| `doxygen`             | `dev-cpu`         | OFF    | OFF | OFF | Release, Doxygen only |

### Library choices

- **BLAS: OpenBLAS by default, MKL behind a build ARG.** The earlier `ALT-CPP` defaulted to MKL
  with hardcoded `/opt/intel/oneapi` paths. Since the GPU target is AMD, the CPUs are likely AMD
  too, where MKL has historically dispatched to slower code paths. AMD AOCL/BLIS is the
  alternative worth benchmarking in development stage 4.
- **HDF5: distribution packages for both flavours.** Ubuntu installs serial and parallel HDF5 side
  by side under `hdf5/serial` and `hdf5/openmpi`, and CMake selects between them with
  `HDF5_PREFER_PARALLEL`. This removes the custom `/opt/hdf5-parallel` build that `ALT-CPP`
  needed.
- **MPI: OpenMPI from the distribution** for development convenience. Cluster deployment may
  require rebuilding against the site MPI, which is why the MPI flavour is a base-image ARG.
- **GPU base: `rocm/dev-ubuntu-24.04` for AMD.** See the NVIDIA caveat below.

### NVIDIA support via HOP

The code is written in HIP and ported to CUDA only if needed, using
[cschpc/hop](https://github.com/cschpc/hop) ("Header Only Porting", MIT licensed, from CSC).
HOP redefines identifiers at preprocessing time and intercepts the include statements, so the port
is a matter of compile flags rather than source changes:

```
# build the HIP sources for CUDA
-x cu -I$HOP_ROOT -I$HOP_ROOT/source/hip -DHOP_TARGET_CUDA
```

Consequences for this project:

- **HOP is vendored under `external/`** alongside `argparse`. It ships no CMake package, so a
  small `INTERFACE` target in `cmake/` supplies the include directories, the `HOP_TARGET_*`
  definition and the `-x` language flag.
- **HOP covers the runtime API, BLAS, FFT, RAND, RTC and SPARSE, but there is no SOLVER header.**
  This does not block us, because of a decision already taken for performance reasons: the
  training step is a very large number of *tiny* `l x l` symmetric eigenproblems with `l` in the
  range 3 to 8, which is served far better by a hand-written Jacobi kernel with one thread per
  matrix than by a batched rocSOLVER call. The GPU backend therefore needs only the runtime API
  and a batched GEMM for the projection, and both are inside HOP's coverage. **Do not introduce a
  hipSOLVER dependency**, or the CUDA port stops being a flag change.
- **HOP gives API portability, not performance portability.** Wavefront width differs (64 on AMD,
  32 on NVIDIA) and occupancy tuning will not transfer. The one-thread-per-matrix Jacobi kernel is
  largely insensitive to this, which is convenient, but the projection and the feature extraction
  will still need retuning if CUDA becomes a real target.
- Its documented weak spot is source files that do not include the GPU headers explicitly, so the
  backend sources must include them rather than relying on transitive includes.

A native `hip-runtime-nvidia`-on-CUDA base image is therefore **not** planned. If CUDA is ever
needed, it is a new preset and a new image built from the same sources.

### Managing image tags

The scheme follows [`docker-builder`](https://github.com/halmosb/docker-builder): every git tag
produces a matching image tag, alongside a rolling tag, with a registry build cache and a Trivy
scan. Two things are added, because `docker-builder` builds **only** on `v*` tags and that is not
enough here: a development image that tracks the newest commit, and a content-addressed tag that
keeps CI from rebuilding that image on every push.

**One GHCR package per flavour**, with the version alone in the tag:

```
ghcr.io/<owner>/altx-cpp/dev-cpu:v1.2.3
ghcr.io/<owner>/altx-cpp/runtime-cpu:v1.2.3
```

rather than `docker-builder`'s single package with the variant folded into the tag
(`.../python:3.14-cpu-v0.2.0`). One package per flavour gives per-flavour retention rules, a
separate Trivy category in the Security tab, a `latest` that means something per flavour, and --
most usefully -- it makes registry cleanup a generic per-package rule instead of the
variant-prefix regular expression that `docker-builder`'s `finalize` job has to maintain.

**Plus one shared package for the machine-facing tags.** A per-flavour package is the right home
for the three tags a person might type and the wrong home for the churn: `sha-…` accumulates one
version per commit and `hash-…` one per change to the image inputs, which within a few weeks
buries `edge` under a page of hex. Those go to a single `buildcache` package instead, alongside the
buildx registry cache they are conceptually part of:

| Package                             | Tags                                              | Read by |
| ----------------------------------- | ------------------------------------------------- | ------- |
| `altx-cpp/base-cpu`, `altx-cpp/dev-cpu`, … | `vX.Y.Z`, `latest`, `edge`                  | people  |
| `altx-cpp/buildcache`               | `<name>-hash-…`, `<name>-sha-…`, `<name>-cache`   | CI      |

Every tag in the shared package is prefixed with the image name, because tags are unique per
package and a bare `hash-abc123` could not distinguish `base-cpu` from `dev-cpu`. The prefix is
generated in `scripts/ci/images.py`; nothing else constructs a reference.

| Tag                       | Package    | Written on                          | Mutable | Audience                     |
| ------------------------- | ---------- | ----------------------------------- | ------- | ---------------------------- |
| `vX.Y.Z`                  | per image  | push of git tag `v*`                | no      | releases, reproducibility    |
| `latest`                  | per image  | push of git tag `v*`                | yes     | humans, "give me the release"|
| `edge`                    | per image  | push to `main` or a `*docker*` branch | yes   | **humans: newest dev image** |
| `<name>-sha-<short>`      | buildcache | every build of that image           | no      | debugging a specific build   |
| `<name>-hash-<content>`   | buildcache | when the image inputs change        | no      | **CI jobs**                  |
| `<name>-cache`            | buildcache | every build that pushes             | yes     | buildx, `type=registry`      |

The last rows are the point:

- **`edge` answers "I want the most recent development image."** `docker pull …/dev-cpu:edge` is
  the everyday command, and both a `main` build and an image-work branch refresh it -- see
  [What runs when](#what-runs-when) for why the branch case is included and what it costs.
- **`hash-<content>` answers "CI must not rebuild the dev image on every commit."** The tag is a
  hash of everything the image depends on: `docker/`, the base image digest and the package list.
  The workflow computes the hash, asks the registry whether that tag exists, and **skips the build
  entirely if it does**. A dev image build is minutes; a per-commit rebuild would dominate CI.

These do not conflict: the same build writes all of its tags at once, which costs nothing because
they are one manifest -- and cross-package tagging on a skipped build is a registry-side blob
mount, so it costs nothing either. Humans follow the moving tag, CI pins the immutable one. CI
must never reference `edge` or `latest` -- that is exactly the drift the layered build structure
exists to prevent, and with the split it is now also structurally awkward to get wrong: the
package CI reads has no moving tag in it, and the package humans read has no hash in it.

The build arguments follow the same rule. `dev.Dockerfile` carries
`ARG BASE_IMAGE=…/base-cpu:edge` as a convenience default for a hand-run `docker build`, but CI
always passes `--build-arg BASE_IMAGE=…/buildcache:base-cpu-hash-<digest>` explicitly, so the
default is never what a published image is built from.

Release builds additionally **pin by digest** (`@sha256:…`).

### Registry hygiene

The policy is the `retention:` block of `docker/images.yaml`; it is enforced by
`scripts/ci/prune_packages.py`, run from the single-writer `prune` job at the end of
`docker-images.yml`. Deletion happens when a build publishes, not on a schedule, and only after
the whole matrix has succeeded: pruning against a half-built matrix expires an old image while its
replacement does not exist. As in `docker-builder`, the job is **one** job and never a matrix
entry -- parallel deleters each decide "this is the sixth newest, drop it" from a different
snapshot of the same package.

**The package split does not, on its own, keep the human packages clean**, which was the initial
expectation and is worth correcting here rather than rediscovering. Moving a tag does not delete
what it pointed at: every time `edge` advances, the previous manifest stays in `dev-cpu` as an
*untagged* version. So the per-image packages do accumulate garbage -- just garbage of exactly one
kind, which is what makes the rule for them a single line:

- **Per-image packages: untagged versions only.** Every tag there is one a person may have typed
  into a Dockerfile or a job description, so nothing tagged is ever removed automatically. Nothing
  is lost by dropping the untagged ones: the identical manifest is still in `buildcache` under its
  `-hash-` tag, with a `-sha-` tag recording which commit built it. They are not a cache either --
  `cache-from`/`cache-to` name only `<name>-cache`.
- **`buildcache`: untagged versions, plus `-hash-`/`-sha-` versions beyond `keep`,** counted **per
  image**. The tags share a package but not a lifetime; five pushes to `dev-cpu` must not evict
  `base-cpu`'s history.

Three rules keep this from deleting something in use.

- **A version is protected if *any* of its tags is.** A package version is a manifest, not a tag,
  and one manifest carries several: in `buildcache`, `dev-cpu-hash-<digest>` and
  `dev-cpu-sha-<commit>` are the same version whenever that commit is the one that last changed the
  image. An age rule over `sha-…` tags would take the current hash with them.
- **The hash resolved from the working tree is protected unconditionally**, however old it is.
  This is why retention is count-based rather than the age-based rule first sketched here (prune
  `hash-…` after 90 days, `sha-…` after 30): age is the wrong axis. An image that has not changed
  in a year is not stale, it is *current* -- `base-cpu` is expected to sit untouched for months
  while every build depends on it. What "in use" actually means is "named by the plan", and the
  plan is computable.
- **Untagged versions must survive a grace window** (`grace_minutes`, ten). Our own builds do not
  need it -- buildx and `imagetools create` both `PUT` a manifest at its tag, so a version here is
  untagged only *after* a tag moved off it -- but `concurrency` is keyed on the ref, so a second
  branch can be mid-push while this runs.

One assumption underneath all of this is worth naming, because it is true only by configuration:
**untagged means garbage only while every image is single-platform.** A multi-platform build
publishes an index, and each per-platform manifest under it is an untagged version of its own;
deleting those leaves a tag pointing at children that no longer exist. Attestation manifests
behave the same way, which is why the build passes `provenance: false`. So does
`docker buildx imagetools create`, which by default wraps even a single manifest in a new one-entry
index instead of copying it. **That one happened.** On 2026-09-13 a merge rebuilt nothing, so
`edge` was moved by retag. That turned every `edge` into an index, the prune then deleted the
`base-cpu` manifest beneath its index, and `base-cpu:edge` stopped resolving. At the time it was
also blamed for the empty package pages, since the description label sat in a config under an
index with no annotations of its own. That was not the whole cause: the pages stayed blank once
`edge` was a plain manifest again (see the description below). The retag now passes
`--prefer-index=false`, which copies the manifest byte for byte. The build action also fails any
tag it writes that resolves to an index, so "every tag names a single manifest" is checked on each
run instead of assumed. `platforms` is a per-image
key, so adding `linux/arm64` is a one-line change that would otherwise turn the prune job into a
wrecking ball -- `prune_packages.py` therefore skips untagged deletion, with a warning annotation,
for any image declaring more than one platform. Supporting it properly means resolving each
index's children and protecting those digests.

The split does remove the worst form of the first trap: a release tag and a hash tag can no longer
be the same version, because they are no longer in the same package.

> **Checked, not copied:** `docker-builder`'s cleanup job calls
> `/orgs/{owner}/packages/container/…`. That endpoint is for **organisation**-owned packages and
> returns 404 for a personal account, where listing is `/users/{owner}/packages/…` and deleting is
> `/user/packages/…` -- the authenticated user's own packages, with no owner in the path at all.
> A job written against the wrong pair deletes nothing while reporting success, which is the worst
> available outcome for a cleanup job. `prune_packages.py` therefore probes `GET /orgs/{owner}`
> once and picks the pair, so it is correct whichever the account turns out to be.

The workflow's `GITHUB_TOKEN` is enough to delete, but only because the images carry
`org.opencontainers.image.source` and are therefore linked to this repository. That label is
already load-bearing for pushing; it is what makes the packages inherit repository access at all.
Unlink a package and the same token stops being able to clean it up.

Every image also carries **`org.opencontainers.image.description`**, the text GHCR shows on the
package page. It is a required `description:` per image in `docker/images.yaml`. `images.py`
passes it as the `IMAGE_DESCRIPTION` build argument, and a `LABEL` at the very end of each
Dockerfile turns it into the label. The obvious alternative, a literal `LABEL` in the Dockerfile,
cannot work, because each of the three Dockerfiles builds several images (`base-cpu` and
`base-gpu`, for instance). build-push-action's `labels:` would work in CI but not in
`scripts/build_docker_images_locally.sh`, and that script is the second consumer this layout
exists to keep honest. Four details:

- **The `LABEL` is last** because an `ARG` takes part in the cache key of every `RUN` after it;
  declared any earlier, rewording a description would rebuild the whole image.
- **The `ARG` has no default.** Labels are inherited, so a Dockerfile that stopped setting one
  would ship its parent's description. An empty description is less wrong than someone else's.
- **The description is part of the content hash**, because a label is image content. Without that,
  a rewording would never reach a published image, since its unchanged hash would skip the build.
- **CI writes it a second time, as a manifest annotation**, and that copy is the one GHCR shows.
  GHCR reads a config label only for Docker v2 manifests. buildx pushes OCI manifests here, and on
  2026-09-13 all three package pages were blank even though every config carried the label.
  `../docker-builder`, which pushes v2 manifests with a label and nothing else, shows its
  description. The annotation is written by build-push-action's `annotations:`, from a
  `description` field in the plan. The `LABEL` stays for `docker inspect` and local builds.
  `HASH_SCHEMA` went to `v2` with this change, since an image whose hash already exists is retagged
  rather than rebuilt and would otherwise never get the annotation. `images.py` also enforces
  GHCR's 512-character limit, because a longer description is accepted silently and not shown.

### Python in the images: light only, installed with uv

The development images carry a **light** Python: enough for `pre-commit` and small helper scripts,
and nothing more. The hard rule is **no pytorch**, because it is several hundred megabytes of
wheel in an image that is otherwise pulled constantly.

That rule decides where the fixture generator runs. `scripts/gen_reference.py` needs the Python
`altx` and therefore torch, so **it runs in the existing
[`docker-builder`](https://github.com/halmosb/docker-builder) image**,
`ghcr.io/halmosb/docker-builder/python:3.14-cpu`, which already exists for exactly this kind of
job. Nothing else in the C++ pipeline needs it: the fixtures are committed, and regenerating them
is a rare, deliberate act rather than part of any build.

For the light Python that does live in `dev-cpu` and `dev-gpu`, the answer to
**uv or micromamba is uv**:

- A single static binary, added with
  `COPY --from=ghcr.io/astral-sh/uv:<pinned> /uv /usr/local/bin/uv`. No shell hook, no activation,
  nothing to source in a `RUN` layer -- which is where conda-style tools cost the most inside a
  Dockerfile, and the cost is pure overhead when the requirement is "pre-commit and a few
  scripts".
- Fast enough that the layer stops being something to think about.
- `UV_COMPILE_BYTECODE=1`, `UV_LINK_MODE=copy`, a **pinned** uv version rather than `latest`, and a
  lock file, so the image is reproducible.
- `uv python install 3.14 --default`, so that `python` and `python3` in the container are the same
  interpreter version as `ghcr.io/halmosb/docker-builder/python:3.14-cpu`, where
  `scripts/gen_reference.py` runs. A helper script then behaves identically in both places instead
  of being written against whatever Ubuntu happens to ship. `python` is not a rename of anything:
  Ubuntu provides no unversioned alias at all, and the python3.12 that exists is incidental --
  Vim depends on it. Both stay under `/usr/bin`; `${HOME}/.local/bin` merely comes first.

  **The order of that step against the pre-commit layer is load-bearing, in both directions.** It
  must come *after*, because `uv tool install` resolves the default interpreter: install 3.14 first
  and pre-commit's tool environment is built on 3.14, and its hook environments with it, so the
  baked `py_env-python3.12` directories become cache misses a fresh container tries to rebuild over
  the network -- and some pinned hooks would not survive it, mypy 1.10.0 having no 3.14 wheel. And
  it is *safe* to come after only because pre-commit resolves its default interpreter from its own
  `sys.executable` rather than from `python3` on PATH, so the shims are invisible to it. That was
  measured, not assumed: with 3.14 as the default, the hook environments stay `py_env-python3.12`
  and nothing reinstalls. `smoke_precommit` runs the suite with `--network none` so that a future
  reordering fails the build rather than the next person's first commit.

  The same step deletes the interpreter's extracted `pip`. A python-build-standalone build ships
  one in `site-packages`, and it is the identical finding the pre-commit prune deals with -- trivy
  reads pip's vendored `msgpack` and `setuptools` out of it -- reappearing by a different route.
  `uv pip install` is what this image documents anyway, `python -m venv` is unaffected, and
  ensurepip's bundled wheel stays, so `python -m ensurepip` restores pip for anyone who wants it.
  Trivy does not open a `.whl`, so keeping the wheel costs nothing.

**micromamba is the better tool for a job this project does not have.** Its real advantage is
conda-forge's handling of native libraries -- an `h5py` genuinely built against the same MPI and
HDF5 that the C++ links, instead of the PyPI wheel's bundled serial HDF5. That matters when Python
and C++ must share native libraries inside one process. Here they never do: they communicate only
by exchanging `.h5` files as separate processes. So micromamba's strength goes unused while its
activation machinery is paid for in every layer. Worth revisiting only if that changes.

One practical detail: `pre-commit` builds and caches an environment per hook, so the image should
run `pre-commit install-hooks` at build time to bake `~/.cache/pre-commit` into a layer.
Otherwise the first commit in a fresh container pays for every hook environment at once.

Three things that turned out to matter when `dev.Dockerfile` was wired up this way:

- **`uv tool install pre-commit`, not `uvx pre-commit`.** `uvx` resolves into an ephemeral cache
  directory, and `pre-commit install` writes that path into `.git/hooks/pre-commit` verbatim. One
  `uv cache clean` later, every `git commit` in the repository fails with `` `pre-commit` not
  found `` -- the generated hook's only fallback is a `pre-commit` on `PATH`, which `uvx` does not
  provide. `uv tool install` gives both a stable path and that fallback.
- **`.pre-commit-config.yaml` is an `input` of `dev-cpu` and `dev-gpu` in `docker/images.yaml`.**
  The cache is baked, so it is part of the image's identity: bumping a hook `rev` has to rebuild
  the image. Without that entry the baked environments silently stop matching the configuration,
  which is precisely the cost this layer exists to avoid paying twice.
- **The cache is not small, and most of what makes it big is not needed after the build.**
  `install-hooks` materialises a virtualenv per Python hook, downloads binaries for hadolint and
  shellcheck, and fetches an entire Go toolchain for `actionlint`, whose hook is `language:
  golang`. That is the trade: image size, once, against every fresh container rebuilding it over
  the network. But the trade is much better than it first looked, because three parts of that are
  purely build-time:

  | Leftover | Size | Why it can go |
  | --- | --- | --- |
  | Go toolchain + module cache | 270 MB | The five binaries it produced are static; nothing re-links them |
  | `pip` in nine hook virtualenvs | 101 MB | pre-commit keys an environment on repo + rev + `additional_dependencies`, so changing any of them builds a *new* environment with a fresh `pip` rather than reusing this one |
  | Four unused `go install ./...` binaries | ~50 MB | `actionlint` is the hook entry point; the rest are that project's own code generators |

  Pruning them, plus `~/.cache/{go-build,pip,virtualenv,uv}`, takes the hook cache from 796 MB to
  386 MB and `~/.cache` as a whole from 993 MB to 407 MB. It must happen **inside the `RUN` that
  creates them** -- a file deleted in a later layer still occupies the earlier one, so a separate
  cleanup layer would improve only the Trivy result, not the size.

  It also *is* the Trivy result: see [Vulnerability scanning](#vulnerability-scanning). The prune
  is the one place in these Dockerfiles where a later edit can silently break a hook, so
  `scripts/build_docker_images_locally.sh` runs the whole suite inside the finished image.

### Vim

The right mechanism is **clangd driven by `compile_commands.json`**, which CMake emits with
`CMAKE_EXPORT_COMPILE_COMMANDS=ON`. Autocomplete and diagnostics for OpenMP, MPI, HDF5 and BLAS
then work with no per-library configuration, because clangd sees the real include paths and
defines of the actual build. **Vim 9 with `vim-lsp` is the editor configuration**, shipped as
`docker/vim/`.

Neovim with its built-in LSP client would need no plugins at all, and was the earlier proposal.
Vim is chosen instead for consistency with the
[`docker-builder`](https://github.com/halmosb/docker-builder) images, which are already part of
the daily workflow and already carry a `.vimrc` and vim-plug: one editor to configure and one set
of habits, rather than two. The price is four plugins where Neovim needs zero --
`prabirshrestha/{async.vim,vim-lsp,asyncomplete.vim,asyncomplete-lsp.vim}`, since `vim-lsp` alone
supplies only an `omnifunc` and not an as-you-type completion popup. All four are **pinned by
commit**, or the image stops being reproducible and the `hash-<content>` tag becomes a lie.
`vim-lsp-settings` is deliberately *not* used: it downloads language servers at run time, which
contradicts a pinned image where `clangd` comes from apt.

Two details decide whether this works at all, and both are invisible until they fail:

- **`--query-driver`.** `clangd` is clang, the build is GCC. Without
  `--query-driver=/usr/bin/g++*,/usr/bin/gcc*` clangd guesses where `libstdc++` lives; when the
  guess is wrong every line is red with `'bits/c++config.h' file not found`.
- **A fallback for when there is no compile database.** `compile_commands.json` does not exist
  until CMake has configured, so the image also ships `~/.config/clangd/config.yaml` adding
  `-std=c++20 -fopenmp -I/usr/include/hdf5/serial`. Of the four CPU libraries only serial HDF5
  needs an explicit include path -- OpenBLAS and LAPACKE resolve through
  `/usr/include/x86_64-linux-gnu` and `/usr/include`, and `omp.h` comes with GCC behind
  `-fopenmp`. These flags are additive and harmless once a real compile database takes over.

Because six presets mean six build directories, the compile database is selected explicitly by a
committed repo-root `.clangd` (`CompilationDatabase: build/cpu-omp-debug`) rather than by a
symlink that whichever `cmake --preset` ran last happens to win.

The one thing that needs deliberate handling: **clangd does not understand `hipcc`.** Entries for
`.hip` files must either be rewritten to `clang` with the HIP flags, or clangd must be given
`--query-driver`. Without this, the GPU sources are the only part of the codebase with no editor
support, which is exactly where it would be missed most.

**Accepting a completion is bound to `<Tab>` and `<Right>`**, alongside Vim's own `<C-y>`.
`completeopt` is `menuone,noinsert,noselect,popup`, which `asyncomplete` needs to behave: without
`noselect` Vim highlights the first candidate immediately, and a `<Tab>` that sometimes indents
and sometimes accepts a candidate the user never looked at is worse than no binding. The cost of
`noselect` is that accepting the obvious match would take two keystrokes, so both keys take the
first match when nothing is highlighted yet and accept the highlighted one otherwise. They are
`inoremap <expr>` mappings testing `pumvisible()`, not anything `asyncomplete`-specific, so they
also cover Vim's built-in completions -- and `inoremap` rather than `imap` matters, since the keys
an `<expr>` mapping returns are fed back as typed input and would otherwise match the mapping
again.

**One word list is shared between Vim and VS Code**: `spell/en.utf-8.add`, committed. It is the
first entry of Vim's `'spellfile'`, so `zg` appends to it, and it is declared in
`cspell.config.yaml` with `addWords: true`, so VS Code's "Add word to dictionary" appends to it
too. The alternative -- Vim's `~/.vim/spell` inside a `--rm` container and VS Code's `cSpell.words`
in a gitignored `.vscode/settings.json` -- gives every developer a private list that dies with the
container, and gives the two editors on the *same* machine different opinions about the same word.
`~/.vim/spell/en.utf-8.add` remains as the second entry, reached with `2zg`, for words that should
not be in someone else's checkout.

Two details make it work, and both are the sort that look like the feature is broken:

- **Vim reads the compiled `.add.spl`, not the text**, and does not notice when the text is newer
  -- so a word added by VS Code, or arriving in a `git pull`, stays underlined. The vimrc
  recompiles on `VimEnter` when the timestamps say so, on `BufWritePost` of the list itself, and
  on demand through `:SpellSync`. `:mkspell!` writes the file but does not make Vim re-read it;
  reassigning `'spelllang'` is what forces the reload.
- **codespell must not read the list.** It corrects on edit distance, and the one file in the
  repository that is by construction a page of non-words is this one. It needs two `skip` entries
  in `pyproject.toml`, because codespell `fnmatch`es each entry against the path as given and
  pre-commit hands it `spell/en.utf-8.add` where a tree walk would produce `./spell`.

`cspell.config.yaml` is YAML rather than `cspell.json` so that it can carry comments past the
`check-json` hook. It gates nothing; codespell remains the checker that gates commits.

**The system clipboard is the X11 one, reached through `vim-gtk3`**, the same arrangement as the
`docker-builder` images. `vim-gtk3` is the only Vim in Ubuntu built with `+clipboard`. `vim-nox`
has no X11 support, so `"+y` there yanks into a register nothing outside the container can read.
`DISPLAY` and `/tmp/.X11-unix` are passed in at run time. The host admits the container with
`xhost +SI:localuser:$(id -un)`, which is narrower than docker-builder's `xhost +local:` (that
admits every local process of every user). It is enough because the container user already shares
the developer's uid, the same arrangement that keeps bind-mounted files correctly owned. `xclip`
comes along for the shell. The price is about 125 GTK and X11 packages that the terminal editor
never draws with, in an image whose Trivy gate must stay green. Rejected alternatives:

- **OSC 52**, which copies through a terminal escape sequence and needs neither an X server nor
  any packages. It only copies, never pastes. It needs a `TextYankPost` hook or a plugin, and it
  depends on the terminal (and tmux) passing the sequence through. It is the better answer over
  SSH, and the one to add if these images are ever used interactively on a remote machine.
- **`vim-nox` plus `xclip` mappings** (`:w !xclip`, `:r !xclip -o`), which keeps the image smaller
  but reimplements registers badly and still needs the X socket.

The same image is used for VS Code through `.devcontainer/devcontainer.json`, so both editors
resolve symbols identically -- same clangd, same flags, same `compile_commands.json`, mounted at
the same `/workspace` the Vim workflow uses. `updateRemoteUserUID` is what keeps files in the
mounted repository owned by the developer, and `overrideCommand` is required because the image's
`ENTRYPOINT` is `bash` with no `CMD` and the container would otherwise exit at once.

### Debuggers and profilers

There should be debuggers and profilers in the development images:

- **gdb** -- from apt, no complications.
- **Score-P** -- not packaged for Ubuntu; it must be built from source against `binutils-dev`,
  `libunwind`, PAPI and the image's MPI. This is a slow source build, so it belongs in its own
  build stage whose result is copied in, keeping it out of the iteration path.
- **Intel VTune** -- available only through the Intel oneAPI apt repository, roughly 2--3 GB, and
  it needs relaxed `perf_event_paranoid` plus `CAP_PERFMON` on the host, so it cannot be assumed
  to work in every environment. Several of its features are Intel-only and therefore of limited
  value on AMD hardware. It goes into the development image behind `ARG WITH_VTUNE=0` so the
  default image stays lean, with `perf` and AMD uProf as the AMD-side alternative.
- **rocprof / omniperf** -- included with ROCm in `dev-gpu`, for the HIP work in stage 6.

### Vulnerability scanning

Images are scanned with Trivy in CI. **Every image fails the build on a HIGH or CRITICAL finding**,
development images included.

> **Revised.** This section originally made development images report-only, on the reasoning that
> compilers, debuggers and VTune guarantee a permanent backlog of findings that would otherwise
> block all work. Measurement did not support it. Scanned with `ignore-unfixed: true`, `dev-cpu`
> produced seven HIGH findings and `base-cpu` none, and not one of the seven came from the
> toolchain:
>
> * five from `generate-webhook-events`, one of the five binaries pre-commit's `language: golang`
>   produces from the actionlint repository via `go install ./...`. It is a code generator for that
>   project's own source tree, it is the only one of the five linked against `golang.org/x/net`,
>   and nothing in the image ever runs it;
> * two from the `pip` that seeds every hook virtualenv -- `msgpack` and `setuptools`, both reached
>   through pip's vendored dependency tree rather than installed on their own account, and counted
>   once per virtualenv.
>
> Both are build-time leftovers, so the fix is to prune them in the layer that creates them rather
> than to accept them: see
> [Python in the images](#python-in-the-images-light-only-installed-with-uv). A backlog that turns
> out to be empty is not a reason to switch the alarm off, and the reasoning above would have kept
> it off permanently while the actual findings had nothing to do with the premise.
>
> Two consequences worth stating. The gate is now the thing that notices when a *new* leftover
> arrives -- a hook added in a language whose toolchain outlives its output, say -- which is exactly
> the class of problem that would otherwise go unexamined for months. And `.trivyignore` stops
> being decoration: it is the only release valve, so an entry there needs a reason and an expiry.
>
> The operational consequence to plan for: because the scan runs even when the build is *skipped*
> (an unchanged image still accumulates CVEs), a new advisory against a package in `base-cpu` will
> start failing every pull request, including ones that touch no Dockerfile. The remedy is a
> rebuild, and a rebuild only happens when the content hash changes -- so it takes an edit to the
> Dockerfile. `apt-get upgrade` is what makes that edit *sufficient*; before it, rebuilding
> refreshed only the packages the Dockerfile names.
>
> **The remaining gap -- that nothing rebuilds on a schedule -- is closed**, and not by
> `nightly.yml`: see [Refreshing the package set](#refreshing-the-package-set-without-a-human-in-the-loop)
> below. It belongs in `docker-images.yml` because that workflow already knows how to build, tag,
> publish, scan and prune an image; a second workflow would be a second copy of all of it.
>
> What this does **not** change: VTune. It stays behind `ARG WITH_VTUNE=0`, and if the 2--3 GB
> Intel layer does turn out to carry an irreducible backlog, the per-image `trivy:` override in
> `docker/images.yaml` is still there -- the mechanism was never removed, only its default
> flipped.

#### The Security tab is the quiet half of the same signal

The gate is CRITICAL and HIGH, while the SARIF upload deliberately carries **every** severity, so
MEDIUM findings appear as code-scanning alerts and fail nothing. They are not decoration either,
because the scan runs with `ignore-unfixed: true`: a MEDIUM alert against an apt package means a
fix exists in the archive and the image does not have it. That is the same fact the gate would
shout, arriving quietly, and it gets the same one-line answer -- bump `ARG APT_SNAPSHOT` in the
Dockerfile, which invalidates the apt layer, makes `apt-get upgrade` mean something again, and
changes the content hash so CI rebuilds rather than re-scanning the published image.

Worked example, 2026-09-13: 34 alerts, all MEDIUM, all from two packages -- `libc6` and friends at
`2.39-0ubuntu8.8` against `8.9`, and Ubuntu's `python3.12` (present only because `vim-nox` depends
on it) at `3.12.3-1ubuntu0.16` against `0.17`. The count is inflated by the structure rather than
by the problem: one alert per CVE per *package name* for the same source package, times one
code-scanning category per image, and `runtime-cpu` joining the matrix added a third category
reporting `base-cpu`'s own findings again. Bumping the date cleared all of them, and the alerts
close themselves when the next scan of that category no longer reports them.

The conclusion to carry: **read the alert count as "how stale are the base layers", not as a list
of things to fix one by one.** Nothing in `.trivyignore` was needed for those. Its first entry
came the same day and is the other kind: `CVE-2026-39824`, an UNKNOWN-severity advisory against
`golang.org/x/sys/windows` in the actionlint binary. That code is not compiled on Linux, and the fix
is upstream's to release, so the entry carries an expiry. Nothing should be added
for a finding that a rebuild fixes.

#### Refreshing the package set without a human in the loop

Bumping a date by hand in response to an alert is a process that works exactly as long as someone
is watching, which is the property that makes it the wrong mechanism. Two things freeze an image's
package set, and an automatic refresh has to defeat **both**:

1. the workflow skips a build whose content hash already exists -- correct, an unchanged tree
   should not produce a new image;
2. buildx reuses the apt layer, whose cache key is its instruction text plus the parent image, and
   neither changes when a security update lands in the archive.

`docker-images.yml` therefore runs **weekly**, on Saturday morning Central European time
(`0 4 * * 6`; cron is UTC and ignores daylight saving, so 06:00 CEST or 05:00 CET). A forced run
rebuilds every image from the apt layer down, which is the most expensive thing this repository
asks of CI, and at the weekend it competes with nobody's pull request. On that run -- or a manual
one with `force_rebuild` -- the build-image action skips the existence check *and* passes
`--build-arg APT_SNAPSHOT=<today>` to every image whose Dockerfile declares it. The first makes
buildx run; the second is what actually refreshes anything. Everything downstream is unchanged, so
the refreshed image is tagged, scanned, gated and pruned exactly as a normal build, and stale
alerts close themselves when the next scan of that category stops reporting them.

The date literal stays in the Dockerfiles, with a smaller job: it is a **floor** ("at least this
fresh"), and editing it is how a *specific tree* forces the refresh, since only that changes the
content hash and rebuilds every descendant immediately. The routine case no longer needs it.

What this concedes, stated rather than hidden: an image published under `hash-<digest>` may then
contain a package set that a local `docker build` of that tree would not reproduce. That is not a
new concession -- Ubuntu keeps one version per package, which is why `DL3008` is silenced and why
the versions were never pinned -- so the hash has always named the **inputs**, not the bytes.
Reproducing a particular CI run still works: that is what the `-sha-` tags are for, and they stay
on the manifest they were written against.

Three alternatives, and why not:

- **Pin package versions and let a bot bump them.** Rejected already, under
  [Build structure](#build-structure): Ubuntu's archive keeps one version per package, so a pin
  starts failing the moment a security update lands.
- **A scheduled job that edits the date and opens a pull request.** It keeps the hash honest, and
  it does not work here: a push or pull request made with `GITHUB_TOKEN` triggers no workflows, so
  the one change whose entire purpose is to rebuild the images would arrive with no image build to
  review. A personal access token would fix that by taking the guard off, which is a poor trade for
  a cosmetic gain.
- **A content-addressed cache buster** -- `ADD` of a URL whose checksum changes when the archive
  moves, such as the `noble-security` `Release` file -- so a forced rebuild is a full cache hit in
  the weeks when nothing changed. It is the better mechanism if the weekly rebuild ever costs too
  much CI time, at the price of a build that fails when a URL moves. Worth revisiting when the GPU
  images, which are far more expensive to rebuild, join the matrix.

Size expectation: `runtime-cpu` in the low hundreds of MB, `runtime-gpu` several GB. The ROCm
layer dominates and is reduced by installing the ROCm *runtime* rather than the full SDK in the
runtime image -- the SDK belongs only in `dev-gpu`.

## Pre-commit
It should be enforced that the code is formatted with clang-format and the documentation, which will be generated with Doxygen, in the code should be checked:
- Every function/class has documentation.
- Every argument is documented.
- Other linting (if possible) e.g. variable cases...

> This section is the *reasoning*. The resulting checks, and how to configure or silence one, are
> documented for use in `docs/CodeQuality.md`.

The question mark can be dropped: the **`pre-commit` framework itself is language-agnostic**. It
is a git hook runner that happens to be written in Python, and it drives hooks in any language,
including plain `system` hooks. The same `.pre-commit-config.yaml` structure as the Python
repository carries over directly, with C++ hooks substituted for black, ruff and mypy. The
framework needs a Python interpreter in the development image; that is the *only* reason one is
there, and it is kept light -- see
[Python in the images](#python-in-the-images-light-only-installed-with-uv). Note that the hooks
supply their own tools, so this stays light: the `clang-format` PyPI package ships a binary wheel,
and the hadolint, actionlint and shellcheck hooks fetch their own binaries.

### Three tiers, split by what a check needs

The organising principle is **what a check requires in order to run**, because that determines
where it can live without making commits slow or unreliable:

| Tier         | Requirement                          | Examples                                     |
| ------------ | ------------------------------------ | -------------------------------------------- |
| `pre-commit` | nothing but the changed files        | clang-format, whitespace, hadolint, actionlint |
| `pre-push`   | the whole tree, still local          | Doxygen documentation coverage                 |
| CI           | a **configured build**               | clang-tidy, `-Wdocumentation`, coverage        |

The middle column is the reason clang-tidy is **not** a pre-commit hook. clang-tidy needs
`compile_commands.json`, which only exists once CMake has configured a build directory. A hook
that silently skips when the file is missing gives different results to different developers,
which is worse than not having the check. clang-tidy therefore runs in CI, where the build is
guaranteed, and locally on demand through a CMake target.

Doxygen sits between the two: it needs no build, but it must see the whole tree, so it is too slow
for every commit and belongs at `pre-push`. `pre-commit` supports this directly with
`stages: [pre-push]`, so it is still one configuration file and one tool.

That hook exists, as `doxygen`, and it is the only occupant of the tier. It runs
`scripts/ci/docs.sh`, which `.github/workflows/docs.yml` also runs, so the local check and the CI
check cannot drift apart -- the argument `scripts/ci/coverage.sh` already makes for coverage. Two
details are load-bearing. It needs `pass_filenames: false` **and** `always_run: true`: the check is
of the tree as a whole rather than of a file list, and a push touching no C++ still has to run it.
And the script configures the **`doxygen` preset**, which exists so that the hook has a build
directory of its own -- a hook that rewrote the cache of the directory a developer is compiling in
would make `git push` trigger a full rebuild. That preset also sets `ALTX_ENABLE_TESTS=OFF`, so
pushing does not require GoogleTest, and hence does not require the network once
doxygen-awesome-css is populated.

In CI that hook is **skipped** in `pre-commit.yml` and enforced by `docs.yml` instead. The reason is
the no-container rule that workflow is built on: every other hook supplies its own tool at a pinned
version, which is what lets a bare runner agree with the image, and doxygen is the one tool that
cannot be pinned that way. Whatever doxygen an Ubuntu runner ships need not be the one `dev-cpu`
ships, while `WARN_AS_ERROR`, `MARKDOWN_ID_STYLE` and `HTML_COLORSTYLE` are all version-sensitive --
so installing it there would buy a second, differently-versioned opinion about the same tree rather
than a second check. `docs.yml` runs the same script inside the image on every pull request, so
nothing is lost; the push-stage step in `pre-commit.yml` stays for the next whole-tree hook that a
bare runner can actually run.

The one thing to know about running it by hand is that `pre-commit run --all-files` does **not**
include it: `default_stages: [pre-commit]` means the commit tier only, and the push tier needs
`pre-commit run --hook-stage pre-push --all-files`. A clean `--all-files` run therefore says nothing
about documentation coverage, which is exactly the kind of false reassurance worth writing down.

### Hooks

Carried over from the Python repository: `trailing-whitespace`, `end-of-file-fixer`, `check-yaml`,
`check-json`, `check-merge-conflict`, `no-commit-to-branch` (`main` and `master`), and
`check-added-large-files`.

> `check-added-large-files` matters more here than it did in Python. The plan commits `.h5`
> fixtures for the cross-language round-trip test, so the limit is the thing standing between the
> repository and someone committing a multi-gigabyte dataset. The Python repository allows
> `--maxkb=5000`; **500 is more appropriate** for fixtures that were deliberately chosen to be
> small.

Added for this project:

| Hook                            | Purpose                                          |
| ------------------------------- | ------------------------------------------------ |
| `mirrors-clang-format`          | formatting, on changed files                     |
| `omp-braces` (local)            | a `{` block after every OpenMP block directive   |
| `gersemi`                       | `CMakeLists.txt` and `*.cmake` formatting        |
| `hadolint`                      | the Dockerfiles in `docker/`                     |
| `actionlint`                    | the workflows in `.github/workflows/`            |
| `shellcheck`                    | the entrypoints and helper scripts               |
| `codespell`                     | typos, including in comments and documentation   |

The last four exist because this project carries far more non-C++ configuration than the Python
one did -- seven workflows, five Dockerfiles and a set of shell entrypoints -- and those are
exactly the files where a mistake is not caught until CI runs.

Four details settled when these were wired up:

- **`gersemi`, not `cmake-format`.** Its pre-commit manifest lives in a *separate* repository,
  `BlankSpruce/gersemi-pre-commit`; it was moved out of the tool repository at 0.27.1, and pinning
  the tool repository instead fails with "`.pre-commit-hooks.yaml` is not a file". Both carry the
  same version tags. Its default line length is already 80, matching `.clang-format`'s
  `ColumnLimit`, so no `args` are passed -- overriding them would also drop the manifest's `-i`.
- **`AleksaC/hadolint-py`, not the upstream `hadolint-docker` hook**, which shells out to
  `docker run` and therefore cannot work inside the development container that
  [Keeping the hook and the image in agreement](#keeping-the-hook-and-the-image-in-agreement) wants
  `pre-commit` run from.
- **`clang-format` is pinned to `v18.1.3`**, which is what Ubuntu 24.04 packages as
  `clang-format-18` and what `docker/dev.Dockerfile` installs. That equality is the whole point of
  the section above; a `rev` bump is a Dockerfile edit too.
- **`.hadolint.yaml` silences four rules, and only four.** The dividing line it maintains: a rule
  is disabled when hadolint is wrong about this repository (`DL3006` fires on `FROM base-${FLAVOR}`,
  a *stage* reference, while the real bases are pinned by digest; `DL3064` matches the *name*
  `ARG USERNAME`; `DL3001` objects to the headless `vim -c PlugInstall` that installs the editor's
  plugins) or when it argues with a decision already made here (`DL3008`, pin apt versions --
  Ubuntu's archive keeps only the current version of a package, so a pin fails as soon as a
  security update lands, and reproducibility is bought instead by digest-pinned bases and the
  per-Dockerfile content hash). Everything hadolint is *right* about is fixed in the Dockerfile.
  A configuration entry hiding a real defect is worse than not running the linter.

### Ruff and mypy stay, for `scripts/`

Above, the C++ hooks *substitute* for black, ruff and mypy. That is right for the source tree and
wrong for `scripts/`, which holds real Python: `scripts/ci/images.py` and
`scripts/ci/prune_packages.py` decide every image tag in CI, and `scripts/gen_reference.py` will
generate the correctness oracle. Those files are load-bearing and unreviewed by any compiler, so
`ruff` and `mypy --strict` run on them, scoped to `^scripts/.*\.py$`.

`black` and `pydocstyle` do **not** come across, even though the Python repository has both:
`ruff format` and ruff's `D` rules do the same work in one hook. Of the two `nbqa` hooks only
**`nbqa-mypy`** does: both ruff hooks declare `types_or: [python, pyi, jupyter]` and ruff reads
`.ipynb` natively, so `nbqa-ruff` and `nbqa-black` would report the same findings a second time.
mypy has no such support, which is the one real gap nbqa fills. It is configured now, before the
first notebook exists, so that notebook is checked on the day it is added.

The settings live in a **`pyproject.toml` that has no `[build-system]` and no `[project]` table**.
Both tools read `[tool.*]` from it with no other setup, which is the only reason the file exists;
it is a config carrier, not a package manifest. A `[project]` table would declare this repository
to be a distributable Python package, which it is not.

It has one side effect worth knowing about before it is rediscovered as a mystery: `uv` reads any
root `pyproject.toml` as a project, so a bare `uv run scripts/ci/images.py` now materialises a
`.venv/` in the working tree. Ad-hoc runs pass `--no-project`; CI is unaffected, since the
workflows invoke these scripts with `python3`.

Two mypy details that are not obvious and will otherwise be rediscovered:

- pre-commit passes **explicit filenames**, and an explicit path overrides `files`/`exclude` in
  `pyproject.toml`. Scoping has to be expressed with the hook's `files:` key.
- the hook runs mypy in an **isolated environment** without the project's dependencies, so stub
  packages are listed in `additional_dependencies` (`types-PyYAML`) and everything else is covered
  by `ignore_missing_imports`.

Because `prune_packages.py` imports `images.py`, the hook sets `pass_filenames: false` and passes
the directory. Checking one of a pair of files in isolation reports different errors from checking
both, which would make `pre-commit run` and `pre-commit run --all-files` disagree.

For an occasional exception, prefer `# type: ignore[code]` on the offending line -- with the code
in brackets, since `strict` rejects a bare one -- and fall back to a `[[tool.mypy.overrides]]`
block per module, switching off the single `strict` sub-flag that is in the way rather than
`strict` itself.

### Documenting every function and every argument

This is enforceable, but only with the right Doxygen settings, and there is a trap:

```
EXTRACT_ALL           = NO                    # YES SILENTLY DISABLES the check below
WARN_IF_UNDOCUMENTED  = YES                   # "every function/class has documentation"
WARN_NO_PARAMDOC      = YES                   # "every argument is documented"
WARN_AS_ERROR         = FAIL_ON_WARNINGS      # report everything, then fail
```

`EXTRACT_ALL = YES` is the common default and it **suppresses undocumented-entity warnings**,
because it tells Doxygen to document everything whether or not the author wrote anything. With it
set, `WARN_IF_UNDOCUMENTED` has no effect and the check appears to pass while enforcing nothing.
`FAIL_ON_WARNINGS` is preferred over plain `YES` because it completes the run before failing, so
one push reports every missing comment rather than only the first.

There is a **second trap, discovered while implementing `docs/Doxyfile.in`**, and it disables the
same check just as completely: Doxygen attributes a namespace-scope or global function to the
*file* it is declared in, and ignores the documentation of such entities unless that file carries a
`@file` block. A header without one is not undocumented -- it is invisible. `WARN_IF_UNDOCUMENTED`
and `WARN_NO_PARAMDOC` then have nothing to report about anything in it, and the run passes. It was
verified on Doxygen 1.9.8 with a header holding an undocumented function and a `@param` naming an
argument that does not exist: without a `@file` block the run is clean and exits 0; with one, both
are reported and the run fails. **Every header therefore opens with a `@file` comment**, and that
is a rule about the code rather than a setting, which is why it is written here as well as in the
Doxyfile.

**Namespaces are the third trap.** An undocumented namespace gives no warning, but Doxygen leaves it
and everything below it out of the namespace list, which was empty for as long as `altx` itself had
no description. Each namespace therefore carries one `@brief`, in the header that introduces it:
`altx` in `core/Real.hpp`, `altx::backend` in `backend/Backend.hpp`, and so on.

A complementary check runs in CI, on the compiler rather than on Doxygen: **`-Wdocumentation` and
`-Wdocumentation-pedantic`** (Clang) verify that a doc comment *agrees with the code* -- a
`\param` naming an argument that does not exist, a documented return on a `void` function, a
parameter renamed without updating its comment. Doxygen catches documentation that is **missing**;
`-Wdocumentation` catches documentation that is **wrong**. The second failure mode is the one that
appears later in a project's life, when signatures change and comments do not.

### Naming conventions

clang-tidy's `readability-identifier-naming` covers the "variable cases" requirement, configured
per entity kind in `.clang-tidy`, and it can auto-fix.

There is a predictable conflict to plan for. The Python configuration already disables `N802`,
`N803` and `N806` because the algorithm is written in mathematical notation -- `R`, `L`, `K`, `P`,
`S`, `M`, `m`, `tau`, `nol`. The C++ port inherits those names, and a strict
`readability-identifier-naming` will reject most of them. Rather than weakening the rule
everywhere or annotating every occurrence with `NOLINT`, the resolution is to **confine the
mathematical names to the layer that implements the mathematics** -- the backends and the
algorithm classes -- and require descriptive names everywhere else, which is where an unfamiliar
reader will be. The exception list belongs in `.clang-tidy` with a comment pointing at this
paragraph.

### The clang-format configuration

`ALT-CPP` already has a `.clang-format`: Google-based, `IndentWidth: 4`, `ColumnLimit: 80`,
`PointerAlignment: Left`. The indent width and column limit are a reasonable house style and are
worth carrying over. Five changes:

1. **Commit a minimal delta, not a `--dump-config` output.** The existing file is a full dump of
   every option for one clang-format version. New releases add options and occasionally change
   defaults, so a full dump silently pins the project to the assumptions of the version that
   produced it and produces large, meaningless diffs on every upgrade. `BasedOnStyle: Google` plus
   the five or six genuine overrides expresses the same intent and survives upgrades.
2. **`PointerAlignment: Right`, reversing `ALT-CPP`.** `int *p`, not `int* p`: the star binds to
   the declarator, not to the type, which is what the grammar says and what makes `int *p, *q`
   read correctly rather than looking like it declares two pointers when written `int* p, q`.
3. **Set `DerivePointerAlignment: false`.** The existing file sets `PointerAlignment` and then
   leaves Google's `DerivePointerAlignment: true` in place, which tells clang-format to infer
   the alignment *per file* from what is already there -- so the explicit setting is ignored and
   `int* p` and `int *p` can both persist in different files. The setting above is inert without
   this one.
4. **`BreakBeforeBraces: Allman`, reversing Google's `Attach`.** Braces go on a line of their own,
   after `if`, `for`, `while`, `switch`, `else` and `catch` as well as after a function, class or
   namespace header. It stays a *named* style rather than `Custom` with a `BraceWrapping:` block:
   the block is fifteen keys, most of them wrapping decisions this project has no opinion about,
   and committing all fifteen would be the `--dump-config` mistake of point 1 in miniature.

   `Stroustrup` is the near miss -- it breaks only before function definitions, `else` and
   `catch`, leaving `if`, `for`, `while` and `switch` attached, which is not what the rule means
   to anyone reading the result.

   Google's `AllowShort*` options are orthogonal to this and are left alone, so a short function
   body and a short lambda still fit on one line. That is deliberate: breaking them turns a
   one-line accessor into four lines and makes every STL algorithm call four lines taller, for no
   gain in the readability the brace rule is about. `AllowShortFunctionsOnASingleLine: Empty` and
   `AllowShortLambdasOnASingleLine: Empty` make the rule literal if that judgement changes. A
   braced `if` or `for` body is a separate option again, `AllowShortBlocksOnASingleLine`, which
   Google already sets to `Never`.
5. **`InsertBraces: true`: braces around every body, one-liners included.** clang-format *adds* them
   after `if`, `else`, `for`, `while` and `do`, rather than only complaining. A region's extent is
   then read off its braces, and a second statement added under an unbraced `if` cannot silently
   fall outside it. A `#pragma` is an opaque line to clang-format, though, so a single statement
   under `#pragma omp critical` or `#pragma omp parallel` stays unbraced. clang-tidy's
   `readability-braces-around-statements` does not look at OpenMP either. That half is a local
   pre-commit hook, `scripts/check_omp_braces.py` (`omp-braces`). It requires a `{` block after
   every *block* directive.
   - **Loop directives are skipped.** After `parallel for`, `simd` or `taskloop` the `for`
     statement itself must follow, a brace there is a compile error, and `InsertBraces` already
     braces the loop body.
   - **`atomic` is skipped** because it must be followed by an expression, and so are directives
     that take no statement at all.
   - **Unknown directives are not checked**, so a newer OpenMP spelling produces a missed check
     rather than a false positive.
   - **It reports and does not fix.** Where the closing brace goes is a statement boundary, which a
     line-based script should not guess.
   - **It is `language: system`.** It uses only the standard library, so there is no hook
     environment for `dev.Dockerfile` to bake or prune.

   clang-format's documentation warns that `InsertBraces` lacks full semantic information and can
   brace a macro-built body wrongly, so a commit that it reformats deserves a look at the diff.

### Keeping the hook and the image in agreement

clang-format output differs between major versions, so a developer running a different version
from CI will fight an endless reformatting loop. The version is pinned in **one** place and
consumed by both: the `rev` of `mirrors-clang-format` and the `clang-format` installed in
`dev-cpu` must match, and the simplest way to guarantee that is to **run `pre-commit` inside the
development container**, where they are identical by construction.

### Version consistency: not a check

The original plan listed "check that the version in the argparse and the documentation is
consistent with the latest git tag" as a pre-commit item. It is deleted here, because the version
is **derived** rather than duplicated -- see
[Version consistency](#version-consistency) under CI/CD. There is nothing to check when there is
only one source.

## Github CI/CD

### Workflows

| Workflow            | Trigger                                            | Does                                                    |
| ------------------- | -------------------------------------------------- | ------------------------------------------------------- |
| `pre-commit.yml`    | push to **any** branch, pull request, manual       | the same hooks as the local pre-commit                   |
| `docker-images.yml` | push to `main` / `**docker**` / `v*`, PR, manual, **weekly** | build the images *this event can have changed*, and only if the content hash is absent; push and Trivy-scan. A pull request additionally excludes `src`/`apps`. The weekly run rebuilds every image regardless and refreshes apt |
| `build-test.yml`    | push to **any** branch, pull request, manual       | the preset matrix: configure, build, `ctest`, coverage   |
| `nightly.yml`       | schedule                                           | sanitizers, GPU build, Trivy, benchmarks                 |
| `release.yml`       | push of git tag `v*`                               | rebuild all, version tags, Trivy gating, GitHub release  |
| `docs.yml`          | push to `main` / `v*`, pull request, manual        | Doxygen; **builds** on all four, **publishes** to GitHub Pages only from `main` and a tag |

`pre-commit.yml`, `docker-images.yml`, `build-test.yml` and `docs.yml` exist so far; the rest
arrive with the code they test.

The build-versus-publish split in `docs.yml` is a **revision of the original plan**, which had it
run on a push to `main` and on a tag only. `WARN_AS_ERROR = FAIL_ON_WARNINGS` makes the
documentation-coverage rule a *gate*, and a gate whose first run is after the merge is one that
breaks `main` instead of protecting it. The `pre-push` hook covers the same ground locally, but
only for somebody who installed it and did not reach for `--no-verify`, and not at all for a fork's
pull request. Building on a pull request costs about a minute; publishing from one would put an
unreviewed branch's documentation on the site, so the deployment job is gated on the ref rather
than on the event -- a `workflow_dispatch` from a feature branch must not publish either.

`build-test.yml` and `docs.yml` both run inside `dev-cpu` at the content hash resolved from the
working tree, so the resolution lives in `.github/actions/resolve-image` rather than in either of
them. The rule that no data flows between workflows -- only the guarantee that both compute the
same name from the same tree -- holds exactly as long as there is one implementation to compute it
with; two copies would be two answers to the question "which image is this tree's", and they would
diverge silently, since each is only ever read in the workflow that owns it.

Three decisions inside `build-test.yml` that the table does not show:

- **It runs inside `dev-cpu`, at the content hash resolved from the working tree**, not on a bare
  runner. `runtime-cpu` is compiled inside that image, so a job that built anywhere else would be
  testing a toolchain nothing ships with. The hash is computed by `scripts/ci/images.py`, the same
  resolver `docker-images.yml` builds with, which is the "no data flows between jobs" rule applied
  across two workflows. The one case it cannot cover is a pull request that *changes* the
  development image: the two workflows are triggered together and GitHub orders neither, so the
  tag may not exist yet. The job then falls back to `dev-cpu:edge` and says so with a warning
  annotation, rather than failing on a race.
- **`-Werror` is a `-D` flag on the configure line, not a `ci-*` preset.** The plan's
  [Three compiler-flag decisions](#three-compiler-flag-decisions) says the CI presets turn it on;
  in practice that would mean a parallel configure, build and test preset for every configuration
  to express one cache variable, and two preset families that drift apart. One flag in one
  workflow step keeps the preset a developer runs and the preset CI runs literally the same
  object.
- **Coverage runs on every push and pull request**, though only a push to `main` commits the badge.
  The plan scheduled it for merges only; it costs about a minute and the number is most useful
  while the change that moved it is still open.
- **The preset matrix is chosen from the ref, not from the event.** `main` and a manually
  dispatched run get all four CPU presets; everything else -- a branch push, a pull request -- gets
  the fast pair. Testing `github.ref` rather than `github.event_name` is what makes that one rule
  instead of two: a pull request's ref is `refs/pull/N/merge`, so it falls on the right side
  without a second condition.
- **`defaults.run.shell: bash`, stated rather than inferred.** The documented default is `bash -e`
  with a fallback to `sh`, and in a container job the fallback is what happens even though
  `dev-cpu` has bash at `/usr/bin/bash` and on `PATH`. The symptom is remote from the cause --
  `set: Illegal option -o pipefail`, from dash, on a line that has nothing to do with the step's
  purpose -- and it cost one red run on `main`. Every `run` here uses `set -o pipefail`, `${VAR,,}`
  or `[[ ]]`, so none of them is portable to `sh` by accident.

### Coverage

`scripts/ci/coverage.sh` is the whole of it, and CI calls that script rather than spelling the
steps out in YAML -- the same "CI is a second consumer" rule the Dockerfiles follow, so a coverage
number can be reproduced locally in one command.

Two details are not obvious and were both found by doing it:

- **Two captures, not one.** A translation unit that is never executed writes no `.gcda`, so it is
  absent from the report entirely -- the least covered code silently leaving the denominator. A
  `--capture --initial` pass reads the `.gcno` files, giving every instrumented line a zero, and
  the merge of the two is the honest number. The `cli.runs` CTest entry exists for the same
  reason: `apps/` is only covered if something actually executes the binary.
- **lcov 2.0 turns three warnings into errors**, and all three are properties of this project
  rather than defects: `mismatch` (gcov's function end lines disagree with the source for anything
  macro-expanded -- every `TEST()`), `unused` (a `--remove` pattern matching nothing) and `empty`
  (what `--capture --initial` legitimately produces). They are listed in `--ignore-errors` with
  that reasoning next to them.

The badge is generated by `scripts/ci/coverage_badge.py` and **committed** -- as the Python
implementation does, rather than fetched from shields.io -- but to an orphan `badges` branch holding
that one file in one force-pushed commit, not to `.badges/` on `main`. The original design committed
to `main`, and stopped working when the ruleset on `main` began requiring a pull request for every
change, the Actions token included. The README links to the branch by its raw URL, which works
while the repository is public; a private one would need the badge served some other way. The percentage is computed from the
tracefile's `LH`/`LF` records rather than by parsing `lcov --summary`, whose output is meant for a
terminal -- and whose `--list` and `--summary` already disagree on how to present it.

Three decisions inside `pre-commit.yml` that are not obvious from the table:

- **Every branch, not just `main` and pull requests.** The checks are cheap -- under a minute cold,
  and the hook environments are cached -- and their value is entirely in how early they arrive.
  Learning that a file is unformatted when a pull request is opened is the delay the job exists to
  remove. Tags are excluded: a tag names a commit that was already linted as a branch. The cost is
  that a push to a branch with an open pull request runs the job twice; that is accepted rather
  than deduplicated, because the two runs check different trees -- `pull_request` runs against the
  merge of head into base, `push` against the branch as written.

- **`SKIP=no-commit-to-branch`.** That hook is a statement about the branch a developer is working
  on. The one place it would ever fire in CI is the push event *on* `main` -- after the pull
  request carrying the change has been reviewed and merged -- where it can only fail a job for
  something no longer preventable.
- **It does not run inside `dev-cpu`.** [Keeping the hook and the image in
  agreement](#keeping-the-hook-and-the-image-in-agreement) argues for running `pre-commit` in the
  container, and that is still the right advice for a *developer*, whose editor and manual
  `clang-format` invocations use the image's binary. It is not needed for the hook itself:
  `mirrors-clang-format` is a `language: python` hook that installs the pinned `clang-format`
  wheel, so it never touches `/usr/bin/clang-format-18` and a plain runner formats identically. The
  `rev` pin is what enforces agreement, in every context. Using the image here would also make
  linting wait on the image build, and deadlock on a pull request that changes a Dockerfile.

The separate
`cleanup.yml` originally planned here is **not** wanted: registry pruning is a `prune` job inside
`docker-images.yml`, because what a build supersedes is known exactly at the moment it publishes
and only approximately a week later. See [Registry hygiene](#registry-hygiene).

`docker-images.yml` and `build-test.yml` form a dependency chain: the first publishes the
content-addressed dev image tag, the second computes that same tag from the working tree and
consumes it as a `--build-arg BASE_IMAGE`, and the runtime images are assembled from the compiled
artefacts. This is the same layering described under [Build structure](#build-structure),
expressed as a job DAG.

**No data flows between the jobs, only ordering.** Every image reference is a pure function of the
working tree, computed by `scripts/ci/images.py` from `docker/images.yaml`, so a job that needs
`dev-cpu` derives its tag itself and necessarily agrees with the job that built it. This
sidesteps the fact that the outputs of a matrix job are shared by all of its entries and overwrite
each other. The workflow contains **no image name at all**: one job per *tier* of the parent
graph, each with a `strategy.matrix` filled from the resolved plan, which is why adding an image
is a `docker/images.yaml` edit and only adding a *layer* is a workflow edit.

**Which branches build.** `main` and `v*` are obvious. Beyond them, any branch whose name contains
`docker` builds and scans too, on the grounds that the branch where the images are being changed is
exactly the branch that must not wait for a pull request to discover that a Dockerfile no longer
builds -- and the cost is near zero, since the content-hash check skips a build whose inputs have
not changed.

**Which images build, within the branches that do.** The content-hash check makes a *build* cheap
to skip, and leaves everything around it: on a push that changes no image, three jobs still set up
buildx, log in, retag and run two Trivy scans each, per image. So `prepare` narrows the matrix
itself. An image is in it when a file it is built from changed -- its Dockerfile, its `inputs`, its
`payload_inputs`, or, recursively, anything its parents are built from -- and is left out
otherwise. `docker/images.yaml` and `scripts/ci/images.py` count as a change to *every* image: the
first holds the descriptions and build arguments, the second defines the hashing rule, and neither
appears in any glob.

Skipping is safe rather than merely cheap, and for one reason worth stating: an image is only ever
left out when its content hash is unchanged, so the `hash-` tag it would have published **already
exists**. `build-test.yml` computes that same tag from the same tree and finds it, exactly as it
would have after a rebuild. The resolver fails open -- a base commit it cannot diff against, from a
new branch, a force-push or a shallow clone, means "build everything" -- because a needless rebuild
costs minutes while a wrongly skipped one leaves the registry a commit behind with nothing to say
so.

**A pull request also excludes `src/` and `apps/`**, through the `payload_inputs` key those globs
now live under in `docker/images.yaml`. They are what `runtime-cpu` *compiles*, not how it is
built, and `build-test.yml` compiles the same sources from the same commit in parallel -- so
assembling the release image on a pull request spends minutes to prove what the preset matrix is
already proving. The build files stay under `inputs`: a renamed preset breaks `runtime.Dockerfile`,
which names the presets it builds, and the preset matrix would not notice. A push to `main`, a
`v*` tag and a `**docker**` branch all ignore the distinction, so a *published* image always
matches its commit.

**The required status check is therefore `gate`, not a tier.** A skipped job reports no status at
all, so requiring a per-image job name would leave a pull request waiting for a check that is never
coming -- and those names come from the matrix, so they change with `docker/images.yaml`. `gate`
always runs, treats `skipped` as a pass and fails only on a real failure.

**Those branches also move `edge`.** The alternative -- immutable tags only until a merge -- was
tried first and is the more conservative rule, but it makes the image packages unobservable
during precisely the work that changes them: `dev-cpu:edge` would keep pointing at the last merge
while the branch that rewrites the image publishes nothing anyone can pull by name. `edge` means
"newest development image", and an image-work branch is where the newest development image is.

The price is stated rather than hidden: `edge` may point at unmerged work, and an abandoned branch
leaves it there until the next push to `main` *that rebuilds that image* -- which, since the matrix
was narrowed, is no longer every push to `main`, and at the outside is the weekly forced run. That is tolerable because `edge` is a convenience
tag for humans and nothing consumes it -- **CI still pins `hash-…` exclusively**, so no build
result depends on which commit `edge` happens to name. Two limits keep it from spreading:

- **`latest` is never written by a branch build.** It means "newest release" and is a `v*`
  artefact only.
- **A pull request writes no moving tag at all**, even from a `*docker*` branch: its `GITHUB_REF`
  is `refs/pull/N/merge`, and that merge commit exists in no one's clone. `edge` follows branches,
  not synthetic merges.

### What runs when

The constraint is that a pull request must stay fast enough to be useful, while a merge to `main`
can afford breadth.

**Per push to any branch, and per pull request (target: under ten minutes)**

- `cpu-omp-release`: build and full `ctest`. This is the primary configuration.
- `cpu-serial-debug` with ASan and UBSan: build and full `ctest`. Cheap, and it catches undefined
  behaviour that the release build hides.
- Coverage, for the number in the job summary. The badge is only written from `main`.
- `pre-commit`.
- **No image build at all**, unless the change touches what an image is built from -- and a change
  under `src/` or `apps/` does not count here, since the presets above already compile it. See
  [Workflows](#workflows).

The original rule here was "per pull request". It is **per push**, on the same reasoning
`pre-commit.yml` already applies to linting: the value of a check is in how early it arrives, and
learning that a branch does not compile when the pull request is opened is exactly the delay worth
removing. The branch and the pull request therefore build the same pair twice, which is accepted
rather than deduplicated for the reason recorded there -- `push` tests the branch as written,
`pull_request` tests its merge into the base, and those are different trees.

**Per merge to `main`**

- All CPU presets, release and debug.
- Coverage, from `coverage`, uploaded as a badge in the manner of the Python repository.
- **`cpu-omp-mpi-release` with `mpirun -n 4 --oversubscribe`.** A hosted runner has four vCPUs, so
  four ranks oversubscribe, but oversubscription affects speed and not correctness: the
  decomposition, the allgather and the collective HDF5 writes are all genuinely exercised. The
  MPI implementation can therefore be *finished and verified* in CI with no cluster; only the
  scaling numbers need real hardware.
- The cross-language round-trip against the committed Python fixtures.
- Every image the merge actually changed, rebuilt and published — `src/` and `apps/` do count
  here, unlike on a pull request, because this is where `runtime-cpu` has to start matching the
  commit again.

**Nightly**

- Full sanitizer sweep, including TSan on the OpenMP build.
- The synthetic-dataset benchmark from development stage 4, with results retained so regressions
  are visible over time.
- Trivy over all images.
- The GPU build, see below.

### The GPU job builds, and still runs the tests

GitHub-hosted runners have no AMD GPU, so a HIP job can normally only prove that the code
compiles. Here it can do better, because **the backend is chosen at run time**: the binary built
by `gpu-hip-release` contains both backends, so on a GPU-less runner

```
altx-hip --device cpu
```

runs the entire test suite. The GPU job therefore validates that the HIP translation unit
compiles and links, *and* that the rest of the program is unbroken, on hardware that has no GPU.
Only the correctness of the device kernels themselves has to wait. This is a concrete payoff from
choosing a runtime seam over compile-time dispatch.

The GPU job is nightly, not per-PR: the ROCm toolchain image is several gigabytes, and pulling it
would dominate pull request latency.

### Runner constraints

Hosted `ubuntu-latest` runners provide four vCPUs, 16 GB of RAM and roughly 14 GB of free disk.
The disk is the binding constraint once ROCm is involved, so the GPU jobs need a disk-reclaim step
before the pull. Registry-backed build caching, as `docker-builder` already uses
(`type=registry,mode=max`), applies here unchanged and matters more, since a C++ toolchain layer
is far more expensive to rebuild than a `pip install`.

### Build documentation with Doxygen
The HTML documentation of the code should be build automatically with Doxygen. The docker images should be scanned for vulnerabilities.

Doxygen runs on every pull request and on every push to `main` and to a release tag, and publishes
to GitHub Pages from the last two only -- see the [workflow table](#workflows) for why the build
and the publication are separated. The workflow's build step is `scripts/ci/docs.sh`, which is also
the `doxygen` pre-push hook, so the gate a developer meets locally and the gate a pull request meets
are the same command. Warnings are errors, which is what makes the "every function and
every argument is documented" rule of the [pre-commit section](#pre-commit) enforceable rather than
aspirational. Note the `EXTRACT_ALL = NO` requirement documented there, and the `@file` requirement
beside it: either one missing makes the check silently enforce nothing.

Two implementation notes that the settings alone do not convey. The Doxyfile is a `configure_file`
template, and it is regenerated by `cmake/GenerateDoxyfile.cmake` **on every build of the `docs`
target** rather than once at configure time, for exactly the reason the version header is
(`cmake/Version.cmake`): `PROJECT_NUMBER` comes from `git describe`, and a commit on the current
branch does not touch `.git/HEAD`, so a configure-time substitution would keep labelling the
published site with whatever commit created the build directory. And `WARN_LOGFILE` is deliberately
left blank: naming a file sends warnings there *instead of* to stderr, so a run that fails on
`FAIL_ON_WARNINGS` would print nothing at all and the reason would have to be downloaded as an
artefact.

The site is styled with **doxygen-awesome-css**, fetched by `docs/CMakeLists.txt` and pinned to a
commit rather than to a tag -- a tag can be moved, and the appearance of the published site should
not change because an upstream maintainer retagged. It is a stylesheet and not a library: the
repository ships no `CMakeLists.txt`, so `FetchContent_MakeAvailable` populates it and calls no
`add_subdirectory`, nothing is compiled, and nothing of it reaches the install tree. It is attached
with `HTML_EXTRA_STYLESHEET`, which *appends* to Doxygen's own stylesheet, rather than with the
deprecated `HTML_STYLESHEET`, which replaces it and therefore breaks on every Doxygen upgrade. The
cost is that `ALTX_ENABLE_DOCS=ON` now needs the network at configure time, exactly as
`ALTX_ENABLE_TESTS` does for GoogleTest, with the same `FETCHCONTENT_SOURCE_DIR_…` escape hatch.

The theme is **four settings, not one**: `HTML_EXTRA_STYLESHEET` selects it, and `DISABLE_INDEX =
NO`, `GENERATE_TREEVIEW = YES` and `FULL_SIDEBAR = NO` select the layout it is written for. The
Doxyfile comment above `DISABLE_INDEX` suggests setting it to `YES` when a treeview exists; doing so
silently switches to the theme's *sidebar-only* variant, which needs `FULL_SIDEBAR = YES` and a
second stylesheet as well, and looks broken without them.

`HTML_COLORSTYLE = LIGHT` is a **requirement of the theme on Doxygen 1.9.5 and newer, not a
preference**, and the reason is worth recording because the failure is a plausible-looking page
rather than an error. Doxygen implements its colour styles by rewriting literal colour values
throughout the generated `doxygen.css`: between a `LIGHT` and a `DARK` run of this project's
Doxyfile, 466 lines of that file differ and **not one of them is a custom-property declaration**.
So the theme cannot override them through the cascade the way it overrides its own variables. The
result of combining them is not a dark site but a half-recoloured one -- Doxygen's dark literals
wherever the theme does not restyle, the theme's light values wherever it does.

`LIGHT` does not mean the site is always light. `doxygen-awesome.css` carries its own
`prefers-color-scheme: dark` block, so a reader whose browser or desktop is in dark mode gets the
theme's dark palette, which is designed rather than derived from a hue rotation. The setting decides
*which stylesheet owns the decision*, not which colours a reader sees. A **manual** toggle is the
one part deliberately not taken: it requires a custom `HTML_HEADER`, and a header generated by
`doxygen -w` is coupled to the version that produced it, so a Doxygen upgrade can render it subtly
wrong in a file nobody remembers is generated. Following the reader's system preference costs
nothing and cannot rot.

Three of the theme's optional extensions *are* taken: a **copy-to-clipboard button on every code
fragment**, which matters for pages that are mostly commands; an **interactive table of contents**
that follows the reader's position, which matters for pages long enough to need one; and a
**permanent-link anchor on every heading**, so a section of a page can be cited rather than
described. Their appearance is already in `doxygen-awesome.css`; only the scripts are missing, and
one of them -- the interactive table of contents -- silently needs `GENERATE_TREEVIEW = YES`, which
the theme's layout already requires, because it attaches its scroll handler to an element no other
layout produces. Doxygen 1.9.8 has no `HTML_EXTRA_SCRIPT` to match `HTML_EXTRA_STYLESHEET`, so
JavaScript can reach the page only through
`HTML_HEADER` or `HTML_FOOTER`. Both are coupled to the Doxygen version that generated them, so the
choice is which one to own: the footer is fifteen lines of navigation path, the header is
seventy-four lines of stylesheet links, treeview and MathJax bootstrap. `docs/footer.html` is
therefore the one file in this setup that is generated *and* committed; it records the version it
came from, and a Doxygen upgrade means regenerating it and re-applying the script block. The scripts
themselves travel through `HTML_EXTRA_FILES` rather than a CDN, so the site has no run-time
dependency beyond MathJax, which is one because vendoring a TeX renderer is a different order of
size.

Two things about that file are worth knowing before editing it, both learned the hard way: Doxygen
copies the footer's HTML comment into **every** generated page, and it expands its own
`$`-markers inside comments as well as outside them. A comment there explaining what `$navpath` and
`$generatedby` are therefore publishes itself on every page *and* rewrites itself into nonsense on
the way. The reasoning lives in `docs/Doxyfile.in` under `HTML_FOOTER`; the footer carries a pointer
to it and nothing more.

Prose documentation lives in `docs/` as Markdown carrying a Doxygen `@page` command, so it appears
under "Related Pages" in the same HTML output as the API reference rather than as a second,
separate site. `docs/DevelopmentEnvironment.md` (`@page development_environment`) is the first of
these: the image matrix, the ways of running the containers, and the editor tooling. The Doxyfile
must therefore list `docs/` in `INPUT` alongside `src/`, and set
`USE_MDFILE_AS_MAINPAGE = docs/mainpage.md`.

`docs/DoxygenLayout.xml` groups the sidebar the way the header menu is grouped. By default Doxygen
lists the sections of the main page and the pages of `docs/` side by side at the top level, where a
section cannot be told from a page. The file wraps each in a `usergroup` tab and holds only the
`navindex` part of a layout; Doxygen keeps its defaults for the rest.

`README.md` describes the method, how to start a session, build, debug and contribute, and how to
cite the articles. The main page of the site repeats the method and adds the state of the port. Other
container configurations and the details of the editor tooling belong on the page above.

Vulnerability scanning follows `docker-builder`: Trivy with `scanners: vuln`, SARIF uploaded to
the GitHub Security tab under a per-image category, `ignore-unfixed: true` and a `.trivyignore`.
Every image gates on HIGH or CRITICAL, for the reasons recorded under
[Vulnerability scanning](#vulnerability-scanning). Each image is scanned in its own build job --
hence the per-image category, without which every upload would resolve the previous image's alerts
as fixed.

Three details that are not obvious:

- **The SARIF run cannot also be the gate.** `trivy-action` unsets the severity filter whenever the
  format is `sarif` (`unset TRIVY_SEVERITY` in its entrypoint, announced in the log as "Building
  SARIF report with all severities"), on the reasoning that code scanning wants everything and
  filters at display time. Attach `exit-code` to that step and the build gates on *every* severity
  while `defaults.trivy.severity` quietly means nothing -- which is how the first gated build
  failed, on a lone UNKNOWN-severity advisory against `golang.org/x/sys` inside the `actionlint`
  binary. So there are two runs: SARIF first with `exit-code: 0`, then the upload, then a `table`
  run that carries the severity filter and the exit code. The order matters as much as the split;
  gate first and a failure means nothing reaches the Security tab.
- **The scan runs even when the build was skipped.** An image whose content has not changed still
  accumulates new CVEs, and it is precisely the unchanged base image that everything else is built
  on. Skipping the scan with the build would mean a base image is scanned once and then never
  again.
- **The scan targets the `hash-…` reference**, not a locally built tag, so the same step works
  whether the image was just built, was built weeks ago, or was loaded into the runner's daemon by
  a fork pull request that may not push. The SARIF upload is the one part that a fork cannot do:
  its `GITHUB_TOKEN` has no `security-events: write`, so the upload is skipped there rather than
  failing the job for a reason unrelated to the image.

### Run tests
The tests should be run automatically and code coverage should be calculated.

Test binaries are registered with CTest and labelled, so that a job can select a subset:
`unit`, `integration`, `mpi`, `gpu`, `slow`. The pull request jobs run everything except `slow`
and `gpu`.

### Version consistency

The plan asks for a check that the version in the argument parser and the documentation matches
the latest git tag. A check is the wrong mechanism: **derive the version instead**, with
`git describe --tags` feeding `Version.hpp.in` through `configure_file`, and have the argument
parser and the Doxygen configuration both read that single value. Then the versions cannot
disagree, and no CI job is needed to confirm it. The one thing still worth verifying is that a
release build was made from a clean, tagged commit, which `git describe --dirty --exact-match`
answers in one line in `release.yml`.

## High performance computing libraries

### HDF5
The inputs and outputs of the code should be saved to .csv and to .h5 files. For the .h5 files, it should be possible to read and write in parallel from and to the files if the filesystem is suitable.

In the code there should be a wrapper for the low-level C API.

The program parameters (ang full git hash), optionally the law-vectors, optionally the multiplied matrices, and the extracted features should be stored.

All of this goes into **one** file with optional groups, specified normatively under
[File formats](#file-formats). That schema is a bidirectional contract with the Python
implementation and must not be changed without a `format_version` bump.

### OpenMP
The serial and the OpenMP code should be the same but sometimes the OpenMP is enabled and sometimes disabled.

#### One thing breaks "the same source"

`#pragma omp` directives vanish when the compiler is invoked without `-fopenmp`, so the
directives themselves need no guarding. The **runtime API** does not: `omp_get_thread_num()` and
`omp_get_max_threads()` become undefined symbols, and guarding each call site with `#ifdef
_OPENMP` would scatter conditionals through the algorithm -- exactly what
[the two-axis design](#two-orthogonal-axes-not-three-versions) forbids.

The fix is a shim, `src/core/Omp.hpp`, exposing `altx::omp::thread_num()` and `max_threads()`
which return `0` and `1` when `_OPENMP` is undefined. **One `#ifdef`, in one file**, and the
algorithm never mentions OpenMP outside a pragma.

#### Where the parallelism goes

**Training** parallelises over a flattened `(instance, window)` index space. The channels are an
inner loop and not part of the index: a law index is shared by all channels, in `P` of shape
`(m, l, n_laws)` as in `P_classes`, so a slice that ended between two channels of a window would own
half a column. It has to be flattened rather than `collapse(2)`, because instances have different `train_length` values and
the loop nest is therefore not rectangular. That flat index space is the same one
[MPI splits](#parallel-decomposition), so a single decomposition serves both axes -- which is what
makes MPI+OpenMP a combination rather than a third implementation.

**Transforming** parallelises over instances in `transform_set`. For a single instance there are
no instances to spread, so the parallelism moves inward to the row blocks of
[the projection loop](#the-projection-is-a-thin-k-gemm-and-m-may-not-fit). These are two separate
parallel regions selected by which level is non-trivial; they are never nested.

#### "The same code" should also mean the same numbers

The requirement is worth reading strictly: serial and OpenMP builds should produce **bitwise
identical output**, not merely similar output. That is achievable here, and it converts the
serial-versus-OpenMP comparison from a tolerance check into an exact one, where any difference at
all is a bug rather than noise. Two things are needed.

**Compact the laws with a prefix sum, not an atomic counter.** Failed eigendecompositions leave
gaps, and the surviving laws must be packed down. Appending through an atomic index is the obvious
implementation and it is wrong: the resulting law order depends on thread scheduling, so `/laws`
would differ between runs and between thread counts. A prefix sum over the validity flags assigns
each surviving law the position it would have had serially, at negligible cost. This is what makes
the law-level comparison of
[canonical sign](#canonical-sign) meaningful across thread counts.

**Reduce in a fixed order.** `reduction(+:sum)` over the row axis gives a result that depends on
the number of threads, because floating-point addition is not associative. Instead, each block
writes its partial sum to a slot indexed by block number, and those partials are summed
sequentially afterwards. There are only `nol_tilde / B` of them, so the cost is nothing and the
result no longer depends on the thread count.

#### Thread-safety rules

- **All I/O happens outside parallel regions.** The HDF5 C library is not thread-safe unless
  specially built, and even then it serialises on a global lock. One thread does the writing.
- **Per-thread LAPACK workspace.** The `SymEigenSolver` of the
  [reference path](#two-implementations-one-interface-one-differential-test) holds a workspace, so
  each thread needs its own instance. The Jacobi kernel is stateless and needs nothing.
- **BLAS stays single-threaded** beneath the OpenMP loop, as described under
  [Threading](#threading-parallelism-at-one-level-only).

#### Scheduling and false sharing

Work per window is nearly constant -- same `l`, similar Jacobi iteration counts -- so
`schedule(static)` is the starting point, to be confirmed in development stage 4.

Static scheduling also matters for a reason beyond load balance. With `P` stored as
`(m, l, n_laws)`, consecutive laws are adjacent in memory, so threads writing neighbouring law
indices would share cache lines. Static scheduling gives each thread a contiguous run and confines
false sharing to the two boundaries per thread; `schedule(dynamic, 1)` would be pathological here.

#### What OpenMP is deliberately not used for

**GPU offload.** OpenMP 5 target offload is a genuine alternative to HIP, and it is rejected: the
Jacobi kernel and the radix select both want explicit control over thread-per-matrix mapping and
shared memory, and the project already commits to HIP plus [HOP](#nvidia-support-via-hop) for
portability. OpenMP here is a CPU-only construct. This is recorded so the choice is not
re-litigated later.

The baseline is OpenMP 4.5, which every compiler in the images supports comfortably.

#### Testing

The test suite runs at several thread counts and asserts **bitwise identical** results, which the
determinism rules above make a legitimate assertion rather than an aspiration.

ThreadSanitizer needs care: GCC's `libgomp` is not instrumented, so TSan reports a flood of false
positives on any OpenMP program built with it. The nightly TSan job must therefore use Clang's
`libomp`, or Archer, the OpenMP-aware TSan tool. Running TSan against `libgomp` and triaging the
output is wasted effort.

For benchmarking in stage 4, `OMP_PROC_BIND=close` and `OMP_PLACES=cores` are set by the benchmark
harness -- not hardcoded in the program -- so that measurements are stable and comparable.

### MPI
The load balancing might be difficult, if the dataset is imbalanced. There should be communicator for each unique class in the data, but then the load balancing will be difficult. The data can be divided easily between the ranks, but then the feature extraction will be difficult.

### HIP
It should be possible to run the code on NVIDIA and on AMD GPUs, so it will be written in HIP and
ported to CUDA with [HOP](https://github.com/cschpc/hop) if needed. See
[NVIDIA support via HOP](#nvidia-support-via-hop) for the consequences, the most important of
which is that the GPU backend must restrict itself to the runtime API and a batched GEMM. The
eigenproblems are solved by a hand-written Jacobi kernel, one thread per matrix, which is both
faster for `l` in the range 3 to 8 and free of the SOLVER dependency that HOP does not cover.

### LAPACK, BLAS
Wrapper classes will be written around the low-level APIs.

The code has exactly two linear-algebra needs, and they pull in opposite directions:

| Use            | Shape                                                        | Regime               |
| -------------- | ------------------------------------------------------------ | -------------------- |
| Training       | symmetric eigenproblem, `l x l`, `l` in 3..8, millions of them | call-overhead bound  |
| Transform      | `(nol_tilde x l) * (l x n_laws)` per channel                  | memory-bandwidth bound |

#### The eigenproblem: LAPACK is the wrong tool at this size

Python calls `torch.linalg.eigh`, which reaches LAPACK `?syevd`. Translating that literally would
be a mistake, because at `l = 4` the cost of a LAPACK call is dominated by the call itself:
workspace queries, argument validation, and `ILAENV` blocking lookups, all repeated for every one
of hundreds of thousands of windows. The matrix is too small for any of the blocked algorithms to
reach their advantage.

`?syevr` looks attractive because it can compute a subset, but it cannot help here: it selects
eigenvalues by **index in ascending order** or by value range, whereas the algorithm needs the
smallest eigenvalue *in absolute value*, which may sit anywhere in the spectrum. Getting it would
take one call for all eigenvalues and a second for the chosen vector -- two calls where the
problem wanted none.

The alternative is a **cyclic Jacobi eigenvalue iteration**, hand-written: no workspace, no
allocation, register-resident for `l <= 8`, branch-light, quadratically convergent, and with
better relative accuracy than QR on small or graded matrices. The same kernel then serves both
backends -- scalar or SIMD on the CPU, one thread per matrix on the GPU -- which is the shape
already required by [HOP's missing SOLVER coverage](#nvidia-support-via-hop).

That convergence is worth stating plainly: the hand-written eigensolver was introduced earlier as
a *GPU* necessity, but it is independently the right *CPU* choice, for an unrelated reason. One
kernel satisfies both, and the cross-backend diff test compares it against itself.

#### Two implementations, one interface, one differential test

The claim above is a prediction, not a measurement, so both paths are built behind the `LinAlg`
interface:

- **LAPACK `?syevd`** -- the reference implementation. It is what Python uses, so it doubles as the
  correctness oracle for the port.
- **Jacobi** -- the fast path.

A unit test runs both over random symmetric matrices and asserts agreement, and development
stage 4 decides which is the default. Keeping the reference path permanently is cheap and means a
suspicious result can always be checked against LAPACK.

#### Canonical sign

Eigenvectors are defined only up to sign, and LAPACK and Jacobi will disagree. The features are
unaffected, since the projection result is squared, but the *laws* are not comparable across
implementations without a convention.

Fixing one costs a single pass over `l` elements: **make the component of largest magnitude
positive** (more stable than using the first component, which may be near zero). With this, the
`/laws` group becomes directly comparable between the CPU and GPU backends and between C++ and
Python, upgrading the round-trip test from "compare features" to "compare laws as well". Note that
this removes only the *sign* ambiguity -- law **ordering** still depends on the loop order, which
is deterministic in serial but permuted under MPI, so law-level comparison stays a serial-only
check.

#### Near-degenerate eigenvalues

When the two smallest absolute eigenvalues are close, the choice between them is ill-conditioned:
a perturbation far below the tolerance flips the selection, and the two eigenvectors are
completely different. This is not a bug to fix but a property of the problem, and it is the most
likely cause of a mysterious round-trip test failure.

The implementation therefore **counts the windows whose two smallest absolute eigenvalues are
within a relative gap threshold** and reports the number, and the committed fixtures are chosen to
have no such cases. Without this, an unreproducible comparison failure would be very hard to
diagnose.

Precisely: with `a <= b` the two smallest of the `|lambda_i|`, a window is counted when
`b - a <= gap * max_i |lambda_i|`. The difference is of absolute values, because that is what the
selection compares. It is scaled by the *largest* eigenvalue, the scale of the rounding error, and
not by `b`: a rank-deficient window -- a constant series -- has two "zero" eigenvalues that are
pure rounding noise, arbitrarily far apart relative to each other, and must be counted.

#### Row-major, column-major, and one simplification

`ALT-CPP`'s TODO list carried "rethink column and row major data storage" as an open problem. Much
of it dissolves on inspection:

- LAPACK is column-major, but the input `S` is **symmetric**, so its row-major and column-major
  representations are byte-identical. It can be passed straight through with no transpose.
- The eigenvector output is not symmetric, but the chosen eigenvector is a *column* of `V`, which
  in column-major storage is contiguous -- so extracting it is a straight copy of `l` values.

For BLAS, the wrapper uses CBLAS with `CblasRowMajor` where available and the
`C^T = B^T A^T` argument-swap otherwise. This is precisely the kind of thing a wrapper exists to
settle once, so that no call site ever reasons about it again.

#### The projection is a thin-k GEMM, and `M` may not fit

The inner dimension is `l`, between 3 and 8, while the other two are large. Arithmetic intensity
is therefore low and the operation is **bandwidth-bound, not compute-bound**, which means the
choice of BLAS vendor will matter far less here than one might expect.

The more serious consequence is size. For the running example of roughly 500k laws over two
classes and a test instance yielding `nol_tilde` of a few hundred, `M` for one class is about
`500 x 250000` values -- a gigabyte, for a single instance. Python materialises it because its
problems have been small enough. That will not scale.

**The fix is to nest the loops correctly, and then there is no memory problem at all.** The
quantile reduces along the law axis *independently for each row*: row `i` needs every value of row
`i` and nothing from any other row. So the rows are independent, and the blocking goes over the
**row** axis, not the law axis:

```
for each class c, channel j:
    for each block of B rows:
        M_blk = data[rows] * P[:, laws of class c]   # B x n_laws_c, one GEMM
        square in place
        for each row: exact quantile, accumulate the statistic over rows
```

Peak memory is `B * n_laws_c * sizeof(Real)`, so `B` is a tuning knob for cache behaviour and GEMM
efficiency rather than a feasibility constraint. In the example a single row is 2 MB and `B = 64`
is 128 MB. The GEMM re-reads `P` once per block, but `P` is only about 16 MB: re-reading the
*small* operand to avoid materialising the *large* result is the right trade.

The per-row quantile uses **`std::nth_element`, not a sort**. Torch's linear interpolation needs
the order statistics at `floor((n-1)q)` and the next one, which is one `nth_element` plus a
`min_element` over the upper partition -- `O(n)` against `O(n log n)`. For several quantiles, sort
them ascending and partition left to right, each call restricted to the sub-range left by the
previous one. **The interpolation convention must match torch exactly**, or the round-trip test
produces small unexplained disagreements.

#### Selection when a row is not in one place

Row-blocking fails in exactly one situation: when a single row's values are **distributed across
ranks**, which happens only if the laws ever stop being replicated
(see [Parallel decomposition](#parallel-decomposition)). Then no rank can call `nth_element` on a
whole row, and selection has to be done without gathering.

The standard answer is **two-pass histogram selection**. To find the value at rank `r` among `N`
values: partition the value range into `B` buckets and have every rank histogram its local share,
then `MPI_Allreduce` the `B` counters -- reducing the whole dataset to `B` numbers. The cumulative
counts identify the bucket containing rank `r`, and how many values `C` lie strictly below it. A
second pass keeps only values inside that bucket, roughly `N/B` of them, which are then either
gathered for an exact `nth_element` of the `(r - C)`-th smallest, or recursed on. With `B = 1024`
this converges in two or three passes, and the data is never materialised -- only counters are.

The variant worth implementing is **radix select on the bit patterns**, for two reasons specific
to this algorithm:

- The values are `M`-squared and therefore **non-negative**, and for non-negative IEEE-754 floats
  the bit pattern read as an unsigned integer orders identically to the float. So the histogram
  can be taken directly on bit patterns: no min/max pre-pass, no floating-point bucket boundaries,
  and the result is **exact** rather than interpolated.
- The [no-NaN policy](#numerical-policy-nan-is-not-a-legal-value) is what makes this safe, since
  NaN is the one bit pattern that breaks the monotonic mapping.

This is not purely a contingency. `nth_element` suits a CPU and suits a GPU badly, whereas radix
select is the standard GPU selection primitive, so the HIP backend is likely to want it
regardless. CPU uses `nth_element`, GPU uses radix select, both exact, and the cross-backend diff
stays meaningful.

#### Threading: parallelism at one level only

BLAS libraries thread internally. Calling a threaded BLAS from inside an OpenMP parallel region
oversubscribes the machine, and for the tiny GEMMs here it is pure loss. The rule is that
**OpenMP parallelises over windows and instances, and BLAS runs single-threaded** beneath it,
enforced in code rather than left to environment variables.

One specific landmine: OpenBLAS ships in pthread, OpenMP and serial builds, and the pthread build
is known to deadlock or degrade badly when called from OpenMP regions. Ubuntu exposes these as
`libopenblas-{pthread,openmp,serial}-dev`. The images must select deliberately rather than take
whatever the alternatives system points at.

#### Shape of the wrapper

The plan says "wrapper classes". For BLAS that is the wrong shape: the operations are stateless,
so a class with no members is a namespace with extra syntax. The wrapper is a namespace of free
function templates with `float`/`double` specialisations selecting `s`/`d` routines -- the one
genuinely templated component identified under [Scalar type](#scalar-type).

A class is justified in exactly one place: the LAPACK reference path needs a workspace, and
allocating it per call would reintroduce the overhead the design is trying to avoid. That becomes
a small `SymEigenSolver` object holding a reusable per-thread workspace. The Jacobi path needs no
workspace at all.


### Other development choices

**C++ standard: C++20.** Two features earn it directly rather than as a matter of taste:
`std::span`, which is exactly the non-owning view that `Tensor` needs to hand out, and
`std::bit_cast` in `<bit>`, which is exactly what the
[radix select](#selection-when-a-row-is-not-in-one-place) needs to reinterpret floats as unsigned
integers without undefined behaviour. GCC 13 on Ubuntu 24.04 covers this comfortably. The one
risk is `hipcc` lagging on C++20; if it does, the `.hip.cpp` translation unit drops to C++17
alone, which is harmless because it sits behind the backend interface and shares no templates with
the host code.

**Exceptions, but not everywhere.** They are used for input validation, file format errors and
configuration mistakes -- all of which happen once, outside any loop. They are used **never** in
the compute kernels, which is not a style preference: HIP device code cannot use them at all, so
the kernels must be exception-free by construction if the CPU and GPU paths are to share
structure.

> One consequence that is easy to miss: **an exception escaping on a single MPI rank hangs the
> whole job**, because the other ranks wait forever in a collective the aborting rank will never
> reach. Every rank's entry point therefore wraps its work in a `try`/`catch` that reports and
> calls `MPI_Abort`. Getting this wrong produces a job that hangs instead of failing, which is far
> more expensive to diagnose.

**Logging** is a small header-only, level-based, rank-aware facility written in-project rather
than a dependency such as spdlog -- consistent with the decision to avoid Boost. Only rank 0
prints by default, output happens on one thread, and `--verbose` raises the level.
Made concrete by `tests/unit/test_logger.cpp`:

- **An instance, not a global.** `Logger` writes to a `std::ostream &` it is given and does not
  own -- `std::cerr` from `main`, a string stream in a test -- and components receive it by
  reference, as they will the `Communicator`.
- **It knows a rank as an `int`, never through MPI**, so `core/` stays MPI-free; `main` reads the
  rank from the communicator and passes it in.
- **Rank 0 prints up to the threshold; every other rank prints errors only**, tagged `rank N`.
  The rank that throws is the one that calls `MPI_Abort`, and its message must not be the one
  suppressed.
- **Messages are `std::format` strings, and a suppressed one is never formatted**, so a
  `debug()` in a loop costs a comparison.
- **Each message is one whole line, written under a lock and flushed before returning**:
  `MPI_Abort` does not flush streams, and a call from inside an OpenMP region must not splice two
  lines together.

**Namespace** `altx`, with sub-namespaces mirroring the directories (`altx::io`,
`altx::backend`, `altx::dist`).

**Random numbers** appear only in the benchmark harness and the synthetic dataset generator, never
in the algorithm. They use `std::mt19937_64` with an explicit seed that is recorded in
`/parameters`, so a benchmark run can be reproduced exactly.

## Argument parser
I do not want to use Boost in the project, so the argument parser of the code will be the: [github/p-ranav/argparse](https://github.com/p-ranav/argparse).

It is header-only and MIT licensed, it supports the subcommands that
[the CLI](#command-line-interface) needs, and it is vendored the same way as HOP and GoogleTest
(see [Dependencies](#dependencies)).

### The parser fills `Parameters`; nothing else reads argv

`argparse` is confined to `apps/altx_main.cpp`. It parses, validates and populates a single
`Parameters` object, and everything below receives that object. No library code includes the
parser header or touches `argv`. Three things follow from this, all of which are the reason for
the rule:

1. **Tests construct `Parameters` directly**, so every configuration is reachable from a unit test
   without building a command line.
2. **`/parameters` in the output file is a serialisation of that one object**, so the provenance
   record cannot drift from what the program actually did.
3. A future non-CLI entry point costs nothing.

### Validation happens once, in one place

The Python implementation validates `R`, `L` and `K` inside `__init__`, mixing type coercion,
broadcasting of scalars against lists, and mathematical constraints. In C++ this splits cleanly:

- **`argparse`** handles syntax -- the option exists, it is an integer, it appears the right number
  of times.
- **`Parameters::validate()`** handles semantics -- `R`, `L`, `K` broadcast to a common length;
  every value positive; `(r-1) % (2l-2) == 0`; `r` no larger than the shortest instance.

The semantic rules live with the data, not with the parser, because they must also run when
`Parameters` is reconstructed from the `/parameters` group of an existing file rather than from a
command line. Validation that only exists in the parser would be skipped on exactly the path where
a mismatched file is most likely.

The per-triplet rules live one level lower still, in `core/RLK.hpp`: an `altx::RLK` can only be
built through a constructor that enforces them, so a kernel holding one never re-checks
`step >= 1`. `broadcastRLK` does the broadcasting and `requireFitsLength` the comparison against
the shortest instance; `Parameters::validate()` calls both. The C++ rules are deliberately a
little different from Python's, always by accepting a superset with the same result, or by
rejecting earlier what Python would fail on later:

- **A list of length 1 broadcasts like a scalar**, for `R` as well as `L` and `K`. A command
  line cannot tell `-L 3` from a one-element list, so the int/list distinction Python draws
  cannot exist. Python raises for an `R` list against a scalar `L`; C++ repeats `L`.
- **Zero is rejected, and so are `l = 1` and `r < 2l-1`.** Python checks `< 0`, so zero passes;
  `l = 1` then divides by `2l-2 = 0`, and `r = 1` passes `(r-1) % (2l-2) == 0` and fails on a zero
  slice step in `_embed`.
- **Arithmetic is overflow-free**: a triplet whose `2l-2`, or default `r = 2l-1`, does not fit an
  `int` is rejected.
- **A repeated triplet is rejected.** Python trains it once (`Ps` is a dict keyed by the triplet)
  and then emits its feature columns twice under the same header.

### Extraction methods on the command line

The Python API takes `[["mean", 0.05], ["mean_all"]]`, where a missing quantile defaults to `0.05`
and `mean_all` takes none. The CLI spelling is `--extract mean:0.05 --extract mean_all`, repeated
per method, with the same defaulting rule.

> The Python implementation **mutates the caller's list in place** while applying that default, so
> reusing one list across calls changes its meaning. The C++ parser produces a new value and never
> writes back. This is a deliberate divergence and it cannot affect the round-trip comparison,
> since each fixture run parses its methods once.

The spelling is parsed in `core/`, not in `apps/`, because `/parameters` records the same text and
a reader must rebuild the methods from it. `altx::ExtractionMethod::parse` is the only way to make
one, so, as with `RLK`, a method that exists is valid. `toString()` is its exact inverse: the
quantile is always written out and keeps full precision. The rules, pinned by
`tests/unit/test_parameters.cpp`:

- The names are `mean`, `var`, `excess_kurtosis`, `<n>th_moment` and `mean_all`. They are
  case-sensitive, as in Python. A moment's order `n` is a positive `int`, written as digits before
  an ordinal suffix, and `toString()` writes the correct English ordinal (`1st`, `2nd`, `11th`).
  Python reads `method[:-9]` and never checks the suffix.
- A quantile must be a number in `[0, 1]` with nothing around it. NaN and infinity are rejected,
  in line with the numerical policy.
- **`mean_all:<q>` is rejected.** Python accepts the quantile, computes it and ignores it. This is
  the rejecting-earlier kind of divergence.
- **A repeated method is rejected by `Parameters::validate()`**, after defaulting, so `mean` and
  `mean:0.05` are a repeat. The reason is the same as for a repeated triplet: duplicate columns
  under one header. An empty list is valid, because `train` needs no methods.

`Parameters` is an aggregate whose defaults are Python's (`R` empty, `L = {5}`, `K = {1}`), so
tests and readers build it with designated initialisers. `validate(shortest_length)` is `const`
and *returns* the broadcast triplets. It never writes them back.

## Storing tensors
Since for MPI and HIP the values has to be stored in a way that a raw pointer should be available for the data. Also the row-major order of the data should be consistent.

The multi-dimensional arrays will be stored as a Tensor object which handles the manual indexing.
It is *not* a wrapper around `std::vector`: device memory cannot be allocated into one sensibly,
and host memory should be aligned for BLAS and SIMD. Instead the storage is a small owning class
parameterised on an allocator policy, `Tensor<Real, HostAlloc>` (64-byte aligned) and
`Tensor<Real, HipAlloc>` (`hipMalloc`). It still exposes `data()` as a raw pointer, which is all
that MPI and HIP require.

The layout principle throughout the code is **channel index outermost**, because every stage of
the algorithm is independent per channel and this is the only layout that lets the projection go
straight into BLAS. See rule 2 of [the ALTX file specification](#the-altx-file-normative)
for the derivation.

## Scalar type
The scalar type is a **typedef selected at configure time**, `ALTX_SCALAR = double` (default) or
`float`, exposed as `using Real = ...`. Since the deliverable is a CLI tool, exactly one
instantiation exists per binary, so templating the algorithm would buy nothing while costing
compile time. A `float` build for the GPU is a different binary and a different image anyway.

The one component that *is* templated is the BLAS and LAPACK wrapper (`src/backend/cpu/LinAlg.hpp`),
because `ssyevd`/`dsyevd` and `sgemm`/`dgemm` need compile-time selection and because both paths
should be unit tested in a single test binary regardless of `ALTX_SCALAR`. Everything above that
wrapper says `Real`.

Consequence for the tests: the comparison tolerance is a function of the build configuration, so
the fixtures take a tolerance parameter instead of a hardcoded epsilon. The proposed values are a
relative tolerance of `1e-10` for `double` and `1e-4` for `float`.

## Numerical policy: NaN is not a legal value

The Python implementation uses NaN as ordinary control flow: as an "unfilled" sentinel in
`P_classes`, and as a signal that a statistic could not be computed, in which case it substitutes
zeros. The C++ implementation **forbids NaN entirely**. It is rejected at the boundary and
prevented at every point where it could be created, so no `isnan` test is needed in the pipeline.

This requires a decision at each of the places where the Python version currently produces one:

| Source of NaN in Python                                     | C++ behaviour                                      |
| ----------------------------------------------------------- | -------------------------------------------------- |
| Non-finite values in the input data                          | **Rejected on load**, see below                     |
| `P_classes` initialised to NaN, compacted later              | Explicit validity flags, compacted; no sentinel     |
| Eigendecomposition failed (`_LinAlgError`)                   | The law is not stored; failures counted and reported|
| `excess_kurtosis`: `fourth_moment / variance**2` with zero variance | Tested **before** dividing, result defined as 0 |
| `var` over a single sample (`n - 1 == 0`)                    | Tested before dividing, result defined as 0         |
| `nth_moment` overflow for large `n`                          | Detected as non-finite and reported as an error     |

**Input validation is the most valuable part of this.** Real time series datasets contain missing
values, and the Python implementation propagates them silently: one NaN in one channel yields a
feature vector of NaNs, which a downstream classifier will happily consume. The C++ reader scans
for non-finite values on load and fails with the instance, channel and time index. A
`--on-nonfinite=error|drop-instance` switch can relax this later; the default is `error`.

The invariant is kept honest by an `assert_all_finite()` check after each stage, active in debug
builds and compiled out in release. It is a debugging aid, not the enforcement -- the enforcement
is that no operation can create a NaN in the first place.

### Deliberate divergences from Python

These are behaviour changes, not just refactorings, and the cross-language round-trip test
has to account for them:

1. **Input containing NaN**: Python returns NaN features, C++ refuses to run. There is no
   agreeing answer, so the fixtures must be NaN-free -- which they are, being synthetic.
2. **Zero variance**: Python's `excess_kurtosis` and `var` check `isnan().any()` and then return
   `zeros_like(...)`, zeroing **the entire tensor** when any single element is NaN. C++ handles
   each element independently, so where Python zeroes a whole vector, C++ zeroes only the
   degenerate entries. This is arguably a bug in the Python implementation; if a fixture ever
   triggers it the two will disagree, and the right fix is to correct the Python side rather than
   to reproduce the behaviour.
3. **The number of rows in the transform**: Python's `_multiply`, which `transform` uses, takes
   `(length - step*l + 1) // k` rows; its `multiply_only` takes
   `(length - step*(l-1) - 1) // k + 1`, which is every row that fits. C++ uses the second for
   everything. They agree for `step = k = 1` and otherwise the first may drop rows at the end, down
   to none at all: `(r, l, k) = (5, 2, 3)` on five points gives zero rows, and so a NaN mean. The
   features differ wherever the counts do, so `_multiply` has to be corrected before the round-trip
   test covers a triplet with `step > 1` or `k > 1`.
4. **A window that fails in some channels only**: Python keeps its column of `P`, with zeros for the
   failed channels, which then pull the low quantiles of the features towards zero. C++ drops the
   column in every channel.

The fixtures should include a case that *approaches* the degenerate condition -- a constant time
series, which drives the variance to zero -- so that the divergence is exercised deliberately
rather than discovered later.

## CMake
For compiling the code CMake will be used.

`cmake_minimum_required(VERSION 3.25)`. That is the floor for preset schema 6 and for mature
first-class HIP language support, and Ubuntu 24.04 ships 3.28, so it costs nothing.

### Everything is target-scoped

`ALT-CPP` used directory-scoped commands -- `link_libraries(${BLAS_LIBRARIES})`,
`include_directories(...)`, `add_definitions(-DINTEL_MKL)` -- which apply to every target created
afterwards, including the tests and any future tool. The replacement rule is that **nothing is
directory-scoped**: every include directory, definition and link is attached to a target with
`target_*` and an explicit `PUBLIC`/`PRIVATE`/`INTERFACE` keyword.

Cross-cutting concerns become `INTERFACE` targets that other targets link:

| Target             | Carries                                                     |
| ------------------ | ----------------------------------------------------------- |
| `altx_warnings`    | the warning set, and `-Werror` when `ALTX_WERROR` is on      |
| `altx_sanitizers`  | the ASan/UBSan/TSan flags, empty when disabled               |
| `altx_coverage`    | the gcov flags, empty when disabled                          |
| `altx_hop`         | HOP's include directories, `HOP_TARGET_*`, and the `-x` flag |

### Options

```
ALTX_ENABLE_OPENMP    ON            ALTX_SCALAR         double | float
ALTX_ENABLE_MPI       OFF           ALTX_BLAS_VENDOR    OpenBLAS | MKL | AOCL
ALTX_ENABLE_HIP       OFF           ALTX_SANITIZERS     "" | address,undefined | thread
ALTX_ENABLE_TESTS     ON            ALTX_WERROR         OFF (on in CI)
ALTX_ENABLE_COVERAGE  OFF           ALTX_NATIVE_ARCH    OFF
```

The options are orthogonal by construction, and an unsupported combination must **fail at
configure time with a readable message** rather than produce a subtly wrong build --
`ALTX_ENABLE_HIP=ON` without a HIP compiler being the obvious case.

### One library, conditional sources

`ALT-CPP` declared `SOURCES` and `PARALLEL_SOURCES` as two identical lists and built `alt_lib` and
`alt_parallel_lib` from them. That is the duplication that
[Two orthogonal axes](#two-orthogonal-axes-not-three-versions) exists to prevent, and CMake is
where it either happens or does not.

There is **one** `altx_core` target. MPI and HIP add *files*, never copies:

```cmake
add_library(altx_core STATIC ${ALWAYS_COMPILED_SOURCES})
if(ALTX_ENABLE_MPI)
    target_sources(altx_core PRIVATE src/dist/MpiComm.cpp)
endif()
if(ALTX_ENABLE_HIP)
    target_sources(altx_core PRIVATE src/backend/hip/HipBackend.hip.cpp)
endif()
```

`SerialComm` (header-only, `src/dist/SerialComm.hpp`) and `CpuBackend.cpp` are always compiled. This is the two-axis design expressed
as a build file, and it is the single most important thing in this section.

### How one image gets two binaries

`runtime-cpu` ships `altx-serial` and `altx-omp`. These differ in `ALTX_ENABLE_OPENMP`, which is a
configure-time option, so they cannot come from one build directory. They come from **two preset
builds in the Docker builder stage**, whose outputs are both copied into the runtime image:

```
cmake --preset cpu-serial-release && cmake --build --preset cpu-serial-release
cmake --preset cpu-omp-release    && cmake --build --preset cpu-omp-release
```

This is why the preset table and the image table are one artifact: a preset is the unit of build,
an image is a set of preset outputs.

### Dependencies

`find_package` with imported targets throughout -- `BLAS::BLAS`, `LAPACK::LAPACK`,
`MPI::MPI_CXX`, `OpenMP::OpenMP_CXX`, `HDF5::HDF5`. BLAS vendor selection goes through
`BLA_VENDOR` rather than the hardcoded `/opt/intel/oneapi/...` paths and manual
`-Wl,--start-group` lists of `ALT-CPP`. HDF5 selects its flavour with
`set(HDF5_PREFER_PARALLEL ${ALTX_ENABLE_MPI})` before the `find_package`, using the C API as the
plan requires.

> The elaborate RPATH handling in `ALT-CPP` -- `CMAKE_BUILD_WITH_INSTALL_RPATH`, and explicitly
> removing `$ENV{CONDA_PREFIX}/lib` from the RPATH -- existed because a conda installation was
> polluting the library search path. Inside the container there is no conda, so **all of it can be
> deleted**. This is a concrete, immediate payoff from building in Docker.

`argparse`, HOP and GoogleTest come through `FetchContent`, pinned to **commit hashes rather than
tags**, since a tag can be moved. To keep CI and offline builds from depending on the network,
the development image pre-populates `FETCHCONTENT_BASE_DIR`, so a configure inside the image
resolves them locally.

### Three compiler-flag decisions

1. **`-march=native` must default to OFF.** `ALT-CPP` had it unconditionally in
   `CMAKE_CXX_FLAGS_RELEASE`. That was safe when the binary was built and run on one workstation.
   It is *not* safe now: an image built on a GitHub runner and run anywhere else will die with an
   illegal instruction on the first AVX-512 path the runner happened to support. It becomes
   `ALTX_NATIVE_ARCH`, off for images, on for local benchmarking in stage 4.
2. **`-ffast-math` is forbidden, and the reason must be written down.** Two independent reasons,
   both of which survive the [no-NaN policy](#numerical-policy-nan-is-not-a-legal-value):
   - `-ffinite-math-only` lets the compiler assume no NaN or infinity can occur, and therefore
     **deletes the validation that enforces the policy**: the input scan and every
     `assert_all_finite()` fold to constant false. Banning NaN as a value makes the checks that
     detect it *more* load-bearing, not less, because they are now the only thing standing between
     a malformed input and silently plausible wrong numbers. Overflow to infinity in the higher
     moments also remains possible regardless of the policy.
   - `-fassociative-math` reorders floating-point operations, so results become a function of the
     optimisation level and of whether a loop vectorised. That breaks both comparisons the test
     strategy is built on: the cross-language round trip against the Python fixtures and the
     cross-backend CPU/GPU diff.
3. **`-Werror` in CI only.** A permanently fatal warning is hostile mid-refactor, but a warning
   nobody must fix is decoration. `ALTX_WERROR` defaults off and the CI presets turn it on.

### The version header and provenance

The output file records the full git hash, so a **stale** hash is not cosmetic -- it mislabels
results. Generating `Version.hpp` with `configure_file` at configure time is therefore not
sufficient: every commit after the configure would silently write the wrong hash. It is generated
at **build** time by a custom target that runs `git describe --tags --dirty --always` and writes
the header only when the content changes, so it is both correct and does not force a rebuild on
every invocation.

`--dirty` matters: a build from a modified working tree gets a hash marked as such, so results
that cannot be reproduced from any commit are visibly labelled instead of appearing trustworthy.

#### Two things the container build gets wrong by default

Both were found by building `runtime-cpu` the day `CMakeLists.txt` first existed, and both fail
*silently* -- the image builds, the binaries run, and only the provenance is wrong. That is the
failure mode this whole section exists to prevent, so the countermeasures belong next to it.

1. **`COPY . .` makes git refuse the repository.** The copied tree is owned by root while
   `dev-cpu` runs as `non_root`, so every git command in the builder stage fails with "detected
   dubious ownership" and the version falls back to `unknown`. `runtime.Dockerfile` therefore runs
   `git config --global --add safe.directory /src` before configuring. The fallback in
   `cmake/GitVersion.cmake` additionally emits a **CMake warning** when a `.git` is present and
   git still will not answer: `unknown` is a legitimate answer for a source tarball and must not
   fail the build, but it must never be reached quietly from a checkout.
2. **A tracked file excluded from the build context makes every image `-dirty`.** To the git
   inside the builder, a file that `.dockerignore` filtered out is a *deleted* file, so
   `git describe --dirty` marks the tree modified -- including a release built from a clean tag,
   at which point the marker means nothing. `.dockerignore` may therefore exclude untracked
   artefacts only; `.github/`, `.gitignore` and `.dockerignore` itself were removed from it for
   this reason, at a cost of a few tens of kilobytes of context.

### HIP language support

`enable_language(HIP)` is called only under `ALTX_ENABLE_HIP`, with `CMAKE_HIP_ARCHITECTURES` set
from a cache variable. Because the same `.hip.cpp` source is compiled either as HIP or, through
HOP, as CUDA, the language and flags for that file are applied by a helper function rather than
inline, keeping the choice in one place. See [NVIDIA support via HOP](#nvidia-support-via-hop).

### Testing and presets

`gtest_discover_tests` registers the tests with `LABELS` matching the CI selection: `unit`,
`integration`, `mpi`, `gpu`, `slow`. MPI tests are registered through `mpiexec` wrappers so they
are ordinary CTest entries.

`CMakePresets.json` is committed and holds the matrix from
[Presets map one-to-one onto images](#presets-map-one-to-one-onto-images), built by inheritance
from a common base rather than repeating cache variables. `CMakeUserPresets.json` is for personal
configurations and belongs in `.gitignore`. Every preset sets
`CMAKE_EXPORT_COMPILE_COMMANDS=ON`; a committed `.clangd` points at one build directory so that
clangd works without symlinking the compilation database into the source root.

### Install

Only the executables: `install(TARGETS altx-... RUNTIME DESTINATION bin)`. Because the deliverable
is a CLI tool, there is no header installation, no library installation and no export set --
`ALT-CPP`'s `install(DIRECTORY ... FILES_MATCHING PATTERN "*.hpp")` is deliberately not carried
over.

## Google Tests
For the testing Google Tests will be used. There should be both unit tests and integration tests. Experimenting with test driven development might also be employed.

### Cross-language round-trip test
Because the [ALTX file schema](#the-altx-file-normative) is a contract with the Python
implementation, the central integration test is a round trip:

1. Python trains on a fixed seed and writes an ALTX file containing `/laws`, `/data` and its own
   `/features`.
2. C++ reads that one file for both the laws and the data, transforms, and writes its own
   `/features`.
3. The two feature sets are compared within the tolerance of the build configuration.

Small fixtures (a seeded model and the expected features, a few hundred kilobytes) are committed
to the repository rather than regenerated in CI, so that the C++ test job needs no Python
interpreter and the comparison is deterministic. `scripts/gen_reference.py` regenerates them.

The comparison is primarily on **features**, which are always well defined: the algorithm squares
the projection result, so the sign ambiguity of eigenvectors cannot reach them.

Laws can additionally be compared, but only under two conditions established elsewhere in this
document: the [canonical sign](#canonical-sign) convention must be applied on both sides, and the
comparison must be serial, because law **ordering** is deterministic in serial but permuted under
MPI. Where both hold, the law-level comparison is much sharper than the feature-level one, since
it localises a discrepancy to a single window instead of to a whole feature vector.

A fixture that deliberately approaches the degenerate cases belongs in the set: a constant time
series, which drives the variance to zero and exercises the
[divergences from Python](#deliberate-divergences-from-python). Conversely, fixtures must contain
no [near-degenerate eigenvalues](#near-degenerate-eigenvalues), because there the choice of law is
genuinely ill-conditioned and a disagreement would indicate nothing.

### Cross-backend test
The same input is pushed through the CPU and the HIP backend and the outputs are diffed. This is
the reason the backend seam is a runtime choice rather than a compile-time one.

### Test taxonomy

Tests are labelled for CTest so that CI can select subsets
(see [Run tests](#run-tests)):

| Label         | Contents                                                                  |
| ------------- | ------------------------------------------------------------------------- |
| `unit`        | one component in isolation: `Tensor` indexing, `RLK` validation, the readers and writers, each extraction method |
| `integration` | end to end through the CLI, including the round trip above                 |
| `mpi`         | launched through `mpiexec`; run with `-n 4 --oversubscribe` in CI          |
| `gpu`         | requires a device; skipped on hosted runners, where `--device cpu` covers the rest |
| `slow`        | the sanitizer and large-input runs, nightly only                           |

Three differential tests carry disproportionate weight, because each one pins an
implementation against an independent oracle rather than against a hardcoded expectation:

1. **Jacobi against LAPACK** on random symmetric matrices
   ([two implementations](#two-implementations-one-interface-one-differential-test)).
2. **Serial against OpenMP**, asserting *bitwise* equality, which the determinism rules make a
   legitimate demand rather than an aspiration
   (see [the same numbers](#the-same-code-should-also-mean-the-same-numbers)).
3. **CPU against HIP**, as above.

Test-driven development fits the extraction methods and `Tensor` particularly well, since their
expected values can be written down independently of any implementation. It fits the backends
less well, where the oracle is another implementation rather than a known answer.

## Development stages
0. Planning the code structure and development process.
1. (current) Setting up development environment: creating first docker images with vim and VS Code where autocomplete is set-up.
2. Freezing the ALTX file schema and modifying the Python implementation to write it. This comes
   before the C++ algorithm, because it produces the fixtures that every later stage is tested
   against.
3. Creating the serial version of the code. **This is the first milestone**: serial and OpenMP
   working and matching the Python implementation.
4. Profiling the serial version. Creating another project with generated synthetic dataset and profiling with which the different versions can be compared.
5. Creating and profiling MPI version.
6. Creating and profiling HIP version.

What each stage needs in the way of hardware, given that there is no cluster yet:

| Stage | Testable now?                                                                        |
| ----- | ------------------------------------------------------------------------------------ |
| 1--4  | Yes, entirely on a workstation.                                                       |
| 5     | **Correctness yes, scaling no.** `mpirun -n 4` on one machine exercises the decomposition, the allgather and the collective HDF5 writes, so the logic can be finished and tested. Multi-node scaling numbers must wait for cluster access. |
| 6     | Needs an AMD GPU. Blocked on hardware.                                                |

Because stage 6 is hardware-blocked and stage 5 is only half-verifiable, the order of 5 and 6 is
not fixed; whichever hardware becomes available first should go first. The architecture makes this
cheap, since the backend axis and the distribution axis are independent.

## Stage 3 in detail: build order to a correct serial implementation

The order below is chosen on two principles:

1. **Never write code that cannot yet be run.** Every milestone ends with something executable and
   a test that can fail.
2. **Front-load the risk.** The numerically dangerous parts are written and validated *before*
   anything depends on them, and before the infrastructure that would make debugging them slower.

The second principle is why the algorithm comes **before** HDF5, which looks backwards at first
glance: the fixtures are `.h5` files, so surely the reader must come first? No -- and the reason is
worth stating, because it saves a great deal of time.

> **The Python docstrings already contain exact expected values.** `ExtractMethods.excess_kurtosis`
> of `[[[1.],[2.],[3.],[4.],[5.]]]` is documented as `-1.3`; `nth_moment` with `n=2` and `n=4` as
> `2.0` and `6.8`; `extract(ones(5,20,2), [["mean", 0.5]])` as `[[1., 1.]]`; and `Altx` on a seeded
> `torch.randn(6, 50)` yields `RLK == ((5,3,1),)`, `P.shape == (3, 276, 1)` and a documented
> three-row feature matrix. These are a ready-made test suite for the entire numerical core,
> usable **before a single line of HDF5 exists**. Transcribe them into GoogleTest fixtures.

### Milestone 0 -- the toolchain runs

| # | File | Proven by |
| - | ---- | --------- |
| 1 | `CMakeLists.txt` (minimal: project, C++20, options) | it configures |
| 2 | `cmake/CompilerWarnings.cmake`, `cmake/Dependencies.cmake` (GoogleTest via FetchContent) | -- |
| 3 | `CMakePresets.json` -- the four CPU presets plus `coverage` | `cmake --preset` works |
| 4 | `tests/CMakeLists.txt`, `tests/unit/test_smoke.cpp` | `ctest` reports one passing test |

**Done.** Row 3 is the one deviation from what this section originally said, which was
"only `cpu-serial-debug` and `cpu-omp-release` for now". Two presets do prove the option axes are
orthogonal, but `docker/runtime.Dockerfile` was already written against `cpu-serial-release` and
`cpu-omp-release`, so stopping at two would have left the runtime image unbuildable by a file that
already exists. The set is therefore `cpu-serial-debug`, `cpu-omp-debug`, `cpu-serial-release`,
`cpu-omp-release` and `coverage` -- every configuration whose libraries `dev-cpu` actually
carries. The MPI and HIP presets still wait for `src/dist/` and `src/backend/hip/`, and for the
images that can build them.

Two further notes on what milestone 0 turned out to need:

- `cmake/` also holds `Sanitizers.cmake`, `Coverage.cmake`, `Version.cmake`, `GitVersion.cmake`
  and `AltxOptions.cmake`, one concern each, and the interface targets from
  [Everything is target-scoped](#everything-is-target-scoped) exist from the first commit rather
  than being retrofitted. `altx_hop` still waits for HIP.
- `ALTX_BLAS_VENDOR` is **not** declared yet, and arrives with `find_package(BLAS)` in milestone
  2 (it did, with item 12). An option that nothing reads is a promise the build does not keep -- worse than a missing
  one, because it can be set and appear to have been obeyed.

There is no `altx_core` yet: with one `main` and no `src/*.cpp`, the library would have no
sources, and `apps/altx` links the interface targets directly. It appears in milestone 1, and
takes the same link line with it.

### Milestone 1 -- core value types

Everything here is pure, header-mostly and testable in isolation.

| # | File | Proven by |
| - | ---- | --------- |
| 5 | `src/core/Exceptions.hpp`, `src/core/Logger.hpp` | -- |
| 6 | `src/core/Tensor.hpp` | `test_tensor.cpp`: row-major indexing, the `(m, l, n_laws)` layout, alignment, move semantics |
| 7 | `src/core/RLK.hpp` | `test_rlk.cpp`: `(r-1) % (2l-2) == 0`, broadcasting of scalars against lists, every rejection the Python `__init__` performs |
| 8 | `cmake/GitVersion.cmake`, `src/core/Version.hpp.in` | the hash changes when a commit is made without reconfiguring |
| 9 | `src/core/Parameters.{hpp,cpp}` with `validate()` | `test_parameters.cpp` |
| 10 | `src/io/DataSet.hpp` -- the in-memory value type only, **no HDF5** | `test_dataset.cpp`: shape and length validation, the first non-finite value located, padding zeroed, an empty slice |
| 11 | `src/dist/Communicator.hpp`, `src/dist/SerialComm.hpp` | `test_communicator.cpp`: `blockRange` contiguous, balanced and in rank order for 1-9 ranks without `mpirun`; `SerialComm` as the trivial case; `abort` exits with its code |

Items 10 and 11 are worth their placement. Separating `DataSet` (a value type) from `AltxFile`
(the HDF5 machinery) keeps the algorithm testable with hand-built data. And writing `SerialComm`
now, rather than when MPI arrives, means every later component is built against the communicator
interface from the start -- which is what makes the MPI version an addition rather than a rewrite.

`DataSet` settled three points the schema leaves open. **An empty slice (`tau == 0`) is legal**,
because instances are distributed and an MPI rank may own none. **The padding beyond each length
is zeroed** on construction, and only the useful samples are checked for non-finite values, since
variable-length archives pad with NaN and no NaN may survive. **The input must be 3-D**: Python's
2-D single-channel shortcut is the reader's job to expand, not the data set's.

### Milestone 2 -- the numerical heart, still no I/O

| # | File | Proven by |
| - | ---- | --------- |
| 12 | `src/backend/cpu/LinAlg.hpp` -- `blas_scalar`, `gemm`, `syevd` and its workspace query, for `float`/`double` | `test_linalg.cpp`: GEMM against hand-computed products and a triple loop, all transposes and leading dimensions; `syevd` on known and random matrices; both scalar types |
| 13 | `src/backend/cpu/SymEigenSolver.{hpp,cpp}` -- **LAPACK path first**, plus canonical sign and the near-degeneracy counter | `test_eigen.cpp`: analytically known matrices; the canonical sign is stable under input sign flips |
| 14 | `src/backend/cpu/Jacobi.hpp` -- the hand-written solver | `test_jacobi.cpp`: known, degenerate, badly scaled and non-finite matrices; `test_eigen_differential.cpp`: Jacobi against LAPACK over random symmetric matrices and embeddings |

`LinAlg` settled four points. **The LAPACK routine is `?syevd`** -- the one Python reaches, which
earlier drafts of this plan also called `?syev` and `?syevr`; `?syevr` was argued against above.
**It is called with `LAPACK_COL_MAJOR`**, never `LAPACK_ROW_MAJOR`: the input is symmetric, so the
layout of `S` does not matter, but LAPACKE's row-major path transposes through a temporary it
allocates on every call, and the column-major output already puts eigenvector `i` at
`a[i * n .. i * n + n)`. **The caller owns the workspace**: `syevdWorkspaceSize` is queried once,
and `syevd` takes it as two spans and returns `false`, without calling LAPACK, when they are below
the *documented* minimum (`1 + 6n + 2n^2` and `3 + 5n`, one of each for `n <= 1`) -- not the queried
size, which may be larger and would cost a query per call. Refusing first matters: the reference
`xerbla` stops the process, and `?syevd` writes `WORK(1)` before it checks `LWORK`, so an empty span
crashes before any error is reported. **Neither `gemm` nor `syevd`
throws.** The libraries are found as `BLAS::BLAS`, `LAPACK::LAPACK` and a `find_library` for
`liblapacke`, which CMake has no module for, behind one `altx::linalg` interface target;
`ALTX_BLAS_VENDOR` accepts only `OpenBLAS` until an image provides MKL or AOCL.

`SymEigenSolver` settled five points, pinned by `test_eigen.cpp`. **It speaks `Real`**, not a
template parameter, as everything above the wrapper does; it owns the `?syevd` workspace and a
copy of the matrix, so `solve(std::span<const Real> matrix, std::span<Real> law)` only reads its
input, and returns `bool` without throwing. **Ties go to the lower eigenvalue**: of two equal
`|lambda|`, the first in ascending order wins, which is the one Python's `L.argmin()` takes.
**The canonical sign breaks magnitude ties by the lowest index**, and is a free function,
`canonicalizeSign`, because the Jacobi path needs it too. **The near-degeneracy gap is relative to
the largest `|lambda|`**, not to the two compared -- see
[near-degenerate eigenvalues](#near-degenerate-eigenvalues) -- with a default of
`sqrt(epsilon)` of `Real`; a near-degenerate window still yields its law. **A non-finite matrix
is a failure** like a non-converged one: `false`, the law untouched, counted. The counters are
per instance, as the solver is per thread, and are summed after the loop -- integer addition, so
the order does not matter.

`Jacobi` settled four points, pinned by `test_jacobi.cpp`. **It has the output contract of
`syevd`** -- ascending signed eigenvalues, vector `i` contiguous at `v[i * n]` -- so the selection
in `SymEigenSolver`, with its tie rule and its near-degeneracy count, works on either. Ordering
costs a few swaps the algorithm does not strictly need; whether that matters is a stage 4
measurement. **It is stateless and a template on the scalar type**: the caller passes the matrix,
which is overwritten, and room for the values and the vectors. **It is scale-invariant**: the
convergence test may not square an element, which in `float` underflows to zero, and so looks
converged, already for elements around `1e-23`. **A non-finite matrix returns `false`**, checked by
the kernel itself, since an infinity on the diagonal of a diagonal matrix looks converged. Choosing
between the two paths at run time is not part of item 14.

**LAPACK before Jacobi**, deliberately. The first comparison against Python should differ in as few
respects as possible, and Python reaches LAPACK through `torch.linalg.eigh`. Introducing a
hand-written eigensolver at the same time as everything else means a mismatch has two candidate
causes. Once the pipeline agrees with Python using LAPACK, Jacobi is added and validated against a
working reference -- which is exactly the differential test the plan already calls for.

### Milestone 3 -- algorithm kernels, validated against the docstrings

| # | File | Proven by |
| - | ---- | --------- |
| 15 | `src/algo/Embed.hpp` -- `windowCount`, `rowCount`, `embedWindow`, `embedRows` | `test_embed.cpp` against hand-computed windows |
| 16 | `src/core/Laws.hpp` -- the laws of one triplet as a host value; `src/backend/Backend.hpp` -- the abstract seam | `test_laws.cpp`: every rejection, an empty slice; `test_backend.cpp`: a fake backend written against the header alone, and training to features without a transfer |
| 17 | `CpuBackend::extractLaws` | `test_extract_laws.cpp`: law counts, the prefix-sum compaction, `P.shape == (3, 276, 1)` from the docstring |
| 18 | `src/algo/FeatureExtractor` -- quantile plus `mean`, `var`, `excess_kurtosis`, `nth_moment`, `mean_all` | `test_extract_methods.cpp`, transcribed from the Python docstrings |
| 19 | `CpuBackend::project` -- the row-blocked GEMM | `test_project.cpp` |

At the end of this milestone the whole numerical core is verified and **nothing has been read from
disk**.

`Embed` settled four points, pinned by `test_embed.cpp`. **The two phases embed different shapes**:
training a symmetric `l x l` matrix per window of `r` points, transforming one row of `l` samples
per position, spanning `(l-1)*step + 1` points. Hence two counts, `windowCount` and `rowCount`, and
two functions. **It works on one channel**, a `std::span<const Real>` cut to the valid length of the
instance, so padding is out of reach and no function takes a separate length. **`embedRows` fills a
block of rows**, not the whole matrix, because
[the projection](#the-projection-is-a-thin-k-gemm-and-m-may-not-fit) is blocked over the row axis.
**`rowCount` counts every row that fits**, unlike Python's `transform`; see
[the divergences](#deliberate-divergences-from-python). Nothing in the file throws or allocates: a
series too short for one window or row has a count of zero, and it is the caller that decides
whether that is an error.

`Backend` settled the points listed under [the backend seam](#the-backend-seam), and one more: **a
window that fails in any channel gives no law in any**. The law index is shared by the channels, so
there is no way to store the others. Python keeps the column and leaves the failed channel zero.

### Milestone 4 -- I/O

| # | File | Proven by |
| - | ---- | --------- |
| 20 | `src/io/H5Wrapper.hpp` -- RAII over `hid_t`, so no handle is leaked on an exception path | `test_h5wrapper.cpp` |
| 21 | `src/io/AltxFile` **read** -- optional groups, dtype conversion, the consistency checks | `test_altxfile_read.cpp` against a committed Python-written fixture |
| 22 | `src/io/AltxFile` **write** | `test_altxfile_roundtrip.cpp`: write, read back, compare |
| 23 | `src/io/CsvWriter` -- including the `_generate_header` column naming | `test_csv_writer.cpp` |
| 24 | `src/io/CsvReader`, `src/io/ArffReader` | only if a real dataset needs them; otherwise defer |

Read before write: the fixtures must be consumable before anything produced is worth checking. The
RAII wrapper genuinely comes first -- retrofitting it after the reader exists means revisiting
every error path.

### Milestone 5 -- assembly

| # | File | Proven by |
| - | ---- | --------- |
| 25 | `src/LawExtractor.{hpp,cpp}` | `test_pipeline.cpp`: in-process, fixture in, features out |
| 26 | `src/Transformer.{hpp,cpp}` | as above |

### Milestone 6 -- the CLI and the real exit criterion

| # | File | Proven by |
| - | ---- | --------- |
| 27 | `apps/altx_main.cpp` -- `train`, `transform`, `run` | `--help` for each subcommand |
| 28 | `tests/fixtures/` -- the committed `.h5` files from stage 2 | -- |
| 29 | `tests/integration/test_cli_roundtrip.cpp` | **the definition of done** |

**Stage 3 is complete when** `altx transform` reads a model trained by Python, transforms the same
data, and produces features matching Python's within tolerance -- and the serial and OpenMP builds
agree bitwise with each other.

### Milestone 7 -- hardening

Sanitizers clean on the full suite; the no-NaN validation paths exercised by deliberately malformed
inputs; error messages checked for naming the offending instance, channel and index;
`.pre-commit-config.yaml` and the CI workflows wired up.

### A tolerance trap to expect at milestone 6

The Python implementation works largely in **float32** -- `P` is allocated with the default dtype
and `multiply_only` casts to `torch.float32` -- while the C++ default is `double`. The reference
values therefore carry float32 rounding error, so agreement is bounded by roughly `1e-6` relative
**regardless of how precise the C++ build is**. Setting the round-trip tolerance from the C++
scalar type rather than from Python's will produce a failure that looks like a bug and is not.

### Deliberately not written during stage 3

`MpiComm`, `HipBackend`, the radix select and the two-pass histogram selection, and any blocking or
vectorisation tuning beyond the row-blocked loop structure. Stage 3 establishes correctness;
stage 4 measures, and only then is anything optimised.
