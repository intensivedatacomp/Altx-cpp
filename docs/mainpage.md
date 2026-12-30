@mainpage altx

@brief A C++ implementation of Adaptive Law-Based Transformation (ALT), a method that turns time
series into features for classification.

It is a port of the Python package [`altx`](https://github.com/halmosb/altx), which is the reference
implementation. The method and the package are described in two
[articles](@ref mainpage_citation).

[TOC]

@section mainpage_method The method

ALT learns short linear relations, called **laws**, from labelled time series, then describes a new
series by how well it obeys the laws of each class. An instance may have several channels, and
instances may differ in length. The method is run for one or more triplets
@f$ (r, l, k) @f$: the length of the window, the length of a law, and the step between windows. With
@f$ l \ge 2 @f$, the samples used from a window are
@f$ s = (r - 1) / (2l - 2) @f$ apart, which has to be a whole number.

This is a summary. @ref tutorial explains the method from the beginning, with examples.

@subsection mainpage_method_training Training

Training extracts the laws:

1. Slide a window of length @f$ r @f$ over every channel of every training instance, in steps of
   @f$ k @f$.
2. Take @f$ 2l - 1 @f$ evenly spaced samples @f$ x_0, x_1, \dots, x_{2l-2} @f$ from each window and
   arrange them into the symmetric @f$ l \times l @f$ matrix @f$ S_{ij} = x_{i+j} @f$.
3. Keep the eigenvector of @f$ S @f$ whose eigenvalue is smallest in absolute value. This is the
   law: the unit vector @f$ v @f$ for which @f$ S v @f$ is closest to zero. It is labelled with the
   class of its instance.

A training run is millions of small, independent eigenproblems, and the laws are the model.

@subsection mainpage_method_transformation Transformation

Transformation turns an instance into features:

1. Cut each channel into rows of @f$ l @f$ samples, with the same spacing @f$ s @f$ and the same
   step @f$ k @f$.
2. Multiply every row by every law of that channel and square the results. A value near zero means
   that the row obeys the law.
3. For each class, reduce the values to a few numbers: take a quantile over the laws of the class,
   then a statistic, such as the mean, the variance or the excess kurtosis, over the rows.

The result is one feature for each combination of triplet, class, extraction method and channel.
Using several triplets captures patterns on different time scales. The features can then be passed
to any classifier.

@section mainpage_status The state of the port

The port cannot process data yet: `altx` is still a placeholder program. To use the method today,
use the [Python package](https://github.com/halmosb/altx).

| Part | State |
| --- | --- |
| Build system, container images, automated checks | Done |
| Core types: altx::Tensor, altx::RLK, altx::Parameters, altx::Laws, altx::io::DataSet | Done |
| Eigensolvers: altx::backend::cpu::SymEigenSolver on LAPACK, and a hand-written Jacobi iteration | Done |
| Windowing and embedding: altx::algo | Done |
| Backend interface: altx::backend::Backend | Done |
| CPU backend: extracting laws, projecting instances, extracting features | Next |
| Reading and writing HDF5 files | Planned |
| Command line: `altx train`, `altx transform`, `altx run` | Planned |
| MPI and GPU (HIP) versions | Planned, after the CPU version matches Python |

The [development plan](https://github.com/intensivedatacomp/Altx-cpp/blob/main/DevelopmentPlan.md)
records what arrives when, and the reason for each design decision.

@section mainpage_reference The reference implementation

The Python package decides what is correct. The two implementations will share one HDF5 file format,
so that a model trained by one can be used by the other and their features compared. They differ on
purpose in a few places, which are listed in the development plan under
[Deliberate divergences from Python](https://github.com/intensivedatacomp/Altx-cpp/blob/main/DevelopmentPlan.md#deliberate-divergences-from-python).

@section mainpage_links Documentation and links

| Where | What it covers |
| --- | --- |
| @ref tutorial | The method and the mathematics behind it, for high school students |
| @ref development_environment | The Docker images, how to run them, and the Vim and VS Code setup |
| @ref code_quality | Every automated check, and how to silence one |
| [README](https://github.com/intensivedatacomp/Altx-cpp#readme) | Building, debugging and contributing |
| [Helper scripts](https://github.com/intensivedatacomp/Altx-cpp/blob/main/scripts/README.md) | What each script in `scripts/` does |
| [Source code](https://github.com/intensivedatacomp/Altx-cpp) | The repository on GitHub |
| [Python `altx`](https://github.com/halmosb/altx) | The reference implementation |

@section mainpage_citation Citation

If you use this software in your research, please cite:

- Balázs Paszkál Halmos, Balázs Hajós, Vince Áron Molnár, Marcell Tamás Kurbucz, Antal Jakovác.
  *altx: a python package for adaptive law-based transformation in time series classification*.
  Mach. Learn.: Sci. Technol. **7**, 015034 (2026).
  <https://doi.org/10.1088/2632-2153/ae3e4f>
- Kurbucz, M.T., Hajós, B., Halmos, B.P., Molnár, V.Á., Jakovác, A.
  *Adaptive law-based feature representation for time series classification*.
  Sci. Rep. **15**, 41775 (2025).
  <https://doi.org/10.1038/s41598-025-25667-0>

The [README](https://github.com/intensivedatacomp/Altx-cpp#citation) has both as BibTeX.
