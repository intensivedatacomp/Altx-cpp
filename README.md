# Altx-cpp

[![Pre-commit](https://github.com/intensivedatacomp/Altx-cpp/actions/workflows/pre-commit.yml/badge.svg)](https://github.com/intensivedatacomp/Altx-cpp/actions/workflows/pre-commit.yml)
[![Build and test](https://github.com/intensivedatacomp/Altx-cpp/actions/workflows/build-test.yml/badge.svg)](https://github.com/intensivedatacomp/Altx-cpp/actions/workflows/build-test.yml)
[![Coverage](https://raw.githubusercontent.com/intensivedatacomp/Altx-cpp/badges/coverage.svg)](https://github.com/intensivedatacomp/Altx-cpp/actions/workflows/build-test.yml)
[![Docs](https://github.com/intensivedatacomp/Altx-cpp/actions/workflows/docs.yml/badge.svg)](https://intensivedatacomp.github.io/Altx-cpp/)

A C++ implementation of **Adaptive Law-Based Transformation (ALT)**, a method that turns time series
into features for classification. It is a port of the Python package
[`altx`](https://github.com/halmosb/altx), which is the reference implementation. The method and
the package are described in two [articles](#citation).

> [!NOTE]
> The port is under development and cannot process data yet: `altx` is still a placeholder
> program. To use the method today, use the
> [Python package](https://github.com/halmosb/altx).

## The method

ALT learns short linear relations, called *laws*, from labelled time series, then describes a new
series by how well it obeys the laws of each class. An instance may have several channels, and
instances may differ in length.

**Training** extracts the laws:

1. Slide a window of length `r` over every channel of every training instance, in steps of `k`.
2. Take `2l - 1` evenly spaced samples $x_0, x_1, \dots$ from each window and arrange them into the
   symmetric $l \times l$ matrix $S_{ij} = x_{i+j}$.
3. Keep the eigenvector of $S$ whose eigenvalue is smallest in absolute value. This is the law: the
   unit vector $v$ for which $Sv$ is closest to zero. It is labelled with the class of its instance.

**Transformation** turns an instance into features:

1. Cut each channel into short rows of `l` samples, with the same spacing and the same step `k`.
2. Multiply every row by every law of that channel and square the results. A value near zero means
   that the row obeys the law.
3. For each class, reduce the values to a few numbers: take a quantile over the laws of the class,
   then a statistic, such as the mean or the variance, over the rows.

The result is one feature for each combination of `(r, l, k)` triplet, class, extraction method and
channel. Using several triplets captures patterns on different time scales. The features can then
be passed to any classifier.

## Development

Start an interactive development session with the repository mounted:

```bash
docker run --pull always --rm -it -v "$PWD:/workspace" -w /workspace \
    ghcr.io/intensivedatacomp/altx-cpp/dev-cpu:edge
```

`edge` is the newest build of the development image. `--pull always` is what keeps that true:
without it Docker pulls only when the tag is missing locally, so a stale `edge` from last month
would keep starting silently. Drop it to work offline, or once the pull becomes the slow part.

For the system clipboard in Vim (`"+y`, `"+p`), and to commit and push from inside the container
so the hooks run with the image's tools, also hand it your X11 display, your git identity, your SSH
agent and GitHub's host key (read-only; no keys enter the container):

```bash
xhost +SI:localuser:"$(id -un)"   # once per login session, for the clipboard
docker run --pull always --rm -it -v "$PWD:/workspace" -w /workspace \
    -e DISPLAY -v /tmp/.X11-unix:/tmp/.X11-unix \
    -v "$HOME/.gitconfig:/home/non_root/.config/git/config:ro" \
    -v "$SSH_AUTH_SOCK:/ssh-agent" -e SSH_AUTH_SOCK=/ssh-agent \
    -v "$HOME/.ssh/known_hosts:/etc/ssh/ssh_known_hosts:ro" \
    ghcr.io/intensivedatacomp/altx-cpp/dev-cpu:edge
```

Without the clipboard, leave out `xhost` and the `-e DISPLAY` line; without git, the three lines
after it.

To build the image yourself instead — which is also how you get one matching your own uid — use
`./scripts/build_docker_images_locally.sh --target dev` and run `altx-cpp/dev-cpu:local`.

See [docs/DevelopmentEnvironment.md](docs/DevelopmentEnvironment.md) for the other configurations
and the editor tooling.

## Building

Inside that container, or on any machine with CMake 3.25, Ninja and a C++20 compiler:

```bash
cmake --preset cpu-omp-debug          # configure
cmake --build --preset cpu-omp-debug  # build, into build/cpu-omp-debug/
ctest --preset cpu-omp-debug          # run the tests
```

A preset is the unit of build, and each one corresponds to a Docker image:
`cpu-serial-debug` and `cpu-omp-debug` (sanitizers on) for development, `cpu-serial-release` and
`cpu-omp-release` for what `runtime-cpu` ships, `coverage` for gcov and `doxygen` for the documentation.
`cmake --list-presets` prints them with a description each. The MPI and HIP presets arrive with the
code that needs them.

The build options are `ALTX_ENABLE_{OPENMP,MPI,HIP,TESTS,COVERAGE,DOCS}`, `ALTX_SCALAR`
(`double` or `float`), `ALTX_SANITIZERS`, `ALTX_WERROR` and `ALTX_NATIVE_ARCH`; a configure prints
the resolved set. The first configure downloads GoogleTest, so it needs the network unless
`ALTX_ENABLE_TESTS=OFF`.

The version is not written down anywhere: `git describe` is read at build time into a generated
`core/Version.hpp`, and the full commit hash goes into the provenance of every output file.

Coverage, with the HTML report in `coverage/html/` and the badge above regenerated:

```bash
scripts/ci/coverage.sh          # inside dev-cpu, which has lcov and genhtml
```

CI runs the same script, so a number that looks wrong there reproduces here in one command.

The documentation, with the site in `build/doxygen/docs/html/`:

```bash
scripts/ci/docs.sh              # inside dev-cpu, which has doxygen and graphviz
```

An undocumented function or a `@param` naming an argument that does not exist fails this, which is
why it is also the `pre-push` hook and why the same script is what CI runs.

### Debugging

`gdb` is in `dev-cpu`, with the libstdc++ pretty-printers. It needs `ptrace`, and AddressSanitizer
needs gdb to be able to disable address randomisation, so start an interactive container with the
two security options:

```bash
docker run --rm -it --cap-add=SYS_PTRACE --security-opt seccomp=unconfined \
    --user $(id -u):$(id -g) -v $PWD:/workspace -w /workspace \
    --entrypoint bash ghcr.io/intensivedatacomp/altx-cpp/dev-cpu:edge
```

Inside it, rebuild and debug one test -- `--gtest_filter` takes a test name or a pattern such as
`'SymEigenSolverTest.*'`:

```bash
cmake --build --preset cpu-omp-debug && \
    gdb -iex 'set history save on' --args build/cpu-omp-debug/tests/altx_unit_tests \
    --gtest_filter='SymEigenSolverTest.ReuseDoesNotLeakState'
```

`set history save on` keeps the command history across gdb sessions -- and so across containers,
since the container's home directory is discarded with it. The history goes to `.gdb_history` in
the working directory, which is the clone itself and is ignored by git; the arrow keys and
`Ctrl-R` then reach the previous session's commands. To rebuild without leaving gdb at all, which
also keeps the breakpoints, run the build from the gdb prompt: `run` notices the changed binary
and re-reads it.

```gdb
shell cmake --build --preset cpu-omp-debug
run
```

Useful commands inside gdb:

```gdb
break DataSet.hpp:27           # stop at a line; `catch throw` stops at any throw
run
info args                      # parameters; `info locals` for locals
print my_lengths               # a std::vector prints its elements
print my_series.my_data[0]@12  # the first 12 elements of a raw block
up                             # the caller's frame; `bt` for the whole stack
break __sanitizer::Die         # set before `run`: stop where a sanitizer aborts
```

## Documentation

| Where | What it covers |
| --- | --- |
| [Documentation site](https://intensivedatacomp.github.io/Altx-cpp/) | The API reference and the pages in `docs/`, built from `main` |
| [Understanding the method](https://intensivedatacomp.github.io/Altx-cpp/tutorial.html) | The method and the linear algebra behind it, for high school students |
| [docs/DevelopmentEnvironment.md](docs/DevelopmentEnvironment.md) | The Docker images, how to run them, and the Vim and VS Code setup |
| [docs/CodeQuality.md](docs/CodeQuality.md) | Every automated check, and how to silence one |
| [scripts/README.md](scripts/README.md) | The helper scripts |
| [DevelopmentPlan.md](DevelopmentPlan.md) | The design decisions and the build order, with the reasons |

## Contributing

Install the git hooks once per clone. Formatting, linting, typing and spelling are then checked on
every `git commit`:

```bash
uv tool install pre-commit && pre-commit install
```

Use `uv tool install` rather than `uvx`: the generated git hook records the interpreter path, and
`uvx` puts it in a cache directory that may be cleaned.

To check the whole tree at any time:

```bash
pre-commit run --all-files
```

Every check, and how to silence one, is documented in [docs/CodeQuality.md](docs/CodeQuality.md).

1. Make sure the test suite and pre-commit hooks pass on your branch before
   opening a pull request.
2. Document C++ code with [Doxygen comments](https://www.doxygen.nl/manual/docblocks.html): a
   `@file` block in every file, and a `@brief`, `@param` and `@return` where they apply. The
   available commands are listed in the
   [Doxygen manual](https://www.doxygen.nl/manual/commands.html).
3. In Python scripts, follow the
   [NumPy docstring convention](https://numpydoc.readthedocs.io/en/latest/format.html).
4. Keep each pull request focused on a single change.
5. Rebase your branch onto `main` before merging it.

```bash
git switch -c feature/your-awesome-feature

# ... make changes ...

git add .
git commit -m "Useful commit message"
git push --set-upstream origin feature/your-awesome-feature
xdg-open https://github.com/intensivedatacomp/Altx-cpp/pull/new/feature/your-awesome-feature

# ... before merging, rebase onto the current main ...

git fetch origin
git rebase origin/main
git push --force-with-lease

# ... merge the branch to main, make sure that the pipeline passes, delete the branch ...

git switch main
git pull
git branch -d feature/your-awesome-feature
git branch -d feature/your-awesome-feature --remote
```

If the rebase stops at a conflict, edit the listed files, then continue. `--abort` returns the branch
to its state before the rebase:

```bash
git add <resolved files>
git rebase --continue           # or: git rebase --abort
```

A rebase rewrites the commits of the branch, so the push has to be forced. `--force-with-lease`
refuses to overwrite commits on the remote branch that you have not fetched. Run the tests again
after rebasing.

## Citation

If you use this software in your research, please cite:

- Balázs Paszkál Halmos, Balázs Hajós, Vince Áron Molnár, Marcell Tamás Kurbucz, Antal Jakovác.
  *altx: a python package for adaptive law-based transformation in time series classification*.
  Mach. Learn.: Sci. Technol. **7**, 015034 (2026).
  <https://doi.org/10.1088/2632-2153/ae3e4f>
- Kurbucz, M.T., Hajós, B., Halmos, B.P., Molnár, V.Á., Jakovác, A.
  *Adaptive law-based feature representation for time series classification*.
  Sci. Rep. **15**, 41775 (2025).
  <https://doi.org/10.1038/s41598-025-25667-0>

<details>
<summary>BibTeX</summary>

```bibtex
@article{halmos2026altx,
  title   = {altx: a python package for adaptive law-based transformation in time series classification},
  author  = {Halmos, Bal{\'a}zs Paszk{\'a}l and Haj{\'o}s, Bal{\'a}zs and Moln{\'a}r, Vince {\'A}ron and Kurbucz, Marcell Tam{\'a}s and Jakov{\'a}c, Antal},
  journal = {Machine Learning: Science and Technology},
  volume  = {7},
  number  = {1},
  pages   = {015034},
  year    = {2026},
  doi     = {10.1088/2632-2153/ae3e4f},
  url     = {https://doi.org/10.1088/2632-2153/ae3e4f}
}

@article{kurbucz2025adaptive,
  title   = {Adaptive law-based feature representation for time series classification},
  author  = {Kurbucz, Marcell Tam{\'a}s and Haj{\'o}s, Bal{\'a}zs and Halmos, Bal{\'a}zs Paszk{\'a}l and Moln{\'a}r, Vince {\'A}ron and Jakov{\'a}c, Antal},
  journal = {Scientific Reports},
  volume  = {15},
  number  = {1},
  pages   = {41775},
  year    = {2025},
  doi     = {10.1038/s41598-025-25667-0},
  url     = {https://doi.org/10.1038/s41598-025-25667-0}
}
```

</details>

## License

This project is licensed under the [GNU General Public License v3.0](LICENSE).
