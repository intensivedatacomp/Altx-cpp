# Altx-cpp

[![Pre-commit](https://github.com/intensivedatacomp/Altx-cpp/actions/workflows/pre-commit.yml/badge.svg)](https://github.com/intensivedatacomp/Altx-cpp/actions/workflows/pre-commit.yml)
[![Build and test](https://github.com/intensivedatacomp/Altx-cpp/actions/workflows/build-test.yml/badge.svg)](https://github.com/intensivedatacomp/Altx-cpp/actions/workflows/build-test.yml)
[![Coverage](https://raw.githubusercontent.com/intensivedatacomp/Altx-cpp/badges/coverage.svg)](https://github.com/intensivedatacomp/Altx-cpp/actions/workflows/build-test.yml)
[![Docs](https://github.com/intensivedatacomp/Altx-cpp/actions/workflows/docs.yml/badge.svg)](https://intensivedatacomp.github.io/Altx-cpp/)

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
`cpu-omp-release` for what `runtime-cpu` ships, `coverage` for gcov and `docs` for Doxygen.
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

### Checking and debugging from the host

To build and test without entering the container, run as your own user so that `build/` stays
yours. Configure inside the container too: `.clangd` reads `build/cpu-omp-debug`, and a
host-configured build directory has host paths that break both clangd and a later configure.

```bash
docker run --rm --entrypoint bash --user $(id -u):$(id -g) -v $PWD:/workspace -w /workspace \
    ghcr.io/intensivedatacomp/altx-cpp/dev-cpu:edge -c \
    'cmake --build --preset cpu-omp-debug && ctest --preset cpu-omp-debug'
```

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
2. Follow the [NumPy docstring convention](https://numpydoc.readthedocs.io/en/latest/format.html).
3. Keep each pull request focused on a single change.

```bash
git switch -c feature/your-awesome-feature

# ... make changes ...

git add .
git commit -m "Useful commit message"
git push --set-upstream origin feature/your-awesome-feature
xdg-open https://github.com/dcintlab/artificial-dataset/pull/new/feature/your-awesome-feature

# ... merge the branch to main, make sure that the pipeline passes, delete the branch ...

git switch main
git pull
git branch -d feature/your-awesome-feature
git branch -d feature/your-awesome-feature --remote
```

## License

This project is licensed under the [GNU General Public License v3.0](LICENSE).
