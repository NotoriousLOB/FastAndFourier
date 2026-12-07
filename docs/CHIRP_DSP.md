# Optional Chirp DSP collection

FAF builds independently by default. `FAF_ENABLE_DSP=ON` adds selected FX, PHY,
IO and FFT packages; their `FAF_DSP_FX`, `PHY`, `IO`, `FFT` switches default ON.
`FAF_DSP_BINDINGS`, `INTEGRATIONS` and `TEXTURES` default OFF. Spectral FX follow
`FAF_DSP_SPECTRAL` (defaulting to the FFT switch). Explicitly disabled required
components cause configuration errors rather than silent feature changes.

A supplied source checkout or initialized submodule takes precedence:

```sh
cmake -S . -B /tmp/faf-dsp -DFAF_RUNTIME_ONLY=ON \
  -DFAF_BUILD_CHIRP_TESTS=OFF -DFAF_ENABLE_DSP=ON \
  -DFAF_DSP_SOURCE_DIR=/path/to/chirp-dsp -DFAF_DSP_BINDINGS=ON
cmake --build /tmp/faf-dsp
/tmp/faf-dsp/chirp-dsp/chirp-bindings/chirp-render --list
```

Without a source override, `find_package(chirp-dsp CONFIG COMPONENTS ...)`
tries the installed collection. A mismatched installed collection fails clearly;
use an explicit source path or compatible prefix instead of combining partial
imports. Existing FAF target metadata determines its capabilities. A native-only
FAF target cannot satisfy a Transforms dependency from full legacy PHY packages.

FetchContent requires `FAF_FETCH_DSP=ON` plus either
`FAF_DSP_ARCHIVE_URL` / `FAF_DSP_ARCHIVE_SHA256` (full 64 hex digits), or
`FAF_DSP_GIT_REPOSITORY` / `FAF_DSP_GIT_TAG` (full immutable 40-character commit).
The collection has no published default URL yet. Floating tags/branches are
rejected; raw Git status and extracted cache contents are checked before running
collection CMake code. An explicit local path remains developer-managed.

The collection reuses `FastAndFourier::fastandfourier`, so its native bindings
cannot fetch a second runtime. Collection tests/examples default OFF here;
FAF's own test options remain independent. Additional texture/async dependencies
remain explicit and do not become global audio-callback dependencies. The
collection exports separate installed packages as well as `chirp-dsp` facade
targets; enabling this option does not merge all libraries into the FAF binary.
