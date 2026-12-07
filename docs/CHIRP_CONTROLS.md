# Native Chirp programs and external controls

Chirp can now compile stateful native audio operators and bind their numeric
parameters to external control cells:

```scheme
(pipeline
  (oscillator :freq @hz :slew 0.01)
  (gain :value @level :slew 0.02))
```

`@hz` refers to a named, retained control cell supplied by the host. A hardware
callback, UI thread, coroutine or other producer can publish its new target
with `chirp_control_set()`. Each program samples each unique cell once at the
start of a nonempty processing call. Every use of that cell in the program
sees the same snapshot for the whole block. Independent cells and independent
programs have separate snapshots.

Cells publish the latest value, so intermediate updates between blocks
coalesce. Timestamped event queues remain appropriate for notes, triggers and
sample-accurate automation. A set racing with a block's snapshot may be heard
in a later block. The API adds no waits, locks, allocation or logging to
set/get or builtin processing. It requires lock-free 64-bit atomics, checked
when the cell is created. Multiple writers are supported: the last atomic
store wins. Retain/release and object destruction belong off the audio thread.

## Bind a hardware knob

```c
#include <chirp_runtime.h>

chirp_error error;
chirp_context *context = chirp_context_create(&error);
chirp_control *hz = chirp_control_create(440.0, 20.0, 20000.0, &error);
/* Check context/hz and each returned status in a production host. */
chirp_context_bind_control(context, "hz", hz, &error);

chirp_program_config config = chirp_program_config_default();
config.sample_rate = 48000.0;
config.max_block_size = 128;
chirp_program *voice = chirp_program_compile(context,
    "(oscillator :freq @hz :amplitude 0.2 :slew 0.01)",
    &config, &error);

/* The compiled program retains its operator and control resources. */
chirp_context_destroy(context);

/* In a controller callback/thread/coroutine, with hz retained for its lifetime: */
chirp_control_set(hz, 880.0);

/* On the audio thread: borrowed, disjoint planar stereo buffers. */
float left[128], right[128];
chirp_program_process_f32(voice, left, right, 128);

/* After processing and all controller callbacks have stopped: */
chirp_program_destroy(voice);
chirp_control_release(hz);
```

The controller can keep the original reference returned by create, or call
`chirp_context_find_control(context, "hz")` to acquire another reference before
the context is destroyed. Find/bind/registration/compilation are control-thread
operations. Save the handle for the hardware callback; set/get then use only
the cell. Keep at least one owning reference alive until every reader/writer
has stopped. The cell's range is immutable. Invalid/out-of-range or NaN/Inf
updates return an error and do not publish a value. `chirp_control_get()` reads
the target; an operator's smoothed value is local DSP state.

## Grammar and operators

Native audio programs use one operator form or a pipeline of forms. Operators
have named keyword parameters whose schemas require numeric constants,
quoted strings or `@control` references. Unknown names/keywords, positional
arguments, duplicate keywords, missing required values, wrong types and
incompatible control ranges fail compilation. Dotted registered operator
names such as `my.filter` are supported. Strings support `\\`, `\"`, `\n`,
`\r` and `\t`; UTF-8 string bytes are preserved. Identifiers are ASCII names
with letters/underscore followed by letters, digits, `_`, `-`, `?` and dotted
segments. Native registered names and bindings are limited to 63 bytes.

| Builtin | Parameters | Behavior |
|---|---|---|
| `oscillator` | `freq` default 440, `amplitude` default 1, `slew` default 0 | Phase-continuous sine source, same output on both channels; slew smooths frequency |
| `gain` | `value` default 1, `slew` default 0 | Stereo multiplication; slew smooths gain |

Slew is a time constant in seconds, 0..60. A positive value uses
`1-exp(-1/(seconds*sample_rate))` per sample, including after a control update.
Zero applies the new target immediately at the block boundary. Oscillator
frequency, including the entire bound control range, must fit
`[0, sample_rate/2]`; amplitude and gain fit `[-16,16]`. Frequency changes keep
the existing phase. Each instance has its own phase and smoothing state.
The `slew` parameter itself can also use a control. Oscillator amplitude is a
block-sampled target; use the gain operator for smoothed level changes.

`chirp_program_config_default()` selects 48kHz, FP32, blocks up to 512 samples,
and limits of 128 nodes/unique controls. Supported sample rates are
8000..384000 Hz; block limits are 1..1048576 and node/control limits 1..1024.
Contexts hold up to 128 operators/bindings; schemas have up to 32 parameters.
Source is bounded to 1MiB, nesting to 128, AST to 4096 nodes, strings to 64KiB
and keywords to 64 per form. Compile/prepare may allocate; processing does not.

Native programs use `chirp_program_compile()` and explicit FP32/FP64 planar
stereo processing. Compatible buffers pass straight to native callbacks,
without copies or retained audio pointers. A source overwrites both channels;
otherwise input must already contain finite samples. Each node's output is
checked for non-finite values. Errors are returned without silent recovery;
output can be partially changed and state advanced. A program has one
processing owner; independent programs may process concurrently.

Existing transform programs still use `chirp_compile()` and `faf_buffer`.
Their FFT/DWT/CWT, layouts and existing builtin APIs retain their meaning.
An audio program passed to that legacy API fails clearly. The two handle
types preserve the distinction between stereo native audio and legacy
complex/transform buffers. Legacy function-address getters retain their
existing POSIX/GNU compatibility ABI; the native API uses typed callbacks.

## Native operator ownership and errors

`chirp_context_register()` installs a constructor and a deep-copied parameter
schema. A number parameter accepts either a constant or a control whose whole
range fits the schema. A string parameter owns its copied text. Factories
can additionally constrain a parameter based on the program configuration,
as the oscillator does for Nyquist. Preparation-only parameters should reject
control values in their constructor instead of caching a dynamic value once.

A factory receives resolved `chirp_value` records; `chirp_value_number()` reads
a constant or the block snapshot. Values and strings remain alive until its
instance finalizer returns. The factory attaches owned state, a destructor
and precision-specific processing callbacks to `chirp_native_instance`.
Attach cleanup before returning any later error. The program finalizes partial
instances on compilation failure and successful instances in reverse order
at destruction. A source sets `CHIRP_NATIVE_SOURCE` and must overwrite both
channels without reading input. Callbacks must obey the same no-allocation,
no-I/O, no-lock processing contract as builtins; plugin authors must verify
that contract for their own code.

Optional `destroy_user` transfers operator user-data ownership only when
registration succeeds. Compiled programs retain operator descriptors, so its
user-data finalizer runs only after the context and all programs release it.
The instance finalizer runs before operator user data is destroyed. Borrowed
user data must live as long as every context/program using it. Plugin code
must stay loaded until all finalizers return. Duplicate names, owned user
pointers and same-program state aliases are rejected. Factories must create
fresh state per program and must not mutate their compiler context while
being called. Context registration/compilation are serialized operations.

`chirp_error` provides a status, source line/column, operator, parameter and a
bounded message. Process and cell set/get return status codes without
formatting messages in the callback. Allocation failures leave no published
partial program; existing programs/registrations remain usable. New runtime
structs are an alpha API (`CHIRP_RUNTIME_API_VERSION=1`) and require matched
headers/rebuilds; no binary plugin ABI freeze is claimed.

## Try the example

The render example uses chirp-io for file writing, outside processing. From
the workspace root:

```sh
cmake -S tools/chirp-control-render -B /tmp/chirp-control-render \
  -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/chirp-control-render
/tmp/chirp-control-render/chirp-control-render \
  FastAndFourier/examples/chirp_controls/knob.chirp /tmp/knob.wav 48000 64
```

From a standalone FastAndFourier checkout, the same host project lives at
`examples/chirp_controls/render`; supply an installed chirp-io package or its
sibling source.

The offline host binds `hz`/`level`, renders four seconds, publishes
440→880→660 Hz at one-second boundaries, and lowers level 0.2→0.05 after
three seconds. It splits blocks at those boundaries. The same set/get API is
usable from an independent controller thread, as exercised by the concurrency
and TSan tests. This example provides a WAV render; device transport and a
hardware-driver integration belong to the host.

Installed clients use:

```cmake
find_package(FastAndFourier 1.3 CONFIG REQUIRED COMPONENTS ChirpRuntime)
target_link_libraries(my_host PRIVATE FastAndFourier::fastandfourier)
```

The package exports `CHIRP_RUNTIME_API=1` on the target and
`FastAndFourier_CHIRP_RUNTIME_API=1` as a feature check. The component first
ships in FastAndFourier 1.3.0; request that version or check the component
explicitly.


## Portable native component

`cmake -S . -B /tmp/faf-native -DFAF_RUNTIME_ONLY=ON` builds the native C11
compiler/runtime without the legacy POSIX transform VM/JIT. Both configurations
use `src/chirp_parser.c`; tokenization, grammar and bounded AST ownership have
one implementation. Native-only tests retain lexical/grammar/lifecycle/control
coverage, while legacy-specific assertions require the full configuration.

The exported target remains `FastAndFourier::fastandfourier` with
`CHIRP_RUNTIME_API=1`. Portable packages advertise `ChirpRuntime` and
`FAF_TRANSFORMS=0`; requesting `find_package(FastAndFourier CONFIG REQUIRED
COMPONENTS Transforms)` fails. Full packages advertise both capabilities.
Existing PHY legacy adapters require Transforms and fail explicitly against a
native-only package. Public version 1.2 alone does not establish these features.

Linux GCC/Clang execute both modes. Native Windows MinGW compilation is checked
locally; Windows/UCRT and macOS execution are configured in workspace CI and
are not observed on the Linux host. Neither a legacy Windows JIT nor a stable
binary plugin ABI is claimed. Install consumers with matching headers.
