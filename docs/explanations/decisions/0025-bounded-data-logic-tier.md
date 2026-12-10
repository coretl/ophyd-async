# 25. Add a bounded `DetectorDataLogic` tier

Date: 2026-07-17

## Status

Accepted

## Context

[ADR 0012](0012-detector-rewrite.md) moved data production into `DetectorDataLogic`.
After [ADR 0024](0024-standard-detector-is-a-standard-readable.md) removed the
single-event tier, one tier was left: `prepare_unbounded`, which started writing and
returned a provider that published stream assets. Four open issues come down to two gaps.

**The data logic is not told enough at prepare time.** `prepare_unbounded` got only the
datakey name. Issue #1309 wants HDF chunks sized from the scan: an Xspress at 400 Hz that
flushes at 2 Hz wants 200 frames per chunk. The requirement is a flush rate, so the data
logic needs the frame period, which step scans know too. A chunk size on a `TriggerInfo`
subclass, as Malcolm did, or from the trigger logic, would put a data concern in the
trigger path. ADR 0012 hands each logic only what it needs.

**Some detectors make data but cannot write files.** Issues #1248 and #888 (a duplicate)
come from scalers and electrometers. They want `StandardDetector`, but must emit event
pages, and `StandardDetector` always declared `WritesStreamAssets`.

**These are one gap.** A scaler and an areaDetector stats plugin both own a finite buffer
that must be sized before acquisition, such as a scaler's MCA length or a stats plugin's
`TSNumPoints`. So the data logic must be told how many collections to expect, and a finite
buffer is read back naturally as event pages. One new tier serves both, and the period for
#1309 comes with it. It also lets a detector with no file writer publish a stats time
series, such as `TSTotal`, in a fly scan, where only the scalar was modelled.

## Decision

### One method starts the writer and describes it

A data logic inherits exactly one of `BoundedDataLogic` and `UnboundedDataLogic`. Whether
a source must be told how many collections to take is a property of its type, so the
class says it. Each has one abstract method, `start_provider`, which starts the writer and
returns a provider that describes what is written.

The detector starts the unbounded logics first. Then it starts the bounded ones, and
tells each the datakeys the unbounded providers already make and the scan's
`num_collections`. A bounded logic leaves those datakeys out, and returns `None` if
nothing is left. No two providers may make the same datakey.

We did not split this into a describe step and a start step. The detector could then
choose providers before anything was written, but some sources cannot describe their
data until they write. Odin knows the frame shape only once its file processor runs, and
the PandA's `DATASETS` is empty until capture starts. Telling a bounded logic what the
unbounded providers make means the detector has nothing to choose.

`start_provider` gets the period of one collection, not of one exposure. A writer after a
plugin that averages exposures sees one frame per collection.

### The provider's type says how the data is published

A logic returns a `StreamableDataProvider` for stream assets, or a `PageableDataProvider`
for event pages. Either kind of logic may return either. A step scan's `read()` takes the
last event of a pageable provider's page, so there is no second code path.

### `None` means "not this stage"

`start_provider` returns `None` when the logic has nothing to do in this stage, such as a
writer whose plugin is switched off. The detector does not warn about it (#1364), because
a detector may carry more logics than one scan uses.

### `prepare()` works out the period

A `livetime` of 0 means "whatever is set on the detector". If
`OPHYD_ASYNC_PRESERVE_DETECTOR_STATE=YES`, `prepare()` reads the real values back with
`default_trigger_info()`. It does this after preparing the trigger logic, when the
hardware holds them. This is opt-in for the same reason as the implicit prepare in
`trigger()`: it reads hardware state.

### The HDF writer sizes a chunk to one flush period, up to 4 MiB

A chunk holds the frames written in one flush period, so a slow detector writes small
chunks and a fast detector with small frames, such as an Xspress3 MCA, packs many. The
4 MiB cap keeps a fast detector with large frames near what a filesystem reads well.
4 MiB is a first guess for GPFS, left open for reviewers. If the period or the flush
period is 0, the writer keeps the chunk size set on the IOC.

### Unbounded providers carry over, bounded providers are started again

The next `prepare()` of the same stage reuses an unbounded provider, so a step scan does
not open a new file for each point and a counting source is not restarted. The provider
starts a new `StreamResource` in the same file, because a run cannot refer to an earlier
run's. It carries over only if all of these hold:

- The name, `collections_per_event`, period and flush period are unchanged. They are
  baked into the `StreamResource`, and `num_frames_chunks` can only be set before
  `capture` starts.
- Every unbounded provider has written the same whole number of events. A `StreamDatum`
  indexes events in the file. If one file had a part event, or a frame another file
  lacks, the next run's events would point at the wrong frames.

Otherwise its logic is stopped and started again, so every provider counts afresh.

The detector starts a bounded logic again at every `prepare()`, and at every `trigger()`
after the first one since that `prepare()`, so its buffer holds only the current point.
It does not restart it at `kickoff()`: `prepare()` has already armed it, and arming again
would put a needless stop and start on the arming control. Each start makes a new
provider, so a bounded logic that wants one `StreamResource` per scan should be unbounded
instead.

The first `prepare()` of a stage decides which logics serve it. A logic asked later would
count from 0 while a carried-over provider counts on. So a bounded logic that served the
first point must make the same datakeys at every later start, and the detector raises if
it does not.

### Progress counts from where each provider started

`prepare()` reads how many collections each unbounded provider has written once they are
all started, and progress counts from there. A bounded provider counts from 0 at each
start. A logic that resets its counter does it in `start_provider`, and waits until the
counter reads 0, so the count is never stale. So the data logic, not the acquire logic,
fires a control that clears a buffer and starts it counting, such as the ROI stat
plugin's `Erase/Start`.

### `DetectorLogic` takes each role by keyword

`DetectorLogic(trigger=..., acquire=..., data=...)` names the role of each logic object.
An object fills only the role it is passed as, even if its class could fill another.

### A detector produces stream assets or event pages, never both

The bluesky bundler collects one or the other from a Device. So `prepare()` raises
`TypeError` if the serving providers would make both. What a detector produces is decided
at each `prepare()`, so one detector class can produce either, depending on its
arguments. A Device cannot see run boundaries, so the rule that it must not change
between runs is documented, not enforced.

## Consequences

- Out-of-tree data logics must be rewritten onto `start_provider`. There is no shim.
- When a plan leaves `livetime` at 0, the HDF chunk is sized from the deadtime alone, or
  from the IOC's chunk size if the deadtime is 0 too. A trigger logic that implements
  `default_trigger_info()` avoids this when `OPHYD_ASYNC_PRESERVE_DETECTOR_STATE=YES`.
- A detector that cannot write files can now be written, which is what #1248 and #888
  ask for.
- The areaDetector file writers gain `always_enable`. With `False`, the default, the
  writer sits out a stage whose first `prepare()` finds its plugin switched off. With
  `True` the logic switches the plugin on at `stage()`, as the HDF writer always did
  before. Pass `True` to keep that behaviour.
- On a device whose exposure count and buffer size are one PV, the trigger logic and the
  data logic both write it. They agree only when `exposures_per_collection` is 1. This is
  latent, as such devices do not average exposures.
