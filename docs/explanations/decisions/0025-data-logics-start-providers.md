# 25. Data logics start a provider for each scan

Date: 2026-07-17

## Status

Accepted

Extended by [ADR 0028](0028-bounded-data-logic-tier.md), which adds a bounded tier.

Partly superseded by [ADR 0030](0030-preserve-detector-state-by-default.md), which reads
the period back by default when `livetime` is 0.

## Context

[ADR 0012](0012-detector-rewrite.md) moved data production into `DetectorDataLogic`.
After [ADR 0024](0024-standard-detector-is-a-standard-readable.md) removed the
single-event tier, one tier was left: `prepare_unbounded`, which started writing and
returned a provider that published stream assets.

`prepare_unbounded` got only the datakey name. Issue #1309 wants HDF chunks sized from
the scan: an Xspress at 400 Hz that flushes at 2 Hz wants 200 frames per chunk. The
requirement is a flush rate, so the data logic needs the frame period, which step scans
know too. A chunk size on a `TriggerInfo` subclass, as Malcolm did, or from the trigger
logic, would put a data concern in the trigger path. ADR 0012 hands each logic only what
it needs.

## Decision

### One method starts the writer and describes it

A data logic inherits `UnboundedDataLogic`, whose source takes data for as long as it is
told to. Its one abstract method, `start_provider`, starts the writer and returns a
provider that describes what is written. No two providers may make the same datakey.

We did not split this into a describe step and a start step. The detector could then
choose providers before anything was written, but some sources cannot describe their
data until they write. Odin knows the frame shape only once its file processor runs, and
the PandA's `DATASETS` is empty until capture starts.

`start_provider` gets the period of one collection, not of one exposure. A writer after a
plugin that averages exposures sees one frame per collection.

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

### The HDF writer sizes a chunk from the flush period

See [ADR 0027](0027-flushing-makes-collected-data-readable.md).

### A provider carries over to the next `prepare()`

The next `prepare()` of the same stage reuses a provider, so a step scan does not open a
new file for each point and a counting source is not restarted. The provider starts a new
`StreamResource` in the same file, because a run cannot refer to an earlier run's.

A provider carries over only if all of these hold:

- The name, `collections_per_event`, period and flush period are unchanged. They are
  baked into the `StreamResource`, and `num_frames_chunks` can only be set before
  `capture` starts.
- Every provider has written the same whole number of events. A `StreamDatum` indexes
  events in the file. If one file had a part event, or a frame another file lacks, the
  next run's events would point at the wrong frames.

Otherwise its logic is stopped and started again, so every provider counts afresh.

The first `prepare()` of a stage decides which logics serve it. A logic asked later would
count from 0 while a carried-over provider counts on.

### Progress counts from the end of `prepare()`

`prepare()` reads how many collections each provider has written once they are all
started, and progress counts from there. A logic that resets its counter does it in
`start_provider`, and waits until the counter reads 0, so `prepare()` never reads a stale
count.

### `DetectorLogic` takes each role by keyword

`DetectorLogic(trigger=..., acquire=..., data=...)` names the role of each logic object.
An object fills only the role it is passed as, even if its class could fill another.

## Consequences

- Out-of-tree data logics must be rewritten onto `start_provider`. There is no shim.
- When a plan leaves `livetime` at 0, the HDF chunk is sized from the deadtime alone, or
  is 1 frame if the deadtime is 0 too. A trigger logic that implements
  `default_trigger_info()` avoids this when `OPHYD_ASYNC_PRESERVE_DETECTOR_STATE=YES`.
- The areaDetector file writers gain `always_enable`. With `False`, the default, the
  writer sits out a stage whose first `prepare()` finds its plugin switched off. With
  `True` the logic switches the plugin on, as the HDF writer always did before. Pass
  `True` to keep that behaviour.
