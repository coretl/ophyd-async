# 28. Add a bounded `DetectorDataLogic` tier

Date: 2026-11-17

## Status

Accepted

## Context

[ADR 0025](0025-data-logics-start-providers.md) gave the data logics one tier,
`UnboundedDataLogic`, whose source takes data for as long as it is told to and whose
provider publishes stream assets. Three open issues come down to one gap it left.

Issues #1248 and #888 (a duplicate) come from scalers and electrometers. They want
`StandardDetector`, but cannot write files and must emit event pages, and
`StandardDetector` always declared `WritesStreamAssets`.

A scaler and an areaDetector stats plugin both own a finite buffer that must be sized
before acquisition, such as a scaler's MCA length or a stats plugin's `TSNumPoints`. So
the data logic must be told how many collections to expect, and a finite buffer is read
back naturally as event pages. One new tier serves both. It also lets a detector with no
file writer publish a stats time series, such as `TSTotal`, in a fly scan, where only the
scalar was modelled (#1364).

## Decision

### A data logic is bounded or unbounded

A data logic inherits exactly one of `BoundedDataLogic` and `UnboundedDataLogic`.
Whether a source must be told how many collections to take is a property of its type, so
the class says it. Each has one abstract method, `start_provider`, as in ADR 0025.

The detector starts the unbounded logics first. Then it starts the bounded ones, and
tells each the datakeys the unbounded providers already make and the scan's
`num_collections`. A bounded logic leaves those datakeys out, and returns `None` if
nothing is left. No two providers may make the same datakey. Telling a bounded logic
what the unbounded providers make means the detector has nothing to choose, so
`start_provider` still both starts and describes, as ADR 0025 decided.

So a detector can carry both kinds of logic without making both kinds of data. For
example, a stats total that the HDF writer stores as an NDAttribute is not also read from
the plugin's time series.

### The provider's type says how the data is published

A logic returns a `StreamableDataProvider` for stream assets, or a `PageableDataProvider`
for event pages. Either kind of logic may return either. A step scan's `read()` takes the
last event of a pageable provider's page, so there is no second code path.

### Bounded providers are started again

Unbounded providers carry over to the next `prepare()` of the stage as ADR 0025 says. The
detector starts a bounded logic again at every `prepare()`, and at every `trigger()` after
the first one since that `prepare()`, so its buffer holds only the current point. It does
not restart it at `kickoff()`: `prepare()` has already armed it, and arming again would
put a needless stop and start on the arming control. Each start makes a new provider, so
a bounded logic that wants one `StreamResource` per scan should be unbounded instead.

A bounded logic that served the first point must make the same datakeys at every later
start. The detector raises at a `prepare()` if it does not. It does not check at a step
point: nothing that decides the datakeys changes within a stage, as the plugins read
their switches at `stage()` ([ADR 0029](0029-areadetector-statistic-names.md)), so a
check there would only cost each point a round of `make_datakeys()`.

### A bounded provider counts from its start

A bounded provider counts from 0 at each start, where an unbounded one counts from the
end of `prepare()`. So the data logic, not the acquire logic, fires a control that clears
a buffer and starts it counting, such as the ROI stat plugin's `Erase/Start`.

### A detector produces stream assets or event pages, never both

The bluesky bundler collects one or the other from a Device. So `prepare()` raises
`TypeError` if the serving providers would make both. What a detector produces is decided
at each `prepare()`, so one detector class can produce either, depending on its
arguments. A Device cannot see run boundaries, so the rule that it must not change
between runs is documented, not enforced.

### The Device binds its collect verb at `prepare()`

The bluesky bundler picks the collect verb from the Device's static type. Declaring both
would silently drop the pages, and declaring neither could not fly. So
`StandardDetector.prepare()`, when it succeeds, sets the verb that `DetectorLogic.produces`
names as an instance attribute and removes the other. A step scan keeps the verb it was
prepared with, because its restarted bounded providers must make the same datakeys.

This partly supersedes [ADR 0026](0026-detector-is-a-flyable.md), under which
`StandardDetector` overrode none of the flyer's verbs.

The limit is in the bundler: a Device knows what it produced, and choosing from that is a
few lines in `RunBundler.collect` (bluesky/bluesky#2111). Once that is released, both
verbs become plain methods and the override goes.

## Consequences

- A detector that cannot write files can now be written, which is what #1248 and #888
  ask for.
- A detector declares neither `WritesStreamAssets` nor `EventPageCollectable` until it is
  prepared. The RunEngine checks for them only after `prepare()`.
- Of the flyer's verbs `StandardDetector` overrides only `prepare()`, to bind the collect
  verb.
- On a device whose exposure count and buffer size are one PV, the trigger logic and the
  data logic both write it. They agree only when `exposures_per_collection` is 1. This is
  latent, as such devices do not average exposures.
