# 26. StandardDetector is a StandardFlyable

Date: 2026-08-28

## Status

Accepted

## Context

`StandardDetector` implemented `prepare`, `kickoff` and `complete` itself, and passed its
own state between them. `StandardFlyable` already does this for every other flyer, with a
state machine that sets the order of the verbs
([ADR 0022](0022-fly-generator-and-ensure-stopped.md)). The detector instead checked in
each verb that an earlier verb had left a context, and changes to the flyer did not reach
it.

`StandardFlyable` needs one `FlyableLogic` in its `logic` property
([ADR 0021](0021-single-logic-property.md)). A detector had three logic objects, added by
`add_detector_logics()`.

## Decision

### One `DetectorLogic` holds the trigger, acquire and data logics

`logic` returns a `DetectorLogic`, and the work of a scan moves into it: preparing the
trigger logic, starting the data providers, arming and waiting. It is a plain class
with no reference back to its Device, as [ADR 0017](0017-standard-movable.md) requires.

```python
class MyDetector(StandardDetector):
    def __init__(self, prefix: str, name: str = "") -> None:
        self.driver = MyDriverIO(prefix)
        super().__init__(name=name)

    @cached_property
    def logic(self) -> DetectorLogic:
        return DetectorLogic(
            trigger=MyTriggerLogic(self.driver),
            acquire=MyAcquireLogic(self.driver),
        )
```

- `add_detector_logics()` is removed, not kept as a forwarder. A detector's logics are
  fixed for its lifetime, and one way to wire them is enough.
- `StandardDetector.__init__` takes no logic arguments, as they would get in the way of
  multiple inheritance. Assigning `self.logic` in `__init__` does not work either:
  `logic` is an `abstract_cached_property`, and `ABCMeta` refuses the class before
  `__init__` runs. `DetectorLogic.with_device()` makes an ad-hoc detector.
- Datakeys start with the Device's name, which exists only once `init_devices` calls
  `set_name`. So `StandardFlyable` passes the name to `prepare_to_fly`.

### The Device binds its collect verb at `prepare()`

A detector produces stream assets or event pages, never both
([ADR 0025](0025-bounded-data-logic-tier.md)). The bluesky bundler picks the collect verb
from the Device's static type. Declaring both would silently drop the pages, and
declaring neither could not fly. So `StandardDetector.prepare()`, when it succeeds, sets
the verb that `DetectorLogic.produces` names as an instance attribute and removes the
other. A step scan keeps the verb it was prepared with, because its restarted bounded
providers must make the same datakeys.

The limit is in the bundler: a Device knows what it produced, and choosing from that is a
few lines in `RunBundler.collect` (bluesky/bluesky#2111). Once that is released, both
verbs become plain methods and the override goes.

### A provider's datakey replaces a registered signal of the same name

A value can be both a registered signal and written by a data logic. For example, the HDF
writer can write an areaDetector plugin's scalar as an NDAttribute. The two cannot both
be kept under one name: a stream's datakeys are unique, and each is either in the events
or in a stream resource. While the detector is prepared:

- A registered signal with the name of a provider's datakey is left out of `read()` and
  `describe()`. It keeps its hint, because the replacement has the same name.
- The datakey must have the signal's dtype and shape, or that shape with a leading
  `collections_per_event` dimension. Otherwise `describe()` raises `ValueError`: two
  different things share a name, and one must be renamed.

`StandardReadable` does this through a private hook: a subclass supplies a mapping from
datakey name to the `DataKey` that replaces it. The registered signal with that name is
left out, even if it is registered on a child `StandardReadable`.

A subclass can also map a name to `None`. That signal is switched off: it is left out of
`read()`, `describe()`, `read_configuration()` and `describe_configuration()`, and
loses its hint, because nothing replaces it.

A bounded data logic leaves out the datakeys the unbounded ones make, and sits the scan
out if that is all of them ([ADR 0025](0025-bounded-data-logic-tier.md)). So a detector
can carry both kinds of logic without making both kinds of data. For example, a stats
total that the HDF writer stores as an NDAttribute is not also read from the plugin's
time series.

### A readable switches off its own signals, at `stage()`

The detector does not decide which of its readables are switched off. The readable that
owns the switches does, as only it knows what they gate: an areaDetector readable plugin
reads its switches and maps the signals they gate to `None`
([ADR 0028](0028-areadetector-statistic-names.md)). `stage()` is the only verb that
reaches a readable child, and the detector stages them all before its first `prepare()`,
so every `prepare()` of the stage sees the same set. The detector logic and its
context hold none of it, and a plugin used on its own hides the same signals.

A switch changed during the stage takes effect at the next `stage()`, as
[ADR 0028](0028-areadetector-statistic-names.md) explains.

### The detector flies with one `fly()` generator

`FlyableLogic.fly` is one async generator
([ADR 0022](0022-fly-generator-and-ensure-stopped.md)). It reports the events written
since `prepare()`, out of those requested. `unstage()` cancels it, so the detector needs
no stop logic beyond `ensure_stopped()`.

A fly scan publishes only what the data logics make. Registered signals appear only in
`read()`, which a step scan calls after `trigger()`.

### An acquisition is a generator too

`start_acquiring()` and `wait_for_idle()` had to keep on the logic object what the first
one started, and a cancel between them left it running. One async generator,
`acquire()`, replaces them. It owns what it starts, and closing it at its `yield` ends the
acquisition.

- An externally triggered detector arms in `prepare()`, so it is waiting for its trigger
  before `kickoff()`. The context holds the armed `acquire()` until `fly` or `trigger()`
  takes it. The detector cannot be prepared again before then, so nothing replaces it.
- If it is still armed at `unstage()`, it is closed then, not at garbage collection.
  Stopping the detector stays the job of `ensure_stopped()`.
- `ADAcquireLogic` writes `WaitForPlugins`, on by default, at every `stage()`. Without
  it a step scan can silently read the plugin scalars of the previous frame.
  `ADContAcqAcquireLogic` has no such option, because its driver never stops acquiring.

### One kickoff per prepare

The detector used to be prepared for N events and kicked off a few at a time, through
`events_to_kickoff`. Nothing in ophyd-async set it, so it is removed. `kickoff()` starts
the whole scan, as for every other flyer, and a second `kickoff()` needs a new
`prepare()`. A detector with no data logic is still a valid flyer for its triggering.

### One context per prepare, kept until the next `stage()`

`prepare_to_fly` makes one `DetectorCtx` and `fly` uses it. What exists only once the
detector is flying lives inside `fly`, so no field waits for kickoff as `| None`. The
logic holds no state: the next `prepare()` gets the last context as `previous_ctx`, which
is how unbounded providers carry over and bounded ones start again
([ADR 0025](0025-bounded-data-logic-tier.md)). The trigger
logic is not prepared again at each step point.

- `stage()` forgets the context. A failed `prepare()` needs `unstage()` and `stage()`, so
  the retry is a first prepare: it asks for the hidden readables afresh and starts every
  data logic again.
- The context outlives `complete()`, so `collect_while_completing` can still collect.
- In a step scan, a collect publishes up to the point that `trigger()` waited for. It
  does not read the counter again, so it publishes exactly what `trigger()` saw.

`trigger()` runs in a `TRIGGERING` state. So `unstage()` cancels it, `kickoff()` cannot
overlap it, and a failed `trigger()` needs `unstage()`. If nothing is prepared, it
prepares first.

## Consequences

- A detector declares neither `WritesStreamAssets` nor `EventPageCollectable` until it is
  prepared. The RunEngine checks for them only after `prepare()`.
- A verb called out of order raises `TransitionError`, not `Prepare not run`. A verb that
  changes the state names the states it may start from (`<name>: cannot go to FLYING from
  STAGED, allowed from: PREPARED`). A verb that only reads the context needs a successful
  `prepare()` since `stage()` (`<name>: describe needs a successful prepare() first`), so
  `describe()` and the collect verbs still work after a failed fly. `read()` also needs a
  `trigger()` first, and raises rather than return nothing.
- `StandardDetector` no longer implements `stage`, `unstage`, `kickoff` or `complete`, so
  changes to the flyer reach detectors too. Of the flyer's verbs it overrides only
  `prepare()`, to bind the collect verb. It adds `__on_*` hooks for `read()`,
  `describe()`, `hints`, the replaced datakeys and `unstage()`. Hooks in lists, unlike
  overridden verbs, do not shadow each other through the MRO when mix-ins share a
  Device.
