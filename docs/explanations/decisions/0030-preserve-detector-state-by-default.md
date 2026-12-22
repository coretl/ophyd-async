# 30. Preserve detector state by default

Date: 2026-12-21

## Status

Accepted

Revisits [ADR 0013](0013-preserve-hardware-state-in-step-scan.md)

## Context

ADR 0013 made the implicit prepare in `trigger()` read the current hardware state back with
`DetectorTriggerLogic.default_trigger_info()`, but only when `OPHYD_ASYNC_PRESERVE_DETECTOR_STATE=YES`.
It was opt-in so that downstream code had time to implement `default_trigger_info()`, with the
intention of flipping the default later.

With the default at `NO`, a detector cannot be prepared outside a plan and then handed to a stock
plan such as `bp.count`: `stage()` drops what `prepare()` derived but not the PVs it wrote, and the
implicit prepare then replaces them with a bare `TriggerInfo()`. Users of areaDetector already
set the variable to `YES` themselves.

The cost of flipping is that a PV left by an earlier plan is inherited. A `count` after a fly scan
that set `num_images=1000` takes 1000 frames per trigger. Restoring PVs in `unstage()` was
rejected because back to back fly scans need to avoid the noise and time of setting and restoring PVs.

## Decision

`OPHYD_ASYNC_PRESERVE_DETECTOR_STATE` defaults to `YES`. Setting it to anything else, such as `NO`,
restores the `TriggerInfo()` default of ADR 0013. The same variable governs the `livetime` of 0 case
in `prepare()` ([ADR 0027](0027-flushing-makes-collected-data-readable.md)), which reads the real period back with `default_trigger_info()`.

Plans that need a known `num_images` set `livetime`, `deadtime` and `collections_per_event`
themselves, either by preparing the detector or by wrapping the stock plan, and may reset the
settings at the end of a series of fly scans. Facilities that want this reset are expected to do it
in their own plans.

## Consequences

- A plain `bp.count` inherits the hardware state left by an earlier plan, so `num_images` from a
  fly scan carries over to the next step scan.
- A detector can be prepared outside a plan, then counted by a stock plan.
- A trigger logic without `default_trigger_info()` makes the implicit prepare raise `RuntimeError`.
  Out-of-tree trigger logics must implement it, or their users set the variable to `NO`.
- The variable is a transition aid and will be removed in a later release, leaving this behaviour
  as the only one.
