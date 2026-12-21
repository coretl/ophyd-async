# 29. One name per areaDetector statistic, chosen by the plugin's switches

Date: 2026-11-03

## Status

Accepted

## Context

An areaDetector statistic, such as a stats plugin's total, can reach the documents in
three ways:

- the scalar signal, read once per event when the plugin is registered as a readable,
- its time series, read back from the plugin's buffer by the bounded tier of
  [ADR 0028](0028-bounded-data-logic-tier.md),
- an NDAttribute that the HDF writer puts in the file.

[ADR 0026](0026-detector-is-a-flyable.md) lets the data a detector makes replace a
registered readable of the same name. That works only if all three ways give a statistic
the same name. Users plot stats live from the events of a step scan while the HDF writer
runs (#1364), and a fly scan may want the same statistic from the file.

## Decision

### The detector's data logics choose where a statistic comes from

A plugin listed in `ADDataFactory.hdf(ndattribute_sources=)` has its statistics written into the file, and the file serves them whenever the writer is enabled. A plugin given to `ADDataFactory.time_series` has them read from its time series. If a plugin is in both, the file wins, and the time series serves only the scans the writer sits out. To always take a statistic from the plugin's PVs, leave its plugin out of `ndattribute_sources`.

### Each statistic has one name

A statistic is named after its scalar signal (`det-stats-total`) whether it is read per
event, as a time series or as an NDAttribute. That is the name a user already gets by
registering the signal. So whichever way serves the scan replaces the others, with no
configuration. `setup_ndstats_sum` is removed.

An NDAttribute from the user's own XML has only the name in the file. Its datakey is that
name prefixed by the image's datakey (`det-sample-temp`). Only the data logic knows the
image's full datakey, and the prefix keeps the same attribute apart when two detectors or
two writers stamp it.

`NDROIStatIO` names each channel at `stage()`, as `<plugin name>-<Name PV>` with the PV
sanitised, or with the channel number if `Name` is empty. So the names say what each
channel measures. Naming at `stage()` keeps `get_nd_params()` free of side effects. Two
channels with the same name raise there.

### The plugin's PVs decide which statistics are used

The plugin's switches make the IOC produce the data, and settings already store them.
Switches in Python could only disagree with them.

- `NDReadablePluginIO.get_nd_params()` lists every `NDParam` the plugin can compute, each
  with the `switch` that computes it, such as `ComputeStatistics` or an ROI channel's
  `Use`, or `None` if `EnableCallbacks` alone does. It reads nothing, so `EnableCallbacks`
  and each distinct switch are read once, together.
- A readable plugin (`NDStatsIO`, `NDROIStatIO`, `NDROIIO`) reads its switches at
  `stage()` and, until `unstage()`, hides what they gate. While it is disabled that is
  every signal it registers, configuration included, as it then produces nothing.
  Otherwise it is the signals of the params
  it does not compute. A stats plugin registered under an ROI plugin is staged by it, so
  nothing has to find it.
- `NDReadablePluginIO.get_published_nd_params()` returns the params whose signal the
  plugin reads, so it follows what `stage()` read and reads no switch itself. The HDF
  writer's NDAttributes and the time series both publish exactly these, so each publishes
  what the other would.
- A switch changed since `stage()` is not noticed until the next one. It has no check at
  `prepare()`, which would read every switch again at each step point.
- Only a plugin whose switches no logic writes may gate its readables, so the detector's
  own logics cannot change them during a stage. Readable plugins are such plugins: a logic
  is given them by reference and only reads their switches. The process plugin, file
  writers and the circular buffer are plain `NDPluginBaseIO`, so they are not readable and
  have nothing to hide.

Only the plugin registered as a readable hints a statistic, whichever way serves it.

### A readable switches off its own signals, at `stage()`

[ADR 0026](0026-detector-is-a-flyable.md) lets a `StandardReadable` subclass map a
registered signal's name to the `DataKey` that replaces it. A subclass can also map a name
to `None`. That signal is switched off: it is left out of `read()`, `describe()`,
`read_configuration()` and `describe_configuration()`, and loses its hint, because nothing
replaces it.

The detector does not decide which of its readables are switched off. The readable that
owns the switches does, as only it knows what they gate: an areaDetector readable plugin
reads its switches and maps the signals they gate to `None`. `stage()` is the only verb
that reaches a readable child, and the detector stages them all before its first
`prepare()`, so every `prepare()` of the stage sees the same set. The detector logic and
its context hold none of it, and a plugin used on its own hides the same signals. So a
failed `prepare()`, which needs `unstage()` and `stage()`, asks for the hidden readables
afresh.

### A logic writes only the switches of the plugins it owns

A logic owns the circular buffer its acquire logic is given, the process plugin its
trigger logic is given, its own writer, and the `TS:` time series plugin inside a stats
plugin. It may switch on only these. It only reads the switches of every other plugin,
to decide what to publish. No logic writes the `EnableCallbacks`, `ComputeStatistics`
or ROI channel `Use` of a stats or ROI stat plugin.

- `AreaDetector`'s `plugins` holds all the detector's plugins by attribute name: those the
  caller passes and those the detector makes, such as the circular buffer and the process
  plugin of `proc_suffix`. A detector without a plugin leaves its name out, so `plugins`
  holds no `None`.
- Every plugin is an attribute of the detector and is registered as a readable.
  `set_readable_format(plugin, None)` opts one out. This replaces the per-plugin opt-in
  of [ADR 0024](0024-standard-detector-is-a-standard-readable.md), because a plugin that
  is not read cannot hint the statistics that the other ways publish.
- The factories get all the plugins, so the HDF writer parses the NDAttributes of the
  process plugin too. A factory that takes a plugin by reference requires it to be in
  `plugins`, since a plugin outside it is never connected.
  `ADDataFactory.hdf(ndattribute_sources=)` and `ADDataFactory.time_series` raise
  `ValueError` when the detector is made if it is not.
- The HDF writer knows nothing about stats. `ADDataFactory.hdf(ndattribute_sources=)`
  lists the plugins whose NDAttributes it writes, so two writers can each write only
  their own ROIs.
- A writer's `always_enable` says whether its logic switches it on at `stage()` (`True`),
  or sits out the stage if the user left it off at the first `prepare()` (`False`, the
  default). A detector with no writer is valid: its data is read from the plugins.
- No plugin's `NDArrayPort` is checked, and the chain upstream of a plugin is not walked.
  It can cross IOCs over PVA, and the wiring is the user's business. The one exception is
  the circular buffer of `ADContAcqAcquireLogic`, which must read straight from the
  driver, else `stage()` raises.

### A time series page is read only once the arrays hold it

Both plugins post their arrays only when full, on Stop or Read, or about once a second. A
page read between posts would be short. So:

- The provider is given a `refresh`, which requests a Read before each page. That posts
  the arrays so far without stopping the buffer. It lives on the provider, because the
  provider decides when a page is read.
- A Read can complete before the waveforms process. So the provider watches each array
  with `observe_value` until it holds the page, for at most `ARRAY_WAIT_TIMEOUT`.
- The arrays hold `NCHANS` elements. `start_provider` checks the timestamp waveform's
  `NELM`, and raises at `prepare()` if the scan is longer. `TSNumPoints` cannot be used
  for this, because only the ROI stat plugin clamps it to `NCHANS`.

## Consequences

- Fly scanning an areaDetector with an HDF writer and a time series works, closing #1364.
- `setup_ndstats_sum` is removed, and its `det-sum` is now `det-stats-total`.
- A statistic is switched on and off with the plugin's PVs, not with arguments to the
  data logics.
- `TimeSeriesDataLogic` is one logic per plugin, not one per array. A plugin has a single
  time series control (start, stop and reset) shared by all its arrays, so separate logics
  would fight over it.
- The same `TimeSeriesDataLogic` serves `NDStatsIO` and `NDROIStatIO`. A small helper for
  each plugin type arms, posts and stops its time series.
- `TimeSeriesDataLogic` uses the fixed length mode, so a scan is limited to the buffer's
  length, set when the IOC starts. The circular mode is not used because a read cannot
  tell which points are new.
