# How to implement a Device for an EPICS areaDetector

This document will walk through the steps taken to implement an ophyd-async Device that talks to an EPICS areaDetector

## Create a module to put the code in

The first stage is to make a module in the `ophyd-async` repository to put the code in:

- If you haven't already, `git clone git@github.com:bluesky/ophyd-async.git` and make a new branch to work in
- Create a new file under `src/ophyd_async/epics/` which is the lowercase version of the epics support module for the detector
  - For example, for [`ADAravis`](https://github.com/areaDetector/ADAravis) make a file `adaravis.py`

## Add an IO class for the PV interface

Now you need an IO class that subclasses [](#adcore.ADBaseIO). This should add the PVs that are detector driver specific that are required to setup triggering. 

For example for ADAravis this would include signals for trigger mode, trigger source, and any detector-specific settings. For reference, see the [ADAravis driver documentation](https://areadetector.github.io/areaDetector/ADAravis/ADAravis.html).

## Add Trigger Logic for detector-specific triggering

Now you need a class that subclasses [](#DetectorTriggerLogic). Decorate it with `@dataclass` and declare the driver (and any other constructor arguments) as class-level annotated fields rather than writing an `__init__` method.

Implement methods for each trigger mode your detector supports:
- `prepare_internal(num, livetime, deadtime)` - Setup for internal triggering (detector generates its own triggers)
- `prepare_start(num, livetime, deadtime)` - Setup for external start triggering (one edge starts all the internally-timed exposures)
- `prepare_edge(num, livetime)` - Setup for external edge triggering (rising edge starts an internally-timed exposure)
- `prepare_level(num)` - Setup for external level/gate triggering (high level duration determines exposure time)
- `prepare_exposures_per_collection(exposures_per_collection)` - If your detector should produce multiple exposures per individual frame written to disk, implement this method to configure the detector to produce the requested number of exposures per collection. For AD detectors, this is typically done with an optional process plugin that will perform a filter over a predefined number of exposures (i.e. an average or sum).

Only implement the prepare methods for trigger modes your detector actually supports. The detector will automatically report which trigger types are available based on which methods are implemented.

Configuration values that should be captured in the scan are declared on the IO class,
with [](#StandardReadableFormat.CONFIG_SIGNAL), exactly as on any other
[](#StandardReadable). The trigger logic does not nominate them.

If you support external triggering you should also implement:
- `get_deadtime(config_values)` - Calculate the minimum time between exposures. It is
  given the value of *every* signal the detector reports as configuration, so a signal
  it needs must be declared with [](#StandardReadableFormat.CONFIG_SIGNAL).

Plans like [`bp.count`](#bluesky.plans.count) and
[`bps.trigger_and_read`](#bluesky.plan_stubs.trigger_and_read) call `trigger()`
without a preceding `prepare()`. To preserve hardware state there, which is the
default, implement:
- `default_trigger_info()` - Return the [](#TriggerInfo) to use for the implicit
  prepare. For AD detectors call `await trigger_info_from_driver(self.driver)` to
  read back the current `num_images`, `acquire_time` and `acquire_period` from the
  driver rather than resetting them. Also pass the process plugin,
  `trigger_info_from_driver(self.driver, self.process_plugin)`, if your detector uses
  one to produce multiple exposures per collection. If the detector has no acquire
  period, also pass `has_acquire_period=False` so it is not read back and written.



```{seealso}
[Environment variable reference](../reference/environment-variables.md) for
`OPHYD_ASYNC_PRESERVE_DETECTOR_STATE`, which controls whether `default_trigger_info()`
is called. See
[ADR 0013](../explanations/decisions/0013-preserve-hardware-state-in-step-scan.md)
for rationale.
```

For example, for ADAravis:
```{literalinclude} ../../src/ophyd_async/epics/adaravis.py
:language: python
:pyobject: AravisTriggerLogic
```

## Use ADAcquireLogic or create custom Acquire Logic

Most areaDetectors can use the standard [](#adcore.ADAcquireLogic) which handles starting and stopping acquisition via the driver's `acquire` signal. If your detector requires custom acquisition behaviour (e.g., waiting for a specific ready signal), create a [](#DetectorAcquireLogic) subclass with:
- `acquire()` - An async generator that starts acquisition, yields once armed, then waits until acquisition is complete
- `ensure_stopped()` - Stop acquisition
- `ensure_ready()` - (optional) Override if stage-time reset differs from `ensure_stopped`

## Add a Detector that puts it all together

Now you need to make an [](#adcore.AreaDetector) subclass that uses your IO and Trigger Logic with the standard acquire logic and data logic that come with ADCore. The `__init__` method should:
1. Create the driver IO instance
2. Create instances of your logic classes
3. Call `super().__init__()` passing the driver and logic instances to the baseclass

The constructor parameters should include:
- `prefix`: The PV prefix for the driver and plugins
- `*writer_factories`: Zero or more [](#adcore.ADDataFactory) instances (e.g. `ADDataFactory.hdf(path_provider)`); omit entirely to skip file writing
- `driver_suffix`: A PV suffix for the driver, defaulting to `"cam1:"`
- `proc_suffix`: If your detector can filter exposures, an optional PV suffix for the [](#adcore.NDProcessIO) it creates, and gives to its trigger logic and to `AreaDetector` in `plugins`. Build the plugins and the process plugin together with [](#adcore.plugins_with_proc), which raises `ValueError` if the caller's `plugins` already has a plugin called `proc`
- `plugins`: An optional mapping of {`name`: [](#adcore.NDPluginBaseIO)} for the other plugins of the detector
- `config_sigs`: Additional signals to report in configuration (beyond the standard acquire_time and acquire_period)
- `name`: An optional name for the device
- Any detector-specific override parameters for your trigger logic

For example, for ADAravis:
```{literalinclude} ../../src/ophyd_async/epics/adaravis.py
:language: python
:pyobject: AravisDetector
```

The `AreaDetector` baseclass will:
- Store the driver as `self.driver`
- Build a [](#DetectorLogic) from your trigger and acquire logic and return it from `logic`
- Create and register a data logic for file writing for each factory in `writer_factories`
- Add configuration signals (driver.acquire_time, driver.acquire_period, and any you specify)
- Store any plugins as attributes on the detector, and register each as a readable, so the signals it declares appear in `read()`, `read_configuration()` and `hints` (opt one out with `det.set_readable_format(plugin, None)`). This covers the `plugins`, those you pass and those the detector creates (the process plugin, the circular buffer of `ContAcqDetector`), and the plugin each writer factory creates
- Pass every one of those plugins to the `build` of each factory, so the HDF writer can parse their NDAttributes

## Declare the public interface

Now you should take all the classes you've made and add them to the top level `__all__`. Typically you should export:
- The detector class (e.g., `AravisDetector`)
- The driver IO class (e.g., `AravisDriverIO`)
- The trigger logic class (e.g., `AravisTriggerLogic`)
- Any custom Enum types for PV values (e.g., `AravisTriggerSource`)

For example, for ADAravis:
```{literalinclude} ../../src/ophyd_async/epics/adaravis.py
:language: python
:start-at: __all__
:end-at: ]
```

## Add multiple data streams (optional)

The composition-based architecture makes it possible to give a detector several data outputs. The file writer factories ([](#adcore.ADDataFactory.hdf), `jpeg` and `tiff`) take `always_enable`: `False` (the default) follows the plugin's `EnableCallbacks` PV, so a writer whose plugin is off sits out and another output can serve the scan, and `True` switches the plugin on at `stage()`. A stats time series has no `always_enable`: its plugin's switches decide, as below. A writer with `always_enable=True` is switched on once, at `stage()`; the factory does not write `EnableCallbacks` again at `prepare()`.

### Reading stats plugins alongside file writing
A plugin in `plugins` is registered as a readable, so a detector with a stats plugin needs no
data logic to read it: the plugin declares which of its signals are read and hinted, and they
appear in `read()` alongside whatever the file writer produces.

```python
from ophyd_async.core import StandardReadableFormat as Format

stats = adcore.NDStatsIO("PREFIX:STATS:")
det = adaravis.AravisDetector(
    prefix, adcore.ADDataFactory.hdf(path_provider), plugins={"stats": stats}
)
# Read a statistic the plugin does not read by default
det.set_readable_format(stats.sigma, Format.UNCACHED_SIGNAL)
```

Each statistic of an [](#adcore.NDStatsIO) has one name, that of its scalar signal (`det-stats-total` here), however it is published:

- as the scalar, read once per event, when nothing else serves it
- as a stats time series ([](#adcore.ADDataFactory.time_series)), for a detector that writes no file
- as an NDAttribute in the HDF file, for each plugin listed in the `ndattribute_sources` of [](#adcore.ADDataFactory.hdf)

The time series and the HDF writer take the plugin by reference, so make it first and put it in `plugins`, else constructing the detector raises `ValueError` naming it. Every plugin listed in `ndattribute_sources` must sit upstream of the HDF writer in the areaDetector plugin chain, or the writer never sees its attributes. Only the factories of file writers make a plugin of their own.

```python
stats = adcore.NDStatsIO("PREFIX:STATS:")
det = adaravis.AravisDetector(
    prefix,
    adcore.ADDataFactory.hdf(path_provider, ndattribute_sources=[stats]),
    adcore.ADDataFactory.time_series(stats),
    plugins={"stats": stats},
)
```

The highest of these that serves a scan replaces the others, and the plugin's hints stay. Which statistics are used is set on the plugin, not in Python: a statistic is used if the plugin's `EnableCallbacks` and its group's compute switch (`compute_statistics` or `compute_centroid`) are on at the first `prepare()` after `stage()`, and it has a read format on the plugin. A scalar whose statistic is off is left out of `read()`, `describe()` and `hints`.

The first `prepare()` after `stage()` asks each plugin what it publishes and hides the read signals it does not, and each later `prepare()` raises if a plugin's answer has changed since, so set the switches that decide it before staging, for example in a settings file. The `nd_array_port` of a plugin and the chain of plugins that feeds it are not checked: how they are wired at `stage()` is up to you, except that `stage()` raises unless the circular buffer of a continuously acquiring detector reads directly from the driver. The circular buffer of a continuously acquiring detector is switched on by its acquire logic at `stage()`. The process plugin of a detector with a `proc_suffix` is held by its trigger logic, and `prepare_filter` switches it on. An [](#adcore.NDROIStatIO) works the same way, with the `use` and `Name` of each channel deciding what is published: its channels are readable children of the plugin, named `<plugin name>-<Name PV>` at `stage()`, so a channel called Blue has the total `det-roistat-Blue-total`. A `Name` changed after that takes effect at the next `stage()`. Its time series ([](#adcore.ADDataFactory.time_series)) works like the stats time series, publishing each used channel's statistics under the same names.

```python
roistat = adcore.NDROIStatIO("PREFIX:ROISTAT:", num_channels=3)
det = adaravis.AravisDetector(
    prefix,
    adcore.ADDataFactory.time_series(roistat),
    plugins={"roistat": roistat},
)
```

### Multiple HDF writers for different ROIs
```python
roi1 = adcore.NDROIIO("PREFIX:ROI1:")
roi2 = adcore.NDROIIO("PREFIX:ROI2:")
det = adaravis.AravisDetector(
    "PREFIX:",
    adcore.ADDataFactory.hdf(
        path_provider,
        writer_suffix="HDF1:",
        writer_name="hdf1",
        datakey_suffix="-roi1",
        array_description=lambda driver: adcore.NDArrayDescription(
            shape_signals=(roi1.size_y, roi1.size_x),
            data_type_signal=driver.data_type,
            color_mode_signal=driver.color_mode,
        ),
    ),
    adcore.ADDataFactory.hdf(
        path_provider,
        writer_suffix="HDF2:",
        writer_name="hdf2",
        datakey_suffix="-roi2",
        array_description=lambda driver: adcore.NDArrayDescription(
            shape_signals=(roi2.size_y, roi2.size_x),
            data_type_signal=driver.data_type,
            color_mode_signal=driver.color_mode,
        ),
    ),
    plugins={"roi1": roi1, "roi2": roi2},
)
```

The `array_description` callable receives the fully-constructed driver at detector
initialisation time, which is the earliest point at which `driver.data_type` and
`driver.color_mode` are available.  This also lets plugins that override
`data_type` or `color_mode` (e.g. a processing plugin) pass their own signals
instead of the driver's.

## Continuously acquiring detector

For detectors that acquire continuously, use [](#adcore.ADContAcqTriggerLogic) instead of creating custom trigger logic. This uses the builtin `areaDetector` [circular buffer plugin](https://areadetector.github.io/areaDetector/ADCore/NDPluginCircularBuff.html) to capture frames while the detector runs continuously.

Requirements:
- Your AD IOC must have a circular buffer plugin configured, reading directly from the driver. Otherwise, frames queued in an intermediate plugin would pass the gate long after they were exposed.
- The plugin output should be fed to the file writer
- The detector should already be acquiring continuously before use

Example implementation:
```python
driver = adcore.ADBaseIO("PREFIX:DRV:")
cb_plugin = adcore.NDCircularBuffIO("PREFIX:CB1:")
det = adcore.AreaDetector(
    driver,
    "PREFIX:",
    adcore.ADDataFactory.hdf(path_provider),
    acquire_logic=adcore.ADContAcqAcquireLogic(driver, cb_plugin, num_frames_to_skip=1),
    trigger_logic=adcore.ADContAcqTriggerLogic(driver, cb_plugin, None),
    plugins={"cb1": cb_plugin},
)
```

The [](#adcore.ADContAcqTriggerLogic) will:
- Validate that a requested exposure time matches the driver's current exposure time
- Configure the requested number of post-trigger frames

The [](#adcore.ADContAcqAcquireLogic) does the rest of the circular buffer set-up in its `ensure_ready`, at `stage()`: it checks the circular buffer reads directly from the driver, switches it on, configures zero pre-trigger frames, then arms circular buffer capture. At each acquisition it opens the circular buffer gate instead of starting the driver. Unstaging stops CB capture but leaves the driver acquiring continuously.

### Skip dirty frames

A frame already exposing when `trigger()` is called may include motion from the preceding scan step. Set `num_frames_to_skip` on [](#adcore.ADContAcqAcquireLogic) to wait for incoming frames to pass before opening the gate. Use `0` for no wait (the default), `1` to discard the next frame, or `2` if the detector pipeline can deliver two dirty frames.

Each `trigger()` or internally triggered `kickoff()` takes a fresh CB `ArrayCounter_RBV` baseline immediately before opening the gate would otherwise occur. The gate stays closed until the counter has advanced by at least `num_frames_to_skip`; frames arriving during `stage()` or `prepare()` do not count. Counter jumps are allowed because EPICS monitors may combine updates. Skipped frames are not included in the requested collection or the process plugin's exposure count.

The wait timeout is `num_frames_to_skip * AcquirePeriod_RBV + DEFAULT_TIMEOUT`. If the counter stalls or the operation is cancelled, the gate is not opened. The number of frames needed depends on the detector's exposure/readout pipeline. If your driver cannot set its acquire period, so `AcquirePeriod_RBV` does not match the real frame period, pass a signal holding the real period as `acquire_period_signal`.


## Write tests

Write unit tests to verify your detector implementation works correctly. You should test:

### Test fixture setup

Use a pytest fixture to initialize your detector in mock mode for testing:

```{literalinclude} ../../tests/unit_tests/epics/test_adaravis.py
:language: python
:pyobject: test_adaravis
```

This fixture:
- Initializes the detector with `mock=True` for unit testing
- Sets up required mock values (e.g., `file_path_exists`)
- Returns the detector for use in test functions

### Test PV correctness

Verify that your detector driver correctly maps to the expected PV names:

```{literalinclude} ../../tests/unit_tests/epics/test_adaravis.py
:language: python
:pyobject: test_pvs_correct
```

### Test deadtime calculation

If your detector supports external triggering, test the `get_deadtime()` method for different detector models and configurations:

```{literalinclude} ../../tests/unit_tests/epics/test_adaravis.py
:language: python
:pyobject: test_deadtime
```

### Test prepare methods

Test each trigger mode your detector supports by verifying that `prepare()` configures the detector with the correct PV values. Test external edge triggering:

```{literalinclude} ../../tests/unit_tests/epics/test_adaravis.py
:language: python
:pyobject: test_prepare_external_edge
```

And test internal triggering:

```{literalinclude} ../../tests/unit_tests/epics/test_adaravis.py
:language: python
:pyobject: test_prepare_internal
```

## Conclusion

You have now made a detector, and can import and create it like this:

```python
from ophyd_async.epics import adaravis, adcore

det = adaravis.AravisDetector("PREFIX:", adcore.ADDataFactory.hdf(path_provider))
```

The detector will now support:
- Querying supported trigger types with `get_trigger_deadtime()`
- Step scanning with `trigger()` 
- Fly scanning with `kickoff()` and `complete()`
- Automatic handling of file writing and StreamAsset document emission
- Configuration signal reporting from the signals declared with `StandardReadableFormat.CONFIG_SIGNAL` on the IO classes
