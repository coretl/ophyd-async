from collections.abc import Mapping, Sequence
from functools import cached_property
from typing import Generic

from ophyd_async.core import (
    DetectorAcquireLogic,
    DetectorLogic,
    DetectorTriggerLogic,
    SignalR,
    StandardDetector,
    UnboundedDataLogic,
    logger,
)
from ophyd_async.core import StandardReadableFormat as Format

from ._acquire_logic import ADContAcqAcquireLogic
from ._data_logic import ADWriterFactory
from ._io import (
    ADBaseIO,
    ADBaseIOT,
    NDCircularBuffIO,
    NDPluginBaseIO,
    NDPluginBaseIOT,
    NDProcessIO,
)
from ._trigger_logic import ADContAcqTriggerLogic


class AreaDetector(StandardDetector, Generic[ADBaseIOT]):
    def __init__(
        self,
        driver: ADBaseIOT,
        prefix: str | None = None,
        *writer_factories: ADWriterFactory,
        acquire_logic: DetectorAcquireLogic | None = None,
        trigger_logic: DetectorTriggerLogic | None = None,
        plugins: Mapping[str, NDPluginBaseIO] | None = None,
        config_sigs: Sequence[SignalR] = (),
        name: str = "",
    ) -> None:
        self.driver = driver
        if plugins is not None:
            for plugin_name, plugin in plugins.items():
                self._set_unique(plugin_name, plugin)
        self._trigger_logic = trigger_logic
        self._acquire_logic = acquire_logic
        data_logics: list[UnboundedDataLogic] = []
        if writer_factories:
            if prefix is None:
                raise ValueError("prefix is required when writer_factories are given")
            names = [f.writer_name for f in writer_factories]
            if len(names) != len(set(names)):
                duplicates = sorted({n for n in names if names.count(n) > 1})
                raise ValueError(
                    f"Duplicate writer_name(s) in writer_factories: {duplicates}"
                )
            plugin_list = list(plugins.values()) if plugins else []
            for factory in writer_factories:
                writer, data_logic = factory(prefix, driver, plugin_list)
                self._set_unique(factory.writer_name, writer)
                data_logics.append(data_logic)
        self._data_logics = tuple(data_logics)
        # The driver is always wired up, so register it whole and let ADBaseIO
        # declare which of its signals are configuration. Plugins are
        # deliberately *not* registered: a detector normally carries far more
        # plugins than are wired into the chain, so opt in per plugin with
        # `set_readable_format(det.stats, Format.CHILD)` instead.
        self.set_readable_format(self.driver, Format.CHILD)
        for signal in config_sigs:
            self.set_readable_format(signal, Format.CONFIG_SIGNAL)
        super().__init__(name=name)

    def _set_unique(self, attr: str, value: NDPluginBaseIO) -> None:
        if attr in self.__dict__ or hasattr(type(self), attr):
            raise ValueError(
                f"Cannot add {type(value).__name__} as attribute '{attr}': "
                f"{type(self).__name__} already has an attribute with that name"
            )
        setattr(self, attr, value)

    @cached_property
    def logic(self) -> DetectorLogic:
        return DetectorLogic(
            trigger=self._trigger_logic,
            acquire=self._acquire_logic,
            data=self._data_logics,
        )

    def get_plugin(
        self, name: str, plugin_type: type[NDPluginBaseIOT] = NDPluginBaseIO
    ) -> NDPluginBaseIOT:
        """Get a plugin by name and type.

        :param name: Name of the plugin attribute
        :param plugin_type: Expected type of the plugin
        :return: The plugin instance
        :raises AttributeError: If the plugin does not exist
        :raises TypeError: If the plugin is not of the expected type
        """
        plugin = getattr(self, name, None)
        if plugin is None:
            raise AttributeError(f"{self.name} has no plugin named '{name}'")
        elif not isinstance(plugin, plugin_type):
            raise TypeError(
                f"Expected {self.name}.{name} to be a {plugin_type.__name__}, "
                f"got {type(plugin).__name__}"
            )
        return plugin


def plugins_with_proc(
    plugins: Mapping[str, NDPluginBaseIO] | None,
    prefix: str,
    proc_suffix: str | None,
) -> tuple[dict[str, NDPluginBaseIO], NDProcessIO | None]:
    """Add a process plugin made from proc_suffix to plugins.

    :param plugins: The caller's plugins, which must not include "proc"
    :param prefix: The detector's PV prefix
    :param proc_suffix: The process plugin's PV suffix, if it has one
    :returns: The plugins with "proc" added, and the process plugin
    """
    plugins = dict(plugins or {})
    if "proc" in plugins:
        msg = "Pass proc_suffix to add a process plugin, not plugins['proc']"
        raise ValueError(msg)
    proc = None
    if proc_suffix:
        proc = NDProcessIO(prefix + proc_suffix)
        plugins["proc"] = proc
    return plugins, proc


def _find_cb_plugin(plugins: Mapping[str, NDPluginBaseIO]) -> NDCircularBuffIO:
    """Find the circular buffer plugin that gates continuous acquisition.

    This is the plugin called "cb", or failing that the first `NDCircularBuffIO`
    in `plugins`, with a warning.

    :param plugins: The detector's plugins
    :returns: The circular buffer plugin
    :raises TypeError: If the plugin called "cb" is not an `NDCircularBuffIO`
    :raises ValueError: If there is no `NDCircularBuffIO` in `plugins`
    """
    if "cb" in plugins:
        cb = plugins["cb"]
        if not isinstance(cb, NDCircularBuffIO):
            msg = f"plugins['cb'] must be an NDCircularBuffIO, got {type(cb).__name__}"
            raise TypeError(msg)
        return cb
    for name, plugin in plugins.items():
        if isinstance(plugin, NDCircularBuffIO):
            logger.warning(
                f"No plugin called 'cb', so using plugins['{name}'] to gate "
                "acquisition. Call it 'cb' to silence this warning"
            )
            return plugin
    msg = "No NDCircularBuffIO in plugins, pass one as plugins['cb']"
    raise ValueError(msg)


class ContAcqDetector(AreaDetector[ADBaseIOT]):
    """Create an continuously acquiring AreaDetector instance.

    :param prefix: EPICS PV prefix for the detector
    :param writer_factories: Factories for file writer plugins and their data logics
    :param driver_cls: IO class for the driver, defaults to ADBaseIO
    :param driver_suffix: Suffix for the driver PV, defaults to "cam1:"
    :param proc_suffix: Suffix for the NDProcessIO plugin PV, if any, defaults to None
    :param num_frames_to_skip:
        Incoming frames to skip before each CB gate opening, defaults to 0
    :param plugins:
        Additional areaDetector plugins to include. "proc" is reserved: use
        proc_suffix instead. The `NDCircularBuffIO` called "cb", or failing
        that the first one, gates acquisition.
    :param config_sigs: Additional signals to include in configuration
    :param name: Name for the detector device
    """

    def __init__(
        self,
        prefix: str,
        *writer_factories: ADWriterFactory,
        driver_cls: type[ADBaseIOT] = ADBaseIO,
        driver_suffix: str = "cam1:",
        proc_suffix: str | None = None,
        num_frames_to_skip: int = 0,
        plugins: dict[str, NDPluginBaseIO] | None = None,
        config_sigs: Sequence[SignalR] = (),
        name: str = "",
    ) -> None:
        driver = driver_cls(prefix + driver_suffix)
        plugins, proc = plugins_with_proc(plugins, prefix, proc_suffix)
        cb_plugin = _find_cb_plugin(plugins)
        super().__init__(
            driver,
            prefix,
            *writer_factories,
            acquire_logic=ADContAcqAcquireLogic(driver, cb_plugin, num_frames_to_skip),
            trigger_logic=ADContAcqTriggerLogic(driver, cb_plugin, proc),
            plugins=plugins,
            config_sigs=config_sigs,
            name=name,
        )
