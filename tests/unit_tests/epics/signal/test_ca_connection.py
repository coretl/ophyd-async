import asyncio
from unittest.mock import Mock, call, patch

import pytest
from aioca import DBE_PROPERTY, FORMAT_CTRL, CANothing
from epicscorelibs.ca import dbr

from ophyd_async.core import (
    NotConnectedError,
    SignalRW,
    TriggerableCommand,
    soft_command,
    soft_signal_rw,
)
from ophyd_async.epics.core import CaCommandBackend, CaSignalBackend
from ophyd_async.testing import wait_for_pending_wakeups


class FakeCaValue(float):
    """A scalar with the metadata that `connect()` uses."""

    ok = True
    datatype = dbr.DBR_DOUBLE
    element_count = 1
    precision = 3


class FakeCaInt(FakeCaValue):
    datatype = dbr.DBR_LONG


class FakeCa:
    """Stands in for `camonitor`, sending the updates that a test asks for."""

    def __init__(self):
        self.values: dict[str, FakeCaValue] = {}
        self.open_monitors: list[tuple[str, Mock]] = []

    def camonitor(self, pv, callback, events, format, notify_disconnect):
        assert (events, format, notify_disconnect) == (DBE_PROPERTY, FORMAT_CTRL, True)
        monitor = (pv, callback)
        self.open_monitors.append(monitor)
        if pv in self.values:
            asyncio.get_running_loop().call_soon(callback, self.values[pv])
        return Mock(close=lambda: self.open_monitors.remove(monitor))

    @property
    def monitored_pvs(self) -> list[str]:
        return sorted(pv for pv, _ in self.open_monitors)

    def send(self, pv: str, update: FakeCaValue | CANothing):
        for monitored_pv, callback in self.open_monitors:
            if monitored_pv == pv:
                callback(update)


@pytest.fixture
def ca():
    ca = FakeCa()
    with patch("ophyd_async.epics.core._aioca.camonitor", ca.camonitor):
        yield ca


@pytest.mark.parametrize(
    "read_pv, write_pv, monitored_pvs",
    [("RBV", "RBV", ["RBV"]), ("RBV", "SP", ["RBV", "SP"])],
)
async def test_signal_is_connected_while_all_its_pvs_are(
    ca: FakeCa, read_pv: str, write_pv: str, monitored_pvs: list[str]
):
    ca.values = {pv: FakeCaValue(3.5) for pv in monitored_pvs}
    backend = CaSignalBackend(float, read_pv, write_pv)
    signal = SignalRW(backend)
    callback = Mock()
    backend.set_connected_callback(callback)
    assert callback.mock_calls == [call(False)]

    await signal.connect()
    assert ca.monitored_pvs == monitored_pvs
    assert callback.mock_calls == [call(False), call(True)]
    callback.reset_mock()

    # Disconnected as soon as one PV goes, connected once they are all back
    for pv in monitored_pvs:
        ca.send(pv, CANothing(pv))
    assert callback.mock_calls == [call(False)]
    for pv in monitored_pvs:
        ca.send(pv, FakeCaValue(4.5))
    assert callback.mock_calls == [call(False), call(True)]
    # A change of property is not a change of connection
    ca.send(read_pv, FakeCaValue(4.5))
    assert callback.mock_calls == [call(False), call(True)]
    callback.reset_mock()

    # A forced reconnect replaces the monitors
    await signal.connect(force_reconnect=True)
    assert ca.monitored_pvs == monitored_pvs
    assert callback.mock_calls == [call(False), call(True)]

    # And no updates are sent once unregistered
    callback.reset_mock()
    backend.set_connected_callback(None)
    ca.send(read_pv, CANothing(read_pv))
    assert callback.mock_calls == []


async def test_put_none_after_ioc_restart_puts_value_at_connect(ca: FakeCa):
    ca.values = {"PV": FakeCaValue(3.5)}
    signal = SignalRW(CaSignalBackend(float, "PV", "PV"))
    await signal.connect()
    ca.send("PV", CANothing("PV"))
    ca.send("PV", FakeCaValue(4.5))
    with patch("ophyd_async.epics.core._aioca.caput") as caput:
        await signal.set(None)  # type: ignore
    assert caput.call_args.args == ("PV", 3.5)


async def test_command_is_connected_while_its_pv_is(ca: FakeCa):
    ca.values = {"PV": FakeCaInt(0)}
    backend = CaCommandBackend("PV")
    callback = Mock()
    backend.set_connected_callback(callback)
    await TriggerableCommand(backend).connect()
    ca.send("PV", CANothing("PV"))
    assert ca.monitored_pvs == ["PV"]
    assert callback.mock_calls == [call(False), call(True), call(False)]


@pytest.mark.parametrize(
    "device, match",
    [
        (lambda: SignalRW(CaSignalBackend(float, "NO", "NO")), "ca://NO"),
        (lambda: SignalRW(CaSignalBackend(float, "PV", "NO")), "write_pv.*ca://NO"),
        (lambda: TriggerableCommand(CaCommandBackend("NO")), "ca://NO"),
    ],
)
async def test_timed_out_connect_leaves_no_monitors(ca: FakeCa, device, match):
    ca.values = {"PV": FakeCaValue(3.5)}
    with pytest.raises(NotConnectedError, match=match):
        await device().connect(timeout=0.01)
    assert ca.monitored_pvs == []


@pytest.mark.parametrize(
    "device",
    [
        lambda: SignalRW(CaSignalBackend(str, "PV", "PV")),
        lambda: TriggerableCommand(CaCommandBackend("PV")),
    ],
)
async def test_connect_to_wrong_datatype_leaves_no_monitors(ca: FakeCa, device):
    ca.values = {"PV": FakeCaValue(3.5)}
    with pytest.raises(TypeError):
        await device().connect()
    assert ca.monitored_pvs == []


@pytest.mark.parametrize(
    "backend", [CaSignalBackend(float, "NO", "NO"), CaCommandBackend("NO")]
)
async def test_cancelled_connect_leaves_no_monitors(ca: FakeCa, backend):
    task = asyncio.create_task(backend.connect(timeout=10))
    await wait_for_pending_wakeups()
    assert ca.monitored_pvs == ["NO"]
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert ca.monitored_pvs == []


def do_nothing() -> None:
    pass


@pytest.mark.parametrize("mock", [False, True])
@pytest.mark.parametrize(
    "make_device", [lambda: soft_signal_rw(float), lambda: soft_command(do_nothing)]
)
async def test_soft_and_mock_backends_are_always_connected(make_device, mock: bool):
    device = make_device()
    await device.connect(mock=mock)
    callback = Mock()
    device._connector.backend.set_connected_callback(callback)
    assert callback.mock_calls == [call(True)]
    device._connector.backend.set_connected_callback(None)
    assert callback.mock_calls == [call(True)]
