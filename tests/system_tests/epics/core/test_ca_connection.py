"""System test of the CA backends when their IOC restarts.

In its own module as it needs to be the only IOC running: with two on one host
the kernel can give all the CA searches to the wrong one.
"""

import asyncio

from aioca import get_channel_infos, purge_channel_caches

from ophyd_async.epics.core import CaCommandBackend, CaSignalBackend
from ophyd_async.epics.testing import IOC, generate_random_pv_prefix, start_ioc


async def test_ca_backends_report_ioc_restart():
    prefix = generate_random_pv_prefix()
    pvs = [f"{prefix}ca:{name}" for name in ("int", "partialint", "enum")]
    signal_backend = CaSignalBackend(int, pvs[0], pvs[1])
    command_backend = CaCommandBackend(pvs[2])
    process = start_ioc(IOC, prefix)
    try:
        await signal_backend.connect(timeout=10)
        await command_backend.connect(timeout=10)
        updates: list[asyncio.Queue[bool]] = [asyncio.Queue(), asyncio.Queue()]
        signal_backend.set_connected_callback(updates[0].put_nowait)
        command_backend.set_connected_callback(updates[1].put_nowait)

        async def assert_next_updates(connected: bool):
            async with asyncio.timeout(20):
                assert [await q.get() for q in updates] == [connected, connected]

        await assert_next_updates(True)
        # In a thread so the event loop can process the disconnect
        await asyncio.to_thread(process.stop)
        await assert_next_updates(False)
        process = await asyncio.to_thread(start_ioc, IOC, prefix)
        await assert_next_updates(True)
        # The same monitors are in use after the restart
        monitors = {i.name: i.subscriber_count for i in get_channel_infos()}
        assert {pv: monitors[pv] for pv in pvs} == dict.fromkeys(pvs, 1)
    finally:
        purge_channel_caches()
        process.stop()
