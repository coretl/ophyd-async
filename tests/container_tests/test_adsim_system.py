"""System tests driving a real areaDetector IOC.

These are the only tests in the suite that run containers, so the rules they live
by are written down here rather than somewhere more general.

**Paths must mean the same thing on both sides.** The IOC is started by `docker
compose` against the *host's* container engine (see the `bl01t_di_cam_01`
fixture), so every path in a compose file resolves on the host - not here. A
directory handed to the IOC, as `StaticPathProvider` does below, travels over
Channel Access as a plain string and is opened by the IOC in *its own*
filesystem, so it has to resolve to the same directory there as it does here.
pytest's `tmp_path` does not: a devcontainer's /tmp is not the host's /tmp, and
no IOC container mounts /tmp either way, so the IOC reports the directory missing
and refuses to write. Use `shared_tmp_path`, which is mounted into the IOC at the
same absolute path - see tests/compose-shared-tmp.yaml for how, and note it must
keep working both in a devcontainer and on a bare host (CI), which resolve that
path by different means.

**The IOC outlives each test.** It is started once per module, so whatever a test
leaves configured is what the next test finds, however narrowly the device
fixture is scoped - the device object is not the state that persists, the IOC is.
`reset_adsim_to_baseline` puts it back to a known state before every test, which
is what lets these pass in any order.

**These tests only pass in a pytest session of their own**, which is why they
live here rather than under tests/system_tests - see this directory's conftest.
"""

import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any
from unittest.mock import ANY, patch
from urllib.parse import urlparse

import bluesky.plan_stubs as bps
import bluesky.plans as bp
import bluesky.preprocessors as bpp
import h5py
import numpy as np
import pytest
from aioca import purge_channel_caches
from bluesky.run_engine import RunEngine
from bluesky.utils import MsgGenerator
from event_model.documents import (
    DocumentType,
    Event,
    EventDescriptor,
    RunStart,
    RunStop,
    StreamDatum,
    StreamResource,
)

from ophyd_async.core import (
    EnableDisable,
    StaticFilenameProvider,
    StaticPathProvider,
    TriggerInfo,
    YamlSettingsProvider,
    init_devices,
)
from ophyd_async.epics import adcore
from ophyd_async.epics.adcore import AreaDetector, NDProcessIO
from ophyd_async.epics.adsimdetector import SimDetector
from ophyd_async.plan_stubs import (
    apply_settings,
    apply_settings_if_different,
    get_current_settings,
    retrieve_snapshot,
)

TIMEOUT = 60.0  # allow extra time for docker compose

# The ROIStat plugin is on its own prefix in example-services' bl01t-di-cam-01 IOC
ROISTAT_PREFIX = "BL01T-EA-TST-02:"

# Applies to every test here, not just the one that used to carry it: they all
# need the IOC, and the IOC needs services that are not set up on Windows.
pytestmark = pytest.mark.skipif(
    sys.platform.startswith("win"), reason="Services not set up on Windows"
)


@pytest.fixture(scope="module", autouse=True)
def with_env():
    with patch.dict(
        os.environ,
        {
            "EPICS_CA_NAME_SERVERS": "127.0.0.1:9064",
            "EPICS_PVA_NAME_SERVERS": "127.0.0.1:9075",
        },
        clear=False,
    ):
        yield


@pytest.fixture(autouse=True)
def _aioca_cleanup(event_loop):
    """
    Ensure EPICS CA channels/subscriptions are purged while the asyncio loop
    is still alive, so CA callbacks don't target a closed loop.
    """
    yield
    purge_channel_caches()


@pytest.fixture
def adsim(RE: RunEngine, shared_tmp_path: Path) -> AreaDetector:
    prefix = "BL01T"
    provider = StaticPathProvider(StaticFilenameProvider("adsim"), shared_tmp_path)
    with init_devices():
        process_plugin = NDProcessIO(f"{prefix}-DI-CAM-01:PROC:")
        adsim = SimDetector(
            f"{prefix}-DI-CAM-01:",
            adcore.ADDataFactory.hdf(
                provider, writer_suffix="HDF5:", always_enable=True
            ),
            driver_suffix="DET:",
            plugins={"proc1": process_plugin},
        )

    return adsim


@pytest.fixture
def adsimstat(RE: RunEngine) -> AreaDetector:
    """A writer-less SimDetector whose only data logic is the STAT time series.

    The stats plugin is given to the factory by reference, and listed in `plugins`
    so it is in the detector's tree. It writes no file: the NDPluginStats time
    series is a fixed-length buffer read back as event pages, so this exercises
    the bounded data-logic tier against a real IOC (the
    `ADDataFactory.time_series` factory and NDStatsIO's `TS:*` signals).
    """
    stats = adcore.NDStatsIO("BL01T-DI-CAM-01:STAT:")
    with init_devices():
        adsimstat = SimDetector(
            "BL01T-DI-CAM-01:",
            adcore.ADDataFactory.time_series(stats),
            driver_suffix="DET:",
            plugins={"stats": stats},
        )

    return adsimstat


@pytest.fixture
def adsimroi(RE: RunEngine, shared_tmp_path: Path) -> AreaDetector:
    """A SimDetector with an HDF writer and the ROIStat time series.

    The ROIStat plugin is in `plugins` so it is in the detector's tree, and is
    given to both factories by reference: the writer stamps its NDAttributes into
    the file as `ndattribute_sources`, and the time series reads its `TS*` arrays.
    Which of them serves the statistics is decided by the HDF plugin's
    EnableCallbacks at the first prepare() (`always_enable=False`). Note its prefix
    is not the camera's: example-services puts the ROIStat plugin on
    BL01T-EA-TST-02.
    """
    provider = StaticPathProvider(StaticFilenameProvider("adsimroi"), shared_tmp_path)
    roistat = adcore.NDROIStatIO(f"{ROISTAT_PREFIX}ROISTAT:", num_channels=4)
    with init_devices():
        adsimroi = SimDetector(
            "BL01T-DI-CAM-01:",
            adcore.ADDataFactory.hdf(
                provider,
                writer_suffix="HDF5:",
                always_enable=False,
                ndattribute_sources=[roistat],
            ),
            adcore.ADDataFactory.time_series(roistat),
            driver_suffix="DET:",
            plugins={"roistat": roistat},
        )

    return adsimroi


@pytest.fixture(autouse=True)
def reset_adsim_to_baseline(RE: RunEngine, adsim: SimDetector) -> None:
    """Put the detector back to a known state before every test.

    The IOC is shared by the whole module, so its state outlives any one test
    however narrowly the device is scoped: a test that leaves the driver
    configured differently - `test_prepare_is_idempotent_and_sets_exposure_time`
    sets a 0.2s exposure - would otherwise decide what the next test sees. Every
    test starts from the baseline instead, so they pass in any order.
    """
    RE(apply_baseline_settings(adsim))


def apply_baseline_settings(adsim: SimDetector) -> MsgGenerator[None]:
    current_settings = yield from get_current_settings(adsim)
    provider = YamlSettingsProvider(Path(__file__).parent)
    baseline = yield from retrieve_snapshot(
        provider,
        "baseline",
        adsim,
    )
    yield from apply_settings_if_different(
        baseline.settings,
        apply_plan=apply_settings,
        current_settings=current_settings,
    )


@pytest.mark.timeout(TIMEOUT + 3.0)
def test_prepare_is_idempotent_and_sets_exposure_time(
    RE: RunEngine, adsim: SimDetector, bl01t_di_cam_01: None
) -> None:
    @bpp.stage_decorator([adsim])
    @bpp.run_decorator()
    def prepare_then_trigger() -> MsgGenerator[None]:
        # prepare() must come after stage()
        yield from bps.prepare(
            adsim,
            TriggerInfo(livetime=0.2),
            wait=True,
        )
        yield from bps.trigger_and_read([adsim])

    RE(prepare_then_trigger())

    # bluesky: RE() return type ignores call_returns_result
    actual_exposure_time: float = RE(bps.rd(adsim.driver.acquire_time)).plan_result  # pyright: ignore[reportAttributeAccessIssue]
    assert actual_exposure_time == 0.2


@pytest.mark.timeout(TIMEOUT + 15.0)
def test_software_triggering(
    RE: RunEngine, adsim: SimDetector, bl01t_di_cam_01: None, shared_tmp_path: Path
) -> None:
    docs = run_plan_and_get_documents(RE, bp.count([adsim], num=2))
    assert docs == [
        # event_model: RunStart lacks bluesky's plan metadata keys
        RunStart(  # pyright: ignore[reportCallIssue]
            uid=ANY,
            time=ANY,
            versions=ANY,
            scan_id=ANY,
            plan_type="generator",
            plan_name="count",
            detectors=["adsim"],
            num_points=2,
            num_intervals=1,
            plan_args={
                "detectors": [ANY],
                "num": 2,
                "delay": 0.0,
            },
            hints={
                "dimensions": [
                    (
                        ("time",),
                        "primary",
                    ),
                ],
            },
        ),
        EventDescriptor(
            uid=ANY,
            time=ANY,
            name="primary",
            configuration={
                "adsim": {
                    "data": {
                        "adsim-driver-acquire_period": 0.005,
                        "adsim-driver-acquire_time": 0.1,
                        "adsim-driver-num_images": 1,
                        "adsim-driver-image_mode": "Multiple",
                        "adsim-driver-manufacturer": "Simulated detector",
                        "adsim-driver-model": "Basic simulator",
                        "adsim-driver-serial_number": "No serial number",
                        "adsim-driver-sdk_version": ANY,
                        "adsim-driver-firmware_version": "No firmware",
                    },
                    "timestamps": {
                        "adsim-driver-acquire_period": ANY,
                        "adsim-driver-acquire_time": ANY,
                        "adsim-driver-num_images": ANY,
                        "adsim-driver-image_mode": ANY,
                        "adsim-driver-manufacturer": ANY,
                        "adsim-driver-model": ANY,
                        "adsim-driver-serial_number": ANY,
                        "adsim-driver-sdk_version": ANY,
                        "adsim-driver-firmware_version": ANY,
                    },
                    "data_keys": {
                        "adsim-driver-acquire_period": {
                            "dtype": "number",
                            "shape": [],
                            "dtype_numpy": "<f8",
                            "source": "ca://BL01T-DI-CAM-01:DET:AcquirePeriod_RBV",
                            "units": "",
                            "precision": 3,
                        },
                        "adsim-driver-acquire_time": {
                            "dtype": "number",
                            "shape": [],
                            "dtype_numpy": "<f8",
                            "source": "ca://BL01T-DI-CAM-01:DET:AcquireTime_RBV",
                            "units": "",
                            "precision": 3,
                        },
                        "adsim-driver-num_images": {
                            "dtype": "integer",
                            "shape": [],
                            "dtype_numpy": "<i8",
                            "source": "ca://BL01T-DI-CAM-01:DET:NumImages_RBV",
                            "units": "",
                        },
                        "adsim-driver-image_mode": {
                            "dtype": "string",
                            "shape": [],
                            "dtype_numpy": "|S40",
                            "source": "ca://BL01T-DI-CAM-01:DET:ImageMode_RBV",
                            "choices": ["Single", "Multiple", "Continuous"],
                        },
                        "adsim-driver-manufacturer": {
                            "dtype": "string",
                            "shape": [],
                            "dtype_numpy": "|S40",
                            "source": "ca://BL01T-DI-CAM-01:DET:Manufacturer_RBV",
                        },
                        "adsim-driver-model": {
                            "dtype": "string",
                            "shape": [],
                            "dtype_numpy": "|S40",
                            "source": "ca://BL01T-DI-CAM-01:DET:Model_RBV",
                        },
                        "adsim-driver-serial_number": {
                            "dtype": "string",
                            "shape": [],
                            "dtype_numpy": "|S40",
                            "source": "ca://BL01T-DI-CAM-01:DET:SerialNumber_RBV",
                        },
                        "adsim-driver-sdk_version": {
                            "dtype": "string",
                            "shape": [],
                            "dtype_numpy": "|S40",
                            "source": "ca://BL01T-DI-CAM-01:DET:SDKVersion_RBV",
                        },
                        "adsim-driver-firmware_version": {
                            "dtype": "string",
                            "shape": [],
                            "dtype_numpy": "|S40",
                            "source": "ca://BL01T-DI-CAM-01:DET:FirmwareVersion_RBV",
                        },
                    },
                }
            },
            data_keys={
                "adsim": {
                    # The main dataset's source is the file it is written to;
                    # only NDAttributes carry a PV as their source.
                    "source": (
                        f"file://localhost/"
                        f"{shared_tmp_path.as_posix().lstrip('/')}/adsim.h5"
                    ),
                    "shape": [1, 1024, 1024],
                    "dtype": "array",
                    "dtype_numpy": "|i1",
                    "external": "STREAM:",
                    "object_name": "adsim",
                }
            },
            object_keys={"adsim": ["adsim"]},
            object_classes={"adsim": "ophyd_async.epics.adsimdetector.SimDetector"},
            run_start=ANY,
            # event_model: descriptor hints are keyed by object name
            hints={"adsim": {"fields": ["adsim"]}},  # pyright: ignore[reportArgumentType]
        ),
        StreamResource(
            uid=ANY,
            run_start=ANY,
            data_key="adsim",
            mimetype="application/x-hdf5",
            uri=f"file://localhost/{shared_tmp_path.as_posix().lstrip('/')}/adsim.h5",
            parameters={
                "dataset": "/entry/data/data",
                "chunk_shape": (1, 1024, 1024),
            },
        ),
        StreamDatum(
            stream_resource=ANY,
            descriptor=ANY,
            uid=ANY,
            seq_nums={"start": 1, "stop": 2},
            indices={"start": 0, "stop": 1},
        ),
        Event(
            uid=ANY,
            time=ANY,
            descriptor=ANY,
            data={},
            timestamps={},
            seq_num=1,
            filled={},
        ),
        StreamDatum(
            stream_resource=ANY,
            descriptor=ANY,
            uid=ANY,
            seq_nums={"start": 2, "stop": 3},
            indices={"start": 1, "stop": 2},
        ),
        Event(
            uid=ANY,
            time=ANY,
            descriptor=ANY,
            data={},
            timestamps={},
            seq_num=2,
            filled={},
        ),
        RunStop(
            run_start=ANY,
            uid=ANY,
            time=ANY,
            exit_status="success",
            reason="",
            num_events={"primary": 2},
        ),
    ]


@pytest.mark.timeout(TIMEOUT + 15.0)
def test_stats_time_series_step_scan(
    RE: RunEngine, adsimstat: SimDetector, bl01t_di_cam_01: None
) -> None:
    """A writer-less stats detector arms the TS buffer, acquires, and reads the
    per-frame Total series back as a single event holding the whole array.

    This drives the real STAT plugin's `TS:*` records end to end: prepare sizes
    and arms `TS:TSNumPoints`/`TS:TSAcquire`, the sim driver takes the frames,
    and read() slices `TSTotal` (timestamped by `TSTimestamp`) into a
    single 5-element reading named after the `Total_RBV` scalar.
    """
    collections = 5
    stats = adsimstat.get_plugin("stats", adcore.NDStatsIO)
    # The plugin's switches at the first prepare() decide which statistics are published
    RE(
        bps.mv(
            stats.enable_callbacks,
            EnableDisable.ENABLE,
            stats.compute_statistics,
            True,
        )
    )

    @bpp.stage_decorator([adsimstat])
    @bpp.run_decorator()
    def prepare_then_count() -> MsgGenerator[None]:
        # prepare() must come after stage(), which resets the detector
        yield from bps.prepare(
            adsimstat,
            TriggerInfo(collections_per_event=collections, livetime=0.1),
            wait=True,
        )
        yield from bps.trigger_and_read([adsimstat])

    named_docs: list[tuple[str, Any]] = []
    RE(prepare_then_count(), lambda name, doc: named_docs.append((name, doc)))

    # A bounded logic exposes collect_pages, never collect_asset_docs.
    assert hasattr(adsimstat, "collect_pages")
    assert not hasattr(adsimstat, "collect_asset_docs")

    descriptor = next(doc for name, doc in named_docs if name == "descriptor")
    data_key = descriptor["data_keys"]["adsimstat-stats-total"]
    assert data_key["shape"] == [collections]
    assert data_key["dtype"] == "array"
    assert data_key["dtype_numpy"] == "<f8"

    event = next(doc for name, doc in named_docs if name == "event")
    # read() derives one reading whose value is the whole TS:TSTotal buffer.
    values = event["data"]["adsimstat-stats-total"]
    assert len(values) == collections
    assert all(isinstance(v, float) for v in values)
    # The reading is timestamped from TS:TSTimestamp, so it is populated.
    assert event["timestamps"]["adsimstat-stats-total"] >= 0


@pytest.mark.timeout(TIMEOUT + 30.0)
@pytest.mark.parametrize("hdf_enabled", [True, False])
def test_roistat_is_served_by_the_hdf_file_or_the_time_series(
    RE: RunEngine, adsimroi: SimDetector, bl01t_di_cam_01: None, hdf_enabled: bool
) -> None:
    """The HDF plugin's EnableCallbacks picks who serves the ROIStat statistics.

    On, the HDF writer stamps each used channel's NDAttributes into the file and
    the time series sits out: the documents are stream resources and datums, with
    no event pages. Off, the time series serves them as event pages and there is
    no file. Either way a key is `<plugin name>-<Name PV>-<stat>` for each used
    channel, and an unused channel publishes nothing.

    Relies on ADCore/db/NDROIStat.template and NDROIStatN.template (read, not run
    here): `Name`, `Use`, `MinX`.. are per channel; `TSControl` Erase/Start sizes
    and arms a fixed-length buffer of `TSNumPoints` that the plugin fills one
    point per array it processes; `TSControl` Read posts the arrays so far.
    """
    frames = 5
    roistat = adsimroi.get_plugin("roistat", adcore.NDROIStatIO)
    hdf = adsimroi.get_plugin("hdf", adcore.NDFileHDF5IO)
    # The switches at the first prepare() decide who serves, and the Name PVs name
    # the keys, so
    # all of it is settled before the stage that records it. Channel 3 is unused.
    left, centre, unused = (roistat.channels[number] for number in (1, 2, 3))
    RE(
        bps.mv(
            roistat.enable_callbacks,
            EnableDisable.ENABLE,
            hdf.enable_callbacks,
            EnableDisable.ENABLE if hdf_enabled else EnableDisable.DISABLE,
            # The ROIStat plugin stamps its NDAttributes on the arrays it passes
            # on, so the file only receives them downstream of it. The baseline
            # puts the port back before the next test.
            hdf.nd_array_port,
            "DET.ROISTAT",
            left.name_,
            "Left",
            left.use,
            True,
            left.min_x,
            0,
            left.min_y,
            0,
            left.size_x,
            512,
            left.size_y,
            1024,
            centre.name_,
            "Centre",
            centre.use,
            True,
            centre.min_x,
            256,
            centre.min_y,
            256,
            centre.size_x,
            512,
            centre.size_y,
            512,
            unused.use,
            False,
            roistat.channels[4].use,
            False,
        )
    )
    pixels = {"Left": 512 * 1024, "Centre": 512 * 512}
    stats = ("min_value", "max_value", "mean_value", "total")
    keys = [f"adsimroi-roistat-{name}-{stat}" for name in pixels for stat in stats]

    @bpp.stage_decorator([adsimroi])
    @bpp.run_decorator()
    def fly() -> MsgGenerator[None]:
        yield from bps.prepare(
            adsimroi, TriggerInfo(number_of_events=frames, livetime=0.1), wait=True
        )
        yield from bps.declare_stream(adsimroi, name="primary", collect=True)
        yield from bps.kickoff(adsimroi, wait=True)
        yield from bps.collect_while_completing(
            flyers=[adsimroi], dets=[adsimroi], flush_period=0.5
        )

    docs: dict[str, list[Any]] = defaultdict(list)
    RE(fly(), lambda name, doc: docs[name].append(doc))

    assert docs["stop"][0]["exit_status"] == "success"
    (descriptor,) = docs["descriptor"]
    if hdf_enabled:
        # The file serves them: stream resources, in the file, one value a frame
        assert docs["event_page"] == []
        resources = {doc["data_key"]: doc for doc in docs["stream_resource"]}
        assert sorted(resources) == sorted(["adsimroi", *keys])
        frames_indexed = max(doc["indices"]["stop"] for doc in docs["stream_datum"])
        assert frames_indexed == frames
        (path,) = {urlparse(doc["uri"]).path for doc in resources.values()}
        with h5py.File(path) as hdf_file:
            for key in keys:
                dataset = hdf_file[resources[key]["parameters"]["dataset"]]
                assert isinstance(dataset, h5py.Dataset)
                values = np.asarray(dataset[:])
                assert values.shape == (frames,)
                assert np.isfinite(values).all()
    else:
        # The time series serves them: pages of one reading per frame, no file
        assert docs["stream_resource"] == []
        assert sorted(descriptor["data_keys"]) == sorted(keys)
        assert docs["event"] == []
        pages = docs["event_page"]
        assert sum(len(page["seq_num"]) for page in pages) == frames
        series = {
            key: np.concatenate([np.ravel(page["data"][key]) for page in pages])
            for key in keys
        }
        for name, size in pixels.items():
            prefix = f"adsimroi-roistat-{name}-"
            smallest, largest, mean, total = (series[prefix + stat] for stat in stats)
            assert (smallest <= mean).all()
            assert (mean <= largest).all()
            assert total == pytest.approx(mean * size, rel=1e-3)


def run_plan_and_get_documents(
    RE: RunEngine, plan: MsgGenerator[Any]
) -> list[DocumentType]:
    docs = []
    RE(plan, lambda name, doc: docs.append(doc))
    return docs
