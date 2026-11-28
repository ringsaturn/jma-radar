"""Tests for windows of analyses: listing selection, the frame cache and the
series file."""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
from pytest_httpx import HTTPXMock

from jma_radar.client import JmaTileClient, tile_url
from jma_radar.constants import TARGET_TIMES_URL_TEMPLATE
from jma_radar.io import to_series_dataset, write_netcdf, write_series
from jma_radar.tiles import domain_tile_range
from jma_radar.times import TargetTime, parse_target_times
from jma_radar.window import (
    GridSpec,
    WindowFrame,
    cached_history_times,
    fetch_window,
    parse_start,
    window_target_times,
)


def _entries(fixtures_dir: Path) -> list[TargetTime]:
    return parse_target_times((fixtures_dir / "targetTimes_N1.json").read_bytes())


def test_parse_start_accepts_run_hours_and_stamps() -> None:
    expected = dt.datetime(2026, 9, 15, 23, tzinfo=dt.UTC)
    assert parse_start("2026091523") == expected
    assert parse_start("202609152300") == expected
    assert parse_start("20260915230000") == expected
    assert parse_start(dt.datetime(2026, 9, 15, 23)) == expected
    assert parse_start(expected) == expected


def test_window_target_times_selects_the_analyses_in_range(fixtures_dir: Path) -> None:
    entries = _entries(fixtures_dir)
    # The fixture lists 22:10 through 01:10 the next day, newest first.
    chosen = window_target_times(entries, parse_start("2026091523"), 3)
    assert chosen[0].validtime == "20260915230000"
    assert chosen[-1].validtime == "20260916011000"
    assert [entry.validtime for entry in chosen] == sorted(entry.validtime for entry in chosen)
    assert len(chosen) == 27
    # A window past the listing's end takes what is there; one before it,
    # nothing.
    assert len(window_target_times(entries, parse_start("2026091601"), 3)) == 3
    assert window_target_times(entries, parse_start("2026091510"), 3) == []
    with pytest.raises(ValueError):
        window_target_times(entries, parse_start("2026091523"), 0)


def test_window_target_times_skips_forecasts_and_other_elements() -> None:
    analysis = TargetTime("20260916010000", "20260916010000", ("hrpns", "hrpns_nd"))
    forecast = TargetTime("20260916010000", "20260916013000", ("hrpns",))
    other = TargetTime("20260916010500", "20260916010500", ("thns",))
    chosen = window_target_times([forecast, other, analysis], parse_start("2026091601"), 1)
    assert chosen == [analysis]


def test_grid_spec_key_is_stable_and_distinct() -> None:
    a = GridSpec(zoom=8, dlon=0.01, dlat=0.01, bbox=(121.0, 20.5, 149.0, 45.5), method="max")
    same = GridSpec(zoom=8, dlon=0.01, dlat=0.01, bbox=(121.0, 20.5, 149.0, 45.5), method="max")
    nearest = GridSpec(
        zoom=8, dlon=0.01, dlat=0.01, bbox=(121.0, 20.5, 149.0, 45.5), method="nearest"
    )
    assert a.key == same.key
    assert a.key != nearest.key
    assert len(a.key) == 10


def _mock_window(httpx_mock: HTTPXMock, fixtures_dir: Path, validtimes: list[str]) -> None:
    listing = [
        {"basetime": validtime, "validtime": validtime, "elements": ["hrpns", "hrpns_nd"]}
        for validtime in reversed(validtimes)
    ]
    httpx_mock.add_response(
        url=TARGET_TIMES_URL_TEMPLATE.format(kind="N1"), content=json.dumps(listing).encode()
    )
    tile = (fixtures_dir / "hrpns" / "20260916010500_z4_x13_y6.png").read_bytes()
    for validtime in validtimes:
        for x, y in domain_tile_range(4):
            httpx_mock.add_response(url=tile_url(validtime, validtime, 4, x, y), content=tile)


def test_fetch_window_caches_frames_and_reuses_them(
    httpx_mock: HTTPXMock, fixtures_dir: Path, tmp_path: Path
) -> None:
    validtimes = ["20260916010000", "20260916010500", "20260916011000"]
    _mock_window(httpx_mock, fixtures_dir, validtimes)
    frames_dir = tmp_path / "frames"
    with JmaTileClient() as client:
        frames, spec = fetch_window(
            "2026091601",
            1,
            zoom=4,
            step=0.5,
            bbox=(130.0, 30.0, 140.0, 40.0),
            method="max",
            frames_dir=frames_dir,
            client=client,
        )
    assert [frame.validtime for frame in frames] == validtimes
    assert spec == GridSpec(
        zoom=4, dlon=0.5, dlat=0.5, bbox=(130.0, 30.0, 140.0, 40.0), method="max"
    )
    assert all(frame.grid.shape == (20, 20) for frame in frames)
    cached = sorted(path.name for path in (frames_dir / spec.key).glob("*.nc"))
    assert cached == [f"hrpns_{validtime}.nc" for validtime in validtimes]
    assert json.loads((frames_dir / spec.key / "grid.json").read_text())["method"] == "max"

    # A second window overlapping the first fetches only the listing, not the
    # tiles: every frame comes off the cache.
    httpx_mock.reset()
    listing = [
        {"basetime": validtime, "validtime": validtime, "elements": ["hrpns"]}
        for validtime in validtimes
    ]
    httpx_mock.add_response(
        url=TARGET_TIMES_URL_TEMPLATE.format(kind="N1"), content=json.dumps(listing).encode()
    )
    with JmaTileClient() as client:
        again, _ = fetch_window(
            "2026091601",
            1,
            zoom=4,
            step=0.5,
            bbox=(130.0, 30.0, 140.0, 40.0),
            method="max",
            frames_dir=frames_dir,
            client=client,
        )
    assert len(httpx_mock.get_requests()) == 1
    for before, after in zip(frames, again, strict=True):
        np.testing.assert_array_equal(before.grid.levels, after.grid.levels)
        np.testing.assert_array_equal(before.grid.lat, after.grid.lat)


def test_fetch_window_without_cache_fetches_every_frame(
    httpx_mock: HTTPXMock, fixtures_dir: Path
) -> None:
    validtimes = ["20260916010000", "20260916010500"]
    _mock_window(httpx_mock, fixtures_dir, validtimes)
    frames, _ = fetch_window("2026091601", 1, zoom=4)
    assert [frame.path for frame in frames] == [None, None]
    assert len(httpx_mock.get_requests()) == 1 + 2 * domain_tile_range(4).count


def test_fetch_window_rejects_bad_steps() -> None:
    with pytest.raises(ValueError, match="step"):
        fetch_window("2026091601", 1, zoom=4, step=-0.1)
    with pytest.raises(ValueError, match="zoom"):
        fetch_window("2026091601", 1, zoom=5)


def test_series_file_round_trip(httpx_mock: HTTPXMock, fixtures_dir: Path, tmp_path: Path) -> None:
    validtimes = ["20260916010500", "20260916010000"]
    _mock_window(httpx_mock, fixtures_dir, validtimes)
    frames, _ = fetch_window("2026091601", 1, zoom=4, step=0.5, bbox=(130.0, 30.0, 140.0, 40.0))
    dataset = to_series_dataset([(frame.grid, frame.validtime) for frame in frames], zoom=4)
    # Sorted by time whatever order the frames came in.
    assert list(dataset["time"].values.astype("datetime64[s]").astype(str)) == [
        "2026-09-16T01:00:00",
        "2026-09-16T01:05:00",
    ]
    assert dataset["rain_rate"].dims == ("time", "lat", "lon")
    assert dataset["rain_rate"].attrs["units"] == "mm/h"
    assert dataset.attrs["frame_count"] == 2
    path = write_netcdf(dataset, tmp_path / "series.nc")
    with xr.open_dataset(path) as loaded:
        np.testing.assert_allclose(loaded["rain_rate"].values, dataset["rain_rate"].values)
        assert loaded["level"].dtype == np.uint8
        assert loaded["time"].encoding["units"] == "seconds since 1970-01-01T00:00:00+00:00"
    # The packing is the byte the reader unscales: representative values are
    # whole half-millimetres, no data is 255.
    with xr.open_dataset(path, mask_and_scale=False) as raw:
        assert raw["rain_rate"].dtype == np.uint8
        assert raw["rain_rate"].attrs["scale_factor"] == 0.5
        assert raw["rain_rate"].attrs["_FillValue"] == 255
        levels = raw["level"].values
        packed = raw["rain_rate"].values
        assert (packed[levels == 0] == 255).all()
        assert (packed[levels == 1] == 0).all()
        assert (packed[levels == 3] == 6).all()


def test_series_rejects_mismatched_grids_and_duplicate_times() -> None:
    from jma_radar.mosaic import LatLonGrid

    a = LatLonGrid(lat=np.array([1.0]), lon=np.array([1.0]), levels=np.zeros((1, 1), np.uint8))
    b = LatLonGrid(lat=np.array([2.0]), lon=np.array([1.0]), levels=np.zeros((1, 1), np.uint8))
    with pytest.raises(ValueError, match="same grid"):
        to_series_dataset([(a, "20260916010000"), (b, "20260916010500")], zoom=4)
    with pytest.raises(ValueError, match="two frames"):
        to_series_dataset([(a, "20260916010000"), (a, "20260916010000")], zoom=4)
    with pytest.raises(ValueError, match="at least one"):
        to_series_dataset([], zoom=4)
    with pytest.raises(ValueError, match="variable name"):
        to_series_dataset([(a, "20260916010000")], zoom=4, variable="rain rate")


def test_series_variable_can_be_named() -> None:
    from jma_radar.mosaic import LatLonGrid

    grid = LatLonGrid(lat=np.array([1.0]), lon=np.array([1.0]), levels=np.array([[3]], np.uint8))
    dataset = to_series_dataset([(grid, "20260916010000")], zoom=4, variable="prate")
    assert set(dataset.data_vars) == {"prate", "level"}
    assert dataset["prate"].attrs["units"] == "mm/h"
    assert dataset["prate"].encoding["scale_factor"] == 0.5


def _plain(value: object) -> object:
    """An attribute value as something ``==`` compares: arrays as lists, a
    NaN (which is never equal to itself) as its name."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, float) and np.isnan(value):
        return "nan"
    return value


def _ncdump(path: Path) -> dict[str, object]:
    """Everything a reader sees in a NetCDF4 file except the raw bytes: the
    dimensions, each variable's type, shape, chunking, filters, fill and
    attributes, and the global attributes, with the write stamp left out."""
    import netCDF4

    with netCDF4.Dataset(path) as nc:
        variables = {}
        for name, var in nc.variables.items():
            attrs = {key: var.getncattr(key) for key in var.ncattrs()}
            variables[name] = {
                "dtype": str(var.dtype),
                "dims": var.dimensions,
                "shape": var.shape,
                "chunking": var.chunking(),
                "filters": var.filters(),
                "attrs": {key: _plain(value) for key, value in attrs.items()},
            }
        globals_ = {key: nc.getncattr(key) for key in nc.ncattrs() if key != "created"}
        return {
            "dims": {name: len(dim) for name, dim in nc.dimensions.items()},
            "variables": variables,
            "attrs": globals_,
        }


def test_write_series_matches_the_in_memory_series(tmp_path: Path) -> None:
    """The streaming writer produces the file the in-memory path does: the
    same structure, attributes, packing and bytes, whatever order the
    frames come in."""
    from jma_radar.constants import MAX_LEVEL
    from jma_radar.mosaic import LatLonGrid

    rng = np.random.default_rng(1)
    lat = np.array([40.0, 39.5, 39.0])
    lon = np.array([130.0, 130.5, 131.0, 131.5])
    frames = [
        (
            LatLonGrid(
                lat=lat, lon=lon, levels=rng.integers(0, MAX_LEVEL + 1, (3, 4), dtype=np.uint8)
            ),
            validtime,
        )
        for validtime in ("20260916010500", "20260916010000", "20260916011000")
    ]
    # Every class at least once, so every packed byte is exercised.
    frames[0][0].levels[0, : MAX_LEVEL + 1] = np.arange(MAX_LEVEL + 1, dtype=np.uint8)[:4]
    frames[1][0].levels.flat[: MAX_LEVEL + 1] = np.arange(MAX_LEVEL + 1, dtype=np.uint8)

    reference = write_netcdf(
        to_series_dataset(frames, zoom=4, method="max", variable="prate"),
        tmp_path / "reference.nc",
    )
    streamed = write_series(
        frames, tmp_path / "streamed.nc", zoom=4, method="max", variable="prate"
    )

    assert _ncdump(streamed) == _ncdump(reference)
    with (
        xr.open_dataset(reference, mask_and_scale=False) as raw_reference,
        xr.open_dataset(streamed, mask_and_scale=False) as raw_streamed,
    ):
        for name in ("prate", "level", "time", "lat", "lon"):
            np.testing.assert_array_equal(raw_streamed[name].values, raw_reference[name].values)
    with xr.open_dataset(streamed) as decoded:
        assert list(decoded["time"].values.astype("datetime64[s]").astype(str)) == [
            "2026-09-16T01:00:00",
            "2026-09-16T01:05:00",
            "2026-09-16T01:10:00",
        ]
        assert decoded.attrs["frame_count"] == 3
        assert decoded.attrs["last_validtime"] == "2026-09-16T01:10:00Z"
        assert np.isnan(decoded["prate"].values[decoded["level"].values == 0]).all()
        assert (decoded["prate"].values[decoded["level"].values == 3] == 3.0).all()


def test_write_series_rejects_what_the_series_rejects(tmp_path: Path) -> None:
    from jma_radar.mosaic import LatLonGrid

    a = LatLonGrid(lat=np.array([1.0]), lon=np.array([1.0]), levels=np.zeros((1, 1), np.uint8))
    b = LatLonGrid(lat=np.array([2.0]), lon=np.array([1.0]), levels=np.zeros((1, 1), np.uint8))
    out = tmp_path / "series.nc"
    with pytest.raises(ValueError, match="same grid"):
        write_series([(a, "20260916010000"), (b, "20260916010500")], out, zoom=4)
    with pytest.raises(ValueError, match="two frames"):
        write_series([(a, "20260916010000"), (a, "20260916010000")], out, zoom=4)
    with pytest.raises(ValueError, match="at least one"):
        write_series([], out, zoom=4)
    with pytest.raises(ValueError, match="variable name"):
        write_series([(a, "20260916010000")], out, zoom=4, variable="rain rate")
    assert not out.exists()


def test_write_series_from_loaders_matches_the_grid_path(tmp_path: Path) -> None:
    """Frames handed over as loaders write the same file as frames handed
    over as grids, each loaded once, in time order."""
    from jma_radar.constants import MAX_LEVEL
    from jma_radar.mosaic import LatLonGrid

    rng = np.random.default_rng(2)
    lat = np.array([40.0, 39.5, 39.0])
    lon = np.array([130.0, 130.5, 131.0, 131.5])
    grids = {
        validtime: LatLonGrid(
            lat=lat, lon=lon, levels=rng.integers(0, MAX_LEVEL + 1, (3, 4), dtype=np.uint8)
        )
        for validtime in ("20260916010500", "20260916010000", "20260916011500")
    }
    loads: list[str] = []

    def loader(validtime: str) -> Callable[[], LatLonGrid]:
        def load() -> LatLonGrid:
            loads.append(validtime)
            return grids[validtime]

        return load

    reference = write_series(
        [(grid, validtime) for validtime, grid in grids.items()],
        tmp_path / "grids.nc",
        zoom=4,
        method="max",
        variable="prate",
    )
    streamed = write_series(
        [(loader(validtime), validtime) for validtime in grids],
        tmp_path / "loaders.nc",
        zoom=4,
        method="max",
        variable="prate",
    )
    assert loads == sorted(grids)
    assert _ncdump(streamed) == _ncdump(reference)
    with (
        xr.open_dataset(reference, mask_and_scale=False) as raw_reference,
        xr.open_dataset(streamed, mask_and_scale=False) as raw_streamed,
    ):
        for name in ("prate", "level", "time", "lat", "lon"):
            np.testing.assert_array_equal(raw_streamed[name].values, raw_reference[name].values)


def _spec() -> GridSpec:
    return GridSpec(zoom=4, dlon=0.5, dlat=0.5, bbox=(130.0, 30.0, 140.0, 40.0), method="max")


def _cache_frame(frames_dir: Path, validtime: str, level: int) -> Path:
    """A frame cache file as fetch_window writes it, every cell ``level``."""
    from jma_radar.io import to_dataset
    from jma_radar.mosaic import LatLonGrid, make_grid

    spec = _spec()
    lat, lon = make_grid(spec.zoom, bbox=spec.bbox, dlon=spec.dlon, dlat=spec.dlat)
    grid = LatLonGrid(lat=lat, lon=lon, levels=np.full((lat.size, lon.size), level, np.uint8))
    path = frames_dir / spec.key / f"hrpns_{validtime}.nc"
    dataset = to_dataset(grid, basetime=validtime, validtime=validtime, zoom=spec.zoom)
    dataset.attrs["resampling"] = spec.method
    return write_netcdf(dataset, path)


def test_cached_history_times_are_the_slots_older_than_the_listing() -> None:
    listing = [
        TargetTime(validtime, validtime, ("hrpns",))
        for validtime in ("20260916010000", "20260916005000")
    ]
    slots = cached_history_times(listing, parse_start("2026091600"), 1)
    # Five-minute marks from the start up to the one before the oldest
    # listed analysis; the slot the listing skips (00:55) is not one.
    assert slots == [f"20260916{minute // 60:02d}{minute % 60:02d}00" for minute in range(0, 50, 5)]
    # A start between marks begins at the next mark.
    assert cached_history_times(listing, parse_start("20260916000200"), 1)[0] == "20260916000500"
    # A window the listing covers has none; an empty listing anchors none.
    assert cached_history_times(listing, parse_start("20260916005000"), 1) == []
    assert cached_history_times([], parse_start("2026091600"), 1) == []
    forecast = [TargetTime("20260916010000", "20260916013000", ("hrpns",))]
    assert cached_history_times(forecast, parse_start("2026091600"), 1) == []


def test_fetch_window_takes_cached_frames_older_than_the_listing(
    httpx_mock: HTTPXMock, fixtures_dir: Path, tmp_path: Path
) -> None:
    frames_dir = tmp_path / "frames"
    # Cached slots older than the listing, with gaps (00:10, 00:20 ... 00:45),
    # one before the window (23:55), and one the listing spans but skips
    # (00:55), which must not be taken.
    for validtime, level in (
        ("20260915235500", 5),
        ("20260916000000", 2),
        ("20260916000500", 3),
        ("20260916001500", 4),
        ("20260916005500", 9),
    ):
        _cache_frame(frames_dir, validtime, level)
    listed = ["20260916005000", "20260916010000"]
    _mock_window(httpx_mock, fixtures_dir, listed)
    spec = _spec()
    with JmaTileClient() as client:
        frames, got_spec = fetch_window(
            "2026091600",
            1,
            zoom=4,
            step=0.5,
            bbox=spec.bbox,
            method="max",
            frames_dir=frames_dir,
            client=client,
        )
    assert got_spec == spec
    assert [frame.validtime for frame in frames] == [
        "20260916000000",
        "20260916000500",
        "20260916001500",
        *listed,
    ]
    assert [frame.listed for frame in frames] == [False, False, False, True, True]
    # Listed frames are fetched as before: the listing plus their tiles, no
    # request for any cached slot.
    requests = httpx_mock.get_requests()
    assert len(requests) == 1 + len(listed) * domain_tile_range(4).count
    assert not any("20260916000000" in str(request.url) for request in requests)
    assert int(frames[0].grid.levels.max()) == 2
    assert int(frames[2].grid.levels.min()) == 4

    # The series holds the cached frames and the gaps simply are not there.
    out = write_series(
        [(frame.grid, frame.validtime) for frame in frames], tmp_path / "w.nc", zoom=4
    )
    with xr.open_dataset(out) as dataset:
        assert list(dataset["time"].values.astype("datetime64[s]").astype(str)) == [
            "2026-09-16T00:00:00",
            "2026-09-16T00:05:00",
            "2026-09-16T00:15:00",
            "2026-09-16T00:50:00",
            "2026-09-16T01:00:00",
        ]
        assert dataset.attrs["frame_count"] == 5


def test_fetch_window_without_cached_history_keeps_to_the_listing(
    httpx_mock: HTTPXMock, fixtures_dir: Path, tmp_path: Path
) -> None:
    frames_dir = tmp_path / "frames"
    _cache_frame(frames_dir, "20260916000000", 2)
    listed = ["20260916005500", "20260916010000"]
    _mock_window(httpx_mock, fixtures_dir, listed)
    with JmaTileClient() as client:
        frames, _ = fetch_window(
            "2026091600",
            1,
            zoom=4,
            step=0.5,
            bbox=_spec().bbox,
            method="max",
            frames_dir=frames_dir,
            client=client,
            cached_history=False,
        )
    assert [frame.validtime for frame in frames] == listed


def test_fetch_window_can_leave_grids_on_disk(
    httpx_mock: HTTPXMock, fixtures_dir: Path, tmp_path: Path
) -> None:
    frames_dir = tmp_path / "frames"
    _cache_frame(frames_dir, "20260916000000", 2)
    listed = ["20260916005500", "20260916010000"]
    _mock_window(httpx_mock, fixtures_dir, listed)

    def window(client: JmaTileClient, *, hold_grids: bool) -> list[WindowFrame]:
        frames, _ = fetch_window(
            "2026091600",
            1,
            zoom=4,
            step=0.5,
            bbox=_spec().bbox,
            method="max",
            frames_dir=frames_dir,
            client=client,
            hold_grids=hold_grids,
        )
        return frames

    with JmaTileClient() as client:
        lazy = window(client, hold_grids=False)
    assert [frame.held for frame in lazy] == [False, False, False]
    assert all(frame.path is not None and frame.path.is_file() for frame in lazy)

    httpx_mock.reset()
    httpx_mock.add_response(
        url=TARGET_TIMES_URL_TEMPLATE.format(kind="N1"),
        content=json.dumps(
            [
                {"basetime": v, "validtime": v, "elements": ["hrpns", "hrpns_nd"]}
                for v in reversed(listed)
            ]
        ).encode(),
    )
    with JmaTileClient() as client:
        held = window(client, hold_grids=True)
    assert [frame.held for frame in held] == [True, True, True]
    assert lazy == held
    for a, b in zip(lazy, held, strict=True):
        np.testing.assert_array_equal(a.load().levels, b.grid.levels)
        np.testing.assert_array_equal(a.grid.lat, b.grid.lat)


def test_window_frame_needs_a_grid_or_a_file() -> None:
    target = TargetTime("20260916000000", "20260916000000", ("hrpns",))
    with pytest.raises(ValueError, match="cache file"):
        WindowFrame(target)
