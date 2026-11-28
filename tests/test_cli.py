"""Tests for the command line interface."""

from __future__ import annotations

from pathlib import Path

import pytest
import xarray as xr
from pytest_httpx import HTTPXMock
from typer.testing import CliRunner

from jma_radar.cli import _parse_bbox, _parse_zr, app
from jma_radar.client import tile_url
from jma_radar.constants import TARGET_TIMES_URL_TEMPLATE
from jma_radar.tiles import domain_tile_range

runner = CliRunner()
BASETIME = "20260916011000"


def test_parse_helpers() -> None:
    assert _parse_bbox("130,30,140,40") == (130.0, 30.0, 140.0, 40.0)
    assert _parse_bbox(None) is None
    assert _parse_zr("200,1.6") == (200.0, 1.6)
    for bad in ("130,30,140", "a,b,c,d"):
        with pytest.raises(Exception, match="bbox"):
            _parse_bbox(bad)
    for bad_zr in ("200", "a,b"):
        with pytest.raises(Exception, match="zr"):
            _parse_zr(bad_zr)


def test_version() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert result.stdout.strip()


def test_times(httpx_mock: HTTPXMock, fixtures_dir: Path) -> None:
    httpx_mock.add_response(
        url=TARGET_TIMES_URL_TEMPLATE.format(kind="N1"),
        content=(fixtures_dir / "targetTimes_N1.json").read_bytes(),
    )
    result = runner.invoke(app, ["times", "--limit", "3"])
    assert result.exit_code == 0, result.output
    assert "20260916011000" in result.output
    assert len(result.output.strip().splitlines()) == 4  # header + 3 rows


def test_times_rejects_bad_kind() -> None:
    result = runner.invoke(app, ["times", "--kind", "N9"])
    assert result.exit_code != 0


def test_fetch_rejects_bad_zoom() -> None:
    assert runner.invoke(app, ["fetch", "--zoom", "5"]).exit_code != 0
    assert runner.invoke(app, ["fetch", "--zoom", "4", "--format", "jpeg"]).exit_code != 0


def _mock_frame(httpx_mock: HTTPXMock, fixtures_dir: Path, zoom: int) -> None:
    httpx_mock.add_response(
        url=TARGET_TIMES_URL_TEMPLATE.format(kind="N1"),
        content=(fixtures_dir / "targetTimes_N1.json").read_bytes(),
    )
    tile = (fixtures_dir / "hrpns" / "20260916010500_z4_x13_y6.png").read_bytes()
    tile_range = domain_tile_range(zoom)
    for x, y in tile_range:
        httpx_mock.add_response(url=tile_url(BASETIME, BASETIME, zoom, x, y), content=tile)


def test_fetch_netcdf(httpx_mock: HTTPXMock, fixtures_dir: Path, tmp_path: Path) -> None:
    _mock_frame(httpx_mock, fixtures_dir, 4)
    out = tmp_path / "hrpns.nc"
    result = runner.invoke(
        app, ["fetch", "--zoom", "4", "--out", str(out), "--bbox", "130,30,140,40"]
    )
    assert result.exit_code == 0, result.output
    assert out.is_file()
    with xr.open_dataset(out) as dataset:
        assert set(dataset.data_vars) == {"level", "rain_rate"}
        assert dataset.attrs["zoom"] == 4
        assert dataset.attrs["basetime"] == "2026-09-16T01:10:00Z"
        assert dataset["lat"].values[0] > dataset["lat"].values[-1]
        assert float(dataset["lon"].values[0]) > 130.0
        assert float(dataset["lon"].values[-1]) < 140.0


def test_fetch_png(httpx_mock: HTTPXMock, fixtures_dir: Path, tmp_path: Path) -> None:
    _mock_frame(httpx_mock, fixtures_dir, 4)
    out = tmp_path / "preview.png"
    result = runner.invoke(app, ["fetch", "--zoom", "4", "--format", "png", "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert out.is_file()


def test_fetch_netcdf_with_dbz(httpx_mock: HTTPXMock, fixtures_dir: Path, tmp_path: Path) -> None:
    _mock_frame(httpx_mock, fixtures_dir, 4)
    out = tmp_path / "hrpns_dbz.nc"
    result = runner.invoke(app, ["fetch", "--zoom", "4", "--out", str(out), "--dbz"])
    assert result.exit_code == 0, result.output
    with xr.open_dataset(out) as dataset:
        assert set(dataset.data_vars) == {"cref", "level", "rain_rate"}
        assert dataset["cref"].attrs["units"] == "dBZ"


def test_window_json(httpx_mock: HTTPXMock, fixtures_dir: Path, tmp_path: Path) -> None:
    import json

    validtimes = ["20260916010000", "20260916010500"]
    listing = [
        {"basetime": validtime, "validtime": validtime, "elements": ["hrpns"]}
        for validtime in reversed(validtimes)
    ]
    httpx_mock.add_response(
        url=TARGET_TIMES_URL_TEMPLATE.format(kind="N1"), content=json.dumps(listing).encode()
    )
    tile = (fixtures_dir / "hrpns" / "20260916010500_z4_x13_y6.png").read_bytes()
    for validtime in validtimes:
        for x, y in domain_tile_range(4):
            httpx_mock.add_response(url=tile_url(validtime, validtime, 4, x, y), content=tile)
    out = tmp_path / "window.nc"
    result = runner.invoke(
        app,
        [
            "window",
            "--start",
            "2026091601",
            "--hours",
            "1",
            "--zoom",
            "4",
            "--step",
            "0.5",
            "--bbox",
            "130,30,140,40",
            "--method",
            "max",
            "--frames-dir",
            str(tmp_path / "frames"),
            "--out",
            str(out),
            "--variable",
            "prate",
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    summary = json.loads(result.stdout)
    assert summary["start"] == "2026091601"
    assert summary["variable"] == "prate"
    assert [frame["validtime"] for frame in summary["frames"]] == validtimes
    assert summary["grid"]["method"] == "max"
    assert summary["grid"]["nlat"] == 20 and summary["grid"]["nlon"] == 20
    assert summary["grid"]["north"] == 40.0 and summary["grid"]["west"] == 130.0
    assert all(Path(frame["path"]).is_file() for frame in summary["frames"])
    assert out.is_file()
    with xr.open_dataset(out) as dataset:
        assert dataset["prate"].dims == ("time", "lat", "lon")
        assert dataset.sizes["time"] == 2


def test_window_with_nothing_listed_fails(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(url=TARGET_TIMES_URL_TEMPLATE.format(kind="N1"), content=b"[]")
    result = runner.invoke(app, ["window", "--start", "2026091601", "--zoom", "4"])
    assert result.exit_code == 1
    assert "no analysis listed" in result.output


def test_window_rejects_bad_arguments() -> None:
    assert runner.invoke(app, ["window", "--start", "2026091601", "--zoom", "5"]).exit_code != 0
    assert runner.invoke(app, ["window", "--start", "2026091601", "--hours", "0"]).exit_code != 0
    assert (
        runner.invoke(app, ["window", "--start", "2026091601", "--method", "mean"]).exit_code != 0
    )
    assert runner.invoke(app, ["window", "--start", "2026091601", "--step", "-1"]).exit_code != 0


def test_window_takes_cached_frames_older_than_the_listing(
    httpx_mock: HTTPXMock, fixtures_dir: Path, tmp_path: Path
) -> None:
    import json

    import numpy as np

    from jma_radar.io import to_dataset, write_netcdf
    from jma_radar.mosaic import LatLonGrid, make_grid
    from jma_radar.window import GridSpec

    bbox = (130.0, 30.0, 140.0, 40.0)
    spec = GridSpec(zoom=4, dlon=0.5, dlat=0.5, bbox=bbox, method="max")
    lat, lon = make_grid(4, bbox=bbox, dlon=0.5, dlat=0.5)
    frames_dir = tmp_path / "frames"
    for validtime in ("20260916000000", "20260916001000"):
        grid = LatLonGrid(lat=lat, lon=lon, levels=np.full((lat.size, lon.size), 3, np.uint8))
        write_netcdf(
            to_dataset(grid, basetime=validtime, validtime=validtime, zoom=4),
            frames_dir / spec.key / f"hrpns_{validtime}.nc",
        )
    listed = "20260916010000"
    httpx_mock.add_response(
        url=TARGET_TIMES_URL_TEMPLATE.format(kind="N1"),
        content=json.dumps(
            [{"basetime": listed, "validtime": listed, "elements": ["hrpns"]}]
        ).encode(),
    )
    tile = (fixtures_dir / "hrpns" / "20260916010500_z4_x13_y6.png").read_bytes()
    for x, y in domain_tile_range(4):
        httpx_mock.add_response(url=tile_url(listed, listed, 4, x, y), content=tile)
    arguments = [
        "window",
        "--start",
        "2026091600",
        "--hours",
        "1",
        "--zoom",
        "4",
        "--step",
        "0.5",
        "--bbox",
        "130,30,140,40",
        "--method",
        "max",
        "--frames-dir",
        str(frames_dir),
        "--out",
        str(tmp_path / "window.nc"),
        "--json",
    ]
    result = runner.invoke(app, arguments)
    assert result.exit_code == 0, result.output
    summary = json.loads(result.stdout)
    assert [(frame["validtime"], frame["listed"]) for frame in summary["frames"]] == [
        ("20260916000000", False),
        ("20260916001000", False),
        (listed, True),
    ]
    assert summary["frames"][0]["observed_cells"] == lat.size * lon.size
    assert summary["grid"]["nlat"] == lat.size and summary["grid"]["nlon"] == lon.size
    with xr.open_dataset(tmp_path / "window.nc") as dataset:
        assert dataset.sizes["time"] == 3
        assert float(dataset["rain_rate"].values[0].max()) == 3.0

    # Without the history the window is the listing's alone.
    httpx_mock.reset()
    httpx_mock.add_response(
        url=TARGET_TIMES_URL_TEMPLATE.format(kind="N1"),
        content=json.dumps(
            [{"basetime": listed, "validtime": listed, "elements": ["hrpns"]}]
        ).encode(),
    )
    result = runner.invoke(app, [*arguments, "--no-cached-history"])
    assert result.exit_code == 0, result.output
    assert [frame["validtime"] for frame in json.loads(result.stdout)["frames"]] == [listed]
