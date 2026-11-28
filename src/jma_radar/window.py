"""A window of analyses as one series: the shape a rolling publish reads.

The ``targetTimes_N1`` listing names the last three hours of five-minute
analyses. A *window* is the analyses whose ``basetime`` falls between a
start hour and ``hours`` past it (inclusive), each brought onto one lat/lon
grid and stacked along ``time`` (:func:`jma_radar.io.to_series_dataset`).

Frames are cached one file each (the ordinary single-frame NetCDF) under a
directory keyed by the grid they were resampled onto, so a window rebuilt
every few minutes downloads only the frame the listing gained since the
last build, and a window that overlaps the previous one shares its files.
The cache is also what lets a window reach further back than the listing:
the five-minute slots older than the listing's oldest analysis are taken
from it when their file is there (a window longer than three hours), since
nothing else can name them any more.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .client import DEFAULT_CONCURRENCY, JmaTileClient
from .constants import DEFAULT_ELEMENT
from .io import read_levels, to_dataset, write_netcdf
from .mosaic import LatLonGrid, ResampleMethod, assemble_mosaic, grid_steps, to_latlon_grid
from .tiles import check_zoom, domain_tile_range
from .times import TargetTime, format_time, parse_time

__all__ = [
    "GridSpec",
    "WindowFrame",
    "cached_history_times",
    "fetch_window",
    "parse_start",
    "window_target_times",
]

logger = logging.getLogger(__name__)

#: The analysis cadence: every listed analysis is on a five-minute mark.
ANALYSIS_INTERVAL = dt.timedelta(minutes=5)


def parse_start(value: str | dt.datetime) -> dt.datetime:
    """A window start as an aware UTC datetime.

    Accepts a datetime, a JMA ``YYYYMMDDHHMMSS`` stamp, or the ``YYYYMMDDHH``
    run-hour form a publisher names a window by.
    """
    if isinstance(value, dt.datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=dt.UTC)
        return value.astimezone(dt.UTC)
    text = value.strip()
    if len(text) == 10 and text.isdigit():
        text += "0000"
    if len(text) == 12 and text.isdigit():
        text += "00"
    return parse_time(text)


@dataclass(frozen=True, slots=True)
class GridSpec:
    """The grid every frame of a window lands on: what the frame cache is
    keyed by, since a frame resampled onto another grid is another file."""

    zoom: int
    dlon: float
    dlat: float
    bbox: tuple[float, float, float, float] | None
    method: ResampleMethod

    @property
    def key(self) -> str:
        """A short stable id of the grid, for the cache directory name."""
        payload = json.dumps(
            {
                "zoom": self.zoom,
                "dlon": self.dlon,
                "dlat": self.dlat,
                "bbox": list(self.bbox) if self.bbox else None,
                "method": self.method,
            },
            sort_keys=True,
        )
        return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:10]

    def to_json(self) -> dict[str, object]:
        return {
            "zoom": self.zoom,
            "dlon": self.dlon,
            "dlat": self.dlat,
            "bbox": list(self.bbox) if self.bbox else None,
            "method": self.method,
        }


class WindowFrame:
    """One analysis of a window: its listing entry, its grid, and the cache
    file it was read from or written to (``None`` without a cache).

    A frame either holds its grid or, fetched with ``hold_grids=False``,
    only its cache file; :attr:`grid` (and :meth:`load`) then reads the file
    on every access, so a caller streaming a long window keeps one frame in
    memory at a time. ``listed`` is false for a frame the listing no longer
    names, taken from the cache (:func:`cached_history_times`).
    """

    __slots__ = ("_grid", "listed", "path", "target")

    def __init__(
        self,
        target: TargetTime,
        grid: LatLonGrid | None = None,
        path: Path | None = None,
        *,
        listed: bool = True,
    ) -> None:
        if grid is None and path is None:
            raise ValueError("a window frame needs its grid or a cache file to load it from")
        self.target = target
        self._grid = grid
        self.path = path
        self.listed = listed

    @property
    def validtime(self) -> str:
        return self.target.validtime

    @property
    def held(self) -> bool:
        """Whether the grid is in memory rather than loaded on access."""
        return self._grid is not None

    @property
    def grid(self) -> LatLonGrid:
        return self.load()

    def load(self) -> LatLonGrid:
        """The frame's grid: the one held, or else read from the cache file."""
        if self._grid is not None:
            return self._grid
        assert self.path is not None
        return read_levels(self.path)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, WindowFrame):
            return NotImplemented
        return (self.target, self.path, self.listed) == (other.target, other.path, other.listed)

    def __repr__(self) -> str:
        return (
            f"WindowFrame(target={self.target!r}, path={self.path!r}, "
            f"listed={self.listed}, held={self.held})"
        )


def window_target_times(
    entries: list[TargetTime],
    start: dt.datetime,
    hours: int,
    element: str = DEFAULT_ELEMENT,
) -> list[TargetTime]:
    """The analyses of a window, oldest first: every listing entry carrying
    ``element`` whose ``basetime`` (equal to its ``validtime``, an analysis)
    lies in ``[start, start + hours]``. Forecast entries are skipped."""
    if hours < 1:
        raise ValueError("a window must be at least an hour long")
    start = parse_start(start)
    end = start + dt.timedelta(hours=hours)
    chosen = {
        entry.validtime: entry
        for entry in entries
        if entry.has_element(element)
        and not entry.is_forecast
        and start <= entry.validtime_dt <= end
    }
    return [chosen[key] for key in sorted(chosen)]


def cached_history_times(
    entries: list[TargetTime],
    start: dt.datetime,
    hours: int,
    element: str = DEFAULT_ELEMENT,
) -> list[str]:
    """The analysis times of a window older than the listing, oldest first:
    every five-minute mark in ``[start, start + hours]`` before the oldest
    analysis the listing names for ``element``. These are the slots only a
    frame cache can still fill. Slots the listing spans but skips are not
    among them, so a window the listing covers is the listing's alone; an
    empty listing anchors nothing and gives none."""
    if hours < 1:
        raise ValueError("a window must be at least an hour long")
    analyses = [
        entry.validtime_dt
        for entry in entries
        if entry.has_element(element) and not entry.is_forecast
    ]
    if not analyses:
        return []
    start = parse_start(start)
    end = min(start + dt.timedelta(hours=hours), min(analyses) - ANALYSIS_INTERVAL)
    # The first mark at or after start: a full stamp may fall between marks.
    epoch = dt.datetime(1970, 1, 1, tzinfo=dt.UTC)
    step = ANALYSIS_INTERVAL.total_seconds()
    offset = (start - epoch).total_seconds() % step
    slot = start + dt.timedelta(seconds=(step - offset) % step)
    slots: list[str] = []
    while slot <= end:
        slots.append(format_time(slot))
        slot += ANALYSIS_INTERVAL
    return slots


def _frame_path(frames_dir: Path, spec: GridSpec, validtime: str, element: str) -> Path:
    return frames_dir / spec.key / f"{element}_{validtime}.nc"


def _write_grid_record(frames_dir: Path, spec: GridSpec) -> None:
    record = frames_dir / spec.key / "grid.json"
    if not record.exists():
        record.parent.mkdir(parents=True, exist_ok=True)
        record.write_text(json.dumps(spec.to_json(), indent=2) + "\n", encoding="utf-8")


def fetch_window(
    start: str | dt.datetime,
    hours: int,
    *,
    zoom: int = 8,
    step: float | tuple[float, float] | None = None,
    bbox: tuple[float, float, float, float] | None = None,
    method: ResampleMethod = "nearest",
    frames_dir: str | Path | None = None,
    element: str = DEFAULT_ELEMENT,
    concurrency: int = DEFAULT_CONCURRENCY,
    cache_dir: str | Path | None = None,
    client: JmaTileClient | None = None,
    progress: Callable[[int, int], None] | None = None,
    cached_history: bool = True,
    hold_grids: bool = True,
) -> tuple[list[WindowFrame], GridSpec]:
    """Fetch every analysis of a window onto one grid.

    Args:
        start: the window's first hour (``YYYYMMDDHH``, a JMA stamp, or a
            datetime).
        hours: the window's length; analyses through ``start + hours`` are
            taken, inclusive.
        zoom: tile zoom level, one of :data:`~jma_radar.constants.VALID_ZOOMS`.
        step: output grid spacing in degrees, one number for a square grid
            or ``(dlon, dlat)``; the zoom's native spacing by default.
        bbox: optional ``(west, south, east, north)`` subset.
        method: ``nearest`` or ``max`` (:data:`~jma_radar.mosaic.ResampleMethod`).
        frames_dir: directory to cache one file per frame in; a frame
            already there is read rather than fetched.
        element: tile element id, ``hrpns`` by default.
        concurrency: parallel tile downloads.
        cache_dir: optional raw tile cache handed to the client.
        client: an existing client to reuse.
        progress: optional ``(done, total)`` callback over the window's
            frames (a frame served from the cache counts as done at once).
        cached_history: with ``frames_dir``, also take the window's
            five-minute slots older than the listing from the cache, where
            their file exists (:func:`cached_history_times`); a slot without
            one is a gap. Their tiles are never fetched: the listing alone
            says which times the server holds. A window the listing covers
            is unchanged by it.
        hold_grids: keep every frame's grid in memory. ``False`` keeps only
            the cache file of each frame that has one (a frame fetched is
            written and dropped; a cached one is not read at all), so a long
            window costs a frame at a time; :meth:`WindowFrame.load` reads
            it back. Without ``frames_dir`` the grids are held regardless.

    Returns:
        The frames, oldest first, and the grid they are on. An empty list
        means neither the listing nor the cache holds an analysis in the
        window.
    """
    check_zoom(zoom)
    if step is None:
        dlon, dlat = grid_steps(zoom)
    elif isinstance(step, (int, float)):
        dlon = dlat = float(step)
    else:
        dlon, dlat = (float(step[0]), float(step[1]))
    if dlon <= 0 or dlat <= 0:
        raise ValueError(f"grid step must be positive, got {(dlon, dlat)}")
    spec = GridSpec(zoom=zoom, dlon=dlon, dlat=dlat, bbox=bbox, method=method)
    cache = Path(frames_dir).expanduser() if frames_dir is not None else None
    first_hour = parse_start(start)

    owned = client is None
    active = client or JmaTileClient(concurrency=concurrency, cache_dir=cache_dir)
    try:
        listed = active.fetch_target_times("N1")
        targets = window_target_times(listed, first_hour, hours, element=element)
        history: list[str] = []
        if cache is not None and cached_history:
            history = [
                validtime
                for validtime in cached_history_times(listed, first_hour, hours, element=element)
                if _frame_path(cache, spec, validtime, element).is_file()
            ]
        logger.info(
            "window %s +%d h: %d of %d listed analyses, %d older ones from the frame cache",
            start,
            hours,
            len(targets),
            len(listed),
            len(history),
        )
        total = len(history) + len(targets)
        frames: list[WindowFrame] = []
        for validtime in history:
            assert cache is not None
            cached = _frame_path(cache, spec, validtime, element)
            logger.debug("frame %s from cache %s (older than the listing)", validtime, cached)
            frames.append(
                WindowFrame(
                    TargetTime(validtime, validtime, (element,)),
                    read_levels(cached) if hold_grids else None,
                    cached,
                    listed=False,
                )
            )
            if progress is not None:
                progress(len(frames), total)

        tile_range = domain_tile_range(zoom)
        for target in targets:
            path = (
                _frame_path(cache, spec, target.validtime, element) if cache is not None else None
            )
            grid: LatLonGrid | None
            if path is not None and path.is_file():
                logger.debug("frame %s from cache %s", target.validtime, path)
                grid = read_levels(path) if hold_grids else None
            else:
                tiles = active.fetch_tiles(
                    target.basetime, target.validtime, tile_range, element=element
                )
                mosaic = assemble_mosaic(tiles, tile_range)
                del tiles
                grid = to_latlon_grid(
                    mosaic, tile_range, bbox=bbox, dlon=dlon, dlat=dlat, method=method
                )
                del mosaic
                if path is not None:
                    assert cache is not None
                    _write_grid_record(cache, spec)
                    dataset = to_dataset(
                        grid,
                        basetime=target.basetime,
                        validtime=target.validtime,
                        zoom=zoom,
                        element=element,
                    )
                    dataset.attrs["resampling"] = method
                    write_netcdf(dataset, path)
                    del dataset
                    if not hold_grids:
                        grid = None
            frames.append(WindowFrame(target, grid, path))
            if progress is not None:
                progress(len(frames), total)
        return frames, spec
    finally:
        if owned:
            active.close()
