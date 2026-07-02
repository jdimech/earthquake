#!/usr/bin/env python3
"""Download real waveform + metadata for the 2021 M7.3 East Cape earthquake.

Everything comes from public, anonymously accessible AWS Open Data
buckets -- no credentials or FDSN web services required:

* GeoNet (New Zealand) open-data bucket ``geonet-open-data``:
  - day-long miniSEED for NZ stations at local/regional distances
    (0.3 - 13 deg from the epicentre),
  - the GeoNet ML benchmark dataset metadata CSV, from which we take
    the reference origin, real station coordinates, and GeoNet's own
    arrival picks for cross-checking.
* SCEDC (Southern California) open-data bucket ``scedc-pds``:
  - day-long BHZ miniSEED for CI broadband stations at teleseismic
    distances (~92 deg),
  - FDSN StationXML for their coordinates.

The script trims the day files to short windows around the event and
writes them under ``data/`` so the location step is reproducible without
network access.

Usage:  python scripts/download_data.py [--outdir data]
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

from obspy import UTCDateTime, read

GEONET = "https://geonet-open-data.s3-ap-southeast-2.amazonaws.com"
SCEDC = "https://scedc-pds.s3.us-west-2.amazonaws.com"

EVENT_ID = "2021p169083"          # GeoNet ID, M7.3 East Cape, 2021-03-04
EVENT_DAY = "2021.063"            # GeoNet day-directory (YYYY.DDD)
SCEDC_DAY = "2021_063"            # SCEDC day-directory (YYYY_DDD)
BENCHMARK_CSV = ("seismic-products/benchmark-dataset/event_dataset/metadata/"
                 "metadata_events_2021.csv")

# Nominal origin time used only to trim waveform windows (the reference
# origin proper is downloaded from the benchmark CSV below).
NOMINAL_OT = UTCDateTime("2021-03-04T13:27:35Z")

# NZ stations: local (<2 deg) through regional (up to ~13 deg), chosen for
# distance and azimuth coverage.  RIZ = Raoul Is., CTZ = Chatham Is.
NZ_STATIONS = [
    # < 2 deg
    "ECLS", "TDHS", "WMGZ", "MXZ", "PUZ", "TBAS", "HAZ", "RUGZ",
    # 2 - 4 deg
    "MWZ", "WIZ", "URZ", "KNZ", "RTZ", "BKZ", "PXZ",
    # 4 - 9 deg
    "BFZ", "TSZ", "NNZ", "KHZ", "ODZ", "CTZ", "RIZ",
    # 9 - 13.5 deg
    "LBZ", "JCZ", "TUZ", "MSZ", "WHZ", "DCZ", "PYZ",
]
# stations close enough that S is picked on horizontal components
NZ_WANT_HORIZONTALS_DEG = 9.0

# CI (Southern California) broadband stations, ~92 deg away.
CI_STATIONS = ["PASC", "ISA", "BAR", "MWC", "SBC", "SVD",
               "VTV", "DGR", "RPV", "TIN", "OSI"]

NZ_WINDOW = (-120.0, 620.0)       # s relative to origin time
CI_WINDOW = (620.0, 1000.0)       # covers P at ~92 deg (~780 s) + coda


def http_get(url: str, byte_range: tuple[int, int] | None = None,
             timeout: float = 120.0, attempts: int = 4) -> bytes:
    headers = {}
    if byte_range is not None:
        headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
    last_exc = None
    for attempt in range(attempts):
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:      # transient network hiccups: retry
            last_exc = e
            time.sleep(2 ** attempt)
    raise last_exc


def s3_list(bucket_url: str, prefix: str) -> list[tuple[str, int]]:
    """List (key, size) under a prefix (single page, up to 1000 keys)."""
    url = f"{bucket_url}/?list-type=2&prefix={urllib.request.quote(prefix)}"
    xml = http_get(url).decode()
    keys = re.findall(r"<Key>([^<]+)</Key>", xml)
    sizes = [int(s) for s in re.findall(r"<Size>(\d+)</Size>", xml)]
    return list(zip(keys, sizes))


def s3_size(bucket_url: str, key: str) -> int:
    req = urllib.request.Request(f"{bucket_url}/{key}", method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Length"])


# ----------------------------------------------------------------------
# GeoNet benchmark CSV: reference origin, picks, station coordinates
# ----------------------------------------------------------------------

def _first_row_time(url: str, offset: int) -> str | None:
    chunk = http_get(url, (offset, offset + 65536)).decode("utf-8", "replace")
    for ln in chunk.split("\n")[1:]:
        m = re.match(r"2021p\d+,[^,]*,[^,]*,(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})", ln)
        if m:
            return m.group(1)
    return None


def fetch_benchmark_rows(outdir: Path) -> dict:
    """Range-request the ~200 MB benchmark CSV to pull just our event's rows."""
    url = f"{GEONET}/{BENCHMARK_CSV}"
    size = s3_size(GEONET, BENCHMARK_CSV)
    header = http_get(url, (0, 8192)).decode().split("\n")[0].split(",")

    # binary search for the event day (rows are ordered by event id ~ time)
    target = str(NOMINAL_OT - 6 * 3600)[:19].replace("T", " ")
    lo, hi = 0, size - 100_000
    while hi - lo > 2_000_000:
        mid = (lo + hi) // 2
        t = _first_row_time(url, mid)
        if t is None or t >= target:
            hi = mid
        else:
            lo = mid

    # pull a slice that safely covers the event's rows
    slice_bytes = http_get(url, (lo, min(lo + 25_000_000, size - 1)))
    text = slice_bytes.decode("utf-8", "replace")
    text = text[text.index("\n") + 1:]

    target_rows = []
    for row in csv.reader(io.StringIO(text)):
        if len(row) == len(header) and row[0] == EVENT_ID:
            target_rows.append(row)
    if not target_rows:
        raise RuntimeError(f"event {EVENT_ID} not found in benchmark slice")

    rows_path = outdir / f"geonet_benchmark_{EVENT_ID}.csv"
    with open(rows_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(target_rows)

    d = dict(zip(header, target_rows[0]))
    reference = {
        "event_id": EVENT_ID,
        "agency": "GeoNet (NZ) benchmark dataset",
        "method": d["source_method"], "earth_model": d["source_earth_model"],
        "origin_time": d["source_origin_time"],
        "latitude": float(d["source_latitude_deg"]),
        "longitude": float(d["source_longitude_deg"]),
        "depth_km": float(d["source_depth_km"]),
        "magnitude": float(d["source_magnitude"]),
        "magnitude_type": d["source_magnitude_type"],
    }
    with open(outdir / "event_reference.json", "w") as f:
        json.dump(reference, f, indent=2)
    print(f"[meta] reference origin: {reference['origin_time']} "
          f"({reference['latitude']:.3f}, {reference['longitude']:.3f}) "
          f"z={reference['depth_km']:.0f} km M{reference['magnitude']:.1f}")
    print(f"[meta] {len(target_rows)} benchmark pick rows -> {rows_path.name}")
    return reference


# ----------------------------------------------------------------------
# Waveforms
# ----------------------------------------------------------------------

def _trim_and_save(raw: bytes, t0: UTCDateTime, t1: UTCDateTime, out: Path) -> bool:
    try:
        st = read(io.BytesIO(raw))
    except Exception as e:
        print(f"      unreadable miniSEED ({e})")
        return False
    st.trim(t0, t1)
    st = st.__class__([tr for tr in st if tr.stats.npts > 0])
    if not st:
        return False
    for tr in st:
        tr.data = (tr.data - int(round(float(tr.data.mean())))).astype("int32")
    st.write(str(out), format="MSEED", encoding="STEIM2")
    return True


def fetch_geonet_waveforms(outdir: Path, origin: UTCDateTime,
                           station_coords: dict[str, tuple[float, float, float]]):
    from eqlocate.geodesy import gc_delta_azimuth

    wdir = outdir / "waveforms"
    wdir.mkdir(parents=True, exist_ok=True)
    t0, t1 = origin + NZ_WINDOW[0], origin + NZ_WINDOW[1]

    for sta in NZ_STATIONS:
        prefix = f"waveforms/miniseed/2021/{EVENT_DAY}/{sta}.NZ/"
        listing = s3_list(GEONET, prefix)
        if not listing:
            print(f"[NZ] {sta}: no data on {EVENT_DAY}, skipped")
            continue
        chans = {}
        for key, _ in listing:
            m = re.search(rf"{EVENT_DAY}\.{sta}\.(\d\d)-([A-Z0-9]{{3}})\.NZ\.D$", key)
            if m:
                chans[(m.group(1), m.group(2))] = key

        want = []
        # vertical for the P pick: broadband, else short-period, else strong motion
        for loc, cha in sorted(chans):
            if cha in ("HHZ", "EHZ", "HNZ"):
                want.append((loc, cha))
        picked_z = next((lc for lc in want if lc[1] == "HHZ"),
                        next((lc for lc in want if lc[1] == "EHZ"),
                             next((lc for lc in want if lc[1] == "HNZ"), None)))
        if picked_z is None:
            print(f"[NZ] {sta}: no usable vertical channel, skipped")
            continue
        targets = [picked_z]

        # near stations: also horizontal channels for S picking (strong
        # motion preferred -- broadbands clip on a M7.3 close in -- with
        # broadband horizontals as the fallback further out)
        if sta in station_coords:
            la, lo, _ = station_coords[sta]
            delta, _ = gc_delta_azimuth(-37.405, 179.962, la, lo)
            if delta <= NZ_WANT_HORIZONTALS_DEG:
                have_hn = any(c.startswith("HN") for _, c in chans)
                pref = "HN" if have_hn else "HH"
                for loc, cha in sorted(chans):
                    if (cha.startswith(pref) and cha[2] in "NE12"
                            and (loc, cha) not in targets):
                        targets.append((loc, cha))
                if have_hn:
                    for loc, cha in sorted(chans):
                        if cha == "HNZ" and (loc, cha) not in targets:
                            targets.append((loc, cha))

        for loc, cha in targets:
            key = chans[(loc, cha)]
            out = wdir / f"NZ.{sta}.{loc}.{cha}.mseed"
            if out.exists():
                continue
            try:
                raw = http_get(f"{GEONET}/{key}", timeout=300)
            except Exception as e:
                print(f"[NZ] {sta} {loc}-{cha}: download failed ({e})")
                continue
            ok = _trim_and_save(raw, t0, t1, out)
            print(f"[NZ] {sta} {loc}-{cha}: {'ok' if ok else 'empty window'} "
                  f"({len(raw)//1024} KiB day file)")


def fetch_scedc_waveforms(outdir: Path, origin: UTCDateTime) -> None:
    wdir = outdir / "waveforms"
    xdir = outdir / "stationxml"
    wdir.mkdir(parents=True, exist_ok=True)
    xdir.mkdir(parents=True, exist_ok=True)
    t0, t1 = origin + CI_WINDOW[0], origin + CI_WINDOW[1]

    for sta in CI_STATIONS:
        # StationXML for coordinates (slimmed to station level: the full
        # response-level files are ~6 MB each and we only need coordinates)
        xml_out = xdir / f"CI_{sta}.xml"
        if not xml_out.exists():
            try:
                raw = http_get(f"{SCEDC}/FDSNstationXML/CI/CI_{sta}.xml")
                from obspy import read_inventory
                inv = read_inventory(io.BytesIO(raw))
                for net in inv:
                    for s in net:
                        s.channels = []
                inv.write(str(xml_out), format="STATIONXML")
            except Exception as e:
                print(f"[CI] {sta}: StationXML failed ({e}); station skipped")
                continue

        stem = f"CI{sta:_<5}BHZ"
        listing = s3_list(SCEDC, f"continuous_waveforms/2021/{SCEDC_DAY}/{stem}")
        # prefer location 00, then blank, then 10
        by_loc = {}
        for key, _ in listing:
            m = re.search(rf"{stem}(..)_\d{{7}}\.ms$", key)
            if m:
                by_loc[m.group(1)] = key
        key = next((by_loc[lc] for lc in ("00", "__", "10", "01") if lc in by_loc), None)
        if key is None:
            print(f"[CI] {sta}: no BHZ day file, skipped")
            continue
        loc = re.search(rf"{stem}(..)_", key).group(1).replace("_", "")
        out = wdir / f"CI.{sta}.{loc or '--'}.BHZ.mseed"
        if out.exists():
            continue
        try:
            raw = http_get(f"{SCEDC}/{key}", timeout=300)
        except Exception as e:
            print(f"[CI] {sta}: download failed ({e})")
            continue
        ok = _trim_and_save(raw, t0, t1, out)
        print(f"[CI] {sta} {loc or '--'}-BHZ: {'ok' if ok else 'empty window'} "
              f"({len(raw)//1024} KiB day file)")


def load_station_coords(outdir: Path) -> dict[str, tuple[float, float, float]]:
    coords = {}
    path = outdir / "stations.csv"
    if path.exists():
        with open(path) as f:
            for row in csv.DictReader(f):
                coords[row["station"]] = (float(row["latitude_deg"]),
                                          float(row["longitude_deg"]),
                                          float(row["elevation_m"]))
    return coords


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--outdir", default="data", type=Path)
    args = ap.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    reference = fetch_benchmark_rows(args.outdir)
    origin = UTCDateTime(reference["origin_time"].replace(" ", "T"))
    coords = load_station_coords(args.outdir)
    if not coords:
        print("note: data/stations.csv not found; horizontal-channel selection "
              "will fall back to verticals only", file=sys.stderr)

    fetch_geonet_waveforms(args.outdir, origin, coords)
    fetch_scedc_waveforms(args.outdir, origin)
    print("done.")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    raise SystemExit(main())
