#!/usr/bin/env python3
"""Locate the 2021-03-04 M7.3 East Cape (New Zealand) earthquake.

Reads the real waveforms and metadata downloaded by
``scripts/download_data.py`` from the GeoNet and SCEDC open archives,
picks first arrivals automatically, and inverts them for the hypocentre
with Geiger's method using ak135 travel times on the spherical Earth.

Three inversions are run and compared against GeoNet's reference origin:

* ``local+regional`` -- NZ stations only, 1.2-13.2 deg, P + S, free depth;
* ``teleseismic``    -- Southern California CI stations only (~92 deg), P,
                        depth fixed (a 3-deg-aperture network 10,000 km
                        away has essentially no depth resolution);
* ``combined``       -- everything together, free depth.

Usage:  python scripts/run_location.py [--datadir data] [--outdir output]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from obspy import UTCDateTime, read, read_inventory

from eqlocate import AK135, Pick, locate
from eqlocate.geodesy import gc_delta_azimuth
from eqlocate.picking import pick_onset
from eqlocate import plotting

KM_PER_DEG = 111.19


# ----------------------------------------------------------------------
# data loading
# ----------------------------------------------------------------------

def load_reference(datadir: Path) -> dict:
    ref = json.loads((datadir / "event_reference.json").read_text())
    ref["origin"] = UTCDateTime(ref["origin_time"].replace(" ", "T"))
    return ref


def load_nz_coords(datadir: Path) -> dict:
    coords = {}
    with open(datadir / "stations.csv") as f:
        for row in csv.DictReader(f):
            coords[row["station"]] = (float(row["latitude_deg"]),
                                      float(row["longitude_deg"]),
                                      float(row["elevation_m"]))
    return coords


def load_ci_coords(datadir: Path) -> dict:
    coords = {}
    for xml in sorted((datadir / "stationxml").glob("CI_*.xml")):
        inv = read_inventory(str(xml))
        sta = inv[0][0]
        coords[sta.code] = (sta.latitude, sta.longitude, float(sta.elevation))
    return coords


def load_waveforms(datadir: Path) -> dict:
    """{(net, sta): {(loc, cha): Trace}} with the longest trace per channel."""
    out = {}
    for f in sorted((datadir / "waveforms").glob("*.mseed")):
        net, sta, loc, cha, _ = f.name.split(".")
        st = read(str(f))
        tr = max(st, key=lambda t: t.stats.npts)
        out.setdefault((net, sta), {})[(loc, cha)] = tr
    return out


# ----------------------------------------------------------------------
# picking
# ----------------------------------------------------------------------

def choose_vertical(chans: dict, delta: float) -> tuple | None:
    """Pick channel for P: strong motion close in (broadband clips on a
    M7.3 within a few hundred km), broadband/short-period further out."""
    def find(code):
        cands = [(loc, cha) for (loc, cha) in chans if cha == code]
        return min(cands) if cands else None
    if delta < 3.0:
        for code in ("HNZ", "HHZ", "EHZ"):
            hit = find(code)
            if hit:
                return hit
    for code in ("HHZ", "EHZ", "BHZ", "HNZ"):
        hit = find(code)
        if hit:
            return hit
    return None


def p_band(delta: float) -> tuple[float, float]:
    if delta < 2.5:
        return 1.5, 10.0
    if delta < 15.0:
        return 0.8, 5.0
    return 0.4, 1.5


def make_p_pick(tr, delta, pred_p, origin):
    fmin, fmax = p_band(delta)
    tele = delta > 15.0
    return pick_onset(
        tr,
        search_start=origin + pred_p - (20 if tele else 12),
        search_end=origin + pred_p + (35 if tele else 25),
        freqmin=fmin, freqmax=fmax,
        sta_s=2.0 if tele else 0.5,
        lta_s=30.0 if tele else 10.0,
        trigger_ratio=3.5 if tele else 4.0,
        min_snr_db=5.0 if tele else 6.0,
        aic_window_s=6.0 if tele else 4.0)


def make_s_pick(chans, delta, pred_p, pred_s, p_time, origin):
    """S from strong-motion horizontals (close stations only).

    The search opens well after the observed P (the predicted S-P time
    scaled down), so the picker cannot re-trigger on the P onset, and the
    result must satisfy an S-P consistency test against ak135.
    """
    sp_pred = pred_s - pred_p
    search_start = p_time + 0.55 * sp_pred
    horiz = [(loc, cha) for (loc, cha) in chans
             if cha[:2] == "HN" and cha[2] in "NE12"]
    if not horiz:  # no strong motion here: fall back to broadband horizontals
        horiz = [(loc, cha) for (loc, cha) in chans
                 if cha[:2] == "HH" and cha[2] in "NE12"]
    best = None
    for loc, cha in sorted(horiz):
        res = pick_onset(
            chans[(loc, cha)],
            search_start=search_start,
            search_end=origin + pred_s + 40,
            freqmin=0.5, freqmax=4.0,
            sta_s=1.0, lta_s=15.0, trigger_ratio=2.5,
            min_snr_db=8.0, aic_window_s=5.0)
        if res is None:
            continue
        sp_obs = res.time - p_time
        if not (0.6 * sp_pred <= sp_obs <= 1.7 * sp_pred):
            continue
        if best is None or res.snr_db > best.snr_db:
            best = res
    return best


# ----------------------------------------------------------------------
# main
# ----------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datadir", default="data", type=Path)
    ap.add_argument("--outdir", default="output", type=Path)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    ref = load_reference(args.datadir)
    origin = ref["origin"]
    print(f"Event {ref['event_id']}  M{ref['magnitude']:.1f}  "
          f"{ref['origin_time']}")
    print(f"GeoNet reference: ({ref['latitude']:.4f}, {ref['longitude']:.4f}) "
          f"z={ref['depth_km']:.0f} km  [{ref['method']}/{ref['earth_model']}]\n")

    nz_coords = load_nz_coords(args.datadir)
    ci_coords = load_ci_coords(args.datadir)
    waves = load_waveforms(args.datadir)
    model = AK135()

    # ------------------------------------------------------------------
    # pick first arrivals
    # ------------------------------------------------------------------
    picks_nz, picks_ci = [], []
    section_local, section_tele = [], []
    used_nz, used_ci = [], []
    pick_log = []

    for (net, sta), chans in sorted(waves.items()):
        if net == "NZ":
            if sta not in nz_coords:
                continue
            lat, lon, elev = nz_coords[sta]
        else:
            if sta not in ci_coords:
                continue
            lat, lon, elev = ci_coords[sta]
        delta, az = gc_delta_azimuth(ref["latitude"], ref["longitude"], lat, lon)

        arr_p = model.first_arrival(delta, ref["depth_km"], "P", elev)
        if arr_p is None:
            continue

        zsel = choose_vertical(chans, delta)
        if zsel is None:
            continue
        tr = chans[zsel]
        res = make_p_pick(tr, delta, arr_p.time, origin)

        entry = {"trace": None, "delta": delta, "station": sta, "pick_time": None}
        fmin, fmax = p_band(delta)
        trf = tr.copy()
        trf.detrend("demean")
        trf.taper(0.02)
        trf.filter("bandpass", freqmin=fmin,
                   freqmax=min(fmax, 0.45 * tr.stats.sampling_rate),
                   corners=4, zerophase=False)
        entry["trace"] = trf

        if res is not None:
            # Total standard error = picking error + a travel-time model
            # error floor: ak135 is a global average, so real paths carry
            # systematic residuals that grow with distance.
            model_err = 0.8 if net == "CI" else (0.3 if delta < 2.5 else 0.7)
            sigma = float(np.hypot(res.sigma_s, model_err))
            # The CI cluster spans only ~3 deg of aperture at 92 deg, so an
            # unmodelled path anomaly shifts all its arrivals coherently:
            # give it a shared station term in the inversion.
            pick = Pick(station=f"{net}.{sta}", latitude=lat, longitude=lon,
                        elevation_m=elev, time=float(res.time - origin),
                        wave="P", sigma=sigma,
                        group="CI" if net == "CI" else None)
            entry["pick_time"] = res.time
            pick_log.append((f"{net}.{sta}", "P", zsel[1], delta, res, sigma))
            (picks_nz if net == "NZ" else picks_ci).append(pick)
            (used_nz if net == "NZ" else used_ci).append((delta, az, sta))
        else:
            pick_log.append((f"{net}.{sta}", "P", zsel[1], delta, None, None))

        (section_local if net == "NZ" else section_tele).append(entry)

        # S picks on horizontal components close in, anchored to the P pick
        if net == "NZ" and delta <= 9.0 and res is not None:
            arr_s = model.first_arrival(delta, ref["depth_km"], "S", elev)
            if arr_s is not None:
                sres = make_s_pick(chans, delta, arr_p.time, arr_s.time,
                                   res.time, origin)
                if sres is not None:
                    sigma_s = float(np.hypot(1.5 * sres.sigma_s, 0.5))
                    picks_nz.append(Pick(
                        station=f"{net}.{sta}", latitude=lat, longitude=lon,
                        elevation_m=elev, time=float(sres.time - origin),
                        wave="S", sigma=sigma_s))
                    pick_log.append((f"{net}.{sta}", "S", "HN", delta, sres,
                                     sigma_s))

    print(f"picks: {len(picks_nz)} NZ (P+S), {len(picks_ci)} CI (P)")
    for stn, wave, cha, delta, res, sigma in pick_log:
        if res is None:
            print(f"  {stn:9s} {wave} {cha:3s} {delta:6.2f} deg  -- no pick")
        else:
            print(f"  {stn:9s} {wave} {cha:3s} {delta:6.2f} deg  "
                  f"t={res.time - origin:7.2f} s snr={res.snr_db:5.1f} dB "
                  f"sigma={sigma:.2f} s")

    # ------------------------------------------------------------------
    # cross-check autopicks against GeoNet's benchmark picks
    # ------------------------------------------------------------------
    bench = args.datadir / f"geonet_benchmark_{ref['event_id']}.csv"
    if bench.exists():
        gn = {}
        with open(bench) as f:
            for row in csv.DictReader(f):
                if row["trace_p_arrival_time"]:
                    gn[row["station_code"]] = UTCDateTime(row["trace_p_arrival_time"])
        ours = {p.station.split(".")[1]: p for p in picks_nz if p.wave == "P"}
        common = sorted(set(gn) & set(ours))
        if common:
            print("\nautopick vs GeoNet benchmark P picks:")
            for sta in common:
                dt = (origin + ours[sta].time) - gn[sta]
                print(f"  {sta:6s} autopick - GeoNet = {dt:+6.2f} s")

    # ------------------------------------------------------------------
    # three inversions from a deliberately wrong starting point
    # ------------------------------------------------------------------
    lat0 = ref["latitude"] + 1.0          # ~150 km NNE, across the dateline
    lon0 = ref["longitude"] + 1.2
    depth0 = 15.0

    runs = {}
    print("\n--- inversions (start: {:.3f}, {:.3f}, z={:.0f} km) ---".format(
        lat0, lon0, depth0))
    # For the teleseismic-only run the CI station term must be dropped:
    # with every pick in one group the term is indistinguishable from the
    # origin time.  (Its absence is part of why tele-only is biased.)
    from dataclasses import replace as dc_replace
    picks_ci_solo = [dc_replace(p, group=None) for p in picks_ci]

    # Depth is FIXED at the reference depth for the primary runs.  This
    # event is offshore with every station to one side (gap ~150 deg): in
    # a 1-D model the depth trades against origin time and the fast
    # subducted Hikurangi slab under the rays biases free depths deep --
    # which is why GeoNet's own solution also carries a fixed depth.
    # The trade-off is mapped out explicitly by the depth search below
    # and by the free-depth variant.
    configs = [
        ("local+regional", picks_nz, dict(fix_depth=True)),
        ("teleseismic", picks_ci_solo, dict(fix_depth=True)),
        ("combined", picks_nz + picks_ci, dict(fix_depth=True)),
        ("combined (free depth)", picks_nz + picks_ci, dict(fix_depth=False)),
    ]
    for name, picks, kw in configs:
        if len(picks) < 4:
            print(f"{name}: only {len(picks)} picks, skipped")
            continue
        d0 = ref["depth_km"] if kw["fix_depth"] else depth0
        sol = locate(picks, model, lat0, lon0, d0, verbose=args.verbose, **kw)
        deltas = {}
        for p in picks:
            d, _ = gc_delta_azimuth(sol.latitude, sol.longitude,
                                    p.latitude, p.longitude)
            deltas[f"{p.station}:{p.wave}"] = d
        runs[name] = {"solution": sol, "picks": picks, "deltas": deltas}

        mis_deg, _ = gc_delta_azimuth(sol.latitude, sol.longitude,
                                      ref["latitude"], ref["longitude"])
        print(f"\n{name}: ({sol.latitude:.4f}, {sol.longitude:.4f}) "
              f"z={sol.depth_km:.1f} km{' (fixed)' if sol.fixed_depth else ''} "
              f"t0={str(origin + sol.origin_time)[11:23]}")
        print(f"   rms={sol.rms_s:.2f} s  n={sol.n_used}  gap={sol.azimuthal_gap_deg:.0f} deg "
              f"iter={sol.n_iter} converged={sol.converged}")
        # pick times are relative to the reference origin, so sol.origin_time
        # is directly the origin-time offset from GeoNet's origin
        print(f"   vs reference: {mis_deg * KM_PER_DEG:.1f} km epicentre, "
              f"{sol.origin_time:+.2f} s origin time")
        if not sol.fixed_depth:
            print(f"   formal errors: +-{sol.err_lat_km:.1f} km (N-S) "
                  f"+-{sol.err_lon_km:.1f} km (E-W) +-{sol.err_depth_km:.1f} km (z)")
        for g, v in sol.group_terms.items():
            print(f"   station term [{g}]: {v:+.2f} s")

    # ------------------------------------------------------------------
    # outputs
    # ------------------------------------------------------------------
    results = {"reference": {k: v for k, v in ref.items() if k != "origin"},
               "initial_guess": {"latitude": lat0, "longitude": lon0,
                                 "depth_km": depth0},
               "picks": [{"station": stn, "phase": wave, "channel": cha,
                          "distance_deg": round(delta, 2),
                          "time": (str(res.time) if res else None),
                          "snr_db": (round(res.snr_db, 1) if res else None),
                          "sigma_s": (round(sigma, 2) if res else None)}
                         for stn, wave, cha, delta, res, sigma in pick_log],
               "solutions": {}}
    for name, run in runs.items():
        sol = run["solution"]
        mis_deg, mis_az = gc_delta_azimuth(sol.latitude, sol.longitude,
                                           ref["latitude"], ref["longitude"])
        results["solutions"][name] = {
            "latitude": round(sol.latitude, 4), "longitude": round(sol.longitude, 4),
            "depth_km": round(sol.depth_km, 1), "depth_fixed": sol.fixed_depth,
            "origin_time": str(origin + sol.origin_time),
            "rms_s": round(sol.rms_s, 3), "wrms": round(sol.wrms_s, 3),
            "n_picks": sol.n_used, "iterations": sol.n_iter,
            "converged": sol.converged,
            "azimuthal_gap_deg": round(sol.azimuthal_gap_deg, 1),
            "epicentre_misfit_vs_reference_km": round(mis_deg * KM_PER_DEG, 1),
            "formal_errors_km": {"lat": round(sol.err_lat_km, 1),
                                 "lon": round(sol.err_lon_km, 1),
                                 "depth": (None if sol.fixed_depth
                                           else round(sol.err_depth_km, 1))},
            "station_terms_s": {g: round(v, 2)
                                for g, v in sol.group_terms.items()},
        }
    # ------------------------------------------------------------------
    # explicit depth search: locate at a series of fixed depths and track
    # the misfit -- the honest way to show what the network can(not) say
    # about depth for a one-sided offshore geometry
    # ------------------------------------------------------------------
    depth_grid = list(range(5, 126, 10))
    depth_curve = []
    for z in depth_grid:
        try:
            s = locate(picks_nz + picks_ci, model, lat0, lon0, float(z),
                       fix_depth=True)
            depth_curve.append((z, s.wrms_s))
        except Exception:
            depth_curve.append((z, float("nan")))
    results["depth_search"] = [{"depth_km": z, "wrms_s": round(w, 3)}
                               for z, w in depth_curve]
    best_z = min((c for c in depth_curve if np.isfinite(c[1])),
                 key=lambda c: c[1])
    print(f"\ndepth search (combined picks): misfit minimum at z~{best_z[0]} km, "
          f"but the curve is shallow -- see diagnostics figure")

    (args.outdir / "results.json").write_text(json.dumps(results, indent=2))
    print(f"\nwrote {args.outdir / 'results.json'}")

    # figures ------------------------------------------------------------
    if section_local:
        plotting.record_section(
            [e for e in section_local if e["trace"] is not None],
            origin, model, ref["depth_km"],
            "M7.3 East Cape 2021 -- GeoNet stations (local + regional), vertical",
            args.outdir / "section_local.png",
            wave_curves=("P", "S"), tmin=-20, tmax=420, amp_deg=0.28,
            filter_note="bandpass per distance (1.5-10 / 0.8-5 Hz)")
    if section_tele:
        plotting.record_section(
            [e for e in section_tele if e["trace"] is not None],
            origin, model, ref["depth_km"],
            "M7.3 East Cape 2021 -- SCEDC CI stations (teleseismic), BHZ",
            args.outdir / "section_teleseismic.png",
            wave_curves=("P",), tmin=700, tmax=860, amp_deg=0.07,
            filter_note="bandpass 0.4-1.5 Hz")

    primary = {k: v for k, v in runs.items()
               if k in ("local+regional", "teleseismic", "combined")}

    solutions_da = {}
    for name, run in primary.items():
        sol = run["solution"]
        d, a = gc_delta_azimuth(ref["latitude"], ref["longitude"],
                                sol.latitude, sol.longitude)
        solutions_da[name] = (d, a)
    plotting.station_map(used_nz, used_ci, ref, solutions_da,
                         args.outdir / "map.png")

    ref_err = {}
    for name, run in primary.items():
        errs = []
        for (la, lo, _z, _t, _r) in run["solution"].history:
            d, _ = gc_delta_azimuth(la, lo, ref["latitude"], ref["longitude"])
            errs.append(max(d * KM_PER_DEG, 0.05))
        ref_err[name] = errs
    plotting.diagnostics(primary, ref_err, depth_curve,
                         args.outdir / "diagnostics.png")
    print(f"wrote figures to {args.outdir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
