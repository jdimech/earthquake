"""Self-consistency tests: recover a synthetic hypocentre from ak135 times.

These run offline (the ak135 tables ship with ObsPy) and exercise the
full inversion machinery, including the dateline-straddling geometry of
the real event in this repository.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from eqlocate import AK135, Pick, locate
from eqlocate.geodesy import gc_delta_azimuth, wrap_longitude

MODEL = AK135()

# A mix of local, regional and teleseismic observers around a source
# near the dateline (like the East Cape event).
TRUE = dict(lat=-37.40, lon=179.90, depth=30.0, t0=3.7)

STATIONS = [
    # (name, lat, lon, elev_m) -- local through teleseismic, mixed azimuths
    ("LOC1", -37.60, 178.50, 100.0),
    ("LOC2", -38.20, 178.90, 300.0),
    ("LOC3", -36.60, -179.40, 0.0),
    ("REG1", -39.50, 176.90, 400.0),
    ("REG2", -41.30, 174.80, 50.0),
    ("REG3", -35.00, 173.90, 90.0),
    ("REG4", -44.00, 171.00, 30.0),
    ("REG5", -29.25, -177.93, 69.0),
    ("TEL1", 34.15, -118.17, 250.0),
    ("TEL2", 35.80, -117.60, 700.0),
    ("TEL3", 33.00, -116.30, 1200.0),
]


def synthetic_picks(rng, noise_s=0.05, s_waves=True):
    picks = []
    for name, la, lo, el in STATIONS:
        delta, _ = gc_delta_azimuth(TRUE["lat"], TRUE["lon"], la, lo)
        arr = MODEL.first_arrival(delta, TRUE["depth"], "P", el)
        picks.append(Pick(station=name, latitude=la, longitude=lo,
                          elevation_m=el,
                          time=TRUE["t0"] + arr.time + rng.normal(0, noise_s),
                          wave="P", sigma=max(noise_s, 0.05)))
        if s_waves and delta < 5.0:
            arr_s = MODEL.first_arrival(delta, TRUE["depth"], "S", el)
            if arr_s:
                picks.append(Pick(station=name, latitude=la, longitude=lo,
                                  elevation_m=el,
                                  time=TRUE["t0"] + arr_s.time
                                  + rng.normal(0, 2 * noise_s),
                                  wave="S", sigma=max(2 * noise_s, 0.1)))
    return picks


def test_recovers_synthetic_hypocentre():
    rng = np.random.default_rng(42)
    picks = synthetic_picks(rng)
    sol = locate(picks, MODEL, lat0=TRUE["lat"] + 1.0,
                 lon0=wrap_longitude(TRUE["lon"] + 1.5), depth0=10.0)
    mis_deg, _ = gc_delta_azimuth(sol.latitude, sol.longitude,
                                  TRUE["lat"], TRUE["lon"])
    assert mis_deg * 111.19 < 5.0, f"epicentre off by {mis_deg*111.19:.1f} km"
    assert abs(sol.depth_km - TRUE["depth"]) < 10.0
    assert abs(sol.origin_time - TRUE["t0"]) < 0.5
    assert sol.converged


def test_dateline_wrap():
    """Start on the other side of the dateline; solution must wrap cleanly."""
    rng = np.random.default_rng(1)
    picks = synthetic_picks(rng)
    sol = locate(picks, MODEL, lat0=TRUE["lat"] - 0.8, lon0=-178.6, depth0=40.0)
    assert -180.0 < sol.longitude <= 180.0
    mis_deg, _ = gc_delta_azimuth(sol.latitude, sol.longitude,
                                  TRUE["lat"], TRUE["lon"])
    assert mis_deg * 111.19 < 5.0


def test_outlier_resistance():
    """A grossly wrong pick must not drag the solution away."""
    rng = np.random.default_rng(7)
    picks = synthetic_picks(rng)
    picks[0] = Pick(station=picks[0].station, latitude=picks[0].latitude,
                    longitude=picks[0].longitude,
                    elevation_m=picks[0].elevation_m,
                    time=picks[0].time + 15.0, wave="P", sigma=picks[0].sigma)
    sol = locate(picks, MODEL, lat0=TRUE["lat"] + 0.7,
                 lon0=wrap_longitude(TRUE["lon"] + 0.7), depth0=20.0)
    mis_deg, _ = gc_delta_azimuth(sol.latitude, sol.longitude,
                                  TRUE["lat"], TRUE["lon"])
    assert mis_deg * 111.19 < 10.0, f"outlier captured: {mis_deg*111.19:.1f} km"


def test_fixed_depth_teleseismic_only():
    rng = np.random.default_rng(3)
    picks = [p for p in synthetic_picks(rng, s_waves=False)
             if p.station.startswith("TEL")]
    sol = locate(picks, MODEL, lat0=TRUE["lat"] + 1.0,
                 lon0=wrap_longitude(TRUE["lon"] + 1.0),
                 depth0=TRUE["depth"], fix_depth=True)
    assert sol.depth_km == TRUE["depth"]
    # A 3-deg-aperture P-only array 92 deg away constrains the back
    # azimuth tightly but trades range against origin time, so only the
    # azimuth is tested tightly and the range loosely.
    _, az_true = gc_delta_azimuth(34.3, -117.5, TRUE["lat"], TRUE["lon"])
    _, az_sol = gc_delta_azimuth(34.3, -117.5, sol.latitude, sol.longitude)
    az_err = abs((az_sol - az_true + 180.0) % 360.0 - 180.0)
    assert az_err < 1.0, f"back azimuth off by {az_err:.2f} deg"
    mis_deg, _ = gc_delta_azimuth(sol.latitude, sol.longitude,
                                  TRUE["lat"], TRUE["lon"])
    assert mis_deg < 8.0


if __name__ == "__main__":
    for fn in (test_recovers_synthetic_hypocentre, test_dateline_wrap,
               test_outlier_resistance, test_fixed_depth_teleseismic_only):
        print(f"{fn.__name__} ...", flush=True)
        fn()
        print("  ok")
    print("all tests passed")
