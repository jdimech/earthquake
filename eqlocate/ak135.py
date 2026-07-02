"""First-arrival travel times and derivatives from the ak135 model.

The ak135 model (Kennett, Engdahl & Buland, 1995) is a spherically
symmetric, radially stratified reference Earth model.  ObsPy's TauP
implementation solves the ray equations in spherical geometry, so the
travel times used here fully account for the curvature of the Earth --
essential when the same inversion mixes stations at local (<2 deg) and
teleseismic (~90 deg) distances, where flat-Earth approximations break
down completely.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

from obspy.taup import TauPyModel

from .geodesy import EARTH_RADIUS_KM

# Everything that can be a first P (or first S) arrival from local to
# teleseismic range.  TauP names crustal legs with lowercase prefixes for
# upgoing rays from shallow sources.
P_PHASES = ("p", "P", "Pn", "Pg", "Pdiff", "PKP", "PKIKP")
S_PHASES = ("s", "S", "Sn", "Sg", "Sdiff", "SKS")

# ak135 uppermost-crust velocities, used for the station elevation
# correction (the model's free surface is at sea level).
V_SURFACE = {"P": 5.80, "S": 3.46}


@dataclass(frozen=True)
class Arrival:
    """First arrival of a phase group at one distance/depth."""
    time: float            # travel time [s]
    ray_param_s_deg: float  # dT/dDelta [s/deg]
    phase: str             # TauP phase name of the first arrival
    incident_angle: float  # angle from vertical at the receiver [deg]


class AK135:
    """Cached first-arrival travel-time and derivative evaluations."""

    #: finite-difference step for the depth derivative [km]
    DEPTH_STEP_KM = 1.0

    def __init__(self):
        self.model = TauPyModel(model="ak135")

    @lru_cache(maxsize=200_000)
    def _first(self, delta_deg: float, depth_km: float, wave: str) -> Arrival | None:
        phases = P_PHASES if wave == "P" else S_PHASES
        try:
            arrivals = self.model.get_travel_times(
                source_depth_in_km=depth_km,
                distance_in_degree=delta_deg,
                phase_list=list(phases))
        except Exception:
            return None
        if not arrivals:
            return None
        first = min(arrivals, key=lambda a: a.time)
        return Arrival(time=first.time,
                       ray_param_s_deg=first.ray_param_sec_degree,
                       phase=first.name,
                       incident_angle=first.incident_angle)

    def first_arrival(self, delta_deg: float, depth_km: float, wave: str = "P",
                      elevation_m: float = 0.0) -> Arrival | None:
        """First arrival, including a station elevation correction.

        The correction adds the extra (near-vertical) path from the
        model's surface up to the station: ``dt = h * cos(i) / v`` with
        ``i`` the incidence angle at the surface and ``v`` the ak135
        uppermost-crust velocity.  It is small (<~0.2 s) but systematic.
        """
        # Quantise inputs so the cache is effective during inversion.
        delta_q = round(max(delta_deg, 0.0), 4)
        depth_q = round(min(max(depth_km, 0.0), 750.0), 3)
        arr = self._first(delta_q, depth_q, wave)
        if arr is None or elevation_m == 0.0:
            return arr
        v = V_SURFACE[wave]
        dt = (elevation_m / 1000.0) * math.cos(math.radians(arr.incident_angle)) / v
        return Arrival(time=arr.time + dt,
                       ray_param_s_deg=arr.ray_param_s_deg,
                       phase=arr.phase,
                       incident_angle=arr.incident_angle)

    def dt_ddepth(self, delta_deg: float, depth_km: float, wave: str = "P",
                  elevation_m: float = 0.0) -> float | None:
        """dT/dh [s/km] by a centred finite difference (one-sided at h=0)."""
        h = self.DEPTH_STEP_KM
        lo = max(depth_km - h, 0.0)
        hi = depth_km + h
        a_lo = self.first_arrival(delta_deg, lo, wave, elevation_m)
        a_hi = self.first_arrival(delta_deg, hi, wave, elevation_m)
        if a_lo is None or a_hi is None:
            return None
        return (a_hi.time - a_lo.time) / (hi - lo)


def ray_param_s_per_km(ray_param_s_deg: float) -> float:
    """Convert a ray parameter from s/deg to s/km of surface arc."""
    return ray_param_s_deg * 180.0 / (math.pi * EARTH_RADIUS_KM)
