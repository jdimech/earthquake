"""eqlocate -- earthquake location with the ak135 spherical-Earth model.

Locates hypocentres from arrival-time picks by Geiger's method, with
travel times computed in the spherically symmetric ak135 velocity model
(via ObsPy's TauP), great-circle geometry, and geographic-to-geocentric
latitude conversion, so stations from local (<2 deg) to teleseismic
(~90 deg) distances can be mixed in one inversion.
"""

from .ak135 import AK135
from .geiger import Pick, Solution, locate
from .picking import pick_onset, PickResult

__all__ = ["AK135", "Pick", "Solution", "locate", "pick_onset", "PickResult"]
