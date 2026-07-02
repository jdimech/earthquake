"""Spherical-Earth geometry helpers.

All angular quantities are in degrees unless noted otherwise.

Why this module exists
----------------------
Locating an earthquake with stations hundreds to thousands of kilometres
away cannot be done on a flat map: travel times depend on the *geocentric
angle* (great-circle arc) between hypocentre and station, and rays dive
through a radially stratified sphere.  Two curvature-related corrections
are applied here:

1. Distances and azimuths are computed on the sphere (great-circle
   formulae), never with plane approximations.
2. Geographic (geodetic) latitudes are first converted to *geocentric*
   latitudes, which is the coordinate the spherically symmetric ak135
   model expects.  The Earth's polar flattening moves mid-latitude
   points by up to ~0.19 deg (~21 km) -- far larger than the location
   accuracy we are after.
"""

from __future__ import annotations

import math

# WGS84 flattening
FLATTENING = 1.0 / 298.257223563
EARTH_RADIUS_KM = 6371.0

_GEOCENTRIC_FACTOR = (1.0 - FLATTENING) ** 2


def geographic_to_geocentric(lat_deg: float) -> float:
    """Convert geographic (geodetic) latitude to geocentric latitude.

    tan(phi_geocentric) = (1 - f)^2 tan(phi_geographic)
    """
    lat = math.radians(lat_deg)
    # Poles / equator are fixed points of the transformation.
    if abs(abs(lat_deg) - 90.0) < 1e-9 or abs(lat_deg) < 1e-12:
        return lat_deg
    return math.degrees(math.atan(_GEOCENTRIC_FACTOR * math.tan(lat)))


def wrap_longitude(lon_deg: float) -> float:
    """Normalise longitude to (-180, 180]."""
    lon = math.fmod(lon_deg + 180.0, 360.0)
    if lon <= 0.0:
        lon += 360.0
    return lon - 180.0


def gc_delta_azimuth(lat1: float, lon1: float, lat2: float, lon2: float,
                     geocentric: bool = True) -> tuple[float, float]:
    """Great-circle distance and azimuth from point 1 to point 2.

    Parameters are geographic latitudes/longitudes in degrees.  When
    ``geocentric`` is True (default) latitudes are converted to
    geocentric latitudes before the spherical formulae are applied,
    which is the convention required by spherical travel-time models
    such as ak135.

    Returns
    -------
    (delta_deg, azimuth_deg)
        Geocentric angular distance and azimuth (clockwise from north,
        in [0, 360)) measured at point 1.
    """
    if geocentric:
        lat1 = geographic_to_geocentric(lat1)
        lat2 = geographic_to_geocentric(lat2)

    p1, p2 = math.radians(lat1), math.radians(lat2)
    dlon = math.radians(lon2 - lon1)  # trig functions handle any wrap

    cos_delta = (math.sin(p1) * math.sin(p2)
                 + math.cos(p1) * math.cos(p2) * math.cos(dlon))
    cos_delta = max(-1.0, min(1.0, cos_delta))
    delta = math.degrees(math.acos(cos_delta))

    az = math.degrees(math.atan2(
        math.sin(dlon) * math.cos(p2),
        math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dlon)))
    return delta, az % 360.0


def delta_partials(ev_lat: float, ev_lon: float, sta_lat: float, sta_lon: float
                   ) -> tuple[float, float, float, float]:
    """Partial derivatives of the geocentric distance w.r.t. the epicentre.

    Returns ``(delta_deg, azimuth_deg, ddelta_dlat, ddelta_dlon)`` where the
    partials are dimensionless (degrees of arc per degree of geographic
    latitude/longitude change of the *event*).

    On the sphere, moving the event by an infinitesimal arc towards
    azimuth ``az`` changes the distance by ``-cos(az)`` per unit arc in
    the north direction and ``-sin(az)`` per unit arc in the east
    direction.  Converting geographic to geocentric latitude introduces
    the derivative of the latitude mapping; the east arc per degree of
    longitude carries the usual cos(latitude) metric factor.
    """
    delta, az = gc_delta_azimuth(ev_lat, ev_lon, sta_lat, sta_lon)

    az_rad = math.radians(az)
    lat_c = geographic_to_geocentric(ev_lat)

    # d(lat_geocentric)/d(lat_geographic)
    lat_g_rad = math.radians(ev_lat)
    lat_c_rad = math.radians(lat_c)
    dlatc_dlatg = (_GEOCENTRIC_FACTOR / math.cos(lat_g_rad) ** 2 *
                   math.cos(lat_c_rad) ** 2)

    ddelta_dlat = -math.cos(az_rad) * dlatc_dlatg
    ddelta_dlon = -math.sin(az_rad) * math.cos(lat_c_rad)
    return delta, az, ddelta_dlat, ddelta_dlon
