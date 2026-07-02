"""Hypocentre inversion by Geiger's method on a spherical Earth.

The model vector is m = (latitude [deg], longitude [deg], depth [km],
origin time [s], optional station-group terms [s]).  Travel times
T(delta, h) and their derivatives come from the spherical ak135 model,
and the geometric partials d(delta)/d(lat, lon) are evaluated with the
spherical formulae in :mod:`eqlocate.geodesy` -- i.e. the linearised
problem itself is set up on the curved Earth, not on a plane.

The normal equations are solved as a damped (Levenberg-Marquardt) least
squares problem with iteratively reweighted residuals (Huber weights) so
a bad pick cannot capture the solution.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .ak135 import AK135
from .geodesy import delta_partials, wrap_longitude

KM_PER_DEG = 111.19


@dataclass
class Pick:
    station: str
    latitude: float          # geographic, deg
    longitude: float         # deg
    elevation_m: float
    time: float              # arrival time [s] relative to a common epoch
    wave: str = "P"          # "P" or "S"
    sigma: float = 0.5       # a-priori pick standard error [s]
    #: Optional station-term group.  All picks sharing a group name get one
    #: common time correction solved for alongside the hypocentre -- the
    #: standard treatment for a geographically tight station cluster with a
    #: coherent path anomaly (e.g. a narrow-aperture teleseismic network,
    #: where an unmodelled slab/mantle anomaly shifts every arrival alike).
    group: str | None = None


@dataclass
class Solution:
    latitude: float
    longitude: float
    depth_km: float
    origin_time: float       # seconds relative to the same epoch as the picks
    rms_s: float
    wrms_s: float
    n_used: int
    n_iter: int
    converged: bool
    fixed_depth: bool
    group_terms: dict = field(default_factory=dict)  # group -> solved term [s]
    # 1-sigma formal errors (from the a-posteriori covariance)
    err_lat_km: float = float("nan")
    err_lon_km: float = float("nan")
    err_depth_km: float = float("nan")
    err_time_s: float = float("nan")
    azimuthal_gap_deg: float = float("nan")
    residuals: dict = field(default_factory=dict)   # station:phase -> final residual [s]
    history: list = field(default_factory=list)     # (lat, lon, depth, t0, rms) per iteration


def _huber_weights(residuals: np.ndarray, sigmas: np.ndarray, c: float = 1.5) -> np.ndarray:
    """Huber weights on normalised residuals (1 inside c-sigma, tapering outside)."""
    z = np.abs(residuals / sigmas)
    w = np.ones_like(z)
    mask = z > c
    w[mask] = c / z[mask]
    return w


def _huber_loss(residuals: np.ndarray, sigmas: np.ndarray, c: float = 1.5) -> float:
    """Huber objective: quadratic inside c-sigma, linear outside.

    This (not a weighted rms) is the quantity the IRLS iteration actually
    minimises, so it is also the right accept/reject criterion for a
    trial step -- a weighted rms saturates once residuals are far outside
    the Huber corner and cannot tell a good step from a bad one.
    """
    z = np.abs(residuals / sigmas)
    return float(np.sum(np.where(z <= c, 0.5 * z ** 2, c * z - 0.5 * c * c)))


def _azimuthal_gap(azimuths_deg: list[float]) -> float:
    if len(azimuths_deg) < 2:
        return 360.0
    az = np.sort(np.mod(azimuths_deg, 360.0))
    gaps = np.diff(np.concatenate([az, az[:1] + 360.0]))
    return float(gaps.max())


def locate(picks: list[Pick],
           model: AK135,
           lat0: float, lon0: float, depth0: float, t0: float | None = None,
           fix_depth: bool = False,
           max_iter: int = 30,
           damping: float = 1e-3,
           verbose: bool = False) -> Solution:
    """Iterative damped least-squares hypocentre location.

    Parameters
    ----------
    picks
        Arrival-time picks.  Times (and the returned origin time) are in
        seconds relative to an arbitrary common epoch.  Picks carrying a
        ``group`` name share one solved-for station term; enough
        ungrouped picks must remain to pin down the origin time.
    lat0, lon0, depth0, t0
        Initial hypocentre guess.  If ``t0`` is None it is initialised
        from the median of (pick time - predicted travel time).
    fix_depth
        Keep the depth fixed at ``depth0`` (useful for teleseismic-only
        networks with no depth resolution).
    """
    groups = sorted({p.group for p in picks if p.group is not None})
    n_hypo = 3 if fix_depth else 4          # (lat, lon, [depth], t0)
    cols = n_hypo + len(groups)
    gidx = {g: n_hypo + i for i, g in enumerate(groups)}

    if len(picks) < cols:
        raise ValueError("not enough picks for the number of free parameters")
    if groups and sum(1 for p in picks if p.group is None) < 4:
        raise ValueError("station-term groups need >= 4 ungrouped picks to "
                         "separate the terms from the origin time")

    lat, lon, depth = float(lat0), float(lon0), float(depth0)
    terms = np.zeros(len(groups))

    def predictions(lat, lon, depth):
        """Rows of (pick, delta, az, arrival, ddelta_dlat, ddelta_dlon)."""
        rows = []
        for p in picks:
            delta, az, ddlat, ddlon = delta_partials(lat, lon, p.latitude, p.longitude)
            arr = model.first_arrival(delta, depth, p.wave, p.elevation_m)
            if arr is not None:
                rows.append((p, delta, az, arr, ddlat, ddlon))
        return rows

    def residual_vector(rows, t0, terms):
        return np.array([p.time - (t0 + arr.time
                                   + (terms[gidx[p.group] - n_hypo]
                                      if p.group is not None else 0.0))
                         for p, _, _, arr, _, _ in rows])

    def design_matrix(rows, depth):
        G = np.zeros((len(rows), cols))
        for i, (p, delta, az, arr, ddlat, ddlon) in enumerate(rows):
            dTddelta = arr.ray_param_s_deg              # s/deg
            G[i, 0] = dTddelta * ddlat                  # dT/dlat  [s/deg]
            G[i, 1] = dTddelta * ddlon                  # dT/dlon  [s/deg]
            if not fix_depth:
                dtdh = model.dt_ddepth(delta, depth, p.wave, p.elevation_m)
                G[i, 2] = dtdh if dtdh is not None else 0.0   # dT/dh [s/km]
            G[i, n_hypo - 1] = 1.0                      # dT/dt0
            if p.group is not None:
                G[i, gidx[p.group]] = 1.0               # dT/dterm_g
        return G

    # --- origin time initialisation -------------------------------------
    if t0 is None:
        rows = predictions(lat, lon, depth)
        if not rows:
            raise RuntimeError("no valid travel-time predictions at the initial guess")
        # ungrouped picks only, so an unknown group anomaly cannot bias t0
        base = [p.time - arr.time for p, _, _, arr, _, _ in rows if p.group is None]
        t0 = float(np.median(base if base else
                             [p.time - arr.time for p, _, _, arr, _, _ in rows]))
    t0 = float(t0)

    lam = damping
    prev_loss = None
    plateau = 0
    history = []
    converged = False
    n_iter = 0

    coslat = lambda la: max(math.cos(math.radians(la)), 0.05)

    for n_iter in range(1, max_iter + 1):
        rows = predictions(lat, lon, depth)
        if len(rows) < cols:
            raise RuntimeError("too many picks lost their travel-time branch")

        res = residual_vector(rows, t0, terms)
        sig = np.array([p.sigma for p, *_ in rows])
        w = _huber_weights(res, sig) / sig    # robust / a-priori sigma
        G = design_matrix(rows, depth)

        loss = _huber_loss(res, sig)
        rms = float(np.sqrt(np.mean(res ** 2)))
        history.append((lat, lon, depth, t0, rms))
        if verbose:
            tstr = " ".join(f"{g}={v:+.2f}" for g, v in zip(groups, terms))
            print(f"  iter {n_iter:2d}: lat={lat:9.4f} lon={lon:9.4f} "
                  f"z={depth:6.1f} km t0={t0:8.3f} s rms={rms:6.3f} s {tstr}")

        # Column scaling for a well-conditioned system (degrees -> km-ish).
        scale = np.ones(cols)
        scale[0] = 1.0 / KM_PER_DEG
        scale[1] = 1.0 / (KM_PER_DEG * coslat(lat))
        Gs = (G * w[:, None]) / scale[None, :]
        d = res * w

        # Levenberg-Marquardt with Marquardt scaling: damping proportional
        # to each column's own magnitude, so weak parameters (t0, depth,
        # group terms) are not crushed by the strong epicentre columns.
        GtG = Gs.T @ Gs
        dg = np.diag(GtG).copy()
        dg[dg <= 0] = 1e-12
        A = GtG + lam * np.diag(dg)
        try:
            dm_s = np.linalg.solve(A, Gs.T @ d)
        except np.linalg.LinAlgError:
            lam *= 10.0
            continue
        dm = dm_s / scale

        # Step-size limits keep the linearisation honest.
        max_deg = 3.0
        dm[0] = np.clip(dm[0], -max_deg, max_deg)
        dm[1] = np.clip(dm[1], -max_deg / coslat(lat), max_deg / coslat(lat))
        if not fix_depth:
            dm[2] = np.clip(dm[2], -100.0, 100.0)

        lat_new = float(np.clip(lat + dm[0], -89.9, 89.9))
        lon_new = wrap_longitude(lon + dm[1])
        depth_new = depth if fix_depth else float(np.clip(depth + dm[2], 0.0, 700.0))
        t0_new = t0 + dm[n_hypo - 1]
        terms_new = terms + dm[n_hypo:]

        # Accept / reject the step on the Huber objective (adapt damping).
        rows_new = predictions(lat_new, lon_new, depth_new)
        if rows_new:
            res_new = residual_vector(rows_new, t0_new, terms_new)
            sig_new = np.array([p.sigma for p, *_ in rows_new])
            loss_new = _huber_loss(res_new, sig_new)
        else:
            loss_new = float("inf")

        if loss_new <= loss or not math.isfinite(loss):
            lat, lon, depth, t0, terms = lat_new, lon_new, depth_new, t0_new, terms_new
            lam = max(lam / 3.0, 1e-6)
            step_km = math.hypot(dm[0] * KM_PER_DEG,
                                 dm[1] * KM_PER_DEG * coslat(lat))
            dz = 0.0 if fix_depth else abs(dm[2])
            rel_change = (abs(prev_loss - loss_new) / max(loss_new, 1e-9)
                          if prev_loss is not None else float("inf"))
            # A loss plateau over several iterations also counts as
            # converged: an ill-conditioned geometry (e.g. teleseismic-only)
            # can wander along a trade-off valley with tiny misfit changes.
            plateau = plateau + 1 if rel_change < 1e-5 else 0
            if (step_km < 0.05 and dz < 0.1 and rel_change < 1e-4) or plateau >= 3:
                converged = True
                prev_loss = loss_new
                break
            prev_loss = loss_new
        else:
            lam *= 10.0
            if lam > 1e6:
                break

    # --- final statistics -------------------------------------------------
    rows = predictions(lat, lon, depth)
    res = residual_vector(rows, t0, terms)
    sig = np.array([p.sigma for p, *_ in rows])
    w = _huber_weights(res, sig) / sig
    rms = float(np.sqrt(np.mean(res ** 2)))
    w_rob = _huber_weights(res, sig)
    wrms = float(np.sqrt(np.sum((w_rob * res / sig) ** 2) / np.sum(w_rob ** 2 / sig ** 2)))
    history.append((lat, lon, depth, t0, rms))
    G = design_matrix(rows, depth)

    err = [float("nan")] * 4
    if len(rows) - cols > 0:
        try:
            Gw = G * w[:, None]
            cov = np.linalg.inv(Gw.T @ Gw) * max(wrms, 0.1) ** 2
            e = np.sqrt(np.abs(np.diag(cov)))
            err[0] = e[0] * KM_PER_DEG                      # deg -> km
            err[1] = e[1] * KM_PER_DEG * coslat(lat)        # deg -> km
            if not fix_depth:
                err[2] = e[2]
            err[3] = e[n_hypo - 1]
        except np.linalg.LinAlgError:
            pass

    residuals = {f"{p.station}:{p.wave}": float(r)
                 for (p, *_), r in zip(rows, res)}
    gap = _azimuthal_gap([az for _, _, az, _, _, _ in rows])

    return Solution(latitude=lat, longitude=wrap_longitude(lon), depth_km=depth,
                    origin_time=t0, rms_s=rms, wrms_s=wrms, n_used=len(rows),
                    n_iter=n_iter, converged=converged, fixed_depth=fix_depth,
                    group_terms={g: float(v) for g, v in zip(groups, terms)},
                    err_lat_km=err[0], err_lon_km=err[1],
                    err_depth_km=err[2], err_time_s=err[3],
                    azimuthal_gap_deg=gap, residuals=residuals, history=history)
