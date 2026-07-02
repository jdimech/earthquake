"""Figures for the location run (light mode, validated reference palette)."""

from __future__ import annotations

import math

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Reference palette (validated): categorical slots in fixed order.
C1_BLUE = "#2a78d6"     # slot 1
C2_AQUA = "#1baf7a"     # slot 2 (relief rule: direct labels)
C3_YELLOW = "#eda100"   # slot 3 (relief rule: direct labels)
C4_GREEN = "#008300"    # slot 4
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"


def style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "text.color": INK, "axes.labelcolor": INK2,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.edgecolor": BASELINE, "axes.linewidth": 0.8,
        "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.grid": True, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False,
        "font.size": 10, "axes.titlesize": 11, "figure.titlesize": 13,
        "font.family": "sans-serif",
    })


def record_section(entries, origin, model, depth_km, title, out_png,
                   wave_curves=("P",), tmin=None, tmax=None, amp_deg=0.25,
                   filter_note=""):
    """Distance-vs-time record section with ak135 predicted curves and picks.

    ``entries`` is a list of dicts with keys: trace (filtered obspy Trace),
    delta (deg), station, pick_time (UTCDateTime or None).
    """
    style()
    fig, ax = plt.subplots(figsize=(9, 7))

    deltas = [e["delta"] for e in entries]
    dmin, dmax = min(deltas), max(deltas)
    pad = max(0.35, 0.06 * (dmax - dmin))

    for e in entries:
        tr = e["trace"]
        t = np.arange(tr.stats.npts) / tr.stats.sampling_rate \
            + (tr.stats.starttime - origin)
        sel = np.ones(len(t), bool)
        if tmin is not None:
            sel &= t >= tmin
        if tmax is not None:
            sel &= t <= tmax
        if not sel.any():
            continue
        x = t[sel]
        y = tr.data[sel].astype(float)
        y -= y.mean()
        peak = np.abs(y).max() or 1.0
        ax.plot(x, e["delta"] + amp_deg * y / peak, lw=0.5, color=INK2,
                alpha=0.85, zorder=2)
        ax.annotate(e["station"], xy=(x[0], e["delta"]), xytext=(-4, 0),
                    textcoords="offset points", ha="right", va="center",
                    fontsize=7.5, color=MUTED)
        if e.get("pick_time") is not None:
            px = e["pick_time"] - origin
            ax.plot([px, px], [e["delta"] - 1.6 * amp_deg, e["delta"] + 1.6 * amp_deg],
                    color=C1_BLUE, lw=1.8, zorder=4)

    # ak135 predicted first-arrival curves
    labels = {"P": "ak135 P", "S": "ak135 S"}
    colors = {"P": C2_AQUA, "S": C3_YELLOW}
    for wave in wave_curves:
        dd = np.linspace(max(dmin - pad, 0.05), dmax + pad, 140)
        tt = [model.first_arrival(d, depth_km, wave) for d in dd]
        tv = np.array([a.time if a else np.nan for a in tt])
        ax.plot(tv, dd, color=colors[wave], lw=2.0, alpha=0.9, zorder=3)
        k = int(0.8 * (len(dd) - 1))          # label inside the axes
        if np.isfinite(tv[k]):
            ax.annotate(labels[wave], xy=(tv[k], dd[k]), xytext=(8, -2),
                        textcoords="offset points", color=colors[wave],
                        fontsize=9, fontweight="bold")

    ax.plot([], [], color=C1_BLUE, lw=1.8, label="automatic pick")
    for wave in wave_curves:
        ax.plot([], [], color=colors[wave], lw=2.0, label=labels[wave])
    ax.legend(loc="lower right", frameon=False, fontsize=9)

    ax.set_xlabel(f"time after origin [s]{('   ' + filter_note) if filter_note else ''}")
    ax.set_ylabel("epicentral distance [deg]")
    ax.set_title(title)
    if tmin is not None or tmax is not None:
        ax.set_xlim(tmin, tmax)
    ax.set_ylim(dmin - pad, dmax + pad)
    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def station_map(nz, ci, reference, solutions, out_png):
    """Azimuthal-equidistant view centred on the reference epicentre.

    ``nz``/``ci``: lists of (delta_deg, azimuth_deg, station).
    ``solutions``: dict name -> (delta_deg, azimuth_deg) of located epicentres.
    """
    style()
    fig = plt.figure(figsize=(8.6, 8.6))
    ax = fig.add_subplot(projection="polar")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_facecolor(SURFACE)

    for delta, az, sta in nz:
        ax.plot(math.radians(az), delta, "^", ms=7, color=C1_BLUE, mec=SURFACE,
                mew=0.7, zorder=4)
    for delta, az, sta in ci:
        ax.plot(math.radians(az), delta, "^", ms=7, color=C2_AQUA, mec=SURFACE,
                mew=0.7, zorder=4)

    ax.plot(0, 0, "*", ms=20, color=C3_YELLOW, mec=INK, mew=0.8, zorder=6)
    ax.annotate("M7.3 East Cape (GeoNet ref.)", xy=(0, 0), xytext=(12, 10),
                textcoords="offset points", fontsize=9, color=INK)

    markers = ["o", "s", "D"]
    offsets = [(10, 14), (10, -20), (-80, 26)]
    for i, (name, (delta, az)) in enumerate(solutions.items()):
        ax.plot(math.radians(az), delta, markers[i % 3], ms=9, color=C4_GREEN,
                mec=SURFACE, mew=0.8, zorder=5)
        ax.annotate(name, xy=(math.radians(az), delta),
                    xytext=offsets[i % len(offsets)],
                    textcoords="offset points", fontsize=8.5, color=C4_GREEN,
                    fontweight="bold")

    # direct group labels (relief rule for aqua)
    if nz:
        d, a, _ = max(nz, key=lambda x: x[0])
        ax.annotate("GeoNet NZ stations\n(local + regional)", xy=(math.radians(a), d),
                    xytext=(10, -18), textcoords="offset points", fontsize=9,
                    color=C1_BLUE, fontweight="bold")
    if ci:
        d, a, _ = max(ci, key=lambda x: x[0])
        ax.annotate("SCEDC CI stations\n(teleseismic, ~92 deg)", xy=(math.radians(a), d),
                    xytext=(-95, 14), textcoords="offset points", fontsize=9,
                    color=C2_AQUA, fontweight="bold")

    ax.set_rmax(100)
    ax.set_rticks([20, 40, 60, 80, 100])
    ax.set_yticklabels(["20°", "40°", "60°", "80°", "100°"],
                       color=MUTED, fontsize=8)
    ax.grid(color=GRID, lw=0.8)
    ax.set_title("Stations used, azimuthal-equidistant projection about the epicentre",
                 pad=18)
    fig.savefig(out_png, dpi=160, bbox_inches="tight")
    plt.close(fig)


def diagnostics(runs, reference_km, depth_curve, out_png):
    """2x2 panel: residuals vs distance, residual histogram,
    epicentre-error convergence, fixed-depth misfit search.

    ``runs``: dict name -> {"picks": [...], "solution": Solution,
    "deltas": {station:phase -> delta}}.
    ``reference_km``: dict name -> list of per-iteration epicentre error [km].
    ``depth_curve``: list of (depth_km, wrms_s) from the depth search.
    """
    style()
    order = list(runs.keys())
    colors = {n: c for n, c in zip(order, [C1_BLUE, C2_AQUA, C3_YELLOW])}

    fig, axes = plt.subplots(2, 2, figsize=(11, 8.2))

    ax = axes[0, 0]
    combined = order[-1]
    sol = runs[combined]["solution"]
    for key, res in sol.residuals.items():
        delta = runs[combined]["deltas"].get(key)
        if delta is None:
            continue
        wave = key.split(":")[1]
        ax.plot(delta, res, "o" if wave == "P" else "s", ms=6,
                color=C1_BLUE if wave == "P" else C3_YELLOW,
                mec=SURFACE, mew=0.6)
    ax.axhline(0, color=BASELINE, lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("epicentral distance [deg]")
    ax.set_ylabel("travel-time residual [s]")
    ax.set_title(f"(a) residuals, {combined} solution")
    ax.plot([], [], "o", color=C1_BLUE, label="P")
    ax.plot([], [], "s", color=C3_YELLOW, label="S")
    ax.legend(frameon=False, fontsize=9)

    ax = axes[0, 1]
    res_all = [r for r in runs[combined]["solution"].residuals.values()]
    bins = np.arange(-2.0, 2.01, 0.2)
    ax.hist(np.clip(res_all, -2, 2), bins=bins, color=C1_BLUE, edgecolor=SURFACE)
    ax.set_xlabel("residual [s]")
    ax.set_ylabel("count")
    ax.set_title(f"(b) residual histogram ({combined})")

    ax = axes[1, 0]
    for i, name in enumerate(order):
        err = reference_km[name]
        ax.plot(range(1, len(err) + 1), err, "-o", ms=4, lw=1.8,
                color=colors[name])
        ax.annotate(name, xy=(len(err), err[-1]), xytext=(6, 10 * i - 8),
                    textcoords="offset points", fontsize=9,
                    color=colors[name], fontweight="bold")
    ax.set_yscale("log")
    ax.set_xlabel("iteration")
    ax.set_ylabel("epicentre - reference distance [km]")
    ax.set_title("(c) convergence towards the GeoNet reference epicentre")

    ax = axes[1, 1]
    zz = [z for z, w in depth_curve if np.isfinite(w)]
    ww = [w for _, w in depth_curve if np.isfinite(w)]
    ax.plot(zz, ww, "-o", ms=5, lw=1.8, color=C1_BLUE)
    ax.set_xlabel("fixed trial depth [km]")
    ax.set_ylabel("weighted rms misfit [s]")
    ax.set_title("(d) depth search: misfit vs fixed depth (combined picks)")

    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)
