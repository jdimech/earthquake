# Earthquake location with ak135 on the spherical Earth

Locates an earthquake from **real, downloaded waveform data** recorded at
**local (1.2°), regional (2–13°) and teleseismic (~92°) distances**, using
first-arrival travel times from the **ak135** velocity model computed in
**spherical-Earth geometry** — i.e. the curvature of the Earth is fully
accounted for, both in the travel times (spherical ray tracing) and in the
source–receiver geometry (great-circle distances on geocentric coordinates).

The demonstration event is the **M7.3 East Cape earthquake of
2021-03-04 13:27:35 UTC** (GeoNet ID `2021p169083`), an offshore event at
the northern Hikurangi margin, New Zealand, right next to the antimeridian
(longitude ≈ 180°). It is located here with:

| network | archive | distances | phases |
|---|---|---|---|
| GeoNet NZ (incl. Raoul & Chatham Is.) | AWS Open Data `geonet-open-data` | 1.2° – 13.2° | P + S |
| SCEDC CI (Southern California) | AWS Open Data `scedc-pds` | 90.8° – 93.6° | P |

All data are anonymously downloadable public archives — no credentials or
FDSN web services needed. The reference origin, real station coordinates
and GeoNet's own arrival picks (used only for cross-checking) come from the
GeoNet **ML benchmark dataset** metadata that ships in the same bucket.

## Quick start

```bash
pip install -r requirements.txt

# 1. optional: re-download the raw data (already committed under data/)
python scripts/download_data.py

# 2. pick arrivals + locate + figures
python scripts/run_location.py

# 3. offline self-tests of the locator (synthetic ak135 arrivals)
python tests/test_locator_synthetic.py
```

`run_location.py` writes `output/results.json` and four figures
(`map.png`, `section_local.png`, `section_teleseismic.png`,
`diagnostics.png`).

## How it works

### 1. Data (`scripts/download_data.py`)

Day-long miniSEED files are fetched from the two S3 buckets, trimmed to
short windows around the event and stored under `data/waveforms/`
(29 NZ stations chosen for distance/azimuth coverage, 11 CI broadband
stations). Station coordinates come from the GeoNet benchmark metadata
(NZ, `data/stations.csv`) and SCEDC StationXML (CI). Within ~3° of this
M7.3, broadband channels clip, so strong-motion (HN) channels are used
close in.

### 2. Picking (`eqlocate/picking.py`)

A recursive STA/LTA detector proposes onsets inside a search window; each
candidate must have a quiet characteristic function ahead of it (rejecting
window-edge and coda triggers), and an AIC picker (Maeda, 1985) then
refines the onset. S waves are picked on horizontal components, with the
search window anchored **after** the observed P and an S–P consistency test
against ak135. Pick uncertainties scale with SNR and are combined with a
distance-dependent model-error floor. Autopicks agree with GeoNet's manual
benchmark picks to ≲0.3 s on the common stations.

### 3. Travel times: ak135, spherical Earth (`eqlocate/ak135.py`, `eqlocate/geodesy.py`)

* ak135 (Kennett, Engdahl & Buland 1995) is a spherically symmetric
  reference model; ObsPy's TauP solves the ray equations **in spherical
  geometry**, so times are correct from 0° to the core shadow — no
  flat-Earth approximation anywhere.
* Epicentral distances are **great-circle arcs**, with geographic
  latitudes first converted to **geocentric** latitudes (the Earth's
  flattening shifts mid-latitude points by up to ~0.19°, ~21 km — far
  larger than the location precision).
* First arrivals are the minimum over all candidate branches
  (`p/P/Pn/Pg/Pdiff/PKP…`), so crossovers (Pg→Pn→P→Pdiff) are handled
  automatically across the whole distance range.
* A station **elevation correction** (`h·cos i / v`) accounts for
  receivers above the model's surface.

### 4. Inversion: Geiger's method (`eqlocate/geiger.py`)

Damped iterative least squares for `m = (lat, lon, depth, t0)`:

* Partial derivatives on the sphere: `∂T/∂Δ` is the ray parameter returned
  by TauP (s/deg); `∂Δ/∂(lat,lon)` from the spherical triangle
  (−cos az, −sin az·cos φ) including the geocentric-latitude Jacobian;
  `∂T/∂h` by finite differences of the model.
* Levenberg–Marquardt damping with Marquardt (diagonal) scaling, step-size
  limits, and step acceptance on the **Huber loss**, whose IRLS weights
  also robustify against outlier picks (one is visible in the residual
  figure and is harmless).
* Longitudes are wrapped consistently — the event sits at 179.96°E and the
  inversion is started on the *other* side of the antimeridian.
* Optional **station-term groups**: all picks of a named group share one
  solved-for time constant (see below).

### 5. Results (`output/results.json`)

Starting from a deliberately wrong guess (~150 km away, wrong side of the
dateline, z = 15 km), against GeoNet's reference origin
(−37.405, 179.962, z = 33 km fixed, LOCSAT/iasp91):

| run | picks | epicentre misfit | note |
|---|---|---|---|
| local+regional (NZ) | 37 P+S | ~35 km | depth fixed at 33 km |
| teleseismic (CI only) | 11 P | ~1400 km | back-azimuth is right; range↔t0 trade-off is unconstrained |
| combined | 48 | ~34 km | CI cluster gets a station term (+9 s) |
| combined, free depth | 48 | ~10 km | drifts to z ≈ 105 km (see below) |

Numbers are reproduced by `run_location.py`; see `output/results.json`
for the exact values.

Three genuinely instructive geophysical effects appear:

1. **Teleseismic-only with a narrow-aperture array cannot range.** The CI
   stations span ~3° of aperture at 92°: they constrain the back azimuth
   essentially perfectly, but distance trades off against origin time and
   the solution slides along the great circle (the misfit stays ~0.5 s
   while the epicentre is 1400 km away). This is why real agencies either
   use globally distributed stations or depth phases. The combined run
   shows the cure: mixed distances pin everything down.

2. **The CI arrivals are systematically ≈9 s late** relative to ak135
   predictions through the NZ-constrained hypocentre. The waveforms show
   why: this event nucleated weakly — at 92° the first ~6 s of P are
   buried in microseism noise, and the picker (like any detector) finds
   the energetic onset; the remainder is slab/mantle path anomaly. Because
   the cluster is geographically tight the delay is coherent, and the
   inversion solves for one **source-specific station term** for the
   group — the standard treatment — so the cluster still contributes its
   azimuthal constraint without biasing the origin.

3. **Depth is not resolvable for this geometry.** The event is offshore;
   every station lies to one side (azimuthal gap ≈ 150° even with the CI
   cluster). The explicit depth search in `diagnostics.png` shows the
   weighted misfit varying by only ~0.14 s between 5 and 125 km depth,
   with a shallow minimum near 100 km — an artefact of the fast subducted
   Hikurangi slab under the one-sided ray paths, which a 1-D model cannot
   represent. GeoNet fixed this event's depth at 33 km for the same
   reason; the primary runs here do the same, and the free-depth variant
   is reported to document the trade-off.

## Figures

| file | content |
|---|---|
| `output/map.png` | stations and solutions, azimuthal-equidistant view about the epicentre |
| `output/section_local.png` | NZ record section (1.2–13.2°) with ak135 P and S curves and autopicks |
| `output/section_teleseismic.png` | CI record section (~92°) — note the picks ~6–9 s after the ak135 P line |
| `output/diagnostics.png` | residuals, histogram, convergence, and the fixed-depth misfit search |

## Layout

```
eqlocate/            the library
  geodesy.py         great circles, geocentric latitudes, distance partials
  ak135.py           cached first-arrival times/derivatives via ObsPy TauP
  picking.py         STA/LTA + AIC picker with QC
  geiger.py          damped robust Geiger inversion (+ station terms)
  plotting.py        figures
scripts/
  download_data.py   fetch + trim everything from the public S3 archives
  run_location.py    picking, the four inversions, depth search, figures
tests/
  test_locator_synthetic.py   offline self-consistency tests
data/                committed copy of the downloaded data (~16 MB)
output/              results.json + figures
```

## Data sources & references

* GeoNet Open Data (waveforms, benchmark metadata):
  `https://geonet-open-data.s3-ap-southeast-2.amazonaws.com` (GNS Science / EQC / LINZ, CC-BY)
* SCEDC Open Data (CI waveforms, StationXML):
  `https://scedc-pds.s3.us-west-2.amazonaws.com` (Caltech/USGS SCSN)
* Kennett, B.L.N., Engdahl, E.R. & Buland, R. (1995). Constraints on
  seismic velocities in the Earth from traveltimes. *GJI* 122, 108–124.
* Geiger, L. (1912). Probability method for the determination of
  earthquake epicenters from the arrival time only.
* Maeda, N. (1985). A method for reading and checking phase times in
  auto-processing system of seismic wave data. *Zisin* 38, 365–379.
