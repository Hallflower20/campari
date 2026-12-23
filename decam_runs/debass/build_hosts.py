#!/usr/bin/env python
"""Catalogue description of the host and neighbours of every DEBASS supernova, and how the sky mesh treats them.

    E=/global/cfs/cdirs/desicollab/users/xhall/envs/campari-decam
    CALIBRATION_ROOT=/global/cfs/cdirs/desicollab/users/xhall/CATALOGS $E/bin/python -s build_hosts.py

Reads targets_sn.csv. Writes next to this script:
  hosts.csv             one row per supernova: chosen host, its shape, model surface brightness at the supernova,
                        and the simulated effect of the package's sky mesh on that galaxy
  host_neighbours.csv   Legacy Survey DR11 sources within 30 arcsec of the supernovae

The host is the extended source with the smallest separation in units of its elliptical half-light radius along the
direction to the supernova, among sources within 120 arcsec; d_dlr > 4 is reported as hostless. No redshift is read.
"""

import os
import pathlib

import numpy as np
import pandas as pd
from decam_cosmology.calibration.catalogs import read_cone
from decam_cosmology.pixels import sky as ps
from scipy.ndimage import gaussian_filter

OUT = pathlib.Path(__file__).resolve().parent
LS = pathlib.Path(os.environ["CALIBRATION_ROOT"]) / "LSDR11/ls_dr11_south"
PIX = 0.263
SERSIC_N = {"EXP": 1.0, "REX": 1.0, "DEV": 4.0}
CONE = 120.0                         # arcsec
SB_BANDS = "GRIZ"
HALF = 320                           # px, half width of the simulated image
FWHM_PX = 4.0                        # typical DEBASS seeing for the mesh simulation
SKY_R = 20.9                         # r mag arcsec^-2, dark-to-grey sky of the simulation
DEPTHS = {"15s": 15.0, "100s": 100.0}
ZP_1S = 25.3                         # r magnitude of 1 e-/s (DECam, airmass about 1.2)


def b_n(n):
    return 2 * n - 1 / 3 + 0.009876 / n


def sersic_sb(r_ell, r_half, n, flux, q):
    """Surface brightness (flux per arcsec^2) at elliptical radius r_ell (arcsec, along the major axis)."""
    from scipy.special import gamma

    b = b_n(n)
    norm = 2 * np.pi * n * np.exp(b) * b ** (-2 * n) * gamma(2 * n) * q * r_half ** 2
    return flux / norm * np.exp(-b * ((np.asarray(r_ell) / r_half) ** (1 / n) - 1))


def shapes(ls):
    """Adds n, q and PA (degrees east of north) from the tractor ellipticity components."""
    kind = ls["TYPE"].astype(str).str.strip()
    e = np.minimum(np.hypot(ls["SHAPE_E1"], ls["SHAPE_E2"]), 0.95)
    n = kind.map(SERSIC_N).astype(float)
    n = np.where(kind == "SER", np.clip(ls["SERSIC"], 0.5, 6.0), n)
    return ls.assign(TYPE=kind, n=n, q=(1 - e) / (1 + e), pa=np.degrees(0.5 * np.arctan2(ls["SHAPE_E2"], ls["SHAPE_E1"])))


def elliptical_radius(dx, dy, q, pa):
    """Radius along the major axis of the ellipse through (dx east, dy north)."""
    t = np.radians(pa)
    major, minor = dx * np.sin(t) + dy * np.cos(t), dx * np.cos(t) - dy * np.sin(t)
    return np.hypot(major, minor / q)


def scene(ls, half, band="R"):
    """Model image (nanomaggies per pixel) of all extended sources, centred on the supernova."""
    y, x = np.mgrid[-half:half + 1, -half:half + 1] * PIX
    image = np.zeros(x.shape)
    flux = ls["FLUX_" + band]
    matter = (flux > 0) & ((flux > 2) | (ls["sep"] < 15))     # r < 21.7, or close to the supernova
    for s in ls[(ls["n"] > 0) & (ls["SHAPE_R"] > 0) & matter].itertuples():
        r = elliptical_radius(x - s.dx, y - s.dy, s.q, s.pa)
        image += sersic_sb(np.maximum(r, 0.13), s.SHAPE_R, s.n, getattr(s, "FLUX_" + band), s.q) * PIX ** 2
    return gaussian_filter(image, FWHM_PX / 2.355)


def mesh_effect(image, exptime, rng, n_phase=6):
    """What the package's sky step removes at the supernova for one galaxy image, at several mesh positions.

    Returns the mean galaxy light absorbed at the supernova (fraction of the local surface brightness, and in sky
    sigma), and the rms over mesh positions of the point-source flux error it leaves after a constant is fitted
    within 13 px, expressed as a magnitude-equivalent flux (nanomaggies).
    """
    to_e = 10 ** (0.4 * (ZP_1S - 22.5)) * exptime           # e- per nanomaggy
    sky_e = 10 ** (0.4 * (22.5 - SKY_R)) * PIX ** 2 * to_e
    sigma = np.sqrt(sky_e + 49.0)
    clean = image * to_e
    noisy = clean + rng.normal(0, 1, image.shape) * np.sqrt(sigma ** 2 + clean)
    # The package's object mask: 1.5 sigma per pixel after SExtractor's 3 x 3 filter, grown by 1.5 FWHM
    objects = ps.grow_mask(gaussian_filter(noisy, 0.85) > 1.5 * sigma, ps.GROW_FWHM * FWHM_PX)
    mesh = ps.back_size_for(FWHM_PX)
    c = image.shape[0] // 2
    yy, xx = np.mgrid[-14:15, -14:15]
    use = np.hypot(xx, yy) <= 13
    psf = np.exp(-(xx ** 2 + yy ** 2) / 2 / (FWHM_PX / 2.355) ** 2)
    psf /= psf.sum()
    dp = np.where(use, psf - psf[use].mean(), 0)
    level, error = [], []
    for _ in range(n_phase):
        a, b = rng.integers(0, mesh, 2)
        crop = np.s_[a:, b:]
        sky, _ = ps.sep_background(noisy[crop], objects[crop], back_size=mesh)
        patch = sky[c - a - 14:c - a + 15, c - b - 14:c - b + 15]
        level.append(patch[14, 14])
        error.append(-(dp * patch).sum() / (dp ** 2).sum())
    local = clean[c, c]
    return dict(absorbed_frac=np.mean(level) / local if local > 0 else np.nan, absorbed_sigma=np.mean(level) / sigma,
                absorbed_rms_sigma=np.std(level) / sigma, flux_err_njy=np.mean(error) / to_e * 3631.0,
                flux_rms_njy=np.std(error) / to_e * 3631.0, masked=bool(objects[c, c]))


def main():
    targets = pd.read_csv(OUT / "targets_sn.csv")
    cols = ["RA", "DEC", "TYPE", "SHAPE_R", "SHAPE_E1", "SHAPE_E2", "SERSIC", "MASKBITS", "REF_CAT", "NOBS_R",
            *[f"FLUX_{b}" for b in SB_BANDS]]
    rng = np.random.default_rng(20261223)
    rows, neighbours = [], []
    for t in targets.itertuples():
        if t.Index % 50 == 0:
            print(t.Index, flush=True)
        ls = read_cone(LS, cols, t.ra, t.dec, CONE / 3600, "RA", "DEC")
        row = dict(name=t.name, ls_rows=len(ls))
        rows.append(row)
        if not len(ls):
            continue
        ls = shapes(ls.reset_index(drop=True))
        ls = ls[ls["TYPE"] != "DUP"]
        dra = (ls["RA"] - t.ra + 180) % 360 - 180
        ls = ls.assign(dx=dra * np.cos(np.radians(t.dec)) * 3600, dy=(ls["DEC"] - t.dec) * 3600)
        ls["sep"] = np.hypot(ls["dx"], ls["dy"])
        extended = (ls["n"] > 0) & (ls["SHAPE_R"] > 0) & (ls["FLUX_R"] > 0)
        ls["d_dlr"] = np.where(extended, elliptical_radius(-ls["dx"], -ls["dy"], ls["q"], ls["pa"]) / ls["SHAPE_R"].where(
            extended, np.nan), np.nan)
        keep = ls[ls["sep"] <= 30].assign(name=t.name)
        neighbours.append(keep[["name", "RA", "DEC", "sep", "d_dlr", "TYPE", "SHAPE_R", "q", "pa", "n", "MASKBITS",
                                "REF_CAT", *[f"FLUX_{b}" for b in SB_BANDS]]])
        row["n_30as"] = len(keep)
        point = ls[(ls["TYPE"] == "PSF") & (ls["sep"] < 1.0)]
        row["psf_at_sn"] = len(point)                         # the catalogue may hold the supernova itself
        ext = ls[extended]
        if not len(ext):
            continue
        for band in SB_BANDS:
            use = ext[ext["FLUX_" + band] > 0]
            sb = sersic_sb(np.maximum(use["d_dlr"] * use["SHAPE_R"], 0.13), use["SHAPE_R"], use["n"], use["FLUX_" + band],
                           use["q"]).sum()
            row["sb_" + band.lower()] = 22.5 - 2.5 * np.log10(sb) if sb > 0 else np.nan
        # Galaxies fainter than r = 21.5 with a tiny d_dlr are usually pieces of a larger one
        pick = ext[(ext["FLUX_R"] > 10 ** (0.4 * (22.5 - 21.5))) & (ext["d_dlr"] < 4)]
        pick = pick if len(pick) else ext
        h = pick.loc[pick["d_dlr"].idxmin()]
        row.update(host_ra=h["RA"], host_dec=h["DEC"], host_sep=h["sep"], host_d_dlr=h["d_dlr"], host_type=h["TYPE"],
                   host_r=22.5 - 2.5 * np.log10(h["FLUX_R"]), host_re_as=h["SHAPE_R"], host_re_px=h["SHAPE_R"] / PIX,
                   host_q=h["q"], host_n=h["n"], host_sga=str(h["REF_CAT"]).strip().startswith("L"),
                   host_maskbits=int(h["MASKBITS"]), hostless=bool(h["d_dlr"] > 4))
        image = scene(ls, HALF)
        inside = lambda k: image[HALF - k:HALF + 1 + k, HALF - k:HALF + 1 + k].sum()      # noqa: E731
        total = 10 ** (0.4 * (22.5 - row["host_r"]))
        row.update(light_33=inside(16) / total, light_65=inside(32) / total)
        # Radius along the major axis where the host drops to 27 mag/arcsec^2, and to 1 sigma of a 15 s pixel (24.0)
        r = np.geomspace(0.1, 300, 600)
        mu = 22.5 - 2.5 * np.log10(np.maximum(sersic_sb(r, h["SHAPE_R"], h["n"], h["FLUX_R"], h["q"]), 1e-30))
        for level, label in ((24.0, "r24_px"), (26.0, "r26_px")):
            above = r[mu < level]
            row[label] = above.max() / PIX if len(above) else 0.0
        for label, exptime in DEPTHS.items():
            row.update({f"{k}_{label}": v for k, v in mesh_effect(image, exptime, rng).items()})
    pd.DataFrame(rows).round(4).to_csv(OUT / "hosts.csv", index=False)
    pd.concat(neighbours).round(5).to_csv(OUT / "host_neighbours.csv", index=False)
    print(f"{len(rows)} supernovae, {sum(r['ls_rows'] > 0 for r in rows)} with Legacy Survey sources")


if __name__ == "__main__":
    main()
