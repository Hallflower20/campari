#!/usr/bin/env python
"""Which grid extent, cutoff and spacing does the scene model need on DEBASS hosts? Simulated bundles, real hosts.

    sim_recipe.py [--hosts 12]

For supernovae spread over the distribution of host surface brightness (hosts.csv, host_neighbours.csv), the Legacy
Survey model of everything within 30 arcsec is drawn into synthetic stamps with the pipeline's own PSF renderer:
10 science epochs of 15 s and 10 anchors of 80 s with DEBASS-like seeing. Two fits per setting and host:
noiseless, whose flux at the supernova (true value 0) is the error of the scene model itself, and with sky noise, which
gives the fit error and the time. Results: sim_recipe.csv in the development directory on scratch, table on stdout.
"""

import argparse
import pathlib
import time

import numpy as np
import pandas as pd
from astropy.wcs import WCS
from build_hosts import elliptical_radius, sersic_sb

from campari.decam import runner
from campari.decam.image import parse_header_text
from campari.decam.psf import PSFHandle
from campari.decam.simulate import render_sources, simulate_stampset

HERE = pathlib.Path(__file__).resolve().parent
OUT = pathlib.Path("/pscratch/sd/x/xhall/DESIRT/COSMOLOGY/smp/dev/debass")
PIX, STEP, REACH = 0.263, 0.75, 48.0     # arcsec per px; host sampling and half extent, px
# (label, cutoff radius, cutout, grid width, spacing). campari trims a grid wider than the cutout
SETTINGS = [("DES r13 g33 s1.5", 13, 33, 33, 1.5), ("r13 g45 s1.5", 13, 45, 45, 1.5), ("r13 g57 s1.5", 13, 57, 57, 1.5),
            ("r13 g57 s1.25", 13, 57, 57, 1.25), ("r10 g51 s1.5", 10, 51, 51, 1.5), ("r18 g65 s1.5", 18, 65, 65, 1.5)]
STAMP = 65
SCIENCE = dict(n=10, sky_sigma=8.0, zp=28.2, fwhm=(3.4, 6.0))       # 15 s r band
ANCHOR = dict(n=10, sky_sigma=18.0, zp=30.0, fwhm=(3.2, 5.6))       # 80 s


def host_image_points(neighbours):
    """(east px, north px, FLUXCAL) of a fine point grid that samples all extended sources around a supernova."""
    axis = np.arange(-REACH, REACH + STEP / 2, STEP)
    east, north = (a.ravel() for a in np.meshgrid(axis, axis))
    flux = np.zeros(east.size)
    sub = (np.arange(3) - 1) / 3 * STEP
    for s in neighbours[(neighbours["n"] > 0) & (neighbours["SHAPE_R"] > 0) & (neighbours["FLUX_R"] > 0)].itertuples():
        for a in sub:
            for b in sub:
                r = elliptical_radius((east + a) * PIX - s.dx, (north + b) * PIX - s.dy, s.q, s.pa)
                flux += sersic_sb(np.maximum(r, 0.03), s.SHAPE_R, s.n, s.FLUX_R, s.q) / 9
    return east, north, flux * (STEP * PIX) ** 2 * 10 ** (0.4 * (27.5 - 22.5))


def make(points, seed=1):
    """Noiseless stampset and a copy with sky noise: science epochs at MJD 100+, anchors before."""
    parts = []
    for block, start in ((ANCHOR, 0.0), (SCIENCE, 100.0)):
        parts.append(simulate_stampset(mjds=start + np.arange(block["n"]), stamp_size=STAMP, fwhm_range=block["fwhm"],
                                       zp_mean=block["zp"], zp_spread=0.3, sky_sigma=block["sky_sigma"], n_masked=0,
                                       noiseless=True, seed=seed + int(start))[0])
    out = type(parts[0]).concatenate(parts)
    out.attrs = dict(parts[0].attrs)
    out.epochs["expnum"] = np.arange(len(out.epochs)) + 1
    east, north, flux = points
    ra0, dec0 = out.attrs["ra"], out.attrs["dec"]
    ra, dec = ra0 + east * PIX / 3600 / np.cos(np.radians(dec0)), dec0 + north * PIX / 3600
    images = out.image.astype(np.float64)
    for k, e in enumerate(out.epochs):
        x, y = WCS(parse_header_text(out.wcs[k])).all_world2pix(ra, dec, 0)
        handle = PSFHandle(out.psf_grid[k], float(e["psf_samp"]), float(e["psf_fwhm"]))
        images[k] += render_sources(handle, x - e["x0"], y - e["y0"], flux * 10 ** (0.4 * (e["zp"] - 27.5)), STAMP)
    out.image = images.astype(np.float32)
    noisy = out.select(np.ones(len(out), bool))
    noise = np.random.default_rng(seed).normal(size=images.shape) * out.epochs["sky_sigma"][:, None, None]
    noisy.image = (images + noise).astype(np.float32)
    return out, noisy


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--hosts", type=int, default=12)
    args = ap.parse_args()
    hosts = pd.read_csv(HERE / "hosts.csv").dropna(subset=["sb_r", "host_re_px"]).sort_values("sb_r")
    near = pd.read_csv(HERE / "host_neighbours.csv")
    targets = pd.read_csv(HERE / "targets_sn.csv").set_index("name")
    pick = hosts.iloc[np.linspace(0.04, 0.8, args.hosts) * (len(hosts) - 1)]
    rows = []
    for h in pick.itertuples():
        t, ls = targets.loc[h.name], near[near["name"] == h.name]
        ls = ls.assign(dx=(ls["RA"] - t["ra"]) * np.cos(np.radians(t["dec"])) * 3600, dy=(ls["DEC"] - t["dec"]) * 3600)
        points = host_image_points(ls)
        clean, noisy = make(points)
        for label, cutoff, cutout, grid, spacing in SETTINGS:
            base = "photometry.campari."
            over = {base + "cutout_size": cutout, base + "grid_options.cutoff": cutoff,
                    base + "grid_options.subsize": grid, base + "grid_options.spacing": spacing}
            t0 = time.time()
            a = runner.fit_stampset(clean, "r", 90, 200, overrides=over).table
            seconds = time.time() - t0
            b = runner.fit_stampset(noisy, "r", 90, 200, overrides=over).table
            a, b = a[a["IN_WINDOW"]], b[b["IN_WINDOW"]]
            slope = np.polyfit(a["FWHM"], a["FLUXCAL"], 1)[0]
            rows.append(dict(name=h.name, sb_r=h.sb_r, re_px=h.host_re_px, setting=label, bias_mean=a["FLUXCAL"].mean(),
                             bias_rms=a["FLUXCAL"].std(), slope_per_px=slope, err_fit=b["FLUXERR_FIT"].median(),
                             err_total=b["FLUXCALERR"].median(), seconds=seconds))
        print(h.name, flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "sim_recipe.csv", index=False)
    t["rms_over_err"] = t["bias_rms"] / t["err_total"]
    t["max_abs"] = t["bias_mean"].abs()
    pd.set_option("display.width", 220)
    for col in ("bias_mean", "bias_rms", "rms_over_err", "err_fit"):
        print(f"\n{col} (FLUXCAL)")
        print(t.pivot(index=["sb_r", "re_px", "name"], columns="setting", values=col)[[s[0] for s in SETTINGS]].round(3).to_string())
    print(t.groupby("setting")["seconds"].median().round(2).to_dict())


if __name__ == "__main__":
    main()
