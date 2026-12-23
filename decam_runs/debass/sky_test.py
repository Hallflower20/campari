#!/usr/bin/env python
"""Does the package's sky mesh bias supernovae on large hosts? Real CCDs, mesh of the recipe against 256 px.

For supernovae on large bright hosts, one 15 s science exposure and one deep anchor each: the sky maps of the two meshes
are differenced at the supernova, and the difference is passed through the flux estimator of the scene model (PSF plus
a constant, uniform weights, 13 px). Prints one line per CCD; writes sky_test.csv in the development directory.
"""

import pathlib
import shutil
import tempfile

import numpy as np
import pandas as pd

from campari.decam import staging
from campari.decam import targets as tg

HERE = pathlib.Path(__file__).resolve().parent
OUT = pathlib.Path("/pscratch/sd/x/xhall/DESIRT/COSMOLOGY/smp/dev/debass")


def flux_error(patch, dx, dy, fwhm):
    """Flux a PSF-plus-constant fit within 13 px assigns to a sky difference (ADU)."""
    n = patch.shape[0] // 2
    yy, xx = np.mgrid[-n:n + 1, -n:n + 1]
    r2 = (xx - dx) ** 2 + (yy - dy) ** 2
    psf = np.exp(-r2 / 2 / (fwhm / 2.355) ** 2)
    psf /= psf.sum()
    use = r2 <= 13 ** 2
    dp = np.where(use, psf - psf[use].mean(), 0)
    return (dp * patch).sum() / (dp ** 2).sum()


def main():
    hosts = pd.read_csv(HERE / "hosts.csv", dtype={"name": str}).set_index("name")
    pairs = pd.read_csv(HERE / "pairs.csv.gz", dtype={"name": str, "proposal": str, "in_window": str})
    exposures = pd.read_csv(HERE / "exposures.csv", usecols=["expnum", "image_path", "dq_path"]).set_index("expnum")
    targets = tg.read_targets(HERE / "targets_sn.csv").set_index("name", drop=False)
    big = hosts[(hosts["host_re_px"].between(25, 110)) & (hosts["sb_r"] < 21.3) & (hosts["host_r"] > 11.5)]
    big = big.sort_values("host_re_px").iloc[np.linspace(0, len(big) - 1, 7).astype(int)]
    ok = pairs[(pairs["edge_px"] > 150) & (pairs["det"] != "S7") & (pairs["band"] == "r") & (pairs["FWHM"] < 6)]
    recipes = {0: staging.Recipe(), 256: staging.Recipe(sky_back_size=256)}
    config, rows = recipes[0].config(), []
    for h in big.itertuples():
        mine = ok[ok["name"] == h.Index]
        chosen = pd.concat([mine[(mine["in_window"] == "True") & (mine["exptime"] == 15)].head(1),
                            mine[(mine["in_window"] == "False") & (mine["exptime"] >= 60)].head(1)])
        for p in chosen.itertuples():
            work = pathlib.Path(tempfile.mkdtemp(prefix="skytest_"))
            try:
                image, stem = staging.link_exposure(*exposures.loc[p.expnum, ["image_path", "dq_path"]], work / "exp")
                sn = targets.loc[[h.Index]].reset_index(drop=True)
                _, ccds, _ = staging.find_ccds(image, sn, ())
                ext, detpos = next((c[0], c[1]) for c in ccds if c[1] == p.det)
                skies = {}
                with staging.programs_on_path():
                    for size, recipe in recipes.items():
                        pixels, sky, mask, header, _, info, _ = staging.calibrate_pixels(
                            image, stem, ext, detpos, work / str(size), config, recipe)
                        skies[size] = sky, info
                hit = tg.targets_on_ccd(header, pixels.shape, sn).iloc[0]
                ix, iy = int(round(hit["x"])), int(round(hit["y"]))
                cut = np.s_[iy - 16:iy + 17, ix - 16:ix + 17]
                delta = (skies[0][0] - skies[256][0])
                sigma = 1.4826 * np.median(np.abs(pixels[::7, ::7] - np.median(pixels[::7, ::7])))
                fwhm = skies[0][1]["SKYFWHM"]
                err = -flux_error(delta[cut], hit["x"] - ix, hit["y"] - iy, fwhm)
                rows.append(dict(name=h.Index, expnum=p.expnum, exptime=p.exptime, re_px=h.host_re_px, sb_r=h.sb_r,
                                 mesh=skies[0][1]["SKYBACK"], delta_sigma=delta[iy, ix] / sigma,
                                 delta_ccd_rms=np.std(delta[::16, ::16]) / sigma,
                                 host_adu=np.median(pixels[iy - 2:iy + 3, ix - 2:ix + 3]) / sigma,
                                 flux_err_sigma=err / (sigma * np.sqrt(4 * np.pi) * fwhm / 2.355)))
                print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
            finally:
                shutil.rmtree(work, ignore_errors=True)
    pd.DataFrame(rows).to_csv(OUT / "sky_test.csv", index=False)


if __name__ == "__main__":
    main()
