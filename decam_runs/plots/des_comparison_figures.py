"""DES-comparison figures with SMP beside SFFT, on the identical epochs.

    python -s decam_runs/plots/des_comparison_figures.py --fits <dir> --windows <csv> --tag <tag> \
        --fields S1 C3 --label "<text>" --out <dir>

Two kinds of figure, and they are not equally faithful to the originals:

* ``*_breakdown_*``: drawn by the ORIGINAL function, ``_build_5yr_breakdown_figure``, imported from the script
  that made the published figure (``BREAKDOWN_SCRIPT``).  Only titles that name the ten-field sample are rewritten.
* ``*_photometry_*`` and ``*_colours_*``: a RE-DRAWING.  The originals were drawn by ``clean_status_figures`` and
  ``colour_status_figure`` of an earlier repository that this work may not read or import.  The layout here follows
  the published PNGs and their CSV tables; the numbers come from ``campari.decam.scoring``.  The band-scale fit of
  the colour figure is not reproduced.  ``--check-original`` compares these numbers, computed for SFFT on the full
  five-year table, with the published CSVs.

Only epoch-level fluxes are read, through the scorer's functions; no redshift, light-curve fit or distance.
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from decam_cosmology.blinding import assert_blind_columns  # noqa: E402

from campari.decam import scoring as sc  # noqa: E402

BREAKDOWN_SCRIPT = Path("/global/homes/x/xhall/.gemini/antigravity-cli/brain/2c07b26e-7e9c-4d02-b88d-17a34e2740ed/"
                        "scratch/measure_and_harmonize_des_5yr.py")
PUBLISHED = sc.DEFAULT_BENCHMARK.parent / "figures"

INK, INK2, BG = "#0b0b0b", "#52514e", "#fcfcfb"
# row colours as in the published figures
BAND_ROWS = (("griz", "all four bands", "#52514e"), ("g", "g band", "#0a820a"), ("r", "r band", "#e34948"),
             ("i", "i band", "#2a78d6"), ("z", "z band", "#6250d0"))
COLOUR_ROWS = (("g-r", "#2a78d6"), ("r-i", "#eb6834"), ("i-z", "#1baf7a"), ("g-i", "#7a50c0"), ("r-z", "#c8880a"))
NAMES = {"sfft": "SFFT", "smp": "SMP"}
MAG_EDGES = np.arange(19.0, 25.51, 0.5)
MIN_BIN_SNE = 10
YWIDE, YNARROW = 400.0, 25.0
HIST_STEP = 20.0


def des_mag(flux):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(flux > 0, sc.ZP_FLUXCAL - 2.5 * np.log10(flux), np.nan)


def style(ax):
    for spine in ax.spines.values():
        spine.set_visible(True)
    ax.grid(False)


def epoch_rows(bench, arrays, keep, cut):
    """One row per epoch passing the S/N cut: SNID, band, NIGHT, DES magnitude and each method's dm."""
    sel = keep & (bench["PRED_SNR"].to_numpy(float) > cut)
    out = bench.loc[sel, ["SNID", "band", "NIGHT"]].copy()
    out["mag"] = des_mag(bench["F_REF"].to_numpy(float))[sel]
    for name, (flux, _) in arrays.items():
        out[name] = sc._offsets(bench, flux)[sel]
    return out


def pair_rows(bench, arrays, keep, cut, a, b):
    """Same-night pairs of colour a-b, computed as ``scoring.score_colours`` does."""
    sel = keep & (bench["PRED_SNR"].to_numpy(float) > cut)
    key = bench.loc[sel, ["SNID", "NIGHT", "band"]]
    scale = sc.MMAG / bench["F_LOO"].to_numpy(float)
    e_ref = bench["E_REF_PRED"].to_numpy(float)
    f_ref, ref_err = bench["F_REF"].to_numpy(float), bench["E_REF"].to_numpy(float)

    def nightly(values, weight):
        t = key.assign(w=weight[sel], wv=(weight * values)[sel])
        t = t[np.isfinite(t["w"]) & np.isfinite(t["wv"])]
        g = t.groupby(["SNID", "NIGHT", "band"])[["w", "wv"]].sum()
        return (g["wv"] / g["w"]).unstack("band")

    columns = {}
    for name, (flux, err) in arrays.items():
        table = nightly(sc._offsets(bench, flux), (scale * np.hypot(err, e_ref)) ** -2.0)
        if a not in table or b not in table:
            return pd.DataFrame(columns=["SNID", "mag", *arrays])
        columns[name] = table[a] - table[b]
    ref = nightly(f_ref, ref_err**-2.0)
    out = pd.DataFrame(columns).dropna()
    ref = ref.reindex(out.index)
    out["mag"] = 0.5 * (des_mag(ref[a].to_numpy(float)) + des_mag(ref[b].to_numpy(float)))
    return out.reset_index()


def statistics(rows, names, median, n_boot):
    """Median and slope with supernova-bootstrap errors, and half-magnitude bins, per method."""
    sn, mag = rows["SNID"].to_numpy(), rows["mag"].to_numpy(float)
    out = {}
    for name in names:
        d = rows[name].to_numpy(float)
        med_err, slope_err = np.broadcast_to(
            sc.cluster_bootstrap(sn, lambda i: (median(d[i]), sc.magnitude_slope(mag[i], d[i])), n_boot), 2)
        bins = []
        for lo, hi in zip(MAG_EDGES[:-1], MAG_EDGES[1:]):
            sel = np.flatnonzero((mag >= lo) & (mag < hi))
            if len(np.unique(sn[sel])) < MIN_BIN_SNE:
                continue
            v = d[sel]
            se = sc.cluster_bootstrap(sn[sel], lambda i: median(v[i]), n_boot)
            bins.append({"mag_lo": lo, "mag_hi": hi, "epochs": len(sel), "transients": len(np.unique(sn[sel])),
                         "median_mmag": median(v), "se_mmag": float(se)})
        out[name] = {"median": median(d), "median_err": float(med_err), "slope": sc.magnitude_slope(mag, d),
                     "slope_err": float(slope_err), "n": len(d), "sne": len(np.unique(sn)), "bins": pd.DataFrame(bins)}
    return out


def draw(panels, names, path, title, subtitle, footnote, unit, what, xlabel, words):
    """The published layout: per row, epoch scatter(s), histogram of dm, median per half magnitude.

    With two methods the scatter is one panel per method with shared axes, and the histogram and binned panels
    hold both (SFFT as published, SMP in black).
    """
    plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG, "font.size": 10,
                         "font.family": "DejaVu Sans", "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.grid": False,
                         "axes.spines.top": True, "axes.spines.right": True})
    two = len(names) == 2
    ratios = [2.3] * len(names) + [1.35, 0.12, 1.8]
    width = 19.0 if two else 14.5
    height = 16.0
    fig = plt.figure(figsize=(width, height), dpi=140)
    grid = fig.add_gridspec(len(panels), len(ratios), width_ratios=ratios, left=0.055, right=0.985, top=0.885,
                            bottom=0.085, hspace=0.95, wspace=0.16)
    fig.text(0.012, 0.985, title, fontsize=15, fontweight="bold", va="top")
    fig.text(0.012, 0.965, subtitle, fontsize=10, color=INK2, va="top", linespacing=1.5)
    fig.text(0.012, 0.045, footnote, fontsize=8.8, color=INK2, va="top", linespacing=1.5)

    for r, panel in enumerate(panels):
        rows, stats, colour, ylab = panel["rows"], panel["stats"], panel["colour"], panel["ylabel"]
        looks = {"sfft": dict(color=colour, marker="o", mfc=colour, ls="--"),
                 "smp": dict(color=INK, marker="s", mfc="none", ls=":")}
        axes = [fig.add_subplot(grid[r, k]) for k in range(len(names))]
        hist, binned = fig.add_subplot(grid[r, len(names)]), fig.add_subplot(grid[r, len(names) + 2])
        for ax in (*axes, hist, binned):
            style(ax)
        x = np.clip(rows["mag"].to_numpy(float), MAG_EDGES[0], MAG_EDGES[-1])
        for ax, name in zip(axes, names):
            d = rows[name].to_numpy(float)
            point = colour if name == "sfft" else INK
            alpha = float(np.clip(25.0 / np.sqrt(max(len(d), 1)), 0.15, 0.55))
            ax.scatter(x, np.clip(d, -YWIDE, YWIDE), s=5, lw=0, color=point, alpha=alpha)
            ax.axhline(0, color=INK, lw=1.0)
            ax.axhline(stats[name]["median"], color=point, lw=1.8, ls=(0, (5, 4)))
            ax.set_xlim(MAG_EDGES[0], MAG_EDGES[-1])
            ax.set_ylim(-YWIDE, YWIDE)
            ax.set_xlabel(xlabel)
            ax.text(0.02, 0.96, f"{words[name]} {words['up']}", transform=ax.transAxes, va="top", fontsize=9,
                    color=INK2)
            ax.text(0.02, 0.04, f"{words[name]} {words['down']}", transform=ax.transAxes, fontsize=9, color=INK2)
        axes[0].set_ylabel(ylab)
        if two:
            axes[1].tick_params(labelleft=False)
            for ax, name in zip(axes, names):
                ax.set_title(NAMES[name], loc="right", fontsize=10, fontweight="bold",
                             color=colour if name == "sfft" else INK, pad=3)
        axes[0].text(0.0, 1.27, panel["title"], transform=axes[0].transAxes, color=colour, fontweight="bold",
                     fontsize=12.5, va="bottom")

        edges = np.arange(-YWIDE, YWIDE + 1, HIST_STEP)
        for name in names:
            d = np.clip(rows[name].to_numpy(float), -YWIDE, YWIDE)
            percent = 100.0 * np.histogram(d, edges)[0] / max(len(d), 1)
            if name == "sfft":
                hist.barh(edges[:-1] + 0.5 * HIST_STEP, percent, height=0.8 * HIST_STEP, color=colour, alpha=0.6)
            else:
                hist.stairs(percent, edges, orientation="horizontal", color=INK, lw=1.0)
            hist.axhline(stats[name]["median"], color=looks[name]["color"], lw=1.6, ls=looks[name]["ls"])
        hist.axhline(0, color=INK, lw=1.0, zorder=0)
        hist.set_ylim(-YWIDE, YWIDE)
        hist.tick_params(labelleft=False)
        hist.set_xlabel(f"selected {unit} (%)")

        binned.axhspan(-2, 2, color="#e4e4e2", zorder=0)
        binned.axhline(0, color=INK, lw=1.2)
        for k, name in enumerate(names):
            s, look = stats[name], looks[name]
            binned.axhline(s["median"], color=look["color"], lw=1.6, ls=look["ls"], label=NAMES[name])
            b = s["bins"]
            if len(b):
                mid = 0.5 * (b["mag_lo"] + b["mag_hi"]) + ((k - 0.5) * 0.14 if two else 0.0)
                med = b["median_mmag"].to_numpy(float)
                inside = np.abs(med) <= YNARROW
                binned.errorbar(mid[inside], med[inside], yerr=b["se_mmag"][inside], fmt=look["marker"], ms=5,
                                color=look["color"], mfc=look["mfc"], capsize=2.5, lw=1.3)
                for xm, ym in zip(mid[~inside], med[~inside]):
                    binned.plot([xm], [np.sign(ym) * (YNARROW - 1.2)], "^" if ym > 0 else "v", color=look["color"],
                                mfc=look["mfc"], ms=6)
        if len(stats[names[0]]["bins"]):
            for row in stats[names[0]]["bins"].itertuples():
                binned.text(0.5 * (row.mag_lo + row.mag_hi), -YNARROW + 1.2, f"{row.epochs}", rotation=90,
                            ha="center", va="bottom", fontsize=7, color=INK2)
        binned.set_xlim(MAG_EDGES[0], MAG_EDGES[-1])
        binned.set_ylim(-YNARROW, YNARROW)
        binned.set_xlabel(xlabel, fontsize=9)

        head = [f"{NAMES[n]}: median {s['median']:+.1f} ± {s['median_err']:.1f} mmag"
                for n, s in stats.items()]
        count = f"{stats[names[0]]['n']:,} {unit}, {stats[names[0]]['sne']:,} transients, 1 SE"
        hist.text(1.0, 1.04, "\n".join([*head, count]), transform=hist.transAxes, ha="right", va="bottom",
                  fontsize=9, linespacing=1.4)
        slopes = [f"{NAMES[n]} slope {s['slope']:+.2f} ± {s['slope_err']:.2f} mmag per mag" for n, s in stats.items()]
        binned.set_title("\n".join([f"median per half magnitude (mmag, enlarged){what}", *slopes]), loc="left",
                         fontsize=9, color=INK2, fontweight="normal", linespacing=1.4)
        if two and r == 0:
            binned.legend(fontsize=8, frameon=False, loc="upper left", ncol=1)
    fig.savefig(path)
    plt.close(fig)


def photometry_figure(bench, arrays, keep, cut, names, path, header, n_boot):
    rows = epoch_rows(bench, {n: arrays[n] for n in names}, keep, cut)
    panels, record = [], []
    for band, title, colour in BAND_ROWS:
        part = rows[rows["band"].isin(list(band))]
        stats = statistics(part, names, sc.lower_median, n_boot)
        panels.append({"rows": part, "stats": stats, "colour": colour, "title": title, "ylabel": "Δ (mmag)"})
        record += [{"figure": path.name, "panel": band, "method": n, "snr_min": cut, "n": s["n"], "sne": s["sne"],
                    "median_mmag": s["median"], "median_err": s["median_err"], "slope": s["slope"],
                    "slope_err": s["slope_err"]} for n, s in stats.items()]
    subtitle = (f"epochs chosen by interpolated DES S/N above {cut}  ·  Δ = (DES − method) / interpolated DES flux, "
                f"in mmag; positive = method fainter than DES\n{header}  ·  {rows['SNID'].nunique()} supernovae")
    footnote = ("Every epoch counts once. Right column: median in half-magnitude bins (at least 10 transients); the grey "
                "band is ±2 mmag; a triangle is a bin outside the axis; the number is the epochs in the bin.\n"
                "Uncertainties: one standard error from bootstrap resamples of whole transients. Points beyond the axes "
                "are drawn at the edge. Slope: least squares of Δ against magnitude (5σ clip).\n"
                "Re-drawn in the layout of the published figure; not the original plotting code.")
    draw(panels, names, path, "All epochs with transient light against public DES-SN photometry", subtitle, footnote,
         "epochs", "", "DES measured magnitude", {"sfft": "SFFT", "smp": "SMP", "up": "fainter", "down": "brighter"})
    return record


def colour_figure(bench, arrays, keep, cut, names, path, header, n_boot):
    panels, record = [], []
    for name, colour in COLOUR_ROWS:
        a, b = name.split("-")
        rows = pair_rows(bench, {n: arrays[n] for n in names}, keep, cut, a, b)
        stats = statistics(rows, names, lambda v: float(np.median(v)), n_boot)
        label = f"{a} − {b}"
        panels.append({"rows": rows, "stats": stats, "colour": colour, "title": f"{label} colour",
                       "ylabel": f"D({label}) (mmag)"})
        record += [{"figure": path.name, "panel": name, "method": n, "snr_min": cut, "n": s["n"], "sne": s["sne"],
                    "median_mmag": s["median"], "median_err": s["median_err"], "slope": s["slope"],
                    "slope_err": s["slope_err"]} for n, s in stats.items()]
    subtitle = (f"pairs chosen by interpolated DES S/N above {cut} in both bands  ·  D(a − b) = Δ_a − Δ_b, "
                f"Δ = (DES − method) / interpolated DES flux, in mmag; positive = method's a − b colour redder\n{header}")
    footnote = ("Every same-night pair counts once. Right column: median in half-magnitude bins (at least 10 "
                "transients); the grey band is ±2 mmag; a triangle is a bin outside the axis.\n"
                "Uncertainties: one standard error from bootstrap resamples of whole transients. Re-drawn in the layout "
                "of the published figure; its band-scale fit is not reproduced.")
    draw(panels, names, path, "Colour differences against public DES-SN photometry: same supernova, same night",
         subtitle, footnote, "pairs", "", "DES measured magnitude (mean of the two bands)",
         {"sfft": "SFFT colour", "smp": "SMP colour", "up": "is redder", "down": "is bluer"})
    return record


def load_breakdown_module():
    if not BREAKDOWN_SCRIPT.is_file():
        raise FileNotFoundError(f"The published breakdown figure is drawn by a function in {BREAKDOWN_SCRIPT}, which "
                                "is not there any more: point BREAKDOWN_SCRIPT at a copy of that script.")
    spec = importlib.util.spec_from_file_location("published_breakdown", BREAKDOWN_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def breakdown_figure(module, bench, arrays, keep, name, season, path, header, fields):
    """Call the published function on one method's fluxes, then rewrite the titles that name the full sample."""
    flux, err = arrays[name]
    m = bench.loc[keep, ["SNID", "band", "FIELD", "BATCH", "PRED_SNR", "F_LOO"]].copy()
    m["night"] = bench.loc[keep, "NIGHT"]
    m["season_des"] = season[keep]
    m["cosmo"] = True
    m["F_OURS_U"], m["E_OURS"] = flux[keep], err[keep]
    m["FLUXCAL"] = bench["F_REF"].to_numpy(float)[keep]
    m["d_mmag"] = sc._offsets(bench, flux)[keep]

    close, rc = module.plt.close, dict(plt.rcParams)
    module.plt.close = lambda *a, **k: None
    try:
        plt.rcdefaults()
        plt.rcParams.update({"axes.spines.top": True, "axes.spines.right": True, "axes.grid": False,
                             "axes.edgecolor": "#444444", "figure.facecolor": BG, "axes.facecolor": BG,
                             "axes.titleweight": "bold"})
        stats = module._build_5yr_breakdown_figure(m, path)
        fig = module.plt.gcf()
        axes = fig.axes
        which = " ".join(fields)
        fig.suptitle(f"{NAMES[name]} against DES, fields {which}: photometry and colour uniformity\n{header}",
                     fontsize=12, fontweight="bold", y=0.995)
        axes[0].set_title(f"{NAMES[name]}: photometry by band (S/N > 10)", fontsize=10.5)
        axes[1].set_title(f"{NAMES[name]}: photometry by DES field (S/N > 10)", fontsize=10.5)
        axes[2].set_title(f"{NAMES[name]}: season by season (S/N > 10)", fontsize=10.5)
        for text in axes[1].get_legend().get_texts():
            text.set_text(text.get_text().replace("5-yr 10-field", f"{which}"))
        for ax in axes[3:]:
            ax.set_title(ax.get_title().replace("vs DES Colour", f"vs DES Colour, {NAMES[name]}"), fontsize=10.2)
        for ax in axes:
            style(ax)
        axes[2].set_xlim(-0.5, 4.5)
        outside = []
        for i, ax in enumerate(axes):
            lo, hi = ax.get_ylim()
            for line in ax.lines:
                y = np.asarray(line.get_ydata(), float)
                if line.get_marker() not in ("None", "", None):
                    outside += [(i, round(float(v), 1)) for v in y[np.isfinite(y)] if not lo <= v <= hi]
        fig.tight_layout(rect=(0, 0, 1, 0.99))
        fig.savefig(path, dpi=150)
    finally:
        module.plt.close = close
        plt.close("all")
        plt.rcParams.update(rc)
    if outside:
        print(f"{path.name}: points outside the published axis ranges (panel, value): {outside}")
    return stats


def seasons(bench):
    """The DES observing season of every benchmark row (a calendar label from the matched-epoch table)."""
    columns = ["DES_SNID", "band", "MJD_des", "EXPNUM", "CCDNUM", "season_des"]
    assert_blind_columns(columns)
    t = pq.read_table(sc.DEFAULT_BENCHMARK, columns=columns).to_pandas()
    t = t.rename(columns={"DES_SNID": "SNID", "MJD_des": "MJD"})
    t["SNID"] = t["SNID"].astype(str).str.strip()
    key = ["SNID", "band", "MJD", "EXPNUM", "CCDNUM"]
    joined = bench[key].merge(t.drop_duplicates(key), on=key, how="left", validate="many_to_one")
    return joined["season_des"].to_numpy()


def converged_mask(bench, fits_dir):
    """Rows whose (supernova, band) fit marker says the position fit was adopted."""
    good = {}
    for snid, band in bench[["SNID", "band"]].drop_duplicates().itertuples(index=False):
        marker = Path(fits_dir) / f"{snid}_{band}.json"
        good[snid, band] = marker.exists() and json.loads(marker.read_text()).get("pos_status") == "converged"
    return np.array([good[key] for key in zip(bench["SNID"], bench["band"])])


def check_original(n_boot):
    """The re-drawing's numbers for SFFT on the full five-year table, beside the published CSVs."""
    bench = sc.load_benchmark()
    arrays, common = sc._resolve(bench, {"sfft": sc.SFFT})
    worst = {"median": 0.0, "bin": 0.0, "count": 0}
    for cut in (5, 10):
        rows = epoch_rows(bench, arrays, common, cut)
        tag = f"photometry_cosmology_snr{cut}_all_epochs"
        medians = pd.read_csv(PUBLISHED / f"{tag}_medians.csv").set_index("band")
        bins = pd.read_csv(PUBLISHED / f"{tag}_bins.csv")
        for band, _, _ in BAND_ROWS:
            s = statistics(rows[rows["band"].isin(list(band))], ["sfft"], sc.lower_median, n_boot)["sfft"]
            ref = medians.loc[band]
            print(f"S/N>{cut} {band:4s} n {s['n']}/{ref.epochs} median {s['median']:+.3f}/{ref.median_mmag:+.3f} "
                  f"err {s['median_err']:.3f}/{ref.se_mmag:.3f} slope {s['slope']:+.3f}/{ref.slope_mmag_per_mag:+.3f}")
            worst["median"] = max(worst["median"], abs(s["median"] - ref.median_mmag))
            worst["count"] = max(worst["count"], abs(s["n"] - ref.epochs))
            both = s["bins"].merge(bins[bins["band"] == band], on="mag_lo", how="outer", suffixes=("", "_ref"))
            worst["bin"] = max(worst["bin"], float(np.nanmax(np.abs(both["median_mmag"] - both["median_mmag_ref"]))))
            worst["count"] = max(worst["count"], float((both["epochs"].fillna(0) - both["epochs_ref"].fillna(0))
                                                       .abs().max()))
        ref = pd.read_csv(PUBLISHED / f"batch1_redo_colours_regular_cosmology_list_all_snr{cut}.csv")
        for name, _ in COLOUR_ROWS:
            a, b = name.split("-")
            rows = pair_rows(bench, arrays, common, cut, a, b)
            s = statistics(rows, ["sfft"], lambda v: float(np.median(v)), n_boot)["sfft"]
            head = ref[(ref["colour"] == name) & (ref["kind"] == "colour")].iloc[0]
            print(f"S/N>{cut} {name:4s} pairs {s['n']}/{int(head.pairs)} median {s['median']:+.3f}/"
                  f"{head.paired_median:+.3f} err {s['median_err']:.3f}/{head.paired_median_err:.3f} "
                  f"slope {s['slope']:+.3f}/{head.slope_mmag_per_mag:+.3f}")
    print("largest differences from the published values: photometry", worst)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--fits", help="fit_batch output directory")
    parser.add_argument("--windows", help="window table of the fits")
    parser.add_argument("--tag", help="git tag of the frozen settings (required to compare supernova fluxes)")
    parser.add_argument("--fields", nargs="+", help="DES fields, e.g. S1 C3")
    parser.add_argument("--label", help="text naming this run, printed in every figure")
    parser.add_argument("--out", help="figure directory")
    parser.add_argument("--n-boot", type=int, default=sc.N_BOOT)
    parser.add_argument("--check-original", action="store_true", help="only compare with the published CSVs")
    args = parser.parse_args(argv)
    if args.check_original:
        return check_original(args.n_boot)
    if not all((args.fits, args.windows, args.tag, args.fields, args.label, args.out)):
        parser.error("--fits, --windows, --tag, --fields, --label and --out are required")

    bench = sc.load_benchmark()
    bench = bench[bench["FIELD"].isin(args.fields)].reset_index(drop=True)
    fits = sc.collect_fits([args.fits], names=sorted(set(bench["SNID"])), windows=[args.windows])
    arrays, common = sc._resolve(bench, {"smp": fits, "sfft": sc.SFFT})
    selections = {"allsne": ("ALL SCORED SUPERNOVAE", common),
                  "converged": ("ONLY SMP POSITION FIT ADOPTED", common & converged_mask(bench, args.fits))}
    season = seasons(bench)
    module = load_breakdown_module()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    record, breakdown = [], {}
    for key, (words, keep) in selections.items():
        header = f"{args.label}, fields {' '.join(args.fields)}, settings {args.tag}: {words}"
        for cut in sc.THRESHOLDS:
            for suffix, names in (("smp_sfft", ["sfft", "smp"]), ("sfft_only", ["sfft"])):
                record += photometry_figure(bench, arrays, keep, cut, names,
                                            out / f"des_photometry_snr{cut}_{suffix}_{key}.png", header, args.n_boot)
                record += colour_figure(bench, arrays, keep, cut, names,
                                        out / f"des_colours_snr{cut}_{suffix}_{key}.png", header, args.n_boot)
        for name in ("sfft", "smp"):
            breakdown[f"{key}_{name}"] = breakdown_figure(
                module, bench, arrays, keep, name, season, out / f"des_breakdown_{name}_{key}.png",
                f"{words} · {args.label} · settings {args.tag}", args.fields)
    numbers = pd.DataFrame(record)
    numbers.to_csv(out / "figure_numbers.csv", index=False)
    (out / "figure_numbers_breakdown.json").write_text(json.dumps(breakdown, indent=1) + "\n")

    # the all-supernovae numbers must be the scorer's own
    methods = {"smp": fits, "sfft": sc.SFFT}
    scores = sc.score_methods(bench, methods, fields=args.fields, n_boot=args.n_boot)[0]
    colours = sc.score_colours(bench, methods, fields=args.fields, n_boot=args.n_boot)
    scorer = pd.concat([scores.rename(columns={"band": "panel", "n_epochs": "n"}),
                        colours.rename(columns={"colour": "panel", "n_pairs": "n"})])
    shown = numbers[numbers["figure"].str.endswith("smp_sfft_allsne.png")]
    both = shown.merge(scorer, on=["method", "snr_min", "panel"], suffixes=("", "_scorer"), validate="one_to_one")
    differ = {c: float((both[c] - both[f"{c}_scorer"]).abs().max()) for c in ("n", "median_mmag", "median_err")}
    print(f"{len(both)} of {len(shown)} all-supernova values compared with the scorer; largest differences {differ}")
    print(numbers[numbers["figure"].str.contains("smp_sfft")].drop(columns="figure").assign(
        selection=numbers["figure"].str.extract(r"_(allsne|converged)")[0]).round(2).to_string(index=False))
    print(json.dumps(breakdown))


if __name__ == "__main__":
    main()
