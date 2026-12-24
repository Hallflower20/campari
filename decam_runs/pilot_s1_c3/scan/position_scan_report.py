"""Compare fits of injected fakes and blank sky made with different settings of the position fit, against the truth.

    python position_scan_report.py --reference <dir> --fakes <shards>/fakes --plan <fakes.parquet> --out <csv prefix>
        LABEL=DIR [LABEL=DIR ...] [--workers N] [--names-file f]

Every directory was written by campari.decam.fit_batch with --fit-position joint. The reference has exact input
positions. Reads targets FAKE_* and BLANK_* only.

One number per target and directory, over its bands: the amplitude, sum(t f / e^2) / sum(t^2 / e^2) with t the injected
and f the measured flux, e the fit error. S is the S/N of the injected light, sqrt(sum(t^2 / e^2)), with the errors of
the reference fit. The position error is the distance of the position used from the injected one. Tables printed, and
written as <prefix>_<table>.csv:

moved      per S bin: fraction of fakes whose fitted position was adopted, and the position error (median, 90 percent)
flux       per S bin and per peak magnitude: amplitude - 1 in percent, and the same minus that of the reference fit of
           the same fake, which removes most of the noise. Weighted means with bootstrap errors over fakes.
zero       epochs without light, of blank targets and of fakes: mean and rms pull, and mean flux
captured   fakes whose adopted position is more than 1 px from the truth, by type of host, with their change of flux
status     counts of pos_status
"""

import argparse
import json
import pathlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
import pandas as pd

S_BINS = [0, 8, 12, 15, 20, 30, 60, np.inf]
MAG_BINS = [0, 21, 22, 23, 24, 30]
PIXEL = 0.263
COLUMNS = ["EXPNUM", "CCDNUM", "IN_WINDOW", "FLUXCAL", "FLUXERR_FIT", "FLUXCALERR", "USED"]


def read_truth(folder, names):
    columns = ["name", "expnum", "ccdnum", "status", "fluxcal"]

    def read(path):
        t = pd.read_parquet(path, columns=columns)
        return t[t["name"].isin(names)]

    with ThreadPoolExecutor(16) as pool:
        table = pd.concat(pool.map(read, sorted(pathlib.Path(folder).glob("faketruth_*.parquet"))))
    table = table[table["status"].isin(["injected", "masked"]) & (table["fluxcal"] > 0)]
    return {name: dict(zip(zip(g["expnum"], g["ccdnum"]), g["fluxcal"])) for name, g in table.groupby("name")}


def read_target(arguments):
    """Row of one target in one directory, or None if it has no fit there."""
    folder, name, truth = arguments
    f, e, total, t, marker = [], [], [], [], None
    for band in "griz":
        path = pathlib.Path(folder) / f"{name}_{band}.json"
        content = json.loads(path.read_text()) if path.exists() else {}
        if content.get("status") != "done":
            continue
        marker = content
        table = pd.read_parquet(path.with_suffix(".parquet"))
        table = table[table["IN_WINDOW"] & table.get("USED", True) & np.isfinite(table["FLUXCALERR"])]
        f.append(table["FLUXCAL"]), e.append(table["FLUXERR_FIT"]), total.append(table["FLUXCALERR"])
        t.append([truth.get(key, 0.0) for key in zip(table["EXPNUM"], table["CCDNUM"])])
    if marker is None:
        return None
    f, e, total, t = (np.concatenate(v).astype(float) for v in (f, e, total, t))
    moved = marker.get("pos_status") == "converged"
    shift = [marker.get(f"validation_error_{axis}_px", 0.0) for axis in ("east", "north")]
    used = [marker.get(f"pos_{axis}_arcsec", 0.0) / PIXEL for axis in ("east", "north")]
    row = {"name": name, "status": marker.get("pos_status"), "moved": moved, "input_error": np.hypot(*shift),
           "error": np.hypot(shift[0] + used[0], shift[1] + used[1]), "snr_fit": marker.get("pos_total_snr", np.nan)}
    weight = np.sum((t / e) ** 2)
    if weight > 0:  # else no epoch with light was left
        row |= {"S": np.sqrt(weight), "amplitude": np.sum(f * t / e ** 2) / weight}
    dark = t == 0
    pull = f[dark] / total[dark]
    return row | {"dark": dark.sum(), "sum_pull": pull.sum(), "sum_pull2": np.sum(pull ** 2),
                  "sum_flux": np.sum(f[dark] / total[dark] ** 2), "sum_weight": np.sum(1 / total[dark] ** 2)}


def mean_error(values, weights, rng, n=300):
    values, weights = np.asarray(values, float), np.asarray(weights, float)
    pick = rng.integers(0, len(values), (n, len(values)))
    return np.average(values, weights=weights), np.std(np.sum(values[pick] * weights[pick], axis=1)
                                                       / np.sum(weights[pick], axis=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", metavar="LABEL=DIR")
    parser.add_argument("--reference", required=True)
    parser.add_argument("--fakes", required=True, help="directory of faketruth_<expnum>.parquet")
    parser.add_argument("--plan", required=True)
    parser.add_argument("--out", required=True, help="prefix of the csv files")
    parser.add_argument("--names-file")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    runs = {"reference": args.reference} | dict(run.split("=", 1) for run in args.runs)
    if args.names_file:
        names = pathlib.Path(args.names_file).read_text().split()
    else:
        names = {p.stem.rsplit("_", 1)[0] for p in pathlib.Path(args.reference).glob("*_?.json")}
    names = sorted(n for n in names if n.startswith(("FAKE_", "BLANK_")))
    truth = read_truth(args.fakes, set(names))
    tasks = [(folder, name, truth.get(name, {})) for folder in runs.values() for name in names]
    labels = [label for label in runs for _ in names]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [r | {"run": label} for label, r in zip(labels, pool.map(read_target, tasks, chunksize=50)) if r]
    data = pd.DataFrame(rows)
    plan = pd.read_parquet(args.plan)[["name", "position", "host_mag_r", "mag_peak"]]
    data = data.merge(plan, on="name", how="left")
    reference = data[data["run"] == "reference"].set_index("name")
    data["S"] = data["name"].map(reference["S"])
    data["change"] = data["amplitude"] - data["name"].map(reference["amplitude"])
    data["S_bin"] = pd.cut(data["S"], S_BINS, right=False)
    data["mag_bin"] = pd.cut(data["mag_peak"], MAG_BINS, right=False)
    order = pd.CategoricalDtype(list(runs), ordered=True)
    data["run"] = data["run"].astype(order)
    fakes = data[data["name"].str.startswith("FAKE_") & data["S"].notna()]
    rng = np.random.default_rng(1)

    tables = {"status": pd.crosstab([data["name"].str.split("_").str[0], data["run"]], data["status"])}
    tables["moved"] = fakes.groupby(["S_bin", "run"], observed=True).agg(
        fakes=("moved", "size"), moved=("moved", "mean"), error_median=("error", "median"),
        error_90=("error", lambda v: v.quantile(0.9)), beyond_1px=("error", lambda v: np.mean(v > 1)))
    rows = []
    # Bright gradient hosts have flux errors of their own, so they are left out here and appear in "captured".
    clean = fakes[fakes["position"] != "gradient"]
    for kind in ("S_bin", "mag_bin"):
        for (cell, run), part in clean.groupby([kind, "run"], observed=True):
            part = part[part["amplitude"].notna()]
            weight = 1 / (1 / part["S"] ** 2 + 0.02 ** 2)
            bias, change = mean_error(part["amplitude"] - 1, weight, rng), None
            part = part[part["change"].notna()]
            if len(part):
                change = mean_error(part["change"], weight[part.index], rng)
            rows.append({"by": kind, "cell": str(cell), "run": run, "fakes": len(part), "bias_%": 100 * bias[0],
                         "bias_err": 100 * bias[1], "change_%": 100 * change[0] if change else np.nan,
                         "change_err": 100 * change[1] if change else np.nan,
                         "change_median_%": 100 * part["change"].median()})
    tables["flux"] = pd.DataFrame(rows).set_index(["by", "cell", "run"])
    kind = data["name"].str.split("_").str[0]
    zero = data[data["dark"] > 0].groupby([kind, "run"], observed=True)[
        ["dark", "sum_pull", "sum_pull2", "sum_flux", "sum_weight"]].sum()
    tables["zero"] = pd.DataFrame({
        "epochs": zero["dark"], "mean_pull": zero["sum_pull"] / zero["dark"], "error": zero["dark"] ** -0.5,
        "rms_pull": np.sqrt(zero["sum_pull2"] / zero["dark"]), "mean_flux": zero["sum_flux"] / zero["sum_weight"],
        "flux_error": zero["sum_weight"] ** -0.5})
    fakes = fakes.assign(captured=fakes["moved"] & (fakes["error"] > 1), host=np.where(
        fakes["position"] == "blank", "none", fakes["position"] + np.where(fakes["host_mag_r"] < 19, " r<19", " r>19")))
    captured = fakes.groupby(["host", "run"], observed=True)["captured"].agg(["size", "sum"])
    captured["change_median_%"] = 100 * fakes[fakes["captured"]].groupby(["host", "run"], observed=True)[
        "change"].median()
    tables["captured"] = captured
    data.drop(columns=["S_bin", "mag_bin"]).to_csv(f"{args.out}_targets.csv", index=False)
    for name, table in tables.items():
        table.to_csv(f"{args.out}_{name}.csv")
        print(f"\n== {name}\n{table.round(3).to_string()}")


if __name__ == "__main__":
    main()
