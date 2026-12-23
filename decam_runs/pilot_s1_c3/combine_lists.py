"""Build the two files the pilot staging job reads, from the lists made by build_lists.py.

    exposures_default.csv  the default_use exposures (supernova-survey pointings, standard processing)
    exposures_smoke.csv    for the smoke job (12 CCDs per exposure): first every 42nd default exposure (101,
                           spread over fields, bands and seasons), then every remaining S1 exposure in band
                           order r, i, g, z, so that repeated smoke jobs give complete S1 light curves for the
                           targets on those CCDs
    targets_real.csv       supernova candidates + default_use calibration stars + blank-sky positions
                           (this is the list the fake planner must avoid)
    targets_all.csv        targets_real.csv + the fakes of fakes/targets_fake.csv, when that plan exists
                           (build it with campari.decam.fakes, see fakes/fake_plan.yaml, then rerun this script)

Run from this directory:  python combine_lists.py
"""

import os

import pandas as pd

exposures = pd.read_csv("exposures.csv")
exposures = exposures[exposures["default_use"]]
exposures.to_csv("exposures_default.csv", index=False)
ordered = exposures.sort_values(["field", "band", "expnum"])
sample = ordered.iloc[::42]
rest = ordered[(ordered["field"] == "S1") & ~ordered["expnum"].isin(sample["expnum"])]
rest = rest.assign(_order=rest["band"].map({"r": 0, "i": 1, "g": 2, "z": 3})).sort_values(["_order", "expnum"])
smoke = pd.concat([sample, rest.drop(columns="_order")], ignore_index=True)
smoke.to_csv("exposures_smoke.csv", index=False)

sn = pd.read_csv("targets_sn.csv", dtype={"name": str})
star = pd.read_csv("targets_star.csv")
star = star[star["default_use"]]
blank = pd.read_csv("targets_blank.csv")
columns = ["name", "ra", "dec", "kind", "field"]
real = pd.concat([sn[columns], star[columns], blank[columns]], ignore_index=True)
real.to_csv("targets_real.csv", index=False)
parts = [real]
if os.path.exists("fakes/targets_fake.csv"):
    parts.append(pd.read_csv("fakes/targets_fake.csv", dtype={"name": str})[columns])
targets = pd.concat(parts, ignore_index=True)
if targets["name"].duplicated().any():
    raise SystemExit("duplicate target names")
targets.to_csv("targets_all.csv", index=False)

print(f"exposures_default.csv: {len(exposures)} exposures")
print(exposures.groupby(["field", "band"]).size().to_string())
print(f"exposures_smoke.csv: {len(smoke)} exposures")
print(smoke.assign(year=smoke["caldat"].str.slice(0, 4)).groupby(["field", "band"]).agg(
    n=("expnum", "size"), first=("caldat", "min"), last=("caldat", "max")).to_string())
print(f"targets_all.csv: {len(targets)} targets")
print(targets.groupby(["field", "kind"]).size().to_string())
