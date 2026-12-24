# DECam SMP against DES: state of the debugging, for an independent check

Written 2026-12-23, evening. Branch `decam-smp`, HEAD `ffaa8fa` when written. Everything below is on NERSC.

## The question

Our scene-modelling photometry ("SMP", `campari/decam/`) and the public DES-SN 5-year SMP disagree by several mmag on
the same images. Why, and can it be removed? The existing difference-imaging pipeline ("SFFT", package
`decam_cosmology`) is scored on the same epochs as a third point of comparison.

Offset used throughout: `dm = 1085.7 (F_DES - F_method) / F_LOO` in mmag, positive = our flux fainter than DES; epochs
selected on the DES-only predicted S/N; lower median; errors by bootstrap over supernovae. Fluxes at zeropoint 27.5.

## Where it stands (fields S1 + C3, all five seasons, 350 supernovae)

| S/N | SMP - DES | SFFT - DES | SMP - SFFT | scatter vs DES, SMP / SFFT |
|---|---|---|---|---|
| > 10 | -5.19 +/- 1.32 | -2.12 +/- 1.63 | -3.08 +/- 1.20 | 35.5 / 47.3 |
| > 5 | -6.22 +/- 1.55 | -2.12 +/- 1.87 | -4.38 +/- 1.36 | 56.3 / 71.9 |

Ten fields, SFFT only: +1.68 +/- 0.83 (S/N > 10); with DES's refraction corrections removed from the DES fluxes,
+0.10 +/- 0.91.

Form of the SMP offset: with all in-window epochs, `F_DES - F_SMP = a + b F_LOO` gives a = -0.21 +/- 0.03 flux units
and b = -1.3 +/- 1.3 mmag; SFFT gives a = -0.20 +/- 0.05, b = +1.5 +/- 1.5. On S/N > 5 epochs alone a and b are
degenerate and depend on the estimator. The constant is in C3 for both methods (-0.19 +/- 0.03, -0.20 +/- 0.05); for
SFFT it is -0.14 +/- 0.07 in X3 and -0.03 +/- 0.04 in the other eight fields together.

## Tested and ruled out as the cause

- Starting positions. The DES catalogue coordinates are 0.33 arcsec (1.3 px) from the Gaia frame; fixed with a table of
  starting positions (`fit_batch --positions`, tag `smp-pilot-freeze-2`).
- Calibration: both pipelines use the DES Y6 FGCM standards; no zeropoint, catalogue or passband term of the right size.
- Flux scale of faint sources against the zeropoint stars: about 1 mmag (residual brighter-fatter).
- Supernova light late in the reference epochs: real out to 300 d, but worth 0.02-0.05 flux units.
- Scorer statistics: at most 0.4 mmag (fixes are optional flags in `scoring.py`).
- DES's applied refraction corrections: 3-5 mmag in g, under 1 mmag in r, i, z.

Injected fakes (PSF-model and real-star transplants) are recovered to 0.3 mmag in every band and field, and zero-flux
epochs average 0.000 +/- 0.002 in pull, so SMP is consistent with its own zeropoints and zero level.

## Open, in rough order of importance

1. **Whose zero level is off in C3?** Before our own first-light night SMP reads +0.01 +/- 0.08 and SFFT +0.02 +/- 0.10
   flux units, DES -0.20 +/- 0.13 (ten fields: DES -0.10 +/- 0.07). Combining SMP's zero with the constant puts DES at
   about -0.17 +/- 0.06. Not established: no direct test reaches 2 sigma, and X3 does not repeat it (DES -0.04 +/- 0.13).
   SMP on X3 and on a shallow field is being run to see whether the constant follows depth.
2. **S1.** The constant is in SMP only (-0.41 +/- 0.11; SFFT +0.02 +/- 0.16). SMP's blank-sky fluxes in S1 are
   -0.10 +/- 0.04 with season offsets of 0.1-0.3 units (2013 -0.33 +/- 0.10 ... 2015 +0.12 +/- 0.09); C3 shows none.
   A small additive problem of SMP in the shallow field, of the wrong sign for the constant. Cause unknown.
3. **Bright hosts.** In the brightest quartile of host flux SMP is brighter than DES in proportion, by 7.9 +/- 3.1 mmag
   (i + z: 13.9 +/- 5.0); SFFT -3.6 +/- 3.3. Cause unknown.
4. **SMP against SFFT.** About 3 mmag at S/N > 10 without explanation; SMP - SFFT runs from -7 mmag in sharp seeing to
   +18 in poor seeing, and SFFT - DES depends on seeing over all ten fields (+9.0 +/- 1.3 below 0.95 arcsec to
   -5.1 +/- 2.1 at 1.45-1.75 arcsec; strongest in i and z).
5. **g band.** DES corrects its fluxes for refraction and for the colour dependence of the PSF; we do not. Our star
   residuals in g swing by about 10 mmag across g-i. A star-derived correction needs each supernova's observed colour;
   whether to take it from our own g-i is the user's decision, not yet made.
6. **Not yet checked against data** (claims of an earlier external audit,
   `~/.claude/uploads/dddde886-7150-4ac7-98f4-c524d3a8b37e/8e00f9a9-des_vs_campari_smp_analysis.md`): the package's
   brighter-fatter step skips every masked pixel (`brighter_fatter.py`, `ignore = mask != 0`), which may disable it on
   star cores for some image versions; the 33 px scene grid, the PSF truncation at 2.5 FWHM and the absence of
   smoothing near bright neighbours.
7. Single objects where both of our methods are far from DES (for example 1892072, 1323831, 1431118).

In progress elsewhere, do not duplicate: hardening of the position fit (uncommitted edits in `position.py`, `runner.py`,
`run_one_object.py`, `fit_batch.py`, `decam_config.yaml` in the working tree); staging of field X3.

## Where things are

- Code: `/global/cfs/cdirs/desicollab/users/xhall/GitHub/campari` (`campari/decam/`, run inputs in `decam_runs/`).
  Scorer `campari/decam/scoring.py`; gates `gates.py`; fit driver `fit_batch.py`.
- Pilot: `/pscratch/sd/x/xhall/DESIRT/COSMOLOGY/smp/pilot_s1_c3/` (`bundles/`, `fits/` = stars, blanks and fakes,
  `fits_pos2/` = supernova candidates under freeze 2, `gates/`, `scoring_freeze2_allseasons/`). DEBASS: `.../smp/debass/`.
- Earlier investigations, with scripts and tables: `decam_runs/dev_checks/` (not in git) and
  `/pscratch/sd/x/xhall/DESIRT/COSMOLOGY/smp/dev/` (`calibration_chain`, `faint_scale`, `offset_slices`, `zero_level`,
  `errors2`, `scorer`, `dcr`). Scripts worth reading first: `decam_runs/pilot_s1_c3/checks/score_by_brightness.py`,
  `checks/des_corrections.py`, `dev_checks/zero_level/`.
- SFFT baseline and benchmark: `/pscratch/sd/x/xhall/DESIRT/COSMOLOGY/validation/des-5yr-harmonized-20261219/`.
- Figures: `/global/cfs/cdirs/desicollab/users/xhall/data/DESIRT/COSMOLOGY/smp/pilot_s1_c3/figures/`.

## Traps already hit

- In the matched-epoch table `FIELD` is a pointing name for 2013-2014; the DES field is `FIELD_des`. The scorer now
  handles it; anything that reads the table directly must cut on `FIELD_des`.
- `iv_mmag` in old score tables is unweighted and dominated by one or two supernovae; use `--extra-stats`.
- Light-curve-level pulls reported before commit `ffaa8fa` were inflated by a bug in the gates.
- Jobs import code from frozen snapshots under `envs/campari-decam/pkg_snapshots/`, not from the working tree.
- The login node caps the account at 30 GiB of RAM across all sessions: a deep-field fit is 6 GB. Heavy tests go to a
  compute node (`decam_runs/run_interactive.sh`) or, under 4 GB, to `sbatch -q cron -C cron`.

## Rules that bind any further work

- Cosmology blindness as in `decam-cosmology-pipeline/AGENTS.md`: no redshifts, distance moduli, Hubble residuals, SALT
  parameters or peak dates; DES files through `decam_cosmology.blinding` readers. Two exceptions were approved by the
  user for this debugging only: the `GAIN` column of the DES PHOT file, and
  `validation/des_sn_public/dcr_chrom_20261120/DCRADJ_MAGCOR_v220929.csv` read with explicit columns, never `TREST`,
  `LAMREST`, `MAG_MODEL_g`, `MAG_MODEL_i`.
- Nothing may be tuned to DES or DEBASS supernova fluxes. Settings come from stars, blank sky and injected fakes; the
  comparison with DES is a diagnostic. Settings are frozen under git tags (`smp-pilot-freeze-1`, `-2`) before
  supernovae are scored.
- Never write into `decam-cosmology-pipeline`, the validation trees or the catalogues. Scripts live in the repo, never on
  `/pscratch`.
- To change code, work on a branch or separate checkout made from `decam-smp`, not in this working tree, which holds
  another agent's uncommitted edits.
