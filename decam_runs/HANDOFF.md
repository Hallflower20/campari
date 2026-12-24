# DECam SMP against DES: state of the debugging, for an independent check

Written 2026-12-23, evening; X3 added 2026-12-24 00:15. Branch `decam-smp`. Everything below is on NERSC.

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

Field X3 (the other deep field, 234 supernovae, same frozen settings), added 2026-12-24:

| S/N | SMP - DES | SFFT - DES | SMP - SFFT | scatter vs DES, SMP / SFFT |
|---|---|---|---|---|
| > 10 | -3.56 +/- 1.70 | +3.25 +/- 2.29 | -5.89 +/- 2.02 | 43.4 / 51.9 |
| > 5 | -5.68 +/- 2.18 | +3.60 +/- 2.60 | -7.55 +/- 2.29 | 65.9 / 81.1 |

Ten fields, SFFT only: +1.68 +/- 0.83 (S/N > 10); with DES's refraction corrections removed from the DES fluxes,
+0.10 +/- 0.91.

So SMP is about 4-5 mmag brighter than DES and 3-6 mmag brighter than SFFT in every field measured, while SFFT
against DES changes sign from field to field. The common element is SMP.

Form of the SMP offset: with all in-window epochs, `F_DES - F_SMP = a + b F_LOO` gives a = -0.21 +/- 0.03 flux units
and b = -1.3 +/- 1.3 mmag; SFFT gives a = -0.20 +/- 0.05, b = +1.5 +/- 1.5. On S/N > 5 epochs alone a and b are
degenerate and depend on the estimator. By field, all epochs, ordinary least squares with a 5 NMAD clip (constant in
flux units):

| Field | DES - SMP | DES - SFFT | SFFT - SMP |
|---|---|---|---|
| C3 | -0.22 +/- 0.05 | -0.20 +/- 0.07 | -0.08 +/- 0.05 |
| X3 | -0.32 +/- 0.08 | -0.06 +/- 0.09 | -0.20 +/- 0.09 |
| S1 | -0.71 +/- 0.24 | -0.29 +/- 0.27 | -0.38 +/- 0.20 |

For SFFT the constant against DES is -0.03 +/- 0.04 in the eight fields other than S1 and C3 together.

## Tested and ruled out as the cause

- Starting positions. The DES catalogue coordinates are 0.33 arcsec (1.3 px) from the Gaia frame; fixed with a table of
  starting positions (`fit_batch --positions`, tag `smp-pilot-freeze-2`).
- Calibration: both pipelines use the DES Y6 FGCM standards; no zeropoint, catalogue or passband term of the right size.
- Flux scale of faint sources against the zeropoint stars: about 1 mmag (residual brighter-fatter).
- Supernova light late in the reference epochs: real out to 300 d, but worth 0.02-0.05 flux units.
- Scorer statistics: at most 0.4 mmag (fixes are optional flags in `scoring.py`).
- DES's applied refraction corrections: 3-5 mmag in g, under 1 mmag in r, i, z.
- Flux gained by fitting the position on the same data: 0.2-0.5 mmag on average from the fits' own position
  covariances; the offset is as large for supernovae with a total S/N above 100.
- DES's zero level being low in the deep fields: C3 suggested it (both of our methods share the constant there), but
  in X3 SFFT agrees with DES and only SMP is offset.

Injected fakes (PSF-model and real-star transplants) are recovered to 0.3 mmag in every band and field, and zero-flux
epochs average 0.000 +/- 0.002 in pull, so SMP is consistent with its own zeropoints and zero level.

## Open, in rough order of importance

1. **Why does SMP read about 4 mmag bright on real supernovae when it recovers fakes to 0.3 mmag?** The offset is in
   every field measured and against both DES and SFFT, so something differs between a fake and a real supernova in how
   SMP treats it. Before our own first-light night SMP and SFFT both read zero (C3: +0.01 +/- 0.08, +0.02 +/- 0.10 flux
   units), so the excess appears with the supernova's light, yet it behaves as a constant rather than a fraction of the
   flux. Not understood. Fits of X3's fakes, blanks and stars and of the shallow field C1 are running.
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

Done since this note was first written: the position fit's optional hardening and the error model's drift term are
committed (`9f2b121`, `ffaa8fa`), off by default; recommended values are in `decam_runs/pilot_s1_c3/position_2.yaml`
and `error_model_2.yaml`. The `decam_cosmology` package itself changed on 2026-12-23 22:59 (commit `00eb2df` there:
brighter-fatter mask, baseline, positions, zeropoints); everything staged so far used the frozen copy
`pkg_snapshots/decam_cosmology-1ba6e3768d18`, and staging with the new package means a full restage.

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
- To change code, work on a branch or separate checkout made from `decam-smp`, not in this working tree.
