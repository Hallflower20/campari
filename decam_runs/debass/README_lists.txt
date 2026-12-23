DEBASS input lists for the DECam scene-modelling pipeline. Built 2026-12-23.

Run in this order (environment: E=/global/cfs/cdirs/desicollab/users/xhall/envs/campari-decam, PATH=$E/bin:$PATH,
PYTHONDONTWRITEBYTECODE=1, CALIBRATION_ROOT=/global/cfs/cdirs/desicollab/users/xhall/CATALOGS,
SFFT_ROOT=/global/cfs/cdirs/desicollab/users/xhall/GitHub/sfft_archive):

  build_lists.py    targets_sn.csv windows_sn.csv exposures.csv pairs.csv.gz pairs_not_on_disk.csv.gz   (about 15 min;
                    then gzip exposures.csv: the repository keeps exposures.csv.gz)
  summarise.py      anchors.csv, and the anchor distributions on stdout
  build_hosts.py    hosts.csv host_neighbours.csv                                                        (about 10 min)
  build_validation.py    targets_star.csv targets_blank.csv sites.csv site_pairs.csv.gz                  (about 45 min)
  combine_lists.py real  targets_real.csv windows_real.csv
  python -m campari.decam.fakes --sites ...   fakes/ (command in combine_lists.py; settings fake_plan.yaml; 10 min)
  combine_lists.py all   targets_all.csv exposures_run.csv.gz, and the counts below                      (about 3 min)
  rehearse.py       stage, merge, fit and gates of a few fields in one process   (output in .../smp/dev/debass/rehearsal/)
  rehearse_report.py     first numbers of a rehearsal: fakes, blanks and stars, never supernovae
  trial_staging.py  single-CCD staging trials       (output in /pscratch/sd/x/xhall/DESIRT/COSMOLOGY/smp/dev/debass/)
  sim_recipe.py     grid extent and cutoff on simulated stamps of real hosts                             (same place)
  sky_test.py       sky mesh of the recipe against a 256 px mesh on real CCDs with large hosts           (same place)

The three test scripts need the campari and decam_cosmology snapshots on PYTHONPATH (see pilot_s1_c3/stage_env.sh),
sim_recipe.py also this directory.

SFFT results used: /pscratch/sd/x/xhall/DESIRT/COSMOLOGY/validation/debass-560sn-complete-20261220, run trees
debass-sample-20261217 and debass-recovery-20261220. No redshift, light-curve fit, peak date or DEBASS photometry is read.

FILES
  Read `name` as a string: one supernova is called "2022" in the source list.

  targets_sn.csv (560)
      ra, dec          the position the SFFT pipeline measured at (export_zp27.5/sample.csv RA, DEC; its "own refined"
                       position: stack of its forced-PSF grids over its own detections, no external coordinate).
                       2022sum has no SFFT light curve and carries the catalogue position (position_source).
      cat_ra, cat_dec  position in completeness_560_sne.csv; cat_sep_arcsec is the distance between the two
      field            "D" + first name of the group of supernovae that share an exposure, directly or through others
      sfft_req         the export's SNID/REQ (BOX0000000...). Its TARGET_SNID equals the completeness list's SNID and is
                       `name` here. Run-tree scopes (P<ra>m<dec>-b<dates>) are pointings, not objects: the export's
                       points table links (SNID, band) to scopes, several per supernova and band.
  windows_sn.csv (559)
      Format of campari.decam.windows. pipeline (527): Rule B1 light windows, from 60 days before the first to
      300 after the last light night, as for the DES fits since 23 December (the pipeline itself uses 200). undetected
      (32): SFFT science nights with the same padding; the pseudo-seasons of windows.py cover 2013 to 2017 and do not apply here.
  exposures.csv (54179)
      Exposure-list format plus extras. Every griz exposure on disk with a CCD that contains a supernova. sn_ccds lists
      "name:CCD". inventory: which list it came from; disk_only = found by path, in no November inventory.
      mjd and med_fwhm_px (exposure median, pixels) are from the archive metadata.
  pairs.csv.gz (58577)
      One row per (supernova, exposure). x, y, edge_px from the header WCS of the CCD, before registration. in_window: inside
      the light window. sfft_role: science, baseline (dark epochs of the SFFT baseline), template, combinations, or
      none. A nightly SFFT row counts every exposure of its scope's night. template means selected for a template
      serving the supernova and covering it; the coadd may still have clipped it.
      FWHM (px), SKYSIGMA, MAGZERO, teff (effective exposure time, s): archive metadata of the CCD, often empty.
  pairs_not_on_disk.csv.gz (12675)
      Archive exposures of the same positions that were not found on disk.
  anchors.csv (559 x 4 bands)
      Counts and depth inside and outside the window, usable exposures only (33 px from the edge, not S7, 5 s or more).
  hosts.csv (560), host_neighbours.csv
      Legacy Survey DR11 south. host = extended source of smallest distance in its own half-light radii within 120
      arcsec, brighter than r = 21.5 if there is one within 4 radii. sb_* = model surface brightness of all sources at
      the supernova, before seeing (mag/arcsec2). r24_px, r26_px: major-axis radius at r = 24, 26 mag/arcsec2.
      absorbed_*, flux_*: simulated effect of the package's sky mesh (15 s and 100 s).

VALIDATION TARGETS AND FAKES (built 2026-12-23)
  A site is one supernova; everything is planned per site, within 400 arcsec of the supernova, at positions that fall on
  its CCD in at least 70% of its exposures in the light window and 50% of its anchors (S7, S30, N30 not counted).

  targets_star.csv (3355)    0 to 8 per site, median 8; 14 sites have none
      Standards of the first survey of the ladder des-dr11-dr10-ps1 with 20 r-band standards there, as the package
      selects them, in at least three bands, 15.5 <= r < 20.5 in five bins. Gaia DR4 counterpart within 0.7 arcsec:
      5/6-parameter solution, ruwe < 1.4, ipd_frac_multi_peak <= 2, 10 visibility periods, proper motion <= 5 (else
      <= 10) mas/yr, not VARIABLE or POSSIBLE. Position: Gaia, at the middle of the site's exposure dates.
      Nothing brighter within 15 arcsec, no Gaia source within 8, no Legacy Survey source within 4 mag at 1 to 8 arcsec.
      15 arcsec from supernovae and each other; model galaxy light fainter than r = 23 mag/arcsec2.
      fgcm_id is the identifier in the survey named in `survey` (the column name the gates expect), mag_* are on the DES
      system as the package transforms them.
  targets_blank.csv (2757)   5 per site; 7 sites have none (supernova in a very large galaxy, or no catalogue)
      More than 10 arcsec from every Gaia, Legacy Survey DR11 and standard-star source, 3 half-light radii from galaxies,
      model galaxy light fainter than 26; bright-star circles and bleed strips as in the DES pilot. 9 sites have no
      Legacy Survey sources: PS1 objects instead (39 blanks), no fakes.
  sites.csv (560), site_pairs.csv.gz    what the fake planner reads. run_* is the run of SFFT science epochs, mjd_* the window.
      Every supernova has one run and one window. In a group with several supernovae each site keeps its own.
  fakes/ (8262, digest 967d2d3d321f14cd, seed 20261226)    0 to 20 per site, median 16; 10 sites have none
      mirror 448, twin 2395, bright 2180, gradient 522, host 1625, blank 1092. See campari/decam/fakes.py, "Sites".
      Lit fake epochs: 29% at model r surface brightness above 21 mag/arcsec2 (2302 fakes), 7.4% above 20 (605 fakes).
      58% of the supernovae lie too close to the nucleus for a mirror position 8 arcsec away; twins replace those.
  windows_real.csv           supernovae as windows_sn.csv, 2022sum 59767 to 60154 (its only DEBASS run); stars all time;
                             blanks the window of their site
  exposures_run.csv.gz (53630)    exposures with at least one stamp. 78523 (exposure, CCD) tasks, 1.47 million stamps.
                             More than 90% of the blank and fake light curves have two anchors and five epochs in a band.

CAVEATS
  - Footprints use the archive metadata of the version with the same MD5 as the file on disk where listed, else another
    processing version of the same exposure (same pointing).
  - disk_only exposures were looked up in the directory predicted from the archive pointing. A file stored under another
    directory would be missed and sits in pairs_not_on_disk.csv.gz.
  - Presence of image and mask was checked, not their contents.
  - Shredded or saturated galaxies have poor catalogue models; hosts brighter than r = 11.5 are not reliable.

Note (lead): exposures.csv is stored compressed as exposures.csv.gz (25 MB uncompressed); pandas reads it directly.
build_lists.py writes exposures.csv; gzip it before committing.
