DEBASS input lists for the DECam scene-modelling pipeline. Built 2026-12-23.

Run in this order (environment: E=/global/cfs/cdirs/desicollab/users/xhall/envs/campari-decam, PATH=$E/bin:$PATH,
PYTHONDONTWRITEBYTECODE=1, CALIBRATION_ROOT=/global/cfs/cdirs/desicollab/users/xhall/CATALOGS,
SFFT_ROOT=/global/cfs/cdirs/desicollab/users/xhall/GitHub/sfft_archive):

  build_lists.py    targets_sn.csv windows_sn.csv exposures.csv pairs.csv.gz pairs_not_on_disk.csv.gz   (about 15 min)
  summarise.py      anchors.csv, and the anchor distributions on stdout
  build_hosts.py    hosts.csv host_neighbours.csv                                                        (about 10 min)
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
      Format of campari.decam.windows. pipeline (527): Rule B1 light windows. undetected (32): SFFT science nights
      padded by the same 60 and 200 days; the pseudo-seasons of windows.py cover 2013 to 2017 and do not apply here.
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

CAVEATS
  - Footprints use the archive metadata of the version with the same MD5 as the file on disk where listed, else another
    processing version of the same exposure (same pointing).
  - disk_only exposures were looked up in the directory predicted from the archive pointing. A file stored under another
    directory would be missed and sits in pairs_not_on_disk.csv.gz.
  - Presence of image and mask was checked, not their contents.
  - Shredded or saturated galaxies have poor catalogue models; hosts brighter than r = 11.5 are not reliable.

Note (lead): exposures.csv is stored compressed as exposures.csv.gz (25 MB uncompressed); pandas reads it directly.
build_lists.py writes exposures.csv; gzip it before committing.
