DECam SMP pilot input lists: DES-SN fields S1 and C3, 2013-08-01 to 2018-02-28, griz
Built 2026-12-22 by build_lists.py (seed 20261222).

INPUTS
  science inventory : /pscratch/sd/x/xhall/DESIRT/COSMOLOGY/rerun/des1517-max80-20261219/inventory/local_exposures.csv
  template inventory: /pscratch/sd/x/xhall/DESIRT/COSMOLOGY/rerun/des1517-max80-20261219/inventory/local_template_exposures.csv
  archive metadata  : /pscratch/sd/x/xhall/DESIRT/COSMOLOGY/misc/cosmology/exposures_latest_public_20261214.csv
  DES-SN5YR HEAD    : /pscratch/sd/x/xhall/DESIRT/COSMOLOGY/validation/des_sn_public/DES-SN5YR_c9a4fca/DES-SN5YR_DES_HEAD.FITS.gz
  identifier list   : /global/cfs/cdirs/desicollab/users/xhall/GitHub/DECAM_FOLLOWUP_COSMOLOGY/config/des_sn5yr_hd_cids.csv
  standards         : /global/cfs/cdirs/desicollab/users/xhall/CATALOGS/DES_6yr_CalibStarCat/des_y6_fgcm_v3_3_1
  Gaia DR4          : /global/cfs/cdirs/desicollab/users/xhall/CATALOGS/gaia_dr4/gaia
  The templates/inventory/local_exposures.csv copy (Nov 28) is equal row for row to the science
  inventory used (same values; the rerun copy was chosen).

FIELD CENTRES (median pointing of science-inventory exposures with object naming SN-<field>)
  C1: RA 54.27396  Dec -27.11186  (n=909)
  C2: RA 54.27430  Dec -29.08856  (n=883)
  C3: RA 52.64754  Dec -28.10061  (n=3396)   <- pilot field
  E1: RA 7.87387  Dec -43.00974  (n=854)
  E2: RA 9.49983  Dec -43.99806  (n=816)
  S1: RA 42.81963  Dec -0.00044  (n=789)   <- pilot field
  S2: RA 41.19396  Dec -0.98900  (n=804)
  X1: RA 34.47558  Dec -4.92997  (n=854)
  X2: RA 35.66425  Dec -6.41225  (n=861)
  X3: RA 36.44900  Dec -4.60050  (n=3177)

ROW COUNTS
  exposures.csv 4749; exposures_missing.csv 42; targets_sn.csv 5117; targets_star.csv 600; targets_blank.csv 600

exposures: field x band x season (season = start year of Aug-Feb)
season      2013  2014  2015  2016  2017  total
field band                                     
C3    g       83   150   134   139   157    663
      i       85   200   185   204   230    904
      r       72   146   146   126   156    646
      z      298   387   323   326   354   1688
S1    g       35    57    56    63    56    267
      i       21    31    28    34    29    143
      r       31    31    27    35    29    153
      z       62    54    52    61    56    285
total        687  1056   951   988  1067   4749

exposures_missing: field x band x season (season = start year of Aug-Feb)
season      2013  2014  2015  2016  2017  total
field band                                     
C3    g        3     1     2     0     0      6
      i        5     3     5     0     2     15
      r        2     1     3     1     1      8
      z        5     5     1     0     0     11
S1    g        0     1     0     1     0      2
total         15    11    11     2     3     42

exposures.csv default_use = True (4201 rows): field x band x season
season      2013  2014  2015  2016  2017  total
field band                                     
C3    g       74   115    98   135   116    538
      i       76   165   152   202   191    786
      r       62   112   112   123   115    524
      z      287   350   288   323   312   1560
S1    g       28    52    56    61    54    251
      i       19    27    26    31    27    130
      r       28    27    27    31    27    140
      z       54    54    51    59    54    272
total        628   902   810   965   896   4201

other_processing_version_on_disk rows (default_use False)
 expnum band     caldat field  tag
 369148    i 2014-10-18    C3   vx
 372983    i 2014-10-29    C3 ls10
 371402    z 2014-10-25    C3  ls9
 373348    z 2014-10-30    C3  ls9
 375398    z 2014-11-04    C3  ls9
 364683    g 2014-10-01    S1   vx
 258501    z 2013-11-28    S1  ls9

exposures.csv by field x path_origin
path_origin  archive_listed+disk_glob  other_processing_version_on_disk  science_inventory
field                                                                                     
C3                                 12                                 5               3884
S1                                  4                                 2                842

exposures.csv by field x object class
field                                     C3   S1
object                                           
C26202/HST                               438    0
DES supernova hex SN-C3                 3413    0
DES supernova hex SN-S1                    0  795
other: DES survey hex 419-4 tiling 1       0    4
other: DES survey hex 419-4 tiling 4       0    4
other: DES survey hex 419-4 tiling 5       0    5
other: DES survey hex 419-4 tiling 7       0    2
other: DES survey hex 419-4 tiling 9       0    4
other: DES survey hex 435+6 tiling 1       0    5
other: DES survey hex 435+6 tiling 2       0    5
other: DES survey hex 435+6 tiling 3       0    5
other: DES survey hex 435+6 tiling 8       0    4
other: DES survey hex 435-14 tiling 2      0    5
other: DES survey hex 435-14 tiling 4      0    5
other: DES survey hex 435-14 tiling 6      0    5
other: DES survey hex 485-166 tiling 9     1    0
other: DES survey hex 523-268 tiling 3     4    0
other: DES survey hex 525-288 tiling 1     4    0
other: DES survey hex 525-288 tiling 2     5    0
other: DES survey hex 525-288 tiling 4     4    0
other: DES survey hex 525-288 tiling 5     4    0
other: DES survey hex 525-288 tiling 6     8    0
other: DES survey hex 525-288 tiling 7     4    0
other: DES survey hex 525-288 tiling 8     4    0
other: DES survey hex 525-288 tiling 9     4    0
other: DES survey hex 542-278 tiling 2     4    0
other: DES survey hex 542-278 tiling 3     4    0

exposures.csv exptime (s) by field x band: min / median / max
             min  median    max
field band                     
C3    g     10.0   200.0  200.0
      i     10.0   360.0  360.0
      r     10.0   400.0  400.0
      z     10.0   330.0  330.0
S1    g     10.0   175.0  175.0
      i     90.0   200.0  200.0
      r     90.0   150.0  150.0
      z     90.0   200.0  200.0

missing reasons
field  reason                                                                                       
C3     archive-listed, not in either inventory, not on disk: image (archive rows: image=1, dqmask=1)    40
S1     archive-listed, not in either inventory, not on disk: image (archive rows: image=1, dqmask=1)     2

targets_sn: per field / in DES cosmology list (IDSURVEY 10)
          n  in_list
field               
C3     3418      299
S1     1699      102
  HEAD objects total 19706; DES identifiers in list 1623, of which in HEAD 1623; FAKE values among pilot SNe {'0': 5117}; max distance from centre 1.150 deg; duplicate names 0
  in_overlap per field: {'C3': 455, 'S1': 75}

targets_sn cross-check against PHOT FIELD labels (all epochs of each object)
  objects with each pilot label in HEAD: {'S1': 1636, 'C3': 3128}; of those outside 1.15 deg: {'S1': 0, 'C3': 0} (distinct 0, in cosmology list 0)
  distances of those outside (deg): []
  inside the rule with a label of another field than assigned: 708; without the assigned field's label: 353; with neither S1 nor C3: 353
  breakdown: {'C3 rule, label C2+C3': 185, 'C3 rule, label C1': 151, 'C3 rule, label C1+C3': 151, 'C3 rule, label C2': 139, 'S1 rule, label S2': 63, 'S1 rule, label S1+S2': 19}
  label strings over all HEAD objects: {'X3': 2951, 'C3': 2792, 'X2': 1745, 'S2': 1735, 'E2': 1679, 'C2': 1654, 'S1': 1617, 'X1': 1614, 'C1': 1613, 'E1': 1541, 'E1+E2': 333, 'C2+C3': 185, 'C1+C3': 151, 'X1+X3': 29, 'X1+X2': 26, 'X2+X3': 22, 'S1+S2': 19}

targets_star / targets_blank per field
  S1: stars 300 (pool 6836 isolated candidates; DES Y6 rows in 1.2 deg cone 11575, Gaia 14430); Gaia match 279; with proper motion 276; default_use 279; blanks 300
      r histogram 17.0-17.5:34, 17.5-18.0:34, 18.0-18.5:34, 18.5-19.0:33, 19.0-19.5:33, 19.5-20.0:33, 20.0-20.5:33, 20.5-21.0:33, 21.0-21.5:33
      gaia_variable_flag: {'NON_VARIABLE': 247, 'VARIABLE': 21, nan: 21, 'POSSIBLE': 9, 'NOT_AVAILABLE': 2}
  C3: stars 300 (pool 7090 isolated candidates; DES Y6 rows in 1.2 deg cone 13779, Gaia 16292); Gaia match 293; with proper motion 291; default_use 259; blanks 300
      r histogram 17.0-17.5:34, 17.5-18.0:34, 18.0-18.5:34, 18.5-19.0:33, 19.0-19.5:33, 19.5-20.0:33, 20.0-20.5:33, 20.5-21.0:33, 21.0-21.5:33
      gaia_variable_flag: {'NON_VARIABLE': 247, 'VARIABLE': 41, nan: 7, 'POSSIBLE': 5}

SELECTIONS
  Exposures: proposal 2012B-0001, band griz, caldat in range, pointing within 1.1 deg of S1 or C3
  centre; ooi image and ood mask both exist with non-zero size. Union of science inventory, template
  inventory, and archive-listed exposures found by per-night glob under misc/download/COSMOLOGY.
  Where the archive-listed image file is absent but another processing version of the same exposure
  (same c4d timestamp, matching ooi/ood suffix) is on disk, that pair is used and
  path_origin = other_processing_version_on_disk (check its plver/zeropoint before trusting it).
  SNe: within 1.15 deg of the S1 or C3 centre (field = that pilot field, the nearer if both);
  nearest_des_field = nearest of the ten centres, in_overlap = it differs from field; des_field_label =
  distinct PHOT FIELD values of the object (sliced by HEAD PTROBS_MIN/MAX, joined with +).
  default_use (exposures): object is a DES supernova hex of the row's field and path_origin is not
  other_processing_version_on_disk. default_use (stars): Gaia DR4 phot_variable_flag != VARIABLE.
  Stars: DES Y6 FGCM v3.3.1 columns FGCM_ID, RA, DEC, FLAG in {0,16}, NGOOD_GRIZ > 2,
  MAGERR_STD_GIZ <= 0.05, MAGERR_STD_R <= 0.03, 17.0 <= MAG_STD_R < 21.5;
  within 1.05 deg of centre; no other DES Y6 standard and no Gaia DR4 source within
  6.0 arcsec other than the star's own counterpart (<= 1 arcsec). Equal quota per 0.5 mag bin in r,
  spread over 36 equal-area cells (3 annuli x 12 sectors). Gaia columns: ra, dec, ref_epoch, pmra,
  pmdec, phot_g_mean_mag, phot_variable_flag (mas/yr, pmra includes cos dec).
  Blanks: random within 1.05 deg; > 10.0 arcsec from DES Y6 standards (any flag), Gaia DR4
  and pilot-field DES-SN5YR positions; > 60 arcsec from Gaia G < 13.

CAVEATS
  - Blank positions are NOT guaranteed empty: faint galaxies, faint stars and image artefacts are not
    excluded by DES Y6 standards or Gaia. DES Y6 Gold was not consulted.
  - Star isolation is likewise blind to galaxies and to sources fainter than Gaia/FGCM.
  - No star rows are removed for variability (see default_use) or parallax. Catalogue RA/Dec are FGCM
    positions; apply Gaia proper motion from gaia_ref_epoch where needed. A 1 arcsec match without
    epoch propagation means very high proper motion stars may lack a Gaia match.
  - Targets are spread over a disc; chip gaps and dead CCDs mean not every target is on silicon
    in every exposure.
  - MJD in mjd_or_caldat_note is parsed from the file name timestamp (UTC), not read from headers.
  - exposures.csv includes all 2012B-0001 pointings in the radius, including non-SN ones (C26202/HST
    standard field, wide survey) and short exposures; filter on the 'object' column if unwanted.
  - File existence and size checked only; no checksum and no FITS read.
  - 'Missing' is relative to the archive metadata snapshot of 2026-12-14.
