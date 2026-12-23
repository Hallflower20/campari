DECam SMP pilot input lists: DES-SN fields S1 and C3, 2013-08-01 to 2018-02-28, griz
Built 2026-12-23 by build_lists.py (seed 20261222).

INPUTS
  science inventory : /pscratch/sd/x/xhall/DESIRT/COSMOLOGY/rerun/des1517-max80-20261219/inventory/local_exposures.csv
  template inventory: /pscratch/sd/x/xhall/DESIRT/COSMOLOGY/rerun/des1517-max80-20261219/inventory/local_template_exposures.csv
  archive metadata  : /pscratch/sd/x/xhall/DESIRT/COSMOLOGY/misc/cosmology/exposures_latest_public_20261214.csv
  DES-SN5YR HEAD    : /pscratch/sd/x/xhall/DESIRT/COSMOLOGY/validation/des_sn_public/DES-SN5YR_c9a4fca/DES-SN5YR_DES_HEAD.FITS.gz
  identifier list   : /global/homes/x/xhall/GitHub/decam-cosmology-pipeline/src/decam_cosmology/data/des_sn5yr_hd_cids.csv
  standards         : /global/cfs/cdirs/desicollab/users/xhall/CATALOGS/DES_6yr_CalibStarCat/des_y6_fgcm_v3_3_1
  Gaia DR4          : /global/cfs/cdirs/desicollab/users/xhall/CATALOGS/gaia_dr4/gaia
  LS DR11           : /global/cfs/cdirs/desicollab/users/xhall/CATALOGS/LSDR11/ls_dr11_south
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
  The first lists are kept as targets_star_v1.csv and targets_blank_v1.csv (superseded: star positions
  were the FGCM catalogue positions; blanks ignored faint galaxies and bright-star artefacts).
  S1: stars 300 (pool 1962), blanks 300; reference exposure 376681 (59 CCDs used); stars per CCD 5-6 on 59 CCDs; blanks per CCD 5-6 on 59 CCDs
      star r histogram  17.0-17.5:34, 17.5-18.0:34, 18.0-18.5:34, 18.5-19.0:33, 19.0-19.5:33, 19.5-20.0:33, 20.0-20.5:33, 20.5-21.0:33, 21.0-21.5:33
      candidates per bin 17.0-17.5:116, 17.5-18.0:136, 18.0-18.5:159, 18.5-19.0:178, 19.0-19.5:227, 19.5-20.0:285, 20.0-20.5:366, 20.5-21.0:432, 21.0-21.5:63
      selected stars: Gaia-FGCM sep median 0.017, >0.1: 12, >0.2: 2 arcsec; gaia_variable_flag {'NON_VARIABLE': 300}
      LS DR11 rows in cone 642564; blank trial points surviving all cuts 67531; nearest-source separation of blanks min 10.0 / median 11.4 arcsec
      Gaia stars within 1.05 deg brighter than G: {16: 1253, 13: 213, 10: 20, 8: 6, 6: 0}; brightest in the 1.2 deg cone G = 6.28
  C3: stars 300 (pool 1894), blanks 300; reference exposure 688551 (59 CCDs used); stars per CCD 5-6 on 59 CCDs; blanks per CCD 5-6 on 59 CCDs
      star r histogram  17.0-17.5:34, 17.5-18.0:34, 18.0-18.5:34, 18.5-19.0:33, 19.0-19.5:33, 19.5-20.0:33, 20.0-20.5:33, 20.5-21.0:33, 21.0-21.5:33
      candidates per bin 17.0-17.5:109, 17.5-18.0:109, 18.0-18.5:143, 18.5-19.0:198, 19.0-19.5:230, 19.5-20.0:270, 20.0-20.5:317, 20.5-21.0:348, 21.0-21.5:170
      selected stars: Gaia-FGCM sep median 0.010, >0.1: 16, >0.2: 10 arcsec; gaia_variable_flag {'NON_VARIABLE': 300}
      LS DR11 rows in cone 764271; blank trial points surviving all cuts 34494; nearest-source separation of blanks min 10.0 / median 10.9 arcsec
      Gaia stars within 1.05 deg brighter than G: {16: 1242, 13: 207, 10: 19, 8: 2, 6: 0}; brightest in the 1.2 deg cone G = 7.19

Gaia - FGCM separation, whole FGCM standard-star population within 1.15 deg of the pilot centres (Gaia DR4 at epoch 2015.9, match <= 1 arcsec;
dRA cos dec and dDec are FGCM minus Gaia, arcsec)
  S1: FGCM entries 10812, without Gaia within 1 arcsec 1816 (16.8%)
  C3: FGCM entries 12868, without Gaia within 1 arcsec 2787 (21.7%)
  both: all matched                      n= 19077  median 0.015  90% 0.049  >0.1:   790 (4.1%)  >0.2:   268 (1.4%)  median dRA +0.003 dDec -0.006
  both: good griz (FLAG 0/16, NGOOD>2)   n= 17576  median 0.014  90% 0.047  >0.1:   690 (3.9%)  >0.2:   225 (1.3%)  median dRA +0.003 dDec -0.006
  both: good + PM, ruwe<1.4, pm<=10      n=  9632  median 0.013  90% 0.041  >0.1:   347 (3.6%)  >0.2:   121 (1.3%)  median dRA +0.002 dDec -0.006
  both: no Gaia PM (position at 2017.5)  n=   583  median 0.021  90% 0.068  >0.1:    32 (5.5%)  >0.2:    14 (2.4%)  median dRA -0.004 dDec -0.001
  S1: all matched                        n=  8996  median 0.016  90% 0.047  >0.1:   335 (3.7%)  >0.2:   107 (1.2%)  median dRA +0.002 dDec -0.009
  S1: good griz (FLAG 0/16, NGOOD>2)     n=  7989  median 0.015  90% 0.043  >0.1:   269 (3.4%)  >0.2:    76 (1.0%)  median dRA +0.003 dDec -0.010
  S1: good + PM, ruwe<1.4, pm<=10        n=  4610  median 0.014  90% 0.040  >0.1:   141 (3.1%)  >0.2:    47 (1.0%)  median dRA +0.002 dDec -0.009
  S1: no Gaia PM (position at 2017.5)    n=   271  median 0.020  90% 0.062  >0.1:    13 (4.8%)  >0.2:     6 (2.2%)  median dRA -0.005 dDec -0.002
  C3: all matched                        n= 10081  median 0.013  90% 0.051  >0.1:   455 (4.5%)  >0.2:   161 (1.6%)  median dRA +0.003 dDec -0.003
  C3: good griz (FLAG 0/16, NGOOD>2)     n=  9587  median 0.013  90% 0.050  >0.1:   421 (4.4%)  >0.2:   149 (1.6%)  median dRA +0.003 dDec -0.004
  C3: good + PM, ruwe<1.4, pm<=10        n=  5022  median 0.012  90% 0.043  >0.1:   206 (4.1%)  >0.2:    74 (1.5%)  median dRA +0.002 dDec -0.003
  C3: no Gaia PM (position at 2017.5)    n=   312  median 0.023  90% 0.084  >0.1:    19 (6.1%)  >0.2:     8 (2.6%)  median dRA -0.004 dDec +0.000
  both clean, 0 <= r < 17                n=   881  median 0.013  90% 0.032  >0.1:    22 (2.5%)  >0.2:     6 (0.7%)  median dRA +0.004 dDec -0.008
  both clean, 17 <= r < 18               n=  1050  median 0.015  90% 0.035  >0.1:    26 (2.5%)  >0.2:     9 (0.9%)  median dRA +0.004 dDec -0.009
  both clean, 18 <= r < 19               n=  1524  median 0.013  90% 0.039  >0.1:    52 (3.4%)  >0.2:    17 (1.1%)  median dRA +0.002 dDec -0.007
  both clean, 19 <= r < 20               n=  2350  median 0.013  90% 0.041  >0.1:    86 (3.7%)  >0.2:    30 (1.3%)  median dRA +0.002 dDec -0.006
  both clean, 20 <= r < 20.5             n=  1580  median 0.013  90% 0.041  >0.1:    64 (4.1%)  >0.2:    20 (1.3%)  median dRA +0.001 dDec -0.005
  both clean, 20.5 <= r < 21             n=  1744  median 0.013  90% 0.044  >0.1:    66 (3.8%)  >0.2:    26 (1.5%)  median dRA +0.001 dDec -0.004
  both clean, 21 <= r < 21.5             n=   485  median 0.012  90% 0.063  >0.1:    29 (6.0%)  >0.2:    13 (2.7%)  median dRA -0.000 dDec -0.003
  both clean, 21.5 <= r < 25             n=    18  median 0.012  90% 0.089  >0.1:     2 (11.1%)  >0.2:     0 (0.0%)  median dRA -0.000 dDec -0.005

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
  other_processing_version_on_disk. default_use (stars): all True (variables are already removed).
  Stars: DES Y6 FGCM v3.3.1, FLAG in {0,16}, NGOOD_GRIZ > 2, MAGERR_STD_GIZ <= 0.05, MAGERR_STD_R <= 0.03,
  17.0 <= MAG_STD_R < 21.5, within 1.05 deg of centre. Gaia DR4 counterpart within 1 arcsec (Gaia at
  epoch 2015.9) with pmra and pmdec, astrometric_params 31 or 95 (5/6-parameter), ruwe < 1.4,
  ipd_frac_multi_peak <= 2, visibility_periods_used >= 10, total pm <= 10.0 mas/yr, phot_variable_flag
  not VARIABLE or POSSIBLE. Isolation: no other Gaia or FGCM source within 8 arcsec, none brighter within
  15 arcsec (Gaia G against G, FGCM r against r). At least 15 arcsec from every targets_sn.csv position.
  ra, dec = Gaia position propagated to the epoch;
  fgcm_ra, fgcm_dec = catalogue position. Magnitude: equal share per 0.5 mag bin in r, short bins give all
  they have and the others take up the deficit. Spread: least-filled CCD first, on silicon > 20.0 arcsec
  from an edge in one reference exposure per field, CCDs (2, 31, 61) excluded.
  Blanks: random within 1.05 deg, same CCD spreading; > 10.0 arcsec from every DES Y6 FGCM, Gaia DR4
  and LS DR11 source (all types); > 3 SHAPE_R (capped 180 arcsec) from extended LS sources;
  > 15.0 arcsec from SN targets and new stars; Gaia G < 16/13/10/8 excluded to 30/60/120/300 arcsec;
  and a strip +-10.0 arcsec in Dec, +-300.0 arcsec in RA about G < 10.0 stars (bleed trails along CCD columns).
  nearest_* columns: closest catalogued source in the three catalogues (magnitude band given; blank if none).

CAVEATS
  - Blanks avoid catalogued sources only. Sources below the LS DR11 limit, ghosts, satellite trails,
    cosmic rays, crosstalk and bad columns are not excluded; no image or mask pixel was inspected.
  - Blanks are in unusually empty sky (few percent of the area passes), so they under-sample the typical
    background of a supernova position (faint-neighbour and host light). LS DR11 may include DECam data
    from the same exposures being fitted.
  - Magnitude and isolation cuts use catalogues; unresolved companions can remain.
  - Stars are limited to the Gaia magnitude limit and to clean astrometry; the faint bins thin out.
  - Stars are not filtered on parallax. Offsets below about 0.01 arcsec from the propagation to a single
    epoch remain (pm <= 10 mas/yr over +-2.5 yr is at most 25 mas, 0.1 px; parallax ignored).
  - The separation statistics use Gaia at 2015.9, not at each star's FGCM epoch; sources without a Gaia
    proper motion stay at 2017.5.
  - CCD footprints come from one exposure per field: dithers and dead amplifiers mean not every target is
    on silicon in every exposure. The dead-CCD list is from prior knowledge of DECam, not from the data.
  - fakes/, targets_real.csv and targets_all.csv built from the earlier lists need rebuilding.
  - MJD in mjd_or_caldat_note is parsed from the file name timestamp (UTC), not read from headers.
  - exposures.csv includes all 2012B-0001 pointings in the radius, including non-SN ones (C26202/HST
    standard field, wide survey) and short exposures; filter on default_use or 'object'.
  - File existence and size checked only; no checksum. Pixel data were not read.
  - 'Missing' is relative to the archive metadata snapshot of 2026-12-14.
