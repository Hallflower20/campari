DECam SMP input lists: DES-SN X3, 2013-08-01 to 2018-02-28, griz, proposal 2012B-0001
Built by decam_runs/des5yr/build_lists.py with the selection functions of ../pilot_s1_c3/build_lists.py
(its README_lists.txt states the rules).
Seed of stars and blanks 20261309, of the fakes 20261409.

X3: centre RA 36.44900 Dec -4.60050 (n=3177); reference exposure 268779 (59 CCDs used)
  FGCM entries in the 1.2 deg cone 12387, Gaia 14189, LS DR11 728122
  stars 300 of a pool of 1760; per 0.5 mag bin in r from 17: [103, 98, 108, 162, 196, 231, 346, 418, 98]
  blanks 300 of 38423 surviving trial points

exposures.csv.gz 3240; exposures_default.csv.gz 3183; exposures_missing.csv 7
targets_sn.csv 3059 (in the DES cosmology list 267); targets_star.csv 300; targets_blank.csv 300; fakes 2289; targets_all.csv 5948
supernovae nearer to another field's centre (in_overlap): 96, by that field {'X1': 57, 'X2': 39}

exposures: band x season, all
caldat  2013  2014  2015  2016  2017  total
band                                       
g         65   104    95   116   121    501
i        110   153   145   181   173    762
r         61   102   103   120   118    504
z        279   313   264   302   315   1473
total    515   672   607   719   727   3240

exposures: band x season, default_use
caldat  2013  2014  2015  2016  2017  total
band                                       
g         63    99    94   108   119    483
i        109   150   144   177   170    750
r         61    98   102   116   116    493
z        272   310   263   300   312   1457
total    505   657   603   701   717   3183

exposures by path_origin
path_origin
science_inventory                   3227
archive_listed+disk_glob               7
other_processing_version_on_disk       6

exposures by object class
object
DES supernova hex SN-X3    3187
DES survey hex 371-55        25
DES survey hex 355-45        19
DES survey hex 371-34         6
Saturation test               2
nan                           1

missing: reason by band
band                                                                                           g  r  z
reason                                                                                                
archive-listed, not in either inventory, not on disk: image (archive rows: image=1, dqmask=1)  3  2  2
