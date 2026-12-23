DECam SMP input lists: DES-SN X1, 2013-08-01 to 2018-02-28, griz, proposal 2012B-0001
Built by decam_runs/des5yr/build_lists.py with the selection functions of ../pilot_s1_c3/build_lists.py
(its README_lists.txt states the rules).
Seed of stars and blanks 20261307, of the fakes 20261407.

X1: centre RA 34.47558 Dec -4.92997 (n=854); reference exposure 685414 (59 CCDs used)
  FGCM entries in the 1.2 deg cone 11021, Gaia 14270, LS DR11 721122
  stars 300 of a pool of 1836; per 0.5 mag bin in r from 17: [95, 106, 142, 147, 205, 252, 364, 453, 72]
  blanks 300 of 44881 surviving trial points

exposures.csv.gz 910; exposures_default.csv.gz 856; exposures_missing.csv 3
targets_sn.csv 1859 (in the DES cosmology list 147); targets_star.csv 300; targets_blank.csv 300; fakes 2300; targets_all.csv 4759
supernovae nearer to another field's centre (in_overlap): 202, by that field {'X2': 113, 'X3': 89}

exposures: band x season, all
caldat  2013  2014  2015  2016  2017  total
band                                       
g         29    59    59    68    68    283
i         27    32    29    36    35    159
r         27    33    30    37    37    164
z         57    60    55    69    63    304
total    140   184   173   210   203    910

exposures: band x season, default_use
caldat  2013  2014  2015  2016  2017  total
band                                       
g         27    55    58    63    65    268
i         27    28    28    33    31    147
r         27    29    29    32    31    148
z         54    58    55    66    60    293
total    135   170   170   194   187    856

exposures by path_origin
path_origin
science_inventory                   906
other_processing_version_on_disk      2
archive_listed+disk_glob              2

exposures by object class
object
DES supernova hex SN-X1    858
DES survey hex 339-55       34
DES survey hex 355-45       18

missing: reason by band
band                                                                                           g
reason                                                                                          
archive-listed, not in either inventory, not on disk: image (archive rows: image=1, dqmask=1)  3
