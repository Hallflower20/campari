DECam SMP input lists: DES-SN E2, 2013-08-01 to 2018-02-28, griz, proposal 2012B-0001
Built by decam_runs/des5yr/build_lists.py with the selection functions of ../pilot_s1_c3/build_lists.py
(its README_lists.txt states the rules).
Seed of stars and blanks 20261304, of the fakes 20261404.

E2: centre RA 9.49983 Dec -43.99806 (n=816); reference exposure 474313 (59 CCDs used)
  FGCM entries in the 1.2 deg cone 12577, Gaia 16705, LS DR11 763802
  stars 300 of a pool of 1723; per 0.5 mag bin in r from 17: [64, 91, 102, 175, 215, 292, 317, 351, 116]
  blanks 300 of 34165 surviving trial points

exposures.csv.gz 870; exposures_default.csv.gz 817; exposures_missing.csv 6
targets_sn.csv 2146 (in the DES cosmology list 176); targets_star.csv 300; targets_blank.csv 300; fakes 2279; targets_all.csv 5025
supernovae nearer to another field's centre (in_overlap): 299, by that field {'E1': 299}

exposures: band x season, all
caldat  2013  2014  2015  2016  2017  off-season  total
band                                                   
g         30    57    60    69    57           1    274
i         20    31    30    37    30           0    148
r         28    31    30    36    30           1    156
z         51    58    59    67    55           2    292
total    129   177   179   209   172           4    870

exposures: band x season, default_use
caldat  2013  2014  2015  2016  2017  off-season  total
band                                                   
g         23    57    60    64    54           1    259
i         18    29    30    32    27           0    136
r         24    29    30    32    27           1    143
z         45    58    59    63    52           2    279
total    110   173   179   191   160           4    817

exposures by path_origin
path_origin
science_inventory                   866
other_processing_version_on_disk      3
archive_listed+disk_glob              1

exposures by object class
object
DES supernova hex SN-E2    817
DES survey hex 88-450       21
DES survey hex 111-440      19
DES survey hex 90-430       13

missing: reason by band
band                                                                                           g  i  z
reason                                                                                                
archive-listed, not in either inventory, not on disk: image (archive rows: image=1, dqmask=1)  1  1  4
