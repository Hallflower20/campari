DECam SMP input lists: DES-SN E1, 2013-08-01 to 2018-02-28, griz, proposal 2012B-0001
Built by decam_runs/des5yr/build_lists.py with the selection functions of ../pilot_s1_c3/build_lists.py
(its README_lists.txt states the rules).
Seed of stars and blanks 20261303, of the fakes 20261403.

E1: centre RA 7.87387 Dec -43.00974 (n=854); reference exposure 712187 (59 CCDs used)
  FGCM entries in the 1.2 deg cone 12258, Gaia 16361, LS DR11 733111
  stars 300 of a pool of 1671; per 0.5 mag bin in r from 17: [73, 95, 110, 163, 192, 261, 297, 375, 105]
  blanks 300 of 45868 surviving trial points

exposures.csv.gz 901; exposures_default.csv.gz 855; exposures_missing.csv 1
targets_sn.csv 2008 (in the DES cosmology list 144); targets_star.csv 300; targets_blank.csv 300; fakes 2300; targets_all.csv 4908
supernovae nearer to another field's centre (in_overlap): 302, by that field {'E2': 302}

exposures: band x season, all
caldat  2013  2014  2015  2016  2017  off-season  total
band                                                   
g         26    64    65    70    54           1    280
i         25    33    32    37    28           1    156
r         25    35    33    36    28           1    158
z         56    64    64    66    55           2    307
total    132   196   194   209   165           5    901

exposures: band x season, default_use
caldat  2013  2014  2015  2016  2017  off-season  total
band                                                   
g         23    62    65    64    52           1    267
i         22    32    32    32    26           1    145
r         24    32    33    32    26           1    148
z         50    64    64    63    52           2    295
total    119   190   194   191   156           5    855

exposures by path_origin
path_origin
science_inventory                   897
other_processing_version_on_disk      3
archive_listed+disk_glob              1

exposures by object class
object
DES supernova hex SN-E1    857
DES survey hex 90-430       27
DES survey hex 67-440       17

missing: reason by band
band                                                                                           g
reason                                                                                          
archive-listed, not in either inventory, not on disk: image (archive rows: image=1, dqmask=1)  1
