DECam SMP input lists: DES-SN X2, 2013-08-01 to 2018-02-28, griz, proposal 2012B-0001
Built by decam_runs/des5yr/build_lists.py with the selection functions of ../pilot_s1_c3/build_lists.py
(its README_lists.txt states the rules).
Seed of stars and blanks 20261308, of the fakes 20261408.

X2: centre RA 35.66425 Dec -6.41225 (n=861); reference exposure 482773 (59 CCDs used)
  FGCM entries in the 1.2 deg cone 10241, Gaia 13650, LS DR11 683891
  stars 300 of a pool of 1614; per 0.5 mag bin in r from 17: [86, 101, 118, 120, 182, 241, 331, 363, 72]
  blanks 300 of 49680 surviving trial points

exposures.csv.gz 914; exposures_default.csv.gz 865; exposures_missing.csv 3
targets_sn.csv 1914 (in the DES cosmology list 140); targets_star.csv 300; targets_blank.csv 300; fakes 2300; targets_all.csv 4814
supernovae nearer to another field's centre (in_overlap): 147, by that field {'X1': 77, 'X3': 70}

exposures: band x season, all
caldat  2013  2014  2015  2016  2017  total
band                                       
g         32    60    61    68    62    283
i         30    33    30    36    33    162
r         30    33    30    36    32    161
z         57    63    61    66    61    308
total    149   189   182   206   188    914

exposures: band x season, default_use
caldat  2013  2014  2015  2016  2017  total
band                                       
g         27    59    61    64    60    271
i         27    30    30    32    30    149
r         27    30    30    32    30    149
z         54    60    60    64    58    296
total    135   179   181   192   178    865

exposures by path_origin
path_origin
science_inventory           910
archive_listed+disk_glob      4

exposures by object class
object
DES supernova hex SN-X2    865
DES survey hex 355-65       34
DES survey hex 371-55        8
DES survey hex 371-75        4
DES survey hex 339-75        3

missing: reason by band
band                                                                                           g
reason                                                                                          
archive-listed, not in either inventory, not on disk: image (archive rows: image=1, dqmask=1)  3
