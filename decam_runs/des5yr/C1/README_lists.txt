DECam SMP input lists: DES-SN C1, 2013-08-01 to 2018-02-28, griz, proposal 2012B-0001
Built by decam_runs/des5yr/build_lists.py with the selection functions of ../pilot_s1_c3/build_lists.py
(its README_lists.txt states the rules).
Seed of stars and blanks 20261300, of the fakes 20261400.

C1: centre RA 54.27396 Dec -27.11186 (n=909); reference exposure 362881 (59 CCDs used)
  FGCM entries in the 1.2 deg cone 12695, Gaia 16837, LS DR11 745945
  stars 300 of a pool of 2070; per 0.5 mag bin in r from 17: [94, 129, 146, 180, 262, 314, 355, 375, 215]
  blanks 300 of 36551 surviving trial points

exposures.csv.gz 967; exposures_default.csv.gz 910; exposures_missing.csv 6
targets_sn.csv 1966 (in the DES cosmology list 176); targets_star.csv 300; targets_blank.csv 300; fakes 2288; targets_all.csv 4854
supernovae nearer to another field's centre (in_overlap): 284, by that field {'C3': 243, 'C2': 41}

exposures: band x season, all
caldat  2013  2014  2015  2016  2017  total
band                                       
g         34    56    64    76    72    302
i         31    29    31    39    36    166
r         34    29    32    40    36    171
z         64    58    61    76    69    328
total    163   172   188   231   213    967

exposures: band x season, default_use
caldat  2013  2014  2015  2016  2017  total
band                                       
g         28    56    62    71    70    287
i         26    29    30    36    34    155
r         28    29    30    36    34    157
z         56    58    60    71    66    311
total    138   172   182   214   204    910

exposures by path_origin
path_origin
science_inventory                   964
other_processing_version_on_disk      2
archive_listed+disk_glob              1

exposures by object class
object
DES supernova hex SN-C1    912
DES survey hex 542-278      39
DES survey hex 559-268       7
DES survey hex 541-258       4
DES survey hex 523-268       4
object                       1

missing: reason by band
band                                                                                           g  i
reason                                                                                             
archive-listed, not in either inventory, not on disk: image (archive rows: image=1, dqmask=1)  5  1
