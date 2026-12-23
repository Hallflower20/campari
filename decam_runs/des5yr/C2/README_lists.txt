DECam SMP input lists: DES-SN C2, 2013-08-01 to 2018-02-28, griz, proposal 2012B-0001
Built by decam_runs/des5yr/build_lists.py with the selection functions of ../pilot_s1_c3/build_lists.py
(its README_lists.txt states the rules).
Seed of stars and blanks 20261301, of the fakes 20261401.

C2: centre RA 54.27430 Dec -29.08856 (n=883); reference exposure 245522 (59 CCDs used)
  FGCM entries in the 1.2 deg cone 12264, Gaia 16745, LS DR11 783514
  stars 300 of a pool of 1941; per 0.5 mag bin in r from 17: [124, 117, 152, 181, 243, 278, 339, 381, 126]
  blanks 300 of 29030 surviving trial points

exposures.csv.gz 933; exposures_default.csv.gz 885; exposures_missing.csv 4
targets_sn.csv 2091 (in the DES cosmology list 193); targets_star.csv 300; targets_blank.csv 300; fakes 2271; targets_all.csv 4962
supernovae nearer to another field's centre (in_overlap): 341, by that field {'C3': 299, 'C1': 42}

exposures: band x season, all
caldat  2013  2014  2015  2016  2017  total
band                                       
g         34    59    61    72    64    290
i         29    30    32    36    34    161
r         32    30    32    37    34    165
z         59    59    63    72    64    317
total    154   178   188   217   196    933

exposures: band x season, default_use
caldat  2013  2014  2015  2016  2017  total
band                                       
g         29    59    60    68    61    277
i         25    30    31    34    31    151
r         27    30    31    34    31    153
z         55    59    62    68    60    304
total    136   178   184   204   183    885

exposures by path_origin
path_origin
science_inventory                   929
archive_listed+disk_glob              3
other_processing_version_on_disk      1

exposures by object class
object
DES supernova hex SN-C2    886
DES survey hex 544-298      34
DES survey hex 525-288       8
DES survey hex 542-278       4
SN-C2                        1

missing: reason by band
band                                                                                           g
reason                                                                                          
archive-listed, not in either inventory, not on disk: image (archive rows: image=1, dqmask=1)  4
