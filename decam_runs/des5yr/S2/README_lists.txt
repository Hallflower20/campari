DECam SMP input lists: DES-SN S2, 2013-08-01 to 2018-02-28, griz, proposal 2012B-0001
Built by decam_runs/des5yr/build_lists.py with the selection functions of ../pilot_s1_c3/build_lists.py
(its README_lists.txt states the rules).
Seed of stars and blanks 20261306, of the fakes 20261406.

S2: centre RA 41.19396 Dec -0.98900 (n=804); reference exposure 266102 (59 CCDs used)
  FGCM entries in the 1.2 deg cone 11303, Gaia 15354, LS DR11 731834
  stars 300 of a pool of 1932; per 0.5 mag bin in r from 17: [98, 141, 150, 193, 208, 292, 358, 428, 64]
  blanks 300 of 37363 surviving trial points

exposures.csv.gz 867; exposures_default.csv.gz 804; exposures_missing.csv 2
targets_sn.csv 1819 (in the DES cosmology list 153); targets_star.csv 300; targets_blank.csv 300; fakes 2292; targets_all.csv 4711
supernovae nearer to another field's centre (in_overlap): 72, by that field {'S1': 72}

exposures: band x season, all
caldat  2013  2014  2015  2016  2017  total
band                                       
g         33    57    56    65    58    269
i         27    35    28    33    30    153
r         29    31    28    36    30    154
z         60    57    52    64    58    291
total    149   180   164   198   176    867

exposures: band x season, default_use
caldat  2013  2014  2015  2016  2017  total
band                                       
g         27    52    54    61    55    249
i         27    28    26    30    28    139
r         27    27    26    31    28    139
z         53    56    51    61    56    277
total    134   163   157   183   167    804

exposures by path_origin
path_origin
science_inventory                   861
other_processing_version_on_disk      6

exposures by object class
object
DES supernova hex SN-S2    810
DES survey hex 404-14       23
DES survey hex 419-4        20
DES survey hex 419-24       14

missing: reason by band
band                                                                                           g
reason                                                                                          
archive-listed, not in either inventory, not on disk: image (archive rows: image=1, dqmask=1)  2
