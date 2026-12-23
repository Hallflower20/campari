"""DECam support for campari scene-modelling photometry.

Layout
------
bundle     Stamp-bundle file format: the contract between staging and fitting.
staging    Raw NOIRLab CP exposure -> calibrated native CCD -> stamp shards.
zeropoint  Per-CCD zeropoints from calibration stars measured with the scene-model PSF.
psf        PSFEx PSF class usable by campari's model builder.
image      snappl Image class backed by one bundle epoch.
runner     Bundle -> campari fit -> light-curve table.

Single-epoch calibration (brighter-fatter, sky, astrometry, PSFEx, reference catalogues, zeropoint driver)
comes from the `decam_cosmology` package, which is imported as a library.
"""
