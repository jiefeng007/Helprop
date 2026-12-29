# Local input spectra

The solver, design preview and tests run without scientific input files. For flux analysis place your own `LIS.csv` here. It needs a header and three numeric columns in this order.

1. Kinetic energy in GeV per nucleon, positive and strictly increasing.
2. Positive proton differential flux.
3. Positive antiproton differential flux in the same units.

Use a grid spanning the exit energies of interest. The reconstruction uses log-log interpolation and extends the end slopes outside the grid. Optional spectra use two whitespace-separated columns of energy and flux in `proton_reference.txt`, `proton_zhu.txt`, `antiproton_reference.txt` and `antiproton_zhu.txt`. Freeze the input directory before generating a study because its contents are hashed in the run manifest.
