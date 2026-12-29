# HelProp adiabatic CPU solver

This branch integrates the CPU study with HelProp transport based on upstream revision `f12445b2`. It supports a five-parameter design over D0, indexA, indexB, B0 and current-sheet tilt, with proton runs at both magnetic polarities. The solver uses a 0.2 AU inner reflection radius by default and evolves the adiabatic energy inside 1 AU.

## Radial step control

Both `HelProp` and `ParticleTest` accept `--radial-cap=off` (default), `--radial-cap=first` or `--radial-cap=all`. The equivalent CPU study key is `radial_cap` in [configs/study.json](configs/study.json).

At a selected step, the solver limits the complete outward radial increment to c times the current timestep before computing the energy change. The cap does not change inward or angular increments. The timestep still uses the local diffusion tensor. Clipping changes the statistics of the updates and can affect the spectrum. This option is experimental. A capped step can still overshoot the 100 AU boundary.

With a cap active the trajectory log also records the timestep, proposed radial displacement, light-travel distance and a flag recording whether the cap was applied. The last line is the exit state. A row-plan run may use `--exit-audit=FILE` to retain each launch row, seed, availability, signed energy shift in GeV and exit radius in AU. The signed DELTA histogram retains physical energy gains. Keep the row-plan output for validity and diagnostic flags.

## Origin crossings

After a step, let `q = r + dr`. For `q < 0`, use `|q|` and replace the updated colatitude and azimuth with `pi - theta` and `phi + pi`. This preserves the Cartesian position. If the magnitude is below `rin`, reflect it to `2 * rin - |q|` and increment `nflect`. A positive proposal inside the boundary keeps its direction. The adiabatic energy update uses the final radius. The trajectory log retains the signed increment `dr`.

Use a fresh output directory for the corrected solver. Runs from earlier revisions can diverge at the first inner reflection or origin crossing.

## 1. Build and test

Use a fresh Linux checkout with a C++20 compiler, CMake, Bash, Python 3.11, NumPy and SciPy. The build below reuses an existing installation of libbson and reflect-cpp. NLopt is optional for the legacy distance routine. Set `NLOPT_ROOT` if needed.

    export HELPROP_EXTERN_INSTALL_DIR=/path/to/dependency/prefix
    export HELPROP_BUILD_JOBS=2
    bash scripts/build.sh

The build runs CTest, the synthetic study tests, both-polarity replay checks and radial-cap regression tests. The shell verification script uses `python3.11`. Run `python3.11 -B run.py preview` for a design summary without generating any trajectories. See [local inputs](solar_inputs/README.md) before starting a study.

For a paired comparison with an existing point-28 pilot, supply its manifest and signed diagnostic arrays in the original directory structure. The comparison requires the matching local proton spectrum and a new output directory. It checks the uncapped exits against the pilot by default. For a pilot made before the origin fix, add `--legacy-pilot` to report changed exits and compare both caps to the current uncapped solver using the same seeds.

    python3.11 -B compare_radial_cap.py --pilot /path/to/pilot --out /path/to/new/results

## 2. Make a plan and measure cost first

    python3.11 -B run.py
    cp configs/resources.json my_resources.json
    cp configs/study.json my_study.json
    helprop_study() {
        python3.11 -B run.py "$@" --out "$HOME/helprop_output/adiabatic_001" --config my_study.json --resources my_resources.json
    }
    helprop_study preview
    helprop_study pilot --points 2
    helprop_study pilot-report

Preview needs no compiled solver. All execution stages need Linux, the verified binary and the same library. Edit resources before the first job. Workers run concurrent matrices. Threads apply within each process. Default 3 × 2. cpu_hours is a per-invocation soft allocation converted to wall time by dividing by workers × threads. Running chunks finish before stopping. A single slow trajectory may exceed the budget. A budget stop exits with TimeoutError and is resumable. memory_mb applies only to the virtual parent stack. Allow extra memory for events, probabilities and SciPy. export_mb sets the target archive size, without splitting any individual file.

Run the same command to resume after interruption, or increase --points. Change workers or threads freely. Keep the solver, scripts and study config immutable within a run. Use a new output folder and a unique campaign number (0–254) for independent designs including separate computers. Campaign 255 is for smoke tests. Use the 64 training points for screening and check coverage separately. The 96 coordinates per polarity include 64 train, 12 validation, 12 test and eight refinement candidates. Each polarity is a proton run with A=Z=1. A negative polarity proton can also be folded with the antiproton LIS to study positive-polarity antiprotons. Check the symmetry assumption for any future physics changes.

## 3. Staged investigation

All commands below are separate opt-in stages. Use --polarity 1 or --polarity -1 to generate just one sign, omit it to generate both. Analysis reads all available polarities. A single writer per output is enforced.

    helprop_study pilot
    helprop_study calibrate --screen --points 1
    helprop_study analyze --policy mixed --method linear

Pilot uses 400 particles at every 16th row and both grid endpoints. Read pilot_cost.csv before allocating large budgets. Calibration takes the envelope of the count/stride designs for selected training points, plus equally dense independent repeat and reference streams. At defaults this costs **114 million trajectories per calibration point per polarity**. Do not launch all four calibration points blindly. The default reference and largest candidate each have 19,000 particles on 2,000 rows. Set smaller candidate lists and reference counts in a separate screening config if needed. Retain 400 and stride 16 for pilot. Never claim accuracy from an unresolved reference.

The --screen option uses the union of the nine named baseline allocations and a separate 1,600-particle dense reference. It always reports unresolved at default settings. Drop --screen to expand the same real events to the full calibration. The primary reference folds individual valid particle energies before binning. The binning_max_pct column isolates the histogram approximation. The interpolation column compares reconstructed and dense high-count histograms on omitted rows.

    helprop_study train-data --policy mixed
    helprop_study train-data --policy adaptive
    helprop_study refine --policy adaptive --limit 4
    helprop_study evaluate-data --policy mixed --split validation
    helprop_study reference --split validation --points 1
    helprop_study analyze --policy mixed --method linear
    helprop_study virtual --policy mixed --method linear

Train-data generates matrices only. Choose how many policies to compare. Additional policies reuse particle prefixes and simulate only missing counts. The adaptive schedule estimates per-row noise from the separate pilot and uses changes in log-flux slope to refine row spacing. Refinement ranks candidate coordinates by neighboring train-only log-spectrum variability and distance. It requires completed pilot data on both signs. The default four highest-ranked candidates can be extended to eight.

Generate more validation references by increasing --points. If reference noise exceeds 0.2%, increase --reference-n on reference or calibrate, then analyze again. All complete reference rows use the same smallest accumulated count. Missing rows stay pending. Compare accuracy.csv at equal estimated CPU hours and also compare equal trajectory budgets. Use only validation for choices. Freeze the winning policy and method **before** running evaluate-data and reference with --split test. Repeat analyze and virtual on that frozen selection. The test split must stay independent. No stage promotes a winner automatically.

## 4. Allocation and noise

The original 2,000 TOA rows from 0.43299 to 100 GeV remain in the output. The independently fixed DELTA width is 0.0498084092046023 GeV. The signed bins have edges at integer multiples of this step. For each matrix, column j has center `(first_bin + j + 0.5) * delta_step`. Align matrices on the union of their signed ranges using `first_bin` and zero padding on both sides. The saved `elis_grid` contains the signed centers when `axis_kind` is DELTA. Reconstructing TOA rows does not increase true DELTA resolution.

- dense400 and sparse800/1600/3200/6400 use effectively equal trajectory budgets. n{N}_s{stride} selects one count/stride pair. Endpoints are always simulated.
- alternating launches 600/200 on alternating rows. anchor gives every eighth row 1,800 and the remainder 200, with both endpoints anchored.
- energy applies each band's N densely. mixed applies both stride and N. Each band is [previous upper, upper) except the final inclusive endpoint. Each band includes its first and last available rows. The default mixed design directly simulates 209 rows with 328,400 trajectories.
- custom_policies accepts named integer arrays, one count per TOA row. Use 0 for skipped rows. Always give the first and last rows positive counts. adaptive uses an independent pilot per parameter vector. The count ladder is capped at the configured maximum, so verify its achieved noise.
- Calibration tests the configured count/stride cross product by nested subsampling. It reports the normalized difference between two independent repeats and neighboring error correlations. Shared prefixes are paired comparisons, never independent replicas. Use independent reference seeds to assess prediction errors.
- Estimate simulation cost by counts times measured CPU time per launched particle in each row. Track CPU hours, wall time and throughput separately. A smaller particle budget can still cost more if low energies dominate.

## 5. Data contract and interpretation

The solver keeps both signs of ΔE = E_exit − E_launch. A trajectory is usable when the propagation boundary has been reached at a finite radius with finite positive exit energy. Compression can lower energy in backward propagation.

Use `--row-plan` with `--linear-bin=0` and `--etoa`. Supply `row_index,count,first_seed` as increasing zero-based rows, one per line without a header. Omitted and zero-count rows produce no output. Each emitted line has this layout.

    row E_GeV first_seed count cpu_seconds signed-v2 delta_0 flags_0 ... delta_N-1 flags_N-1

The optional `--exit-audit` retains its five fields of row, seed, boundary availability, signed shift and radius. A signed shift of −1 GeV can be real. Use the separate integer flags for each event.

| Bit value | Meaning |
|---:|---|
| 1 | Valid trajectory. The production histogram and raw flux use this bit only. |
| 2 | An energy increment was negative on a step with q < 0. The energy was computed using the corrected radius. |
| 4 | A negative energy increment occurred on a step whose physical radial interval intersects the 85–95 AU wind transition. Bits 2 and 4 can coincide. |
| 8 | At least one outward radial increment was capped. |

The CPU runner stores ordered `events` in GeV and matching `flags` as uint8 in each signed-v2 NPZ batch. It masks invalid launches while preserving seed offsets. Legacy batches without flags cannot safely distinguish −1 from a failure. Start a new campaign. Reconstruct old shifts only from signed audits or exact replays. The energy grid includes the first and last occupied bins. The reconstruction removes interpolation weight from bins entirely below zero exit energy and uses the positive subinterval midpoint when a bin straddles zero.

Row plans carry their own seeds. Each address reserves 20 bits for particle offsets per row and separate fields for campaign, polarity, point, stream and row. Chunks are atomic so restarting a run reuses the same seed addresses.

Analysis subdirectories are grouped by polarity, policy and method. Use --method linear, pchip or wasserstein. The Wasserstein reconstruction interpolates discrete quantiles and deposits mass on the fixed grid. All methods normalize positive rows and preserve simulated rows. Individual point files contain theta, DELTA centers in elis_grid, full matrices, counts, simulated mask, attempted/valid/failed counts, generated totals, timing, LIS labels, flux and se_pct. SE is a plug-in estimate only for simulated rows. Infinite values mark missing or insufficient statistics. The analysis uses locally supplied LIS spectra, slope variants and any optional reference files in `solar_inputs/`. Positive spectra are interpolated log-log with endpoint slope extrapolation. The transport simulations never depend on the LIS.

- accuracy.csv reports full-grid signed bias, P95, maximum, failures, oracle interpolation errors, noise, peak displacement, distribution width and tails. The oracle uses independent high-count reference anchors and withheld reference rows. Reference SE at most 0.2%, interpolation below 0.2% and final maximum below 1% are screening gates per spectrum. Treat failed or unresolved rows separately. Require all spectra and all independent points before claiming success.
- bands.csv reports band-specific coverage and CPU cost. sensitivity.csv gives descriptive ridge coefficients for five inputs and ten pairwise interactions in unit coordinates. Check rank and coverage before interpretation.
- virtual_audit.csv compares simplex, local quadratic and Wasserstein interpolation with direct reference matrices at withheld coordinates. No extrapolation outside the training hull. Unsupported cases are explicit. A quarter of each default holdout is deliberately interior. The quadratic fit needs at least 21 real training points. Virtual point files include parent IDs, weights and a validation-based reliability proxy. Missing evidence gives NaN. Do not train on unreliable points. Virtual matrices are always separate. Set virtual_ratio before generation to size the pool. Use nested prefixes for later ratio comparisons. Synthetic labels never count as real simulations.

## 6. Export

    helprop_study export

The sibling directory ending in _export contains independent ZIP parts, a JSON manifest of SHA256 values and all recorded prefixes including incomplete stages. Repeating the export verifies and reuses identical parts. Transfer the matching JSON and all parts for one identifier. Unpack together in a fresh directory and check the per-file hashes. Keep original event batches until transfer is verified. Review coverage against manifest.json before analysis. Partial outputs must never be mistaken for completed campaigns.
