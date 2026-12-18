# Milling force-to-deflection experiments

This repository contains exploratory analysis and sequence-modeling experiments for end-milling measurements. The modeling task is to predict the measured tool deflections (`dx`, `dy`) from the corresponding cutting-force components (`Fx`, `Fy`). It is a research notebook project, not a packaged application.

## Experiments

- **Measurement and modal-data exploration** — [`data_visualization.ipynb`](data_visualization.ipynb) reads TDMS and NPZ measurements, examines milling channels and experiment settings, and explores impact-hammer/accelerometer data, frequency spectra, and frequency-response functions. The notebooks discuss settings such as spindle speed, feed per tooth, radial engagement, and tool ID; some interpretation questions remain open.
- **Real-measurement modeling** — [`dl_miling_experiment_v3.ipynb`](dl_miling_experiment_v3.ipynb) prepares a cutting interval, splits it sequentially into 70% training, 10% validation, and 20% test segments with a 3 ms purge gap, and standardizes using training-segment statistics. It compares a static baseline and a 3 ms ridge-regression FIR model with neural sequence models: TCN, LSTM, Transformer, and state-space model (SSM). It also implements a two-stage FIR+TCN hybrid and an Optuna search helper.
- **Simulation and transfer experiment** — [`simulated_dl_miling_experiment_v2.ipynb`](simulated_dl_miling_experiment_v2.ipynb) applies a similar force-to-deflection workflow to simulated data and compares simulation-only training, fine-tuning on 50 ms of real data, and training from scratch on that same real-data budget.
- **Earlier work** — [`archived.ipynb`](archived.ipynb) preserves a previous experiment notebook.

## Recorded results

The following are the saved notebook outputs for the recorded run, not a guarantee of results on other runs or settings. Higher $R^2$ and lower NRMSE indicate better fit. The measurements are sequentially split, so this tests later portions of the same recorded interval rather than generalization to a new tool, setup, or workpiece.

| Real-measurement model | Test $R^2$ (`dx`) | Test $R^2$ (`dy`) | Test NRMSE (`dx`) | Test NRMSE (`dy`) |
| --- | ---: | ---: | ---: | ---: |
| Static baseline | 0.6464 | 0.6808 | 0.5946 | 0.5650 |
| Ridge FIR (3 ms) | 0.9606 | 0.9695 | 0.1984 | 0.1746 |
| TCN | 0.9622 | 0.9763 | 0.1943 | 0.1541 |
| LSTM | 0.9326 | 0.9640 | 0.2596 | 0.1898 |
| SSM | 0.9420 | 0.9473 | 0.2409 | 0.2295 |
| FIR+TCN hybrid | 0.9778 | 0.9804 | 0.1490 | 0.1399 |

In the recorded simulation-to-real comparison, the simulation-trained TCN performed poorly zero-shot (test NRMSE 2.2086 for `dx`, 2.1508 for `dy`). Fine-tuning on 50 ms of real data improved those values to 0.4639 and 0.2611; training from scratch on the same data budget gave 0.2801 and 0.1964. This run therefore does **not** show a benefit from simulation pretraining over the scratch baseline. Interpret these results cautiously: the simulation and measurement units differ, and the notebooks contain exploratory unit scaling and preprocessing choices.

## Repository contents

- `data_visualization.ipynb` — measurement and modal analysis.
- `dl_miling_experiment_v3.ipynb` — modeling on the real measurement.
- `simulated_dl_miling_experiment_v2.ipynb` — modeling on simulated data and real-data transfer comparison.
- `archived.ipynb` — prior iteration.
- `milling_tcn_v2.db` — local Optuna study database, if populated.
- `Neue Versuchsreihe/` — local experimental measurements, calibration/modal data, and images.
- `simulation/simulated_data/` — local simulation force and deflection traces and their combined CSV.

The experimental and simulation data directories are ignored by Git, so they may not be present in a fresh clone. The primary real-data notebook currently expects a filtered NPZ at `Neue Versuchsreihe/Messungen/Kraftmod_fz0,05_Drehzahl12595_Ae1_Wz26_V1_filtered.npz`. Adjust the notebook's `DATA_PATH` if your data is stored elsewhere. The simulation notebook expects its data under `simulation/simulated_data/`.

## Running the notebooks

Open the notebooks in Jupyter or Visual Studio Code with the Python and Jupyter extensions. Use a Python environment with the packages imported by the notebooks, including NumPy, pandas, Matplotlib, SciPy, PyTorch, scikit-learn, statsmodels, Optuna, and `nptdms` for TDMS files. Hardware acceleration is optional; the deep-learning notebook selects CUDA, Apple MPS, or CPU when available.

Start with `data_visualization.ipynb` to inspect the measurement formats, then run the real or simulated modeling notebook after placing its required input data at the expected path. The notebooks include their preprocessing, training, evaluation, and plotting code. No dependency lockfile or automated test suite is currently provided.

## Notes and limitations

- Notebooks are exploratory and contain analysis notes and assumptions that may need confirmation; results can depend on which cells have been run and on the local data files.
- The measured-run model metrics are from one run and a temporal holdout. A separate experiment/run-level holdout is needed before claiming generalization across conditions or tools.
- Simulation-to-real comparisons depend on resampling, offset removal, scaling, and unit conversions. Validate these assumptions before interpreting absolute error values.
