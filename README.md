# Physics-Informed Neural Networks for Multi-Depth Soil Moisture Estimation

[![Scientific Reports](https://img.shields.io/badge/Scientific%20Reports-Accepted%20Nov%202026-183E6C)](https://www.nature.com/srep/)
[![Zenodo DOI](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.24350325-blue)](https://doi.org/10.5281/zenodo.24350325)
[![Framework](https://img.shields.io/badge/TensorFlow%202.19%20%7C%20Keras%203-float64-FF6F00)](requirements.txt)
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](LICENSE)

> **Accepted in *Scientific Reports* (Nature Portfolio, November 26, 2026)** — DOI pending Article-in-Press production.

![Closed-loop PINN soil moisture estimation vs. validation](figures/preview_fig1.png)

Repository accompanying the manuscript:

> **Integrating Fundamental Knowledge and Sensor Data: Physics-Informed Neural Networks for Smart Agricultural Water Management**  
> Gregory Conde¹, Sandra M. Guzmán¹, Jorge I. Poveda², and Flavia T. Zambon³  
> ¹ Agricultural and Biological Engineering, Indian River Research and Education Center (IRREC), University of Florida, Fort Pierce, FL, USA  
> ² Department of Electrical and Computer Engineering, University of California, San Diego, CA, USA  
> ³ Institute of Food and Agricultural Sciences, IRREC, University of Florida, Fort Pierce, FL, USA  
> **Zenodo DOI:** `10.5281/zenodo.24350325` | **License:** CC BY 4.0

---

## 1. Repository Contents

```
.
├── README.md                          # This guide
├── requirements.txt                   # Verified Python dependencies
├── pinn_model.py                      # TwoTankPINN branched architecture (29 branches, 375,089 params)
├── tfsolverMIconstrb_float64.py       # Custom TensorFlow float64 RK4 integrator (Δt = 1 h)
├── pinn_training.py                   # Two-stage PINN training pipeline (Stage 1 j1 + Stage 2 RK4 j2 + c1-c3)
├── verify_paper_details.py            # Reproduces Table 2 metrics, mm water-depth errors & date/percentile audit
├── consolidate_master_benchmarks.py   # Reproduces Tables 3 & 4 and Section 1.2 diagnostics (8 models)
├── paper_figures.ipynb                # Reproduces Fig. 1 and interactive previews of Fig. 2 & Fig. 4
├── regenerate_revised_figures.py      # Reproduces publication-formatted Fig. 2 and Fig. 4
├── generate_scatter_figure.py         # Reproduces Fig. 3 (predicted vs. measured parity scatterplots)
├── data/
│   ├── campbell_1h.json               # Training period irrigation on-time fraction (h/h, 841 rows)
│   ├── davis_1h.json                  # Training period weather, rainfall & FAO-56 ET0 (841 rows)
│   ├── irrimeter_1h.json              # Training period 6-depth soil moisture %VWC (840 rows)
│   ├── campbellv_1h.json              # Later / validation period irrigation (1,009 rows)
│   ├── davisv_1h.json                 # Later / validation period weather & ET0 (1,009 rows)
│   └── irrimeterv_1h.json             # Later / validation period 6-depth soil moisture (1,008 rows)
├── weights/
│   └── pinn_weights_H56_lr7.97e-05.weights.h5   # Main trained Full PINN checkpoint
├── benchmark_weights/
│   ├── ablation1_stage1_only.weights.h5         # Stage 1 only (no RK4 j2)
│   ├── ablation2_no_physics.weights.h5          # Unregularized PINN (lambda_c = 0)
│   ├── bb350_s1.weights.h5                      # BlackBox-374k (Stage 1)
│   ├── bb350_s12.weights.h5                     # BlackBox-374k (Stage 1+2)
│   ├── bb24_s1.weights.h5                       # BlackBox-2.2k (Stage 1)
│   └── bb24_s12.weights.h5                      # BlackBox-2.2k (Stage 1+2)
├── results/
│   ├── verification_report.txt                  # Output of verify_paper_details.py
│   ├── benchmark_ablation_master.csv            # Output of consolidate_master_benchmarks.py
│   └── benchmark_ablation_summary.txt           # Formatted Tables 3 & 4 and Section 1.2 summary
└── figures/
    ├── estimation_vs_validation_with_plant_uptake.pdf   # Fig. 1
    ├── error_analysis_heatmap_boxplot.pdf               # Fig. 2
    ├── predicted_vs_measured_scatter.pdf                # Fig. 3
    └── pinn_functions_vertical_by_layer.pdf             # Fig. 4
```

*Note:* All Python scripts and `paper_figures.ipynb` automatically detect both this structured directory layout (`data/`, `weights/`, `benchmark_weights/`, `results/`, `figures/`) and a flat directory layout (if individual files are downloaded from Zenodo into a single folder).

---

## 2. Field Sensor Datasets (`data/`)

Hourly consolidated measurements collected in the Millennium Block citrus research trial at UF/IFAS IRREC (Fort Pierce, Florida, USA):

- **Soil moisture probe (`irrimeter*.json`)**: Sentek Drill & Drop Series II (probe ID `110027923`) installed 20 cm from a tree trunk on a raised sandy Alfisol bed, reporting hourly mean volumetric water content (`moisture_1`–`moisture_6` in `%VWC` at 5, 15, 25, 35, 45, and 55 cm depths), soil temperature, and salinity.
- **Weather station (`davis*.json`)**: Davis Vantage Pro2 reporting hourly accumulated rainfall (`measured_rain_mm_h`, mm/h) and FAO-56 Penman–Monteith reference evapotranspiration (`potential_evapotranspiration_mm_h`, mm/h), along with air temperature, relative humidity, and solar radiation (`wind_speed_m_s` is `0.0` in this export because $ET_0$ was computed upstream).
- **Irrigation sensor (`campbell*.json`)**: Campbell Scientific CR1000X datalogger measuring supply-line conduction as hourly accumulated irrigation on-time fraction (`measurement` in `h/h`, observed values `{0.0, 0.5, 1.0}`).

### Time Spans (UTC, 1-hour step, inner-joined on `timestamp`)
- **Training set (`*_1h.json`)**: `2025-03-28 21:00:00` to `2025-05-02 20:00:00` (840 hourly records, 839 elapsed hours / 1-h transitions).
- **Extended / unseen validation log (`*v_1h.json`)**: `2025-04-24 21:00:00` to `2025-06-05 20:00:00` (1,008 hourly records). Note the intentional overlap with the end of the training files prior to May 2; strict post-training unseen evaluation begins at `time_hours >= 216` (`2025-05-03 21:00:00`, leaving a 25-h buffer after training):
  - **Held-out 3-day benchmark**: `2025-05-03 21:00:00` to `2025-05-06 21:00:00` (73 rows, 72 elapsed hours).
  - **Rolling unseen horizon**: 792 hourly records from `2025-05-03 21:00:00` through `2025-06-05 20:00:00` (evaluated across 30 rolling 3-day windows and 3d/7d/14d/33d continuous rollouts).

---

## 3. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 4. Reproducing All Results, Tables, and Figures

### A. Verify Table 2 Statistics & Study Dates
Evaluates `weights/pinn_weights_H56_lr7.97e-05.weights.h5` via closed-loop `float64` RK4 integration (`Δt = 1 h`) and writes `results/verification_report.txt`:
```bash
python verify_paper_details.py
```

### B. Reproduce Tables 3 & 4 (Benchmarks, Ablations, Rolling Windows, Admissibility, and Section 1.2)
Runs all 8 configurations (Proposed PINN, Persistence, Linear State-Space ODE, BlackBox-374k S1 & S1+2, BlackBox-2.2k S1+2, Ablation 1 Stage-1 Only, and Ablation 2 Unregularized) across training, 3-day test, 30 rolling 3-day windows, 7d/14d/33d horizons, automatic-differentiation Jacobian admissibility checks, daily $pc_i$ depletion, and counterfactual below-30 cm percolation:
```bash
python consolidate_master_benchmarks.py
```
Uses cached weights in `benchmark_weights/` (~1.2 min on CPU). To retrain the benchmark/ablation baselines from scratch (`GLOBAL_SEED = 42`), clear `benchmark_weights/*.weights.h5` before running. Outputs are saved to `results/benchmark_ablation_master.csv` and `results/benchmark_ablation_summary.txt`.

### C. Reproduce Publication Figures (Figs. 1–4)
1. **Figure 1** (`figures/estimation_vs_validation_with_plant_uptake.pdf`): open `paper_figures.ipynb` and run all cells (or run `jupyter nbconvert --to notebook --execute --inplace paper_figures.ipynb`).
2. **Figures 2 & 4** (`figures/error_analysis_heatmap_boxplot.pdf`, `figures/pinn_functions_vertical_by_layer.pdf`):
   ```bash
   python regenerate_revised_figures.py
   ```
3. **Figure 3** (`figures/predicted_vs_measured_scatter.pdf`):
   ```bash
   python generate_scatter_figure.py
   ```

### D. Retrain the Full Proposed PINN from Scratch
Trains `TwoTankPINN(neurons=56)` in `float64` with fixed seed `42` (Stage 1: 3,000 epochs at $\eta_1 = 7.97 \times 10^{-5}$; Stage 2: 1,000 epochs with RK4 tracking loss at $\eta_2 = 5.0 \times 10^{-6}$; $\lambda_{c_1}=113{,}982{,}766$, $\lambda_{c_2}=1{,}773{,}295$, $\lambda_{c_3}=126{,}704{,}656$):
```bash
python pinn_training.py
```
Saves trained weights to `weights/pinn_weights_H56_lr7.97e-05.weights.h5` and training logs to `results/`.

---

## 5. Funding

This research was supported by the United States - Israel Binational Agricultural Research and Development Fund (BARD, Grant ID IS-5774-25) and the Florida Department of Agriculture and Consumer Services (FDACS, Grant ID 33200).
