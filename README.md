# MW-Twin

Molecular watermarking and patient digital twins for safe insulin delivery over the Internet of Bio-Nano Things (IoBNT).

This repository contains the simulation code, raw results and table/figure scripts for the manuscript

> M. T. A. Chowdhury and F. Ullah. "MW-Twin: Molecular Watermarking and Digital Twins for Safe IoBNT Insulin Delivery." Submitted to *Computer Methods and Programs in Biomedicine* (under review).

## Overview

Implanted nano-sensors report glucose to a bio-cyber gateway over a diffusive molecular link, and the gateway drives an insulin controller. If an attacker injects or replays readings, or if compromised sensors report biased values, the controller can over-dose insulin and cause hypoglycaemia. MW-Twin defends the loop at the gateway with

- a **keyed molecular watermark** on the transmitted frames, so frames without the key are rejected,
- **robust fusion** of several sensors (median, CUSUM-based quarantine),
- a **patient digital twin** (insulin-action and carbohydrate kernels with a two-state Kalman filter for glucose and slow sensor bias), and
- a **safety gate** that holds insulin when the sensors and the twin disagree.

Everything is evaluated end to end on the 30 virtual adults, adolescents and children of the UVA/Padova simulator (simglucose), two days per run (day 1 for enrolment and calibration, day 2 evaluated).

| Config | Defence |
|---|---|
| C0 | No defence |
| C1 | Plausibility checks |
| C2 | Watermark |
| C3 | Watermark + robust fusion |
| C4 | Full MW-Twin (proposed) |

Attacks: `fab` (fabricated frames), `replay`, `sybil`, `insider_bias` (step bias from compromised sensors) and `insider_drift` (slow ramp).

## Results in brief

Against fabricated readings, time below 70 mg/dL fell from 32.8 % without defence (C0) to 1.3 % with MW-Twin (C4), with no loss of time in range when there is no attack. Plausibility checks alone (C1) made the Sybil case worse. A slow drift injected by a majority of colluding sensors is **not** stopped by any configuration, and the paper reports this as a limitation. Full statistics are in `results/analysis_out.txt` and `results/stats.json`.

## Repository layout

```
code/
  mc_phy.py              diffusive molecular link (point transmitter, spherical receiver, Poisson counts)
  phy_experiments.py     link-level Monte Carlo for the watermark
  twin.py                patient digital twin and Kalman filter
  closed_loop.py         closed-loop simulation, all configurations, attacks and ablations
  run_grid.py            parallel driver for every experiment
  merge_c4.py            replaces the C4 rows after the twin-uncertainty fix (see below)
  analysis.py            statistics, Wilcoxon tests and tables
  traces_and_timing.py   glucose traces and per-slot gateway timing
  fig_link.py, fig_radar.py, fig_results.py, figstyle.py    figures
results/
  main.csv, collusion.csv, sweep.csv, ablation.csv          clinical results per run
  phy_results.json, security_summary.csv, stats.json        link and security results
  tune*.csv              tuning runs on training seeds only, never reported as results
  old_v1/, old_v2/       earlier result sets kept for transparency
```

### Note on result versions

The design was revised during the study, after earlier result sets had been produced. The C4 column was rerun after adding the twin's uncertainty to the arbitration step and a rule for a stale twin (`main_c4.csv`, `collusion_c4.csv`), and `merge_c4.py` merges these into `main.csv` and `collusion.csv`. The earlier sets are kept in `old_v1/` and `old_v2/`, and the paper's limitations section states that the design changed after results were seen.

## Installation

```bash
pip install simglucose numpy pandas scipy matplotlib
```

## Reproducing

Run from the `code/` folder.

```bash
python phy_experiments.py
python run_grid.py main ../results/main.csv
python run_grid.py collusion ../results/collusion.csv
python run_grid.py sweep ../results/sweep.csv
python run_grid.py ablation ../results/ablation.csv
python traces_and_timing.py

mkdir -p ../out/figs
python analysis.py           # tables in out/
python fig_link.py; python fig_radar.py; python fig_results.py   # figures in out/figs/
```

The tables and figures can be rebuilt from the result files already in `results/` without rerunning the simulations.

## Citation

The citation will be updated once the paper is published.

```bibtex
@misc{chowdhury2026mwtwin,
  author = {Chowdhury, Md. Tahmid Ashraf and Ullah, Fasee},
  title  = {MW-Twin: Molecular Watermarking and Digital Twins for Safe IoBNT Insulin Delivery},
  year   = {2026},
  url    = {https://github.com/tahmidashraf/MW-Twin}
}
```

## License

The code is released under the [MIT License](LICENSE).

## Contact

Md. Tahmid Ashraf Chowdhury, Department of Computing, Universiti Teknologi PETRONAS, Malaysia.
