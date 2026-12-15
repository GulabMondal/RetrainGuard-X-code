# RetrainGuard-X — code, configuration and logs

Code and per-update logs for the manuscript *RetrainGuard-X: Risk-Bounded and Physics-Aware Secure Model Adaptation Against Adversarial Concept Drift in Industrial Control Systems* (IEEE Access, under review).

RetrainGuard-X decides whether a retrained ICS anomaly detector may replace the deployed one. It certifies, on fresh generated attack episodes, that the candidate does not miss more than ε of the attacks a validated anchor detects, re-certifies the deployed model at every update, and composes all tests over an epoch with a finite-horizon error budget.

## Contents

| Folder | What it holds |
|---|---|
| `src/` | Method and experiment code: `rgx2.py` (data loading, generator, trust gate, mass balance, detectors, certificates), `run2.py` (one experiment: dataset × detector × seeds), `tank_sim.py` (emulated water-tank testbed), `prep2204.py`, `prepswat.py` (data preparation) |
| `analysis/` | Scripts that produce every number, table and figure of the paper from the logs (see the map below) |
| `configs/config.json` | All parameters, seeds and dataset splits |
| `logs/` | Raw per-update logs (JSON lines), one record per update; `logs/main` is the main grid, the other folders the revision experiments |
| `results/` | Aggregated results written by the analysis scripts |
| `paper/` | LaTeX tables and macros written by the analysis scripts |

The datasets are **not** included. HAI 21.03 and 22.04 are public (https://github.com/icsdataset/hai). SWaT (2015) must be requested from iTrust, Singapore University of Technology and Design; its terms do not allow redistribution.

## Environment

Python 3.13; torch 2.15, numpy 2.5, scikit-learn 1.9, scipy 1.18, matplotlib 3.11, pandas 3.0, openpyxl 3.1 (`requirements.txt`). All experiments ran on a two-core CPU without a GPU.

## Reproducing the experiments

```bash
pip install -r requirements.txt
# put the datasets under data/ (see configs/config.json for the expected files), then:
python src/prep2204.py          # HAI 22.04 -> data/hai-22.04/hai2204_10s.npz
python src/prepswat.py          # SWaT -> data/swat/swat_10s.npz
python src/tank_sim.py          # emulated testbed -> data/tank_10s.npz
# one experiment = dataset x detector x seeds, e.g.
python src/run2.py hai2103 LSTM 0,1,2,3,4,5,6,7,8,9
# options (environment variables): EPOCHS=10|20|30|-1 (early stopping), NEVAL=2000, TAG=<log folder suffix>
```

Datasets: `hai2103`, `hai2204`, `swat`, `tank`. Detectors: `IF`, `LSTM`, `USAD`, `TRF`. Seeds 0–9. Each run writes one JSON line per update with every decision, ground-truth estimate, certificate count and raw draw outcome, so all statistics can be recomputed without retraining.

## Seeds

Seed `s` fixes, for each sequence: the detector initialisation (`torch.manual_seed`), the certification draws (`numpy.random.default_rng`), and the contamination placement. Evaluation-only draws use an independent stream `10**6 + 1000 s + t (+ dataset offset)`. See `configs/config.json`.

## Map from scripts to the paper

| Output | Script |
|---|---|
| Tables 5–7, 9–14 and Figs. 2, 4–10 | `analysis/analyze2.py`, then `analysis/tables.py`, `analysis/figs.py` |
| Event-level metrics, attack-stratified results | `analysis/analyze3.py` |
| Transfer, uncertainty-aware ground truth, epoch-level intervals, operational comparison | `analysis/analyze4.py` |
| Generator validation by attack category | `analysis/gencat.py` |
| Convergence and training-budget results | `analysis/convergence.py`, `analysis/analyze5.py` |
| Downsampling check | `analysis/dscheck.py` |
| Overhead timings | `analysis/timing2.py` |
| Every number quoted in the text (LaTeX macros) | `analysis/mkmacros.py` |
| Fig. 1 | `analysis/figarch.py` |

## Scope of the guarantees

The capability-loss certificate is exact for the declared generator under the stated assumptions; the false-alarm bound is approximate because one-minute blocks are not fully independent; transfer to real attacks is measured, not guaranteed. See Table *Scope of the guarantees* in the paper.
