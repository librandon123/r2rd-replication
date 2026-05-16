# R2-RD Replication

Replication of the Robust Rolling Regime Detection (R2-RD) framework from Hirsa, Xu, and Malhotra (2024), "Robust Rolling Regime Detection (R2-RD): A Data-Driven Perspective of Financial Markets" (SSRN 4729435).

## Goal

Reproduce the macroeconomic regime detection results on the FRED-MD dataset, including:
- Initial Gaussian HMM fit with BIC + Silhouette model selection
- Rolling retraining with temporal ensemble (parameter initialization from previous fits)
- Label assignment via the integer-programming formulation
- Threshold policy for detecting emerging regimes (the post-2008 5th regime)
- Regime evolution traces showing non-stationarity of regime characteristics

## Structure

```
.
├── src/r2rd/           Core package
│   ├── data.py         FRED-MD loading and stationarity transforms
│   ├── preprocess.py   Standardization and PCA
│   ├── hmm_fit.py      HMM fitting wrappers around hmmlearn
│   ├── selection.py    BIC and Silhouette model selection
│   ├── assignment.py   Label assignment IP (Hungarian)
│   ├── threshold.py    Threshold policy for emerging regimes
│   ├── rolling.py      Main rolling refit loop
│   └── eval.py         Diagnostics and evaluation
├── notebooks/          Exploratory work, one notebook per stage
├── data/               raw/ (FRED-MD CSV), processed/ (transformed panel)
├── configs/            YAML configs for experiments
├── results/            Saved model artifacts and figures
└── tests/              Unit tests, especially for assignment and HMM fit
```

## Roadmap

- [ ] Stage 1: Data pipeline (load FRED-MD, apply transforms, build panel)
- [ ] Stage 2: PCA preprocessing
- [ ] Stage 3: Single Gaussian HMM fit + model selection (BIC, Silhouette)
- [ ] Stage 4: Toy Baum-Welch from scratch (for understanding, not production)
- [ ] Stage 5: Label assignment IP
- [ ] Stage 6: Rolling refit loop with temporal initialization
- [ ] Stage 7: Threshold policy for K+1 regime detection
- [ ] Stage 8: Regime evolution traces (replicating Figure 14 of paper)
- [ ] Stage 9: Comparison with single-fit GMM baseline
- [ ] Stage 10: Sanity checks against NBER recessions

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## References

- Hirsa, Xu, Malhotra (2024). R2-RD. SSRN 4729435.
- McCracken & Ng (2016). FRED-MD: A Monthly Database for Macroeconomic Research. JBES.
