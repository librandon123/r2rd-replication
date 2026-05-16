# Notebook 1: Data Loading and Stationarity Transformations

This notebook walks through loading FRED-MD, applying transformations, and inspecting the resulting panel before any modeling.

## Cells to run

```python
import sys
sys.path.insert(0, "../src")

import pandas as pd
import matplotlib.pyplot as plt
from r2rd.data import load_fred_md, transform_panel, clean_panel
```

## 1. Load raw data

```python
raw, codes = load_fred_md("../data/raw/2026-04-MD.csv")
print(f"Shape: {raw.shape}")
print(f"Date range: {raw.index.min()} to {raw.index.max()}")
print(f"\nTransform code counts:")
print(codes.value_counts().sort_index())
```

## 2. Inspect a few series before/after transformation

```python
sample = ["INDPRO", "RPI", "UNRATE", "CPIAUCSL", "FEDFUNDS"]
fig, axes = plt.subplots(len(sample), 2, figsize=(12, 2*len(sample)))
for i, col in enumerate(sample):
    if col not in raw.columns: continue
    axes[i,0].plot(raw[col])
    axes[i,0].set_title(f"{col} (raw)")
    transformed = apply_transform(raw[col], codes[col])
    axes[i,1].plot(transformed)
    axes[i,1].set_title(f"{col} (code={codes[col]})")
plt.tight_layout()
```

## 3. Build clean panel

```python
panel = transform_panel(raw, codes)
clean = clean_panel(panel, start="1970-01-01", min_coverage=0.95)
print(f"Clean panel: {clean.shape}")
print(f"Date range: {clean.index.min()} to {clean.index.max()}")
```

## 4. Save processed panel

```python
clean.to_parquet("../data/processed/panel.parquet")
```
