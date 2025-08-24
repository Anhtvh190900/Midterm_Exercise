# Supervised Learning for Link Prediction in Facebook Ego Networks

## Overview
MLP classifier on 11-D edge features with strict no-leakage:
- **5 Topology**: CN, RA, JC, AA, PA
- **4 Basic Attribute**: sigma_NC, sigma_OC, sigma_JI, sigma_CS
- **2 Derived**: psi_s, xi_s (fit on TRAIN_SUB only)
Artifacts: `model_ann_global_state.pt`, `scaler.pkl`, `derived_params.json`, `global_feature_map.json`.

## Requirements
Python 3.9+
```bash
pip install numpy networkx scikit-learn joblib torch
```
Data: Facebook ego files (`*.feat`, `*.egofeat`, `*.featnames`) and `facebook_combined.txt(.gz)` available under one of:
- `/kaggle/input/facebook-dataset/facebook/facebook`
- `/content/facebook`
- `./facebook`
- Combined graph also searched at common roots.

## How to Run (Jupyter)
1) **Training & Eval** — open `01_train_eval.ipynb`, set paths if needed, **Run All**.  
   Saves: `model_ann_global_state.pt`, `scaler.pkl`, `derived_params.json`, `global_feature_map.json`, `test_predictions.csv`.
2) **Inference (Top‑K)** — open `02_inference_demo.ipynb`, load saved artifacts, run:
```python
from ann_global_onehot import predict_topk
topk = predict_topk(model, scaler, artifacts, q=0, k=10, allow_3hop=True, rerank=True, return_explanations=True)
topk  # list of {node, score, hop, mutuals}
```

## Notes
- Negatives enforce shortest‑path ≥ `MIN_DIST` (configurable).
- Standardization & derived-feature fitting use **TRAIN_SUB only** (no leakage).
- Works with `.txt` or `.gz` combined graph.
