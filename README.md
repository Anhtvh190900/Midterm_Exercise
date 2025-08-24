# Supervised Learning for Link Prediction in Facebook Ego Networks

## Overview
End-to-end pipeline for link prediction on Facebook ego networks using **global one-hot profile attributes** and **topology features**. We build an 11-D edge representation (5 topology + 4 attribute + 2 derived) and train an MLP under strict **no-leakage** rules. Includes a `top‑K` recommendation function over 2–3 hop candidates.

## Key Features
- Discover & Load: read `facebook_combined.txt(.gz)` and ego files (`*.feat`, `*.egofeat`, `*.featnames`).
- Global One‑Hot: unify anonymized features across egos into a D‑dim vector per node.
- Sampling (no‑leakage): sample pos/neg pairs; compute topology on `G_base = G_full − pos_edges`.
- Features (11): `CN, RA, JC, AA, PA` + `σNC, σOC, σJI, σCS` + derived `ψs, ξs` (fit on TRAIN_SUB).
- Standardize: z‑score by TRAIN_SUB stats.
- Model: MLP(11 → 150 → 64 → 2), ReLU, Cross‑Entropy, Adam, weight decay `1e-5`.
- Validation: track ROC‑AUC & PR‑AUC; pick best epoch by **PR‑AUC**; choose threshold on VALID by **max F1**.
- Inference: generate 2‑hop (fallback 3‑hop) candidates, score with MLP, return Top‑K.

## Requirements
- Python ≥ 3.9
- `pip install numpy networkx scikit-learn torch joblib`

## How to Run
### 1) Training (build features, train MLP, save artifacts)
```bash
python ann_global_onehot.py
```
Outputs:
- `model_ann_global_state.pt`, `scaler.pkl`, `derived_params.json`, `global_feature_map.json`
- `test_predictions.csv`
- Console metrics for TRAIN(SUB)/VALID/TEST

### 2) Inference (Top‑K recommendation)
Inside the same repo, use the provided `predict_topk(...)` (in the inference script) after training:
```python
from ann_global_onehot import predict_topk, train_pipeline_ANN
# If you just trained in the same process:
model, scaler, artifacts = train_pipeline_ANN()  # or load saved artifacts in your own loader
print(predict_topk(model, scaler, artifacts, q=0, k=10, allow_3hop=True, rerank=True, return_explanations=True))
```
Return format: list of dicts `{node, score, hop, mutuals}` sorted by probability.

## Data Layout (expected)
```
/path/to/facebook/
  ├─ 0.feat, 0.egofeat, 0.featnames
  ├─ 107.feat, 107.egofeat, 107.featnames
  └─ ...
facebook_combined.txt  (or facebook_combined.txt.gz)
```

## Outputs
- Trained model + scaler + derived-params (JSON) + global feature map (JSON).
- Test metrics: ROC‑AUC, PR‑AUC, Accuracy, Precision, Recall, F1, Confusion Matrix.
- Top‑K friend recommendations for a query node.

## Team Information (Vietnamese)
- **Đề tài:** Học có giám sát cho dự đoán liên kết trên Facebook Ego Networks
- **Học viên:** Trương Vũ Hoàng Anh, Bùi Nguyễn Hoài Thương
- **Môn học:** Thị giác máy tính
- **Năm học:** 2025
- **Công cụ:** Python, PyTorch, NetworkX, scikit‑learn, NumPy
