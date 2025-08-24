# README

## Tên dự án
Supervised Learning for Link Prediction in Facebook Ego Networks

## Tổng quan
- Hợp nhất thuộc tính ẩn danh từ các ego thành **global one-hot** cho mọi node.
- Tạo **11-D feature**: 5 topology (CN, RA, JC, AA, PA) + 4 thuộc tính (σNC, σOC, σJI, σCS) + 2 xác suất (ψs, ξs).
- Huấn luyện **MLP** theo **no-leakage** (tính topo trên G_base = G_full \ pos).
- Suy luận **top-K**: xếp hạng ứng viên **2-hop** (fallback 3-hop).

## Chức năng chính
- Nạp & hợp nhất ego features → không gian thuộc tính toàn cục (kích thước D).
- Lấy mẫu positive/negative cân bằng + xây **G_base** không rò rỉ.
- Trích xuất **11-D feature**; chuẩn hóa; huấn luyện; chọn ngưỡng theo **F1** (VALID).
- Inference: dự đoán xác suất liên kết, trả **top-K** (node, p(link), hop, mutuals).

## Yêu cầu
- Python ≥ 3.9
- Cài gói:
```bash
pip install numpy networkx scikit-learn torch joblib
```
- Dữ liệu:
  - `./facebook/` chứa: `*.feat`, `*.egofeat`, `*.featnames`
  - `facebook_combined.txt` hoặc `.gz` ở thư mục gốc

## Cách sử dụng (Jupyter Notebook)
- File: `Midterm_Exercise_AI.ipynb`
- Cells:
  - **Train**: chuẩn bị dữ liệu → build global one-hot → sample pos/neg → trích **11-D** → chuẩn hóa (fit trên training subset) → train MLP → chọn checkpoint theo **PR-AUC (VALID)** → khóa **threshold** theo **F1 (VALID)** → lưu artifacts.
  - **Inference**: nạp artifacts → sinh ứng viên **2-hop** (có thể 3-hop) → trích **11-D** → chuẩn hóa bằng scaler đã lưu → dự đoán xác suất → xếp hạng **top-K**.

**Cấu trúc tối thiểu**
```
project/
  facebook/                  # *.feat, *.egofeat, *.featnames
  facebook_combined.txt(.gz)
  Midterm_Exercise_AI.ipynb  # 2 cells: Train, Inference
```

**Artifacts sinh ra**
- `model_ann_global_state.pt`, `scaler.pkl`
- `global_feature_map.json`, `derived_params.json`
- `test_predictions.csv`

## Đầu ra
- Ma trận đặc trưng đã chuẩn hóa; metric Train/Valid/Test (ROC-AUC, PR-AUC, Accuracy, Precision, Recall, F1).
- Danh sách gợi ý **top-K**: `(node_id, p(link), hop, mutual_friends)`.

## Notes
- **No-leakage**: topo tính trên `G_base = G_full \ pos_edges` khi train.
- **Negatives**: không-cạnh với `shortest_path ≥ 2`.
- **Threshold**: khóa theo VALID (max **F1**) rồi áp cho TEST & inference.

---

## Project name (EN)
Supervised Learning for Link Prediction in Facebook Ego Networks

## Overview (EN)
- Build a **global one-hot** space from anonymized ego features.
- Compose an **11-D** edge feature: 5 topology + 4 attribute similarities + 2 probabilistic.
- Train a compact **MLP** under a **no-leakage** protocol (topology on base graph).
- Rank **2-hop** candidates (fallback 3-hop) for **top-K** friend recommendation.

## How to run (EN, Jupyter)
- Notebook: `Midterm_Exercise_AI.ipynb`
- Cells:
  - **Train**: data prep → global one-hot → sampling → 11-D features → standardize (fit on training subset) → train MLP → select checkpoint by **PR-AUC (VALID)** → fix threshold by **F1 (VALID)** → save artifacts.
  - **Inference**: load artifacts → 2-hop/3-hop candidates → 11-D features → standardize → predict → rank **top-K**.

## Team info
- Đề tài: Supervised Learning for Link Prediction in Facebook Ego Networks
- Học viên: Trương Vũ Hoàng Anh, Bùi Nguyễn Hoài Thương
- Môn học: Thị giác máy tính — Năm học: 2025
- Công cụ: Python, PyTorch, scikit-learn, NetworkX, NumPy
