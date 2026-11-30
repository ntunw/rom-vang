# Hanoi Air AI — Hệ thống Quan trắc, Hiệu chuẩn Mùa Nồm & Quy hoạch Mạng lưới PM2.5

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![Model](https://img.shields.io/badge/Model-LightGBM%20CQR-0F766E)
![Dashboard](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-475569)
[![CI](https://github.com/ntunw/rom-vang/actions/workflows/ci.yml/badge.svg)](https://github.com/ntunw/rom-vang/actions/workflows/ci.yml)

Hệ thống ML **offline-first** hiệu chuẩn cảm biến bụi mịn PM2.5 mùa nồm ẩm (`RH ≥ 85%`), chẩn đoán lỗi trực tuyến 5 cấp độ và quy hoạch mạng lưới quan trắc tại Hà Nội trên **123.697 giờ dữ liệu thật** (02/2024–11/2026). Toàn bộ mô hình và artifact kiểm định đã đóng gói sẵn (< 22 MB) để `pytest` và `streamlit run app.py` chạy ngay lập tức sau khi clone.

---

## Kiến trúc Hệ thống

```mermaid
flowchart LR
    A["OpenAQ v3 +<br/>Open-Meteo / CAMS"] --> B["Medallion Silver<br/>(UTC Grid)"]
    B --> C["Sensor Fault Engine<br/>(5 States)"]
    C --> D["Physical Features<br/>(Zero Leakage)"]
    D --> E["Conformalized LightGBM<br/>(Track A & B)"]
    E --> F["Decision Engine &<br/>Streamlit UI"]
```

---

## Kết quả Benchmark Thực địa

Số liệu trích trực tiếp từ [`calibration_benchmark_report.json`](data/gold/calibration_benchmark_report.json), [`station_placement_plan.json`](data/gold/station_placement_plan.json) và [`duty_cycle_simulation.json`](data/gold/duty_cycle_simulation.json).

### Nhánh A — Hiệu chuẩn Cảm biến Giá rẻ (`Dragon 14581375`)

| Khung đánh giá | Mô hình | Số giờ | MAE (µg/m³) | RMSE (µg/m³) | R² | Bias (µg/m³) | Độ phủ `q10–q90` |
|---|---|---:|---:|---:|---:|---:|---:|
| Walk-Forward Full | Cảm biến Thô | 7.080 | 17,88 | 23,54 | -0,222 | +11,96 | — |
| Walk-Forward Full | **Conformal LightGBM** | **7.080** | **10,05** | **14,17** | **0,557** | **+2,95** | **78,02%** |
| Walk-Forward Nồm (`RH ≥ 85%`) | Cảm biến Thô | 3.269 | 19,97 | 25,49 | -0,591 | +17,25 | — |
| **Walk-Forward Nồm (`RH ≥ 85%`)** | **Conformal LightGBM** | **3.269** | **9,78** | **13,08** | **0,581** | **+4,56** | **76,84%** |
| Holdout Độc lập Full (09–11/2026) | Cảm biến Thô → **CQR** | 1.770 | 18,03 → **11,25** | 24,50 → **14,85** | -0,479 → **0,457** | +12,13 → **+4,58** | **73,84%** |
| Holdout Độc lập Nồm (`RH ≥ 85%`) | Cảm biến Thô → **CQR** | 739 | 21,95 → **12,06** | 29,07 → **16,18** | -1,435 → **0,246** | +19,50 → **+5,49** | **69,01%** |

### Nhánh B — Nội suy Không gian `LOSO-CV` trên 16 Trạm Chuẩn (`103.179` giờ)

| Phạm vi | Mô hình | MAE (µg/m³) | RMSE (µg/m³) | R² | Độ phủ `q10–q90` |
|---|---|---:|---:|---:|---:|
| Toàn bộ `LOSO-CV` | Vệ tinh CAMS Thô | 21,25 | 30,42 | -0,187 | — |
| Toàn bộ `LOSO-CV` | Spatial IDW | 11,02 | 17,24 | 0,619 | — |
| **Toàn bộ `LOSO-CV`** | **Residual Conformal LightGBM** | **10,77** | **16,84** | **0,636** | **80,36%** |
| **Mùa Nồm (`RH ≥ 85%`)** | CAMS Thô → **Residual CQR** | 23,65 → **10,59** | 33,51 → **15,98** | -0,689 → **0,616** | **80,09%** |

### Quy hoạch, Bảo trì Dự đoán & ROI (3 Năm)

- **Top 5 quận ưu tiên mở rộng (`≥ 3,0 km`)**: `#1 Đông Anh`, `#2 Long Biên`, `#3 Hoàng Mai`, `#4 Hà Đông`, `#5 Nam Từ Liêm`.
- **Top 5 trạm ưu tiên phục hồi**: `#1 Tây Mỗ`, `#2 Hanoi`, `#3 556 Nguyễn Văn Cừ`, `#4 Hàng Đậu`, `#5 Đầm Trấu`.
- **Adaptive Duty-Cycling**: Giảm **37,82%** giờ laser mùa nồm trên Dragon (**46,93%** toàn cụm), kéo dài tuổi thọ từ `18,0` lên **`21,55`–`23,15` tháng**, giữ **100,0%** đo tối đa khi `PM2.5 ≥ 75 µg/m³`.
- **ROI mạng 25 trạm (5 trạm chuẩn neo + 20 cảm biến AI)**: Chi phí **1.008.200 USD** so với **4.875.000 USD** thuần trạm chuẩn — tiết kiệm **3.866.800 USD (`79,32%`)**, hiệu suất vốn **4,84x** (tốc độ suy luận lô 4.800 dòng: Nhánh A `69,29 ms`, Nhánh B `44,29 ms`).

---

## Cấu trúc Dự án

```text
├── .github/workflows/ci.yml     # CI Ubuntu + Python 3.12 (pytest -v)
├── .streamlit/config.toml       # Khóa Light Executive Theme
├── config.yaml                  # Tọa độ, ngưỡng vật lý, siêu tham số, chi phí ROI
├── app.py                       # Giao diện Streamlit 5 màn hình Top Bar + Carto Positron
├── src/                         # ingest, fault_diagnosis, features, calibration, decision_engine, stress_engine, ui_helpers
├── models/                      # Mô hình Track A & Track B (.joblib)
├── data/                        # Station metadata, Silver diagnosed & Gold benchmarks
└── tests/test_pipeline.py       # 45 unit tests, anti-leakage tests & AppTest 5 màn hình
```

---

## Chạy nhanh trong 3 lệnh

```bash
pip install -r requirements.txt
pytest -v
streamlit run app.py
```
