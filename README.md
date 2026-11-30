# Air Sensor Control System

Hệ thống giám sát chất lượng không khí thực địa **offline-first** cho Hà Nội: hiệu chuẩn cảm biến bụi mịn PM2.5 giá rẻ dưới tác động ngưng tụ mùa nồm, chẩn đoán lỗi phần cứng 5 cấp độ theo thời gian thực và tối ưu hóa quy hoạch mạng lưới trạm quan trắc trên **123.697 giờ dữ liệu thật** (02/2024–11/2026).

[![CI](https://github.com/ntunw/rom-vang/actions/workflows/ci.yml/badge.svg)](https://github.com/ntunw/rom-vang/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![Model](https://img.shields.io/badge/Model-LightGBM%20CQR-0F766E)
![Dashboard](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-475569)

| Quy mô dữ liệu thực địa | Giảm sai số mùa nồm (`RH >= 85%`) | Độ phủ tin cậy không gian (`LOSO-CV`) | Tiết kiệm chi phí 3 năm (25 trạm) |
|---|---|---|---|
| **123.697 giờ** (17 cảm biến, 2024–2026) | **-51,0% MAE** (`19,97 → 9,78 µg/m³`) | **80,36%** (R² = `0,636`, `q10–q90`) | **79,32%** (3.866.800 USD so với thuần chuẩn) |

---

## Bối cảnh thực địa và bài toán kỹ thuật tại Hà Nội

Kiểm toán trực tiếp dữ liệu lịch sử OpenAQ v3, khí tượng Open-Meteo (UTC) và sản phẩm vệ tinh CAMS giai đoạn `2024-02-01` đến `2026-11-29` chỉ ra 3 thách thức kỹ thuật cốt lõi khi vận hành mạng lưới đo bụi mịn tại Hà Nội:

1. **Suy giảm mật độ mạng lưới trạm chuẩn mặt đất**: Trong tổng số 35 cảm biến chuẩn (`REFERENCE`) từng ghi nhận trên địa bàn Hà Nội, cụm lịch sử 2024–2025 chỉ giữ được 13 trạm; đến nửa cuối năm 2026 chỉ còn **4 trạm chuẩn** hoạt động xuyên suốt (`7772032`, `7772087`, `13502151`, `13502154`, ngoài ra trạm `13502150` ngừng từ 07/2026). Độ thưa trạm tạo ra vùng mù bất định lớn tại các khu vực ngoại vi và ven đô như **Đông Anh, Long Biên, Hà Đông, Hoàng Mai**.
2. **Tán xạ giả do hút ẩm trong mùa nồm (`RH >= 85%`)**: Độ ẩm đạt ngưỡng `>= 85%` chiếm **50,72%** tổng số giờ tháng 2–3/2026 trên cụm hoạt động 2025–2026 (`n = 6.826` giờ) và **46,17%** số giờ tập Walk-Forward Nhánh A (`3.269 / 7.080` giờ). Trong điều kiện ẩm cao và chênh lệch điểm sương thấp, hạt sol khí trương nở kích thước khiến cảm biến quang học giá rẻ (`Dragon 14581375`) đọc vọt sai số trung bình **+17,25 µg/m³** (Walk-Forward) và **+19,50 µg/m³** (Holdout độc lập), đẩy MAE thô lên `19,97–21,95 µg/m³`.
3. **Nhiễu phần cứng đặc thù ngoài thực địa**: Chuỗi dữ liệu thực tế chứa đồng thời các trạng thái hư hỏng nghiêm trọng. Trạm chuẩn Minh Khai - Bắc Từ Liêm (`7772087`) ghi nhận **69 giờ** kẹt giá trị (`FAULT_FLATLINE`) và **4 giờ** xung đột biến (`FAULT_SPIKE`) trong cụm 2025–2026 (`health_score = 15,42/100`), cùng **36 giờ** `FAULT_SPIKE` trong cụm 2024–2025; cảm biến giá rẻ `Dragon (14581375)` ghi nhận **2.212 giờ** trôi nền (`SUSPECT_DRIFT`), **7 giờ** `FAULT_FLATLINE` và **1 giờ** `FAULT_SPIKE`.

---

## Kiến trúc hệ thống và luồng dữ liệu

```mermaid
flowchart LR
    A["OpenAQ v3 + Open-Meteo / CAMS"] --> B["Lớp Silver (Lưới 1h UTC)"]
    B --> C["SensorFaultEngine (5 trạng thái)"]
    C --> D["Đặc trưng vật lý (Zero Leakage)"]
    D --> E["Conformal LightGBM (Nhánh A & B)"]
    E --> F["Decision Engine & Streamlit 5 màn hình"]
```

### Nguyên lý thiết kế cốt lõi

- **Tại sao chọn Conformalized LightGBM Quantile Regression (CQR)**: Mô hình dự báo trực tiếp ba phân vị `q10`, `q50`, `q90` kết hợp hiệu chỉnh phân vị Conformal trên phần dư ngoài mẫu để cung cấp dải tin cậy `[q10, q90]` có bảo chứng thống kê theo thời gian thực. Cấu trúc cây LightGBM hỗ trợ giải thích từng giờ bằng `TreeSHAP` gốc (`pred_contrib=True`), vận hành ổn định ngay cả khi thiếu trường khí tượng (`DEGRADED_MODE` nới rộng biên an toàn, không crash) và đạt độ trễ suy luận **69,29 ms** (Nhánh A) / **44,29 ms** (Nhánh B) cho lô **4.800 dòng** trên CPU.
- **Zero Synthetic Data và Anti-Leakage tuyệt đối**: Mọi phép nội suy giả dữ liệu đều bị cấm. Chuỗi thời gian từng `(cohort, sensor_id)` được chuẩn hóa về lưới 1 giờ UTC liên tục trước khi tính biến trễ và cửa sổ trượt nhân quả (`<= t`, cấm `center=True`). Tách tập kiểm định theo đúng thứ tự thời gian (`train_max < cal_min`, `cal_max < test_min`), tách đặc trưng không gian Leave-Self-Out cho trạm chuẩn `HEALTHY`, và đánh giá tổng quát hóa vị trí bằng Leave-One-Station-Out (`LOSO-CV`) trên 16 trạm không đưa tọa độ `lat`/`lon` vào ma trận đặc trưng.

---

## Chi tiết các động cơ cốt lõi

<details>
<summary><strong>1. Máy trạng thái chẩn đoán lỗi 5 cấp độ (<code>src/fault_diagnosis.py</code>)</strong></summary>

`SensorFaultEngine` phân loại tuần tự từng bản ghi theo thứ tự ưu tiên nhân quả:
1. `OFFLINE`: Thiếu giá trị `pm25_raw` hoặc ngoài dải vật lý `[0, 1000]` µg/m³.
2. `FAULT_FLATLINE`: Giá trị đứng yên (sai phân `<= 1e-6`) kéo dài tối thiểu `flatline_min_hours = 6` giờ liên tục trên lưới 1 giờ.
3. `FAULT_SPIKE`: Bước nhảy đột ngột `>= 120,0 µg/m³` hoặc vượt `350,0 µg/m³` đồng thời lệch cụm chuẩn lân cận vượt tỷ lệ `2,5x`.
4. `SUSPECT_DRIFT`: Trung vị trượt nhân quả 14 ngày (`336` giờ, tối thiểu `120` giờ hợp lệ) lệch đồng thời cả hai ngưỡng so với cụm chuẩn (`20 km`) hoặc CAMS: độ lệch tương đối `>= 0,45` **và** độ lệch tuyệt đối `>= 15,0 µg/m³` (tránh báo động giả khi nền không khí sạch `< 5 µg/m³`).
5. `HEALTHY`: Đạt toàn bộ điều kiện phần cứng và nhất quán không gian.

**Công thức điểm sức khỏe (`health_score`)** có trọng số độ sẵn sàng (`valid_uptime_ratio = valid_rows / expected_hours`):

```text
health_score = 100 * valid_uptime_ratio * (1 - min(1, 2.0 * hard_fault_rate)) * (1 - min(1, 0.35 * drift_rate))
```

*(Trong quá trình huấn luyện Nhánh A, cảm biến giá rẻ giữ lại toàn bộ giờ `is_valid_hardware == True` bao gồm `SUSPECT_DRIFT` để mô hình học cách hiệu chuẩn trôi nền; trong khi trạm chuẩn đối chứng chỉ được làm nhãn/hàng xóm khi `is_clean_for_training == True`.)*

</details>

<details>
<summary><strong>2. Đặc trưng vật lý khí tượng, chuỗi thời gian và không gian (<code>src/features.py</code>)</strong></summary>

- **Đặc trưng vật lý mùa nồm**: Độ chênh điểm sương (`dew_point_depression = temperature_2m - dew_point_2m`), cờ ẩm cao (`is_high_humidity = RH >= 85%`), hệ số phồng hạt hút ẩm `hygroscopic_factor = 1 / clip(1 - RH/100, 0.05, 1.0)`, biến tương tác `pm25_x_rh`, `pm25_x_hygro`, vector gió Đông–Tây / Bắc–Nam (`wind_u`, `wind_v`), chu kỳ giờ địa phương (`Asia/Ho_Chi_Minh`) và độ chênh vệ tinh (`pm25_minus_cams`).
- **Chuỗi thời gian trên lưới 1 giờ liên tục**: Reindex theo `freq="1h"` cho từng cặp `(cohort, sensor_id)` trước khi tạo biến trễ (`1h, 3h, 6h, 24h`), sai phân khí tượng (`rh_delta_1h`, `rh_delta_3h`, `temp_delta_3h`) và cửa sổ trượt nhân quả (`6h, 24h`) để khoảng mất tín hiệu luôn sinh `NaN` chuẩn xác.
- **Không gian Leave-Self-Out (`ref_idw_pm25`)**: Với mỗi mốc `timestamp_utc`, chỉ tổng hợp các trạm `REFERENCE` đang ở trạng thái `HEALTHY` khác `sensor_id` mục tiêu theo trọng số nghịch đảo bình phương khoảng cách (`idw_distance_offset_km = 0,5 km`, `p = 2,0`).

</details>

<details>
<summary><strong>3. Lõi hiệu chuẩn hai nhánh Conformalized LightGBM (<code>src/calibration.py</code>)</strong></summary>

- **Nhánh A (`Track A` — Hiệu chuẩn cảm biến giá rẻ `Dragon 14581375`)**: Khóa danh sách cột đầu vào `track_a_features` cấm tuyệt đối mọi cột `ref_*` (`validate_track_a_features`). Huấn luyện 3 mô hình LightGBM (`alpha = 0.10, 0.50, 0.90`, `n_estimators = 300`, `lr = 0.05`) để dự báo và hiệu chỉnh phần dư bất đối xứng chuẩn hóa bằng `conformal_q_hat = 6,2799 µg/m³` (`conformal_alpha = 0,20`, mục tiêu phủ `80%`). Theo dõi trôi mô hình trực tuyến bằng `check_retrain_required()` trên cửa sổ trượt 14 ngày (`[0,65, 0,95]`; trạng thái hiện tại trên Holdout: `OK` với độ phủ `76,35%`).
- **Nhánh B (`Track B` — Ước lượng không gian tại điểm chưa có trạm `LOSO-CV`)**: Cấm toàn bộ `pm25_raw`, các biến trễ `pm25_*` và tọa độ thô `lat`/`lon` khỏi ma trận đặc trưng (`validate_track_b_features`). Mô hình học **phần dư** trên neo vật lý `ref_idw_pm25` kết hợp đặc trưng tổng quát hóa địa lý (`dist_to_center_km`, `cams_minus_idw`, `ref_nearest_minus_idw`), sau đó cộng lại `ref_idw_pm25` và áp dụng hiệu chuẩn Conformal toàn cục (`production_conformal_q_hat = 2,9611 µg/m³`).

</details>

<details>
<summary><strong>4. Quy hoạch tối ưu, Adaptive Duty-Cycling và phòng thử nghiệm chịu tải (<code>src/decision_engine.py</code>, <code>src/stress_engine.py</code>)</strong></summary>

- **Quy hoạch vị trí tham lam (`rank_optimal_station_locations`)**: Ở vòng lặp 0, khóa cố định thang chuẩn hóa bất định `[min, max]` của độ rộng dải tin cậy `[q10, q90]` từ Nhánh B. Tại mỗi bước chọn 1 ứng viên đạt điểm ưu tiên cao nhất `priority_score = 0.6 * norm_uncertainty + 0.4 * population_density_score` thỏa ràng buộc khoảng cách `min_spacing_km >= 3,0 km` trên danh sách tọa độ đất liền sạch (loại trừ mặt nước sông Hồng và Hồ Tây), sau đó cập nhật lại cụm trạm chuẩn neo để tính lại độ bất định cho bước tiếp theo. Chế độ **Expansion Plan** áp dụng giãn cách tối thiểu đồng thời với cả 4 trạm chuẩn hiện hữu và các điểm vừa chọn.
- **Bảo trì mùa nồm Adaptive Duty-Cycling**: Giảm chu kỳ kích laser xuống `35%` (`reduced_duty_ratio = 0.35`) chỉ khi thỏa đồng thời cả 3 điều kiện: nguy cơ ngưng tụ (`RH >= 85%` hoặc `dew_point_depression <= 2,0 °C`), biến động PM2.5 3 giờ qua ổn định (`<= 8,0 µg/m³`), và nồng độ dưới ngưỡng an toàn (`pm25_raw < 75,0 µg/m³`). Khi PM2.5 `>= 75 µg/m³`, hệ thống cưỡng bức chạy `100%` công suất.
- **Động cơ kiểm thử tách biệt (`stress_engine.py`)**: Chạy độc lập trên bản sao trong bộ nhớ (`is_simulated_fault = True`), hỗ trợ đánh giá cửa sổ thời gian ngẫu nhiên trên dữ liệu thật, giải thích `TreeSHAP` từng giờ, tiêm lỗi có kiểm soát (`FLATLINE`/`SPIKE`/`DRIFT`), giả lập mất kết nối trạm đột ngột (Blackout), kiểm tra suy giảm khi mất API khí tượng/CAMS (`DEGRADED_MODE`), và đo độ trễ suy luận 4.800 dòng.

</details>

---

## Kết quả thực nghiệm và đối chiếu mô hình

Mọi số liệu dưới đây được trích nguyên trạng từ [`calibration_benchmark_report.json`](data/gold/calibration_benchmark_report.json), [`station_placement_plan.json`](data/gold/station_placement_plan.json) và [`duty_cycle_simulation.json`](data/gold/duty_cycle_simulation.json).

### Bảng 1 — Hiệu chuẩn cảm biến giá rẻ (`Dragon 14581375`)

| Khung đánh giá | Mô hình | Số giờ | MAE (µg/m³) | RMSE (µg/m³) | R² | Bias (µg/m³) | Độ phủ `q10–q90` | Độ rộng trung bình (µg/m³) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Walk-Forward CV (Full) | Raw Sensor | 7.080 | 17,877 | 23,539 | -0,2224 | +11,957 | — | — |
| Walk-Forward CV (Full) | Ridge Regression | 7.080 | 16,751 | 21,599 | -0,0293 | -3,853 | — | — |
| **Walk-Forward CV (Full)** | **Conformalized LightGBM** | **7.080** | **10,045** | **14,168** | **0,5572** | **+2,947** | **78,02%** | **30,546** |
| Walk-Forward CV (`RH >= 85%`) | Raw Sensor | 3.269 | 19,968 | 25,489 | -0,5911 | +17,248 | — | — |
| Walk-Forward CV (`RH >= 85%`) | Ridge Regression | 3.269 | 15,431 | 19,343 | 0,0837 | -1,999 | — | — |
| **Walk-Forward CV (`RH >= 85%`)** | **Conformalized LightGBM** | **3.269** | **9,776** | **13,080** | **0,5810** | **+4,558** | **76,84%** | **30,211** |
| Holdout độc lập (09–11/2026, Full) | Raw Sensor | 1.770 | 18,026 | 24,497 | -0,4787 | +12,127 | — | — |
| Holdout độc lập (09–11/2026, Full) | Ridge Regression | 1.770 | 16,534 | 20,074 | 0,0071 | +14,565 | — | — |
| **Holdout độc lập (09–11/2026, Full)** | **Conformalized LightGBM** | **1.770** | **11,251** | **14,845** | **0,4570** | **+4,582** | **73,84%** | **29,875** |
| Holdout độc lập (`RH >= 85%`) | Raw Sensor | 739 | 21,948 | 29,070 | -1,4347 | +19,504 | — | — |
| Holdout độc lập (`RH >= 85%`) | Ridge Regression | 739 | 16,421 | 20,461 | -0,2063 | +15,106 | — | — |
| **Holdout độc lập (`RH >= 85%`)** | **Conformalized LightGBM** | **739** | **12,057** | **16,176** | **0,2461** | **+5,493** | **69,01%** | **29,430** |

### Bảng 2 — Ước lượng không gian tại vị trí chưa từng thấy (`LOSO-CV` 16 trạm chuẩn)

| Phạm vi đánh giá | Mô hình | Số giờ | MAE (µg/m³) | RMSE (µg/m³) | R² | Bias (µg/m³) | Độ phủ `q10–q90` | Độ rộng trung bình (µg/m³) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Toàn bộ `LOSO-CV` | CAMS Raw | 103.179 | 21,252 | 30,418 | -0,1865 | +9,219 | — | — |
| Toàn bộ `LOSO-CV` | Spatial IDW | 103.179 | 11,017 | 17,235 | 0,6191 | -0,660 | — | — |
| Toàn bộ `LOSO-CV` | Ridge Regression | 103.179 | 11,502 | 17,381 | 0,6126 | -0,065 | — | — |
| **Toàn bộ `LOSO-CV`** | **Residual Conformal LightGBM** | **103.179** | **10,769** | **16,840** | **0,6363** | **-1,201** | **80,36%** | **32,455** |
| Mùa nồm (`RH >= 85%`) | CAMS Raw | 43.100 | 23,654 | 33,511 | -0,6888 | +14,739 | — | — |
| Mùa nồm (`RH >= 85%`) | Spatial IDW | 43.100 | 10,866 | 16,402 | 0,5954 | -0,577 | — | — |
| Mùa nồm (`RH >= 85%`) | Ridge Regression | 43.100 | 11,120 | 16,424 | 0,5943 | -0,051 | — | — |
| **Mùa nồm (`RH >= 85%`)** | **Residual Conformal LightGBM** | **43.100** | **10,588** | **15,979** | **0,6160** | **-1,051** | **80,09%** | **32,073** |

### Bảng 3 — Quy hoạch phục hồi và mở rộng trạm ưu tiên tại Hà Nội

| Chiến lược | Hạng | Tên trạm / khu vực | Khoảng cách trạm chuẩn (km) | Độ bất định trung bình (µg/m³) | Dự báo trung bình `q50` (µg/m³) | Điểm dân cư | Điểm ưu tiên |
|---|---:|---|---:|---:|---:|---:|---:|
| Phục hồi trạm cũ (Revival) | #1 | Tây Mỗ (`7772004`) | 4,805 | 43,067 | 26,93 | 0,80 | **0,9200** |
| Phục hồi trạm cũ (Revival) | #2 | Hanoi (`21632`) | 2,101 | 35,212 | 33,47 | 1,00 | **0,7135** |
| Phục hồi trạm cũ (Revival) | #3 | 556 Nguyễn Văn Cừ (`13502150`) | 6,496 | 37,339 | 34,71 | 0,78 | **0,7031** |
| Phục hồi trạm cũ (Revival) | #4 | Hàng Đậu (`7771996`) | 3,569 | 34,481 | 36,74 | 0,95 | **0,6669** |
| Phục hồi trạm cũ (Revival) | #5 | Đầm Trấu (`7771992`) | 2,461 | 32,917 | 38,68 | 0,95 | **0,6098** |
| Mở rộng quận mới (Expansion) | #1 | Đông Anh | 14,468 | 46,219 | 30,24 | 0,50 | **0,8000** |
| Mở rộng quận mới (Expansion) | #2 | Long Biên | 6,991 | 38,771 | 33,98 | 0,78 | **0,6728** |
| Mở rộng quận mới (Expansion) | #3 | Hoàng Mai | 3,590 | 32,172 | 27,46 | 0,85 | **0,4888** |
| Mở rộng quận mới (Expansion) | #4 | Hà Đông | 4,014 | 31,462 | 27,50 | 0,82 | **0,4540** |
| Mở rộng quận mới (Expansion) | #5 | Nam Từ Liêm | 4,051 | 30,211 | 27,13 | 0,80 | **0,4058** |

### Bảng 4 — Bảo trì mùa nồm Adaptive Duty-Cycling và hiệu quả đầu tư 3 năm (ROI)

| Hạng mục đánh giá | Chỉ số đo lường | Giá trị thực chứng | Ghi chú kỹ thuật |
|---|---|---|---|
| Duty-Cycling (`Dragon 14581375`) | Giảm giờ chạy laser mùa nồm | **37,82%** | `2.284 / 9.012` giờ hợp lệ giảm chu kỳ đo (`25,34%`) |
| Duty-Cycling (`Dragon 14581375`) | Tuổi thọ laser ước tính | **18,0 → 21,55 tháng** (`+3,55` tháng) | Chu kỳ đo trung bình `0,8353`; an toàn `PM2.5 >= 75`: **100,0%** (`1.839` giờ) |
| Duty-Cycling (`Cohort 2025–2026`) | Giảm giờ chạy laser mùa nồm | **46,93%** | `16.555 / 48.384` giờ hợp lệ giảm chu kỳ đo (`34,22%`) |
| Duty-Cycling (`Cohort 2025–2026`) | Tuổi thọ laser ước tính | **18,0 → 23,15 tháng** (`+5,15` tháng) | Chu kỳ đo trung bình `0,7776`; an toàn `PM2.5 >= 75`: **100,0%** (`5.021` giờ) |
| ROI 3 năm (25 trạm thuần chuẩn) | Tổng chi phí CAPEX + 3×OPEX | **4.875.000 USD** | CAPEX `3.750.000 USD` + OPEX `1.125.000 USD` (`195.000 USD/trạm`) |
| ROI 3 năm (Mạng lai 5 chuẩn + 20 AI) | Tổng chi phí CAPEX + 3×OPEX + AI | **1.008.200 USD** | CAPEX `758.000 USD` + OPEX `250.200 USD` (`40.328 USD/trạm`) |
| Chênh lệch hiệu quả đầu tư | Tiết kiệm ngân sách 3 năm | **3.866.800 USD (`79,32%`)** | Hiệu suất vốn gấp **4,84x** (triển khai **121 trạm** trên cùng ngân sách) |

---

## Cấu trúc thư mục và hướng dẫn cài đặt

```text
.
├── .github/workflows/ci.yml              # CI Ubuntu + Python 3.12 (cài libgomp1, chạy pytest -v)
├── .streamlit/config.toml                # Khóa cứng giao diện Light Executive Theme
├── pyproject.toml                        # Khai báo pythonpath = ["."] và testpaths = ["tests"]
├── config.yaml                           # Tham số vùng Hà Nội, ngưỡng lỗi, đặc trưng, CQR, ROI
├── requirements.txt                      # Danh sách thư viện Python cốt lõi
├── app.py                                # Giao diện Web SaaS 5 màn hình Top Bar + bản đồ Carto Positron
├── src/
│   ├── __init__.py                       # Loader cấu hình YAML trung tâm
│   ├── schemas.py                        # Pydantic contracts & Enum 5 trạng thái SensorStatus
│   ├── ingest.py                         # Thu thập & kiểm toán dữ liệu thật OpenAQ v3, Open-Meteo & CAMS
│   ├── fault_diagnosis.py                # Động cơ chẩn đoán lỗi 5 trạng thái & tính health_score
│   ├── features.py                       # Đặc trưng vật lý mùa nồm, chuỗi thời gian 1h & không gian IDW
│   ├── calibration.py                    # Huấn luyện & suy luận Conformal LightGBM Nhánh A và Nhánh B
│   ├── decision_engine.py                # Quy hoạch Greedy Placement, Adaptive Duty-Cycling & tính ROI
│   ├── stress_engine.py                  # Kiểm thử cửa sổ ngẫu nhiên, TreeSHAP & tiêm lỗi in-memory
│   └── ui_helpers.py                     # Từ điển Việt hóa đặc trưng, thẻ KPI HTML & làm mượt đồ thị
├── models/
│   ├── track_a_dragon_calibrator.joblib  # Mô hình Nhánh A đã huấn luyện sẵn (2,46 MB)
│   └── track_b_spatial_estimator.joblib  # Mô hình Nhánh B đã huấn luyện sẵn (1,26 MB)
├── data/
│   ├── raw/hanoi_stations_audit.parquet  # Metadata danh sách trạm quan trắc tại Hà Nội
│   ├── silver/
│   │   ├── fault_audit_summary.csv       # Bảng kiểm toán sức khỏe toàn bộ trạm theo cohort
│   │   └── hanoi_diagnosed_silver.parquet# Lớp Silver đã gắn nhãn trạng thái cảm biến
│   └── gold/
│       ├── hanoi_features_gold.parquet   # Bảng đặc trưng Gold (123.697 giờ thực địa)
│       ├── benchmark_track_a_predictions.parquet
│       ├── benchmark_track_b_loso_predictions.parquet
│       ├── calibration_benchmark_report.json
│       ├── station_placement_plan.json
│       └── duty_cycle_simulation.json
└── tests/test_pipeline.py                # 45 bài kiểm thử đơn vị, anti-leakage và Streamlit AppTest
```

### Cài đặt và chạy hệ thống (offline-first)

Yêu cầu Python **3.12+** (CI cấu hình trên Ubuntu Python 3.12; đã chạy kiểm thử đầy đủ cục bộ trên Python 3.14 Windows):

```bash
# 1. Cài đặt thư viện
pip install -r requirements.txt

# 2. Chạy toàn bộ 45 bài kiểm thử (anti-leakage, physics, CQR, ROI, Stress Lab, AppTest 5 màn hình)
pytest -v

# 3. Khởi chạy giao diện web tương tác
streamlit run app.py
```

*(Tùy chọn) Chỉ khi muốn kéo dữ liệu thô mới trực tiếp từ OpenAQ v3 thông qua `python -m src.ingest`, tạo file `.env` từ mẫu [`.env.example`](.env.example) và điền khóa API cá nhân:*

```bash
cp .env.example .env
# Mở .env và điền OPENAQ_API_KEY=<your_key>
```
