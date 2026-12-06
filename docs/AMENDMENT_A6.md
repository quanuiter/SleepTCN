# Phụ lục A6: kiểm soát chuỗi lấy mẫu lại và thêm seed cho E2

Tệp cấu hình khóa: `configs/amendment_a6.json`. Runbook: `docs/AMENDMENT_A6_RUNBOOK_VI.md`. Các phụ lục
trước: A1, A2 (`configs/shhs_holdout_amendment_a2.json`), A3 (`configs/amendment_a3.json`), A4
(`configs/amendment_a4.json`, khóa ở commit `73a2050`). A5 (ISRUC) đã bị hủy và không liên quan.

Lý do: góp ý của giảng viên hướng dẫn ngày 06-12-2026 (mục 2 và 4a, 4d), viết trước khi có bất kỳ kết quả A6 nào.

## 1. Mục đích

**(a) Kiểm soát chuỗi lấy mẫu lại.** SHHS1 ghi ở 125 Hz và đi qua bộ lọc chống răng cưa đa pha
`resample_poly(up=4, down=5, window=("kaiser", 5.0), padtype="constant")` trước khi tới mô hình 100 Hz;
Sleep-EDF ghi ở 100 Hz và không đi qua bước này. A4 cho thấy biên thông thấp 30 Hz mang phần lớn lợi ích trên
SHHS1. Câu hỏi: nếu mô hình không lọc (E2) được huấn luyện trên Sleep-EDF đã đi qua cùng bộ lọc lấy mẫu lại,
lợi ích của E4LP so với nó có còn không?

**(b) Seed của E2.** Chỉ có hai seed của E2, và khoảng cách giữa hai seed (0,0199) lớn hơn dải năm seed của
E4 (0,0189). A6 thêm ba seed cho E2 (2025, 2027, 2029, cùng seed với E4 ở A2) để so độ ổn định và xem E4−E2
trên holdout ở cả năm seed ghép cặp.

A6 không thay đổi, kiểm định lại hay diễn giải lại H1–H3 và các báo cáo của phân tích gốc, A1–A4. A6 là phân
tích mô tả, không có kiểm định giả thuyết.

## 2. Đầu vào

`resample_chain_v6`: cửa sổ đánh giá liên tục chưa lọc `paper_raw_v1` của mỗi bản ghi Sleep-EDF (100 Hz, µV),
coi là một tín hiệu, nâng lên 125 Hz bằng `resample_poly(up=5, down=4)` (cùng cửa sổ Kaiser và padding) rồi
đưa về 100 Hz bằng đúng lời gọi của SHHS1. Không lọc, cắt hay đổi thang gì khác.

Đáp ứng biên độ (đo trước khóa bằng xung đơn vị, ghi trong manifest tiền xử lý): chuỗi gần như phẳng tới
42 Hz (|Δ| < 0,04 dB), −1,27 dB ở 45 Hz, −4,6 dB ở 48 Hz và −5,9 dB ở 49,5 Hz. Lời gọi của SHHS1 một mình:
−1,23 dB ở 45 Hz, −6,0 dB ở 48 Hz, −9,7 dB ở 49,5 Hz.

Đoàn hệ đích dùng đầu vào `paper_raw_v1` không đổi: holdout SHHS1 đã đi qua bộ lọc lấy mẫu lại; Telemetry ghi
ở 100 Hz.

## 3. Huấn luyện (khóa)

- Sleep-EDF SC, split mười fold đã khóa, fold xác thực là fold kế tiếp, runner và `configs/experiments_v2.json`
  không đổi; trình điều khiển `src/sleeptcn/amendment_a6.py` là bản sao đổi tên của trình điều khiển A4 (bỏ
  bước kiểm tra tái lập vì A4 đã báo cáo cho cùng trình điều khiển; cache đặc trưng tách theo arm).
- Arm **E2RS** (E2, `resample_chain_v6`), seed 42 và 123; arm **E2** (E2, `paper_raw_v1`), seed 2025, 2027,
  2029. Mười fold: 50 lần huấn luyện, theo thứ tự E2RS 42, E2RS 123, E2 2025, E2 2027, E2 2029.
- Tập test Sleep-EDF chỉ mở một lần, sau khi mọi lần huấn luyện A6 xong và qua kiểm tra lần chạy.

## 4. Suy luận zero-shot

Holdout SHHS1 (500 người) và Telemetry (44 bản ghi) với đầu vào `paper_raw_v1`; ensemble mười mô hình fold
(trung bình softmax float64 rồi argmax), không cập nhật trọng số, trên CPU của máy phân tích
(`scripts/final_infer.py a6`).

## 5. Phân tích (khóa)

- Bootstrap cụm theo đối tượng có ghép cặp, 10.000 lần, seed 2050. Chỉ số: macro-F1 trung bình theo đối tượng
  (chính), macro-F1 gộp, accuracy, κ, độ thu hồi N3, tỷ lệ N3→N2, F1 từng lớp.
- **(a)** Đối chiếu từng seed (42, 123): E2RS−E2, E4LP−E2RS, E4−E2RS; tỷ lệ (E2RS−E2)/(E4LP−E2).
  **Quy tắc diễn giải** trên holdout: nếu E4LP−E2RS có khoảng trên không ở cả hai seed, lợi ích thông thấp được
  nói là *không* do chênh lệch chuỗi lấy mẫu lại; nếu E2RS−E2 có khoảng trên không và E4LP−E2RS có khoảng chứa
  không hoặc dưới không ở cả hai seed, lợi ích được nói là *do* chênh lệch đó; còn lại là *một phần*. Sleep-EDF
  ngoài fold và Telemetry được báo cáo bên cạnh, không có quy tắc.
- **(b)** macro-F1 trung bình theo đối tượng của E2 ở năm seed (42, 123, 2025, 2027, 2029) trên Sleep-EDF ngoài
  fold và holdout, dải và độ lệch chuẩn bên cạnh của E4 cùng seed; E4−E2 trên holdout ghép theo seed với khoảng
  tin cậy; dải năm seed của E2 trên Telemetry. **Quy tắc:** hướng của lợi ích lọc được nói là ổn định qua seed
  nếu E4−E2 trên holdout có khoảng trên không ở cả năm seed.
- Tham chiếu lưu trữ: E2, E4, E4LP seed 42/123 và E4 seed 2025/2027/2029 (đường dẫn trong tệp cấu hình).

## 6. Chương trình

- `src/sleeptcn/amendment_a6_data.py`, `src/sleeptcn/amendment_a6.py`, `scripts/run_amendment_a6.py`
  (prepare, bundle, verify-bundle, env-check, train, test, status, export).
- `notebooks/final_colab_a6.ipynb` cho Colab; `scripts/final_infer.py a6`; `scripts/a6_analyze.py`.
