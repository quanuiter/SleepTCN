# Runbook A6 (Colab)

Giao thức: `docs/AMENDMENT_A6.md`. 50 lần huấn luyện E2 (E2RS seed 42, 123; E2 seed 2025, 2027, 2029), mỗi lần
mười fold. Ước tính: khoảng 2 giờ 45 phút cho mười fold trên V100, tổng khoảng 14 giờ GPU; với 2-3 tiến trình
song song trên L4/A100 nhanh hơn.

## Trên máy phân tích (đã làm khi khóa)

1. `python scripts/run_amendment_a6.py prepare` dựng `data/processed/resample_chain_v6` (153 bản ghi) và
   `runs/a6/manifests/a6_preprocess_manifest.json`.
2. Khóa: đổi `status` trong `configs/amendment_a6.json` thành `locked_before_a6_training`, commit riêng với
   tiêu đề `Lock Amendment A6`, push.
3. `python scripts/run_amendment_a6.py bundle` tạo `../a6_inputs_sleepedf.tar` (manifest, `paper_raw_v1` và
   `resample_chain_v6` của 153 bản ghi Sleep-EDF). Tải tệp này lên `MyDrive/SleepTCN_upload/`.

## Trên Colab

Mở `notebooks/final_colab_a6.ipynb`, chọn runtime GPU, chạy lần lượt ô 1 → ô 5.

- Chỉ chạy **một** phiên Colab cho A6 tại một thời điểm. Hai tài khoản cùng ghi vào một thư mục backup đã làm
  hỏng checkpoint ở A4.
- Bị ngắt: mở lại, chạy ô 1, 2, 3 rồi ô 4. Tiến độ được đồng bộ lên `MyDrive/SleepTCN_a6_backup/` mỗi 5 phút.
- Ô 5 mở tập test Sleep-EDF một lần (cụm từ xác nhận `OPEN-A6-LOCKED-TEST-ONCE`) và ghi `a6_results.tar.gz`
  vào Drive. Không chạy suy luận SHHS1 trên Colab.

## Sau khi tải kết quả về máy phân tích

1. Giải nén `a6_results.tar.gz` ở gốc repo (tạo `runs/a6/full`, `runs/a6/monitoring`, `runs/a6/test_campaign_a6.json`).
2. `python scripts/final_infer.py a6 --device cpu` (holdout và Telemetry, đầu vào `paper_raw_v1`).
3. `python scripts/a6_analyze.py` ghi `runs/a6/analysis/a6_results.json`.
