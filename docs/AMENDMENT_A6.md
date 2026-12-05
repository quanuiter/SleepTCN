# Phụ lục A6: bộ lọc lấy mẫu lại, E1 trên telemetry và lỗi từng giai đoạn của các arm một biên

Tệp cấu hình khóa: `configs/amendment_a6.json`. Các phụ lục trước: A1, A2, A3 (`configs/amendment_a3.json`),
A4 (`configs/amendment_a4.json`), A5 (`configs/amendment_a5.json`).

## 1. Mục đích

Góp ý v3 nêu ba câu hỏi có thể trả lời bằng checkpoint sẵn có, không cần huấn luyện mới:

- **T1.** SHHS1 được lấy mẫu lại từ 125 về 100 Hz bằng `resample_poly`, bộ lọc chống chồng phổ của bước này
  làm suy giảm dải trên khoảng 43 Hz. Sleep-EDF không qua bộ lọc đó. Nếu áp bộ lọc này lên Sleep-EDF thì hiệu
  năng nguồn của mô hình không lọc E2 có đổi không?
- **T2.** Thiếu hụt REM trên telemetry của các cấu hình ResNet-1D có xuất hiện ở E1 không? E1 giữ bộ mã hóa
  15-CNN của E0 và chỉ đổi mô hình chuỗi sang TCN, nên E1 tách được vai trò của bộ mã hóa và của TCN.
- **T3.** Hai arm một biên E4HP và E4LP sai ở giai đoạn nào trên telemetry?

Ngoài ra, **T4** đo thời gian suy luận CPU của E4 bên cạnh E0 và E3.

A6 không thay đổi, kiểm định lại hay diễn giải lại H1 đến H3 và các báo cáo của phân tích gốc, A1 đến A5.
A6 là phân tích mô tả, không có kiểm định giả thuyết.

## 2. Đầu vào vòng lấy mẫu lại (T1)

Nguồn là cửa sổ đánh giá liên tục chưa lọc đã lưu trong mỗi bản ghi `paper_raw_v1` của 153 bản ghi Sleep-EDF.
Cửa sổ được xử lý như một tín hiệu liền: `resample_poly(x, 5, 4)` đưa 100 Hz lên 125 Hz, rồi
`resample_poly(., 4, 5)` đưa về 100 Hz, cả hai bước dùng cửa sổ Kaiser beta 5 và `padtype='constant'` như
bước lấy mẫu lại của SHHS1. Mỗi bước dùng đúng bộ lọc của SHHS1, nên chuỗi này áp bộ lọc hai lần và cho một
cận trên của tác động. Đáp ứng đo trên sóng sin: lệch không quá 0,04 dB đến 42 Hz, giảm 2,2 dB ở 46 Hz và
4,6 dB ở 48 Hz, gần gấp đôi bộ lọc đơn của SHHS1.

| Biến thể | Cách dựng | Mô hình dùng |
|---|---|---|
| `raw_roundtrip_v6` | chỉ vòng lấy mẫu lại | E2 |
| `bandpass_roundtrip_v6` | vòng lấy mẫu lại, rồi Butterworth thông dải bậc 4, 0,5 đến 30 Hz, pha không, trên cửa sổ | E4 |
| `lowpass_roundtrip_v6` | vòng lấy mẫu lại, rồi Butterworth thông thấp bậc 4, 30 Hz, pha không, trên cửa sổ | E4LP |

Đầu vào chỉ ghi một lần, dưới `data/processed/a6`. Mỗi đầu ra phải có cùng kích thước, chỉ số epoch và nhãn với
nguồn. Con đường cửa sổ phải dựng lại `lowpass_v4` đã lưu với sai số tương đối dưới 1e-4. Với mỗi bản ghi,
manifest ghi tỷ lệ RMS mà vòng lấy mẫu lại loại bỏ và sai lệch lớn nhất bên trong cửa sổ so với đầu vào gốc.

## 3. Checkpoint

- E0, E2, E4 ở seed 42 và 123: workspace `runs/holdout_ckpt_restore_20261010` đã khôi phục trước đây.
- E1 ở seed 42 và 123: `scripts/a6_restore_e1.py` đọc `sequence/tcn/best.pt` và `complete.json` của mười fold
  từ commit `a005df3` cho seed 42 và `8af1d12` cho seed 123 bằng `git cat-file`, không checkout. Mỗi `best.pt`
  phải khớp `best_checkpoint_sha256` trong `complete.json`, và marker phải mang cùng mã băm cấu hình và split
  với các marker cnn15 của E0 cùng fold và seed. Tệp đã có chỉ được băm lại, không ghi đè. E1 dùng lại các
  checkpoint cnn15 của E0 trong cùng workspace.
- E4LP ở seed 42 và 123: `runs/a4/full`, qua `build_a4_context`.

## 4. Suy luận (khóa)

- **T1:** với E2, E4 và E4LP ở seed 42 và 123, mỗi mô hình fold chấm các bản ghi thuộc fold test đã khóa của
  chính nó, một lần trên đầu vào gốc và một lần trên đầu vào vòng lấy mẫu lại cùng loại. Lần chạy trên đầu vào
  gốc đồng thời là kiểm tra tái lập so với dự đoán ngoài fold đã lưu.
- **T2:** ensemble mười fold của E1 trên 44 bản ghi telemetry, đầu vào `paper_raw_v1`; tùy chọn thêm 500 bản
  ghi SHHS1 giữ lại. Trung bình xác suất softmax ở float64 rồi argmax, không cập nhật trọng số.
- Nhãn không được đọc trong lúc suy luận.

## 5. Phân tích (khóa)

- Chỉ số: macro-F1 trung bình theo đối tượng là chỉ số chính, macro-F1 gộp, accuracy, κ, F1 từng lớp, độ thu hồi
  N3, tỷ lệ N3→N2, REM→N2 và N1→N2.
- Bootstrap cụm theo đối tượng có ghép cặp, 10.000 lần, seed 2050.
- **T1:** hiệu vòng lấy mẫu lại trừ gốc theo từng arm và seed, trên Sleep-EDF ngoài fold. Epoch đầu và epoch
  cuối của mỗi cửa sổ bị loại vì lọc trên cửa sổ và phần đệm của bộ lấy mẫu lại tác động ở đó.
  **Quy tắc quyết định:** nếu trị tuyệt đối của hiệu E2 trên macro-F1 trung bình theo đối tượng nhỏ hơn 0,01 ở
  cả hai seed, bộ lọc lấy mẫu lại được mô tả là không làm đổi hiệu năng nguồn và lần huấn luyện có điều kiện
  E2RS không được chạy. Ngược lại, E2RS, tức E2 huấn luyện trên `raw_roundtrip_v6` ở seed 42 và 123, được đề
  xuất thành một phụ lục riêng. E4 và E4LP là đối chứng, vì đầu vào của chúng vốn đã loại phần lớn dải bị suy
  giảm.
- **T2:** E1, E0 và E2 cùng seed; đối chiếu E1−E0, E1−E2 và E2−E0. Cách đọc: nếu E1 giữ được F1 REM của E0
  trên telemetry trong khi E2 mất, thiếu hụt được quy cho bộ mã hóa ResNet-1D học trên đầu vào không lọc chứ
  không phải TCN; nếu E1 mất REM như E2, TCN có liên quan. Nêu theo từng seed, không kiểm định.
- **T3:** E4HP và E4LP bên cạnh E2 và E4 cùng seed trên telemetry, với F1 từng lớp, REM→N2 và N1→N2; đối chiếu
  E4HP−E2, E4LP−E2, E4−E4HP và E4−E4LP.
- **T4:** thời gian suy luận cả đêm trên CPU của một mô hình fold cho E0, E3 và E4. E3 và E4 cùng kiến trúc
  nên thời gian được kỳ vọng như nhau.

## 6. Chương trình

| Bước | Lệnh |
|---|---|
| Dựng đầu vào vòng lấy mẫu lại (CPU) | `python scripts/a6_prepare.py` |
| Khôi phục checkpoint E1 | `python scripts/a6_restore_e1.py` |
| Suy luận T1 | `python scripts/a6_infer.py roundtrip` |
| Suy luận T2 | `python scripts/a6_infer.py e1`, thêm `--holdout` để chấm SHHS1 giữ lại |
| Phân tích T1 đến T3 | `python scripts/a6_analyze.py` |
| T4 | `python scripts/benchmark_cpu_whole_night.py --arms E0 E3 E4 --output runs/cpu_benchmark/whole_night_cpu_benchmark_a6.json` |

Mọi script A6 trừ T4 từ chối chạy cho tới khi `status` trong `configs/amendment_a6.json` là
`locked_before_a6_inference` và tệp đã được commit, push với tiêu đề `Lock Amendment A6`. Khi khóa chỉ đổi
trường `status`.
