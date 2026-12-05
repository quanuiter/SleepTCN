# Đánh giá góp ý v3 (Thái Sơn – Nhật Quân) và kế hoạch sửa bản thảo

Ngày: 2026-12-05. Bản thảo được đối chiếu: `Reports/paper_en/main.tex`, `supplement.tex` (commit `2b05c83`).
Số liệu mới trong tài liệu này được tính lại từ các file đã có trong repo:
`runs/a3/analysis/a3_summary.json`, `runs/cohort_psd/psd_summary.json` và tham số resampling trong
`src/sleeptcn/shhs_preprocessing.py`. Chưa chạy huấn luyện hay suy luận mới nào.

---

## 0. Kết luận nhanh

| # | Góp ý | Đánh giá | Cần làm gì | Chi phí |
|---|---|---|---|---|
| 1 | Nhiễu do bước resampling | **Đúng một phần.** Dữ liệu sẵn có đã bác phần lớn nghi vấn, nhưng câu chữ hiện tại của bài lại **sai** | Phân tích đáp ứng bộ lọc (đã làm) + sửa câu chữ; thêm kiểm tra round-trip trên CPU; E2RS trên GPU là tùy chọn | 0 → vài giờ CPU → khoảng 6 giờ GPU |
| 2 | E0 thắng trên Telemetry | **Đúng.** Nguyên nhân đọc được ngay từ dữ liệu: **REM→N2 và N1**, không phải N3 hay Wake | Bổ sung F1 theo từng giai đoạn; chạy suy luận E1 trên Telemetry | 0 → khoảng 1 giờ CPU |
| 3 | Chỉ có một cặp chuyển miền; cổng biên độ phụ thuộc µV | **Đúng** | Bắt buộc: sửa phạm vi phát biểu. Nên làm: thêm cohort HMC (PhysioNet, mở) theo amendment | 0 → 1–2 tuần |
| 4 | Dồn quá nhiều sang Phụ lục | **Đúng** | Thêm bảng tóm tắt can thiệp vào Mục 4.6 (số liệu đã có) | 0 |
| 5 | Comparator chỉ có 2 seed; ADAST chưa thử trên E4 | **Đúng** | Thêm 3 seed cho E2 (khoảng 8,5 giờ GPU). ADAST trên E4: chỉ sửa câu chữ | khoảng 8,5 giờ GPU |
| 6 | Chỉ tái lập một kiến trúc đối chứng | Đúng, ưu tiên thấp | Nói rõ "so với baseline đã tái lập"; TinySleepNet là tùy chọn | 0 / 1–2 ngày |
| 3.x | Lỗi trình bày | Hầu hết **đúng** (một số phải điều chỉnh, xem Mục 2) | Sửa trực tiếp | 0 |
| 4d | Khai báo AI | Đúng về rủi ro. **Không được xóa thông tin có thật** | Viết lại để nêu rõ phần do con người quyết định | 0 |

**Thứ tự đề xuất:** P0 (chỉ sửa chữ/hình, 1–2 ngày) → commit **Amendment A6** → P1 (CPU, dùng checkpoint sẵn có)
→ P2 (GPU) → P3 (cohort thứ ba, tùy thời gian). Cuối cùng đồng bộ bản dịch tiếng Việt, ZIP mã nguồn và manifest.

---

## 1. Các nhược điểm lớn

### 1.1 Nhiễu do resampling (ưu tiên cao nhất)

**Phát hiện mới, có thể đưa vào bài ngay mà không cần tính toán gì thêm.** Bộ lọc chống răng cưa của
`resample_poly(up=4, down=5, window=('kaiser', 5.0))` (FIR 101 tap ở 500 Hz, cắt ở 50 Hz) có đáp ứng như sau
(tính lại từ đúng cấu hình trong `shhs_preprocessing.py`):

| Tần số | 30–42 Hz | 44 Hz | 45 Hz | 46 Hz | 48 Hz | 50 Hz |
|---|---|---|---|---|---|---|
| Suy giảm do resampling | khoảng 0,0 dB | −0,3 | −0,7 | −1,2 | −3,0 | −6,0 |

So sánh với chênh lệch phổ trung vị SHHS1 − Sleep-EDF (đầu vào chưa lọc, `psd_summary.json`):

| Bin (Hz) | 31,4 | 33,9 | 36,65 | 39,6 | 42,8 | 46,25 | 50,0 |
|---|---|---|---|---|---|---|---|
| Chênh lệch quan sát (dB) | +0,9 | −0,4 | −2,5 | −5,2 | −7,7 | −12,3 | −19,6 |
| Phần resampling giải thích | 0 | 0 | 0 | 0 | khoảng −0,1 | khoảng −1,3 | −6,0 |
| **Phần còn lại** | +0,9 | −0,4 | −2,5 | −5,2 | **−7,6** | **−11,0** | **−13,6** |

Từ đó rút ra:
- Phổ SHHS1 đã bắt đầu sụt từ khoảng 33 Hz, tức là **trước** dải chuyển tiếp của bộ lọc resampling (khoảng 44–50 Hz).
  Kiểu sụt này giống một bộ lọc thông thấp phần cứng hoặc đặc tính thiết bị, không giống bộ lọc resampling.
- Bộ lọc resampling giải thích tối đa 6 dB trong số 19,6 dB ở 50 Hz, và gần như không giải thích được gì dưới 44 Hz.
  Low-pass 30 Hz (E4LP) loại bỏ cả dải 30–44 Hz, là dải hoàn toàn không bị resampling tác động.
- **Câu chữ hiện tại của bài là sai và đang tự tạo ra lỗ hổng này:**
  - `supplement.tex` S7: "The decline ... above 40 Hz coincides with the transition band of the anti-aliasing filter".
  - `main.tex` dòng 778–779: "Because SHHS1 resampling includes anti-alias filtering, that difference cannot be attributed to muscle artefact alone".
  - `main.tex` dòng 840–844 (Limitations): "anti-aliasing filter whose transition band lies above 40 Hz ...".
  → Cần viết lại cho đúng: bộ lọc gần như phẳng đến 42 Hz, giảm 3 dB ở 48 Hz và 6 dB ở 50 Hz. Nói thêm rằng nó chỉ
  giải thích được một phần nhỏ của chênh lệch, và chỉ ở 46–50 Hz.

**Kế hoạch theo ba mức:**

- **L1 – làm ngay, không cần tính toán thêm.** Thêm đường đáp ứng bộ lọc resampling (trục phải, hoặc dạng đường
  "SHHS1 đã hiệu chỉnh theo bộ lọc") vào Hình 4a hoặc S7, đồng thời thêm mốc 40 và 50 Hz trên trục hoành
  (`psd_figure.py`, dòng 48: `xtick={0.1,0.5,1,5,10,30}` → thêm `40,50`). Viết lại ba đoạn nêu trên.
  Script tính đáp ứng: dùng `scipy.signal.freqz` trên đúng `firwin(101, 1/5, window=('kaiser',5))`, fs = 500 Hz.
- **L2 – CPU, dùng checkpoint sẵn có, vài giờ.** Cần ghi vào Amendment A6 trước khi chạy.
  1. *PSD SHHS1 ở tần số gốc 125 Hz, trước resampling* (500 bản ghi holdout, dải 30–62,5 Hz), kèm đọc trường
     `prefiltering` trong header EDF của SHHS1 (C4-A1) và Sleep-EDF (Fpz-Cz). Nếu SHHS1 gốc đã thấp hơn ở 33–45 Hz
     thì chênh lệch là do thiết bị chứ không phải do xử lý. Chỉ chạy được trên máy có raw SHHS.
  2. *Round-trip trên Sleep-EDF:* đưa các test fold Sleep-EDF qua chuỗi 100→125→100 Hz
     (`resample_poly(5,4)` rồi đúng `resample_poly(4,5,kaiser 5)` như SHHS). Chuỗi này lọc mạnh hơn SHHS
     (khoảng −12 dB ở 50 Hz), nên là một kiểm tra *bảo thủ*. Chấm lại các checkpoint E2, E4 và E4LP (seed 42 và 123)
     theo kiểu out-of-fold.
     Quy tắc định trước, ví dụ: nếu |Δ E2| < 0,01 (nhỏ hơn biên độ 5 seed của E4, tức 0,019) thì bước resampling
     không giải thích được mức sụt 0,05–0,06 của E2 trên SHHS1. Thời gian: khoảng 153 đêm × 10 model × 3 cấu hình
     × 2 seed, dưới 2 giờ trên CPU 4 luồng.
- **L3 – GPU, tùy chọn (đúng đề xuất của góp ý).** Huấn luyện E2RS: Sleep-EDF đi qua chuỗi resampling, không lọc gì
  thêm, seed 42 và 123 (khoảng 2 giờ 45 phút mỗi seed), rồi chấm trên holdout/Telemetry. Quy tắc: nếu E4LP − E2RS có
  CI > 0 ở cả hai seed thì lợi ích của low-pass không do resampling gây ra. Chỉ thật sự cần nếu L2 cho thấy E2 nhạy với
  round-trip. Tuy vậy, nếu còn GPU thì vẫn nên chạy để trả lời phản biện trực tiếp.

### 1.2 Vì sao E0 thắng ResNet-1D-TCN trên Telemetry

**Đã tính từ `a3_summary.json` (không cần chạy lại):**

| Cấu hình (Telemetry) | F1 W | F1 N1 | F1 N2 | F1 N3 | F1 REM | REM→N2 | Tỷ lệ Wake dự đoán (tham chiếu 9,9%) |
|---|---|---|---|---|---|---|---|
| E0 s42 / s123 | .806/.813 | .559/.573 | .858/.861 | .819/.819 | **.863/.855** | 13,9% | 10,8% / 11,0% |
| E2 s42 / s123 | .769/.772 | .519/.529 | .854/.851 | .810/.815 | **.746/.740** | – | 12,6% / 12,5% |
| E3 s42 | .785 | .500 | .858 | .817 | .806 | – | 12,0% |
| E4 s42 / s123 | .781/.787 | .487/.511 | .850/.857 | .817/.818 | **.764/.790** | 25,3% (s42) | 12,2% / 11,8% |

Đối chiếu trên Sleep-EDF: F1 REM của E2/E3/E4 là 0,823–0,834, của E0 là 0,809–0,813. Như vậy kém REM chỉ xảy ra trên Telemetry.

Diễn giải:
- Phần thua trên Telemetry nằm ở **REM (REM→N2 tăng từ 14% lên 25%) và N1**. N3 và N2 gần như bằng nhau, và Wake
  không phải nguyên nhân. REM chiếm 19,7% Telemetry (so với 13,2% trên Sleep-EDF), nên lỗi REM có trọng số lớn.
- E2 (không lọc) kém REM như E4, nên nguyên nhân nằm ở **họ ResNet-1D-TCN** (encoder chỉ nhìn epoch hiện tại, hoặc
  công thức huấn luyện), không nằm ở bộ lọc.
- **Giả thuyết của góp ý về TCN và bản ghi ngắn là yếu:** Telemetry trung bình 42.467/44 ≈ 965 epoch trong cửa sổ
  đánh giá, tương đương SHHS1 (458.409/500 ≈ 917 epoch; trung vị 932). Trên SHHS1, ResNet-TCN vẫn thắng E0. Nên
  trả lời như vậy trong thư phản hồi, kèm số liệu.
- Giả thuyết đáng kiểm tra: trên Telemetry, E4HP (giữ thành phần > 30 Hz) tốt nhất và E4LP (cắt > 30 Hz) kém nhất.
  Thành phần cao tần ở Fpz (EMG cơ trán, vốn giảm trong REM do mất trương lực) có thể là manh mối phân biệt REM với N2.
  → Kiểm tra bằng F1 REM và tỷ lệ REM→N2 của E4HP và E4LP trong `runs/a4/analysis/a4_summary.json` (file này nằm trên
  máy chạy A4, không có trong bản checkout này).

**Kế hoạch:**
1. (0 chi phí) Thêm một bảng F1 theo từng giai đoạn trên Telemetry vào Phụ lục S10, kèm 2–3 câu ở Mục 4.4 và 5.2.
   Ghi rõ vai trò *post hoc*.
2. (CPU, khoảng 1 giờ) Suy luận **E1 trên Telemetry** với 2 seed (dùng encoder E0 có sẵn và TCN của E1) để tách hai bước:
   E0→E1 (BiLSTM→TCN) và E1→E2 (gói 15-CNN có ngữ cảnh P/N→ResNet chỉ nhìn epoch hiện tại).
   Tùy chọn: chạy E1 trên holdout (khoảng 2–3 giờ CPU với 4 luồng mỗi seed) để lấp hàng E1 trống ở Hình 3b.
3. (Tùy chọn) PSD của các epoch REM, Telemetry so với Cassette, ở dải 20–50 Hz.

### 1.3 Chỉ có một cặp chuyển miền; cổng biên độ phụ thuộc µV

- **Bắt buộc (sửa chữ):** Abstract, Đóng góp (3) và Mục 5.3 cần nói rõ rằng bằng chứng chuyển miền khác đạo trình
  hiện chỉ dựa trên *một cặp* (Sleep-EDF Cassette → SHHS1). Nêu rõ cổng biên độ **đòi hỏi tín hiệu đã hiệu chuẩn µV**
  làm điều kiện tiên quyết. Có thể biến thất bại ISRUC thành điểm cộng: lỗi hiệu chuẩn đã **được phát hiện trước khi
  tính dự đoán** (SD của N3 chỉ khoảng 1–2 "µV"). Từ đó đề xuất một bước kiểm tra hiệu chuẩn trước khi áp dụng cổng.
- **Nên làm (P3):** thêm cohort đích thứ ba là **HMC sleep staging database** (PhysioNet, CC-BY 4.0, 151 đêm năm
  2018, có C4-M1 và F4-M1, chấm theo AASM 2.4, 256 Hz). Cohort này khác thiết bị và quần thể (lâm sàng), có đạo trình
  trung tâm giống SHHS và không cần DUA. Quy trình:
  1. Commit amendment (A6 hoặc A7) **trước khi tải dữ liệu**. Amendment cố định các arm E0/E2/E3/E4 (seed 42/123),
     cổng đóng băng (16,5 µV, P95 Sleep-EDF), quy tắc diễn giải, và bước kiểm tra hiệu chuẩn µV (dừng lại nếu thất bại,
     như với ISRUC).
  2. Chỉ cần suy luận, không cần huấn luyện: khoảng 151 đêm × 10 model × khoảng 1,4 s × 8 arm, tức khoảng 5 giờ CPU
     một luồng. Riêng việc resampling 256→100 Hz đã là một chuỗi khác SHHS, nên kết quả cũng giúp trả lời Mục 1.1.
  3. Kết quả cho ra (a) cặp chuyển miền khác đạo trình thứ hai và (b) **phép thẩm định độc lập cho cổng biên độ**,
     giúp nâng nó lên trên mức thăm dò.
  - Phương án thay thế: MESA, CFS hoặc MrOS qua NSRR (phải xin DUA riêng cho từng bộ, mất vài ngày đến vài tuần).

### 1.4 Cân bằng nội dung giữa bài chính và Phụ lục

Thêm **Bảng "Target-side interventions and label-free corrections (SHHS1)"** vào Mục 4.6. Mọi số liệu đã có trong supplement:

| Can thiệp | Mẫu / backbone | Δ subject-mean mF1 so với đối chứng (CI) | N3 recall / N3→N2 | Nguồn |
|---|---|---|---|---|
| Nhân biên độ ×1,5 (tốt nhất) | holdout / E4 s42 | −0,001 [−0,010, 0,008] | +0,082 / −11,2 điểm % | S5, tab:sup_amendment_contrasts |
| Nhân biên độ ×0,5 / ×2 | holdout / E4 | −0,115 / −0,127 | N3→N2 93,3% / 48,6% | như trên |
| AdaBN | holdout / E4 s42 | −0,121 [−0,130, −0,112] | +0,009 / −16,4 điểm % | như trên |
| EM prior (500 bản ghi) | holdout / E3 s123 | 0,5162 so với 0,5594 (−0,043) | 0,240→0,129 | tab:sup_a2_em |
| Class weighting | mẫu đầu / … | (lấy từ tab:sup_weighted_intervention) | tăng N3, giảm N2 | S2 |
| ADAST so với source-only | holdout / backbone ADAST | +0,043 (0,5415 so với 0,4986); vẫn < E4 0,5776 | 0,24→0,62 / 35,8% | tab:sup_holdout_arms |
| Quy tắc R1 (16,5 µV) | holdout / EDF / Tele, E4 s42 | +0,053 / −0,028 / −0,077 | – | tab:sup_rule |
| Cổng biên độ (thăm dò) | holdout / EDF / Tele, E4 s42 | +0,038 [0,033, 0,043] / −0,001 / −0,010 | ρ = −0,92 | tab:sup_gate |
| Cổng entropy (thăm dò) | holdout, E4 s42 | +0,030 | ρ = −0,12 | tab:sup_gate |

Thêm một cột "Role" (Descriptive/Exploratory) để khớp với Bảng 3. Để bù số trang, có thể gộp Bảng 1 vào chú thích hoặc
rút gọn đoạn văn Mục 4.6, vì bảng đã thay cho phần lớn các con số trong đó.

### 1.5 Số seed của comparator và ADAST trên E4

- **E2 thêm 3 seed (2025, 2027, 2029), giống E4:** khoảng 3 × 2 giờ 45 phút GPU, cộng suy luận holdout, Telemetry và
  Sleep-EDF trên CPU. Đây là việc đáng làm nhất ở nhóm P2, vì H3, phát biểu "lợi ích nằm ở bộ lọc" và Đóng góp (2)
  ("exceeded the spread of five E4 seeds") đều dựa vào E2. Kèm theo: cập nhật Hình 2b và 3, cùng câu ở Limitations
  (dòng 829–832). Nên ghi vào cùng Amendment A6.
- E0 thêm seed: không khả thi (33 giờ 36 phút mỗi seed). Nói rõ điều này trong bài.
- ADAST trên E4: khối lượng kỹ thuật lớn. Đề xuất **không chạy**, chỉ siết câu chữ: "adaptation methods *as tested here*"
  (Abstract, Đóng góp 3, Mục 4.6 và 5.3). Câu ở Limitations dòng 832–837 đã đúng; chỉ cần đưa ý đó lên Đóng góp (3).

### 1.6 Chỉ tái lập một kiến trúc

- Bắt buộc: mọi chỗ nói "10× / 3,76× nhanh hơn" phải kèm "than the reproduced baseline". Abstract và Mục 5.1 đã có;
  Đóng góp (1) và phần Kết luận cần rà lại.
- Tùy chọn: huấn luyện lại TinySleepNet (bản PyTorch) trong cùng 10 fold với 2 seed. Việc này còn giúp trả lời Mục 1.2:
  nếu một mô hình CNN+LSTM khác cũng thắng trên REM của Telemetry thì nghiêng về vai trò của mô hình chuỗi LSTM.
  Chỉ làm sau khi xong A6.

---

## 2. Lỗi trình bày: kiểm tra từng mục

| Mục | Đúng? | Cách sửa cụ thể |
|---|---|---|
| Thiếu E5 | Đúng (S1, tab:sup_variants có E5 là "input-identity audit", nhưng bài chính không nhắc) | Thêm vào chú thích Bảng 2: *"E5 (band-pass and clip, without scaling) served only to audit input identity and is not analysed; identifiers follow the locked protocol."* Sửa dòng 305 "E2–E6" thành "E2–E4 and E6". **Không đổi mã E**, vì protocol và commit đã khóa |
| Thiếu AUC | Đúng | Đã có trong S8 (tab:sup_stage_sep): SD AUC **0,940** (Sleep-EDF) và **0,892** (holdout); công suất 0,5–4 Hz 0,950/0,913. Thêm vào Mục 4.6, dòng 733–736 |
| Hình 5 dùng n=180 | Đúng | Ma trận holdout **đã có** (`a3_summary.json` → `shhs1_holdout/arms/E3_s42/confusion_unmodified`). Chuẩn hóa theo hàng: N3→N2 72,7%, N3 recall 25,5%, N1→REM 25,0%. Sửa `results_figures.py::confusion()` và các con số ở dòng 706–709. Tỷ lệ oracle 74,5% có thể tính lại từ ma trận holdout |
| Bảng 5: E4 trống | Đúng | Chạy `scripts/benchmark_cpu_whole_night.py` cho E4 (CPU). Với GPU, nếu không còn V100 thì ghi chú "E2, E4, E6 share E3's architecture; latency equal within measurement error" và giữ ô trống có dấu chú thích |
| Hình 1b thiếu Telemetry, E6R, E4HP, E4LP | Đúng | Sửa `study_design.py`: thêm hộp target thứ hai và chip E6R/E4HP/E4LP; đổi "30-s epochs" thành "30 s epochs" |
| Hình 3b: hàng E1 trống | Đúng | Bỏ hàng E1 ở panel b hoặc ghi "E1 not evaluated on holdout" trong chú thích (hoặc chạy E1 holdout, Mục 1.2). Dịch các hình thoi E4 theo chiều dọc (jitter ±0,15) trong `results_figures.py::seeds()` |
| Hình 4 thiếu mốc 40/50 Hz | Đúng | Xem L1 ở Mục 1.1 |
| Chênh 0,052 giữa Bảng 4 và Bảng 8 | Đúng một phần (chú thích Bảng 8 đã nói là subject-mean, nhưng chưa nêu lý do) | **Đừng khẳng định nguyên nhân theo góp ý khi chưa kiểm tra.** Gán F1 = 0 cho lớp vắng mặt chỉ là một phần. F1 từng người của N1/N3 nhỏ và nhiễu (nhiều đối tượng Sleep-EDF lớn tuổi có ít N3). E0 cũng chênh 0,050 (0,7754 so với 0,7249). Cần tính subject-mean khi bỏ các lớp vắng mặt để định lượng, rồi thêm 1 câu |
| "E4−E0 −0.043 and −0.032" | Đúng | Dòng 611: "and E4$-$E0 was $-0.043$ and $-0.032$" |
| 30 s / 30s / 30-s | Đúng một phần (tex dùng `30\,s` nhất quán; chỉ Hình 1 dùng "30-s") | Đồng nhất thành "30 s"; sửa nhãn trong Hình 1 |
| Định dạng CI | Đúng | Định nghĩa macro `\civ{a}{b}` → `[a, b]` và dùng ở toàn bộ phần văn bản (dòng 138, 453, 458, 529, 610, 666–675, 750–756) |
| Tài liệu tham khảo [2] | Đúng | PMC ghi ngày xuất bản 16/12/2025, nhưng thuộc **vol. 9 (2026)**, article 55. Sửa `year={2026}` trong `references.bib`, sau khi đối chiếu mục "Cite this article" trên nature.com |

---

## 3. Khai báo AI (4d)

Góp ý đúng về rủi ro, nhưng **chỉ được viết lại cho rõ, không được bỏ bớt thông tin có thật**. BSPC thuộc Elsevier:
chính sách của Elsevier yêu cầu khai báo, và nếu AI được dùng trong quá trình nghiên cứu thì phải mô tả trong phần Methods.
Bản đề xuất (chỉ dùng nếu đúng sự thật):

> The research questions, hypotheses H1–H3, contrasts, decision rules, cohort selection and all amendments were
> specified by the authors. Anthropic Claude was used to draft the protocol text and analysis code from these
> specifications; the authors reviewed every protocol document line by line before committing it, and verified every
> script against test data and recorded hashes. OpenAI Codex … [giữ nguyên phần còn lại]. No numerical result was
> produced by a language model.

Ngoài ra, nên thêm một câu ngắn ở Mục 3.4 (Methods) trỏ tới phần khai báo này, nếu tạp chí yêu cầu.

---

## 4. Amendment A6 (cần commit trước P1/P2)

Phạm vi đề xuất cho `docs/AMENDMENT_A6.md` và `configs/amendment_a6.json`:
1. Round-trip resampling trên Sleep-EDF (E2/E4/E4LP, seed 42/123), kèm quy tắc |ΔE2| < 0,01.
2. PSD SHHS1 ở tần số gốc 125 Hz và trường prefilter trong header EDF.
3. E2RS (2 seed), kèm quy tắc E4LP − E2RS > 0 ở cả hai seed. (Tùy chọn.)
4. E2 với seed 2025/2027/2029, chấm trên Sleep-EDF, holdout và Telemetry.
5. E1 trên Telemetry (và holdout).
6. (Tùy chọn, có thể tách thành A7) cohort HMC và thẩm định độc lập cổng biên độ.

Sau khi chạy, thêm một hàng A6 vào Bảng 3 (vai trò Descriptive), một mục Phụ lục S14, và cập nhật Hình 2b và 3.

## 5. Checklist thực hiện

**P0: sửa chữ và hình, không cần tính toán**
- [ ] Viết lại đoạn về bộ lọc resampling (S7, dòng 778–779, 840–844) và thêm đường đáp ứng bộ lọc cùng mốc 40/50 Hz vào Hình 4
- [ ] Thêm F1 theo giai đoạn trên Telemetry (bảng S10 và câu trong 4.4/5.2)
- [ ] Thêm bảng tóm tắt can thiệp vào 4.6; thêm AUC
- [ ] Hình 5 dùng holdout n=500; cập nhật các con số ở dòng 706–709
- [ ] Chú thích E5; sửa "E2–E6"
- [ ] Bảng 5: thêm số liệu hoặc chú thích cho E4
- [ ] Hình 1b, Hình 3b (E1 và jitter)
- [ ] Giải thích chênh lệch pooled so với subject-mean (sau khi định lượng)
- [ ] "E4−E0 was"; đơn vị "30 s"; macro CI; năm của ref [2]
- [ ] Phạm vi phát biểu (một cặp chuyển miền, điều kiện µV, "as tested", "relative to reproduced baseline")
- [ ] Khai báo AI

**P1: CPU, sau khi commit A6.** Round-trip; PSD 125 Hz; E1 trên Telemetry/holdout; F1 theo giai đoạn của E4HP/E4LP; benchmark CPU cho E4

**P2: GPU.** E2 × 3 seed (khoảng 8,5 giờ); E2RS × 2 (khoảng 5,5 giờ, tùy chọn)

**P3.** HMC (1–2 tuần); TinySleepNet (tùy chọn)

**Cuối cùng.** Đồng bộ bản dịch tiếng Việt, `SleepTCN_BSPC_Manuscript_Source.zip`, `SUBMISSION_MANIFEST.sha256` và `REPORT_MANIFEST.sha256`

Nguồn đã kiểm tra:
[SLEEPYLAND trên PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12816009/) ·
[HMC sleep staging database (PhysioNet)](https://physionet.org/content/hmc-sleep-staging/)
