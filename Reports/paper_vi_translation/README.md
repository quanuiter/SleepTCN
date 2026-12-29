# Bản dịch tiếng Việt của bài chính nộp BSPC

> **Cập nhật 29-12-2026:** bốn chỗ giới hạn phạm vi của lần rà soát 20-12 nay đã có ở bản Anh; Bảng 9 sửa F1 của N2 với ADAST
> thành −0.044 và khoảng của trọng số lớp thành [−0.0002, 0.0040] (`revision_20261229`).

> **Cập nhật 27-12-2026 (các phép chạy hậu kiểm theo góp ý bản thảo, không huấn luyện mới; sửa cả bản Anh và bản Việt):** E1
> trên 500 người giữ lại (Bảng 6, Hình 2b, 3b, mục 4.3) và hai dòng E1 ở Bảng 7; Bảng 9 dùng trọng số lớp trên mẫu giữ lại và
> thêm khoảng cho EM; Hình 2b có khoảng của E2; Hình 4 có phổ telemetry; mục 4.4 và 5.2 bỏ giả thuyết epoch liền kề cho chênh
> lệch REM; mục 5.1 nêu đủ ba tần số cắt trong tài liệu NSRR; Hạn chế nêu rõ chỉ thử mức cắt 30 Hz. Chênh lệch giữa hai seed
> trên mẫu giữ lại nay là 0.005--0.024. Số liệu gốc: `Reports/analysis/revision_v4_20261227/` (`revision_20261227`).

> **Cập nhật 26-12-2026 (góp ý bản thảo, phần không cần tính lại; sửa cả bản Anh và bản Việt):** thêm macro-F1 trên lớp có
> mặt và nhận xét về độ bền của H2 ở mục 4.3; cột CPU của Bảng 5 đổi từ giây sang tốc độ so với E0, lấy từ lần đo chung năm
> cấu hình (Mục bổ sung S9 có bảng mới); Bảng 9 tách vai trò hai quy tắc biên độ và thêm F1 của N2, REM cho ADAST; chú thích
> E1 ở Bảng 7; tài liệu NSRR về bộ lọc phần cứng SHHS1 ở mục 3.1 và 5.1; DOI không còn bị ngắt dòng; Hình 2 chia đều trục hoành và Hình 1b có E2RS. Bản Anh đồng thời nhận
> năm chỗ làm tròn, ba cấu hình thêm ở Bảng 2 và phạm vi E0, E3, E4 của câu thời lượng N3 từ lần rà soát 20-12-2026; các
> thay đổi phạm vi khác của lần đó vẫn chỉ có ở bản Việt. 23 trang (`revision_20261226`).

> **Rà soát 20-12-2026 (chỉ bản Việt; bản Anh chưa đồng bộ):** đối chiếu số liệu với file kết quả trong `runs/` và
> sửa năm chỗ làm tròn (F1 của N3 0.808/0.395; telemetry E4−E2 0.015; đêm temazepam E4−E0 −0.033; Bảng 7, E4 seed 123
> 14.0%). Giới hạn phạm vi các câu nói quá: kết luận ở Tóm tắt, thời lượng N3 (E0, E3, E4), nhóm con ở seed 42, cổng biên
> độ so với cổng entropy, thích nghi trên nền ResNet-1D-TCN. Bổ sung E4HP, E4LP, E2RS vào Bảng 2 và hai dòng vào Bảng 3.
> Mạch trình bày: câu hỏi nghiên cứu ở Giới thiệu, đoạn mở đầu mục 4 và 5, phổ công suất chuyển từ mục 4.4 sang 4.5, Hạn chế
> chia theo chủ đề. 21 trang (`revision_20261220`).

Ngày 10-12-2026, bản dịch đã đồng bộ mã cấu hình E3 ở Tóm tắt, 20 bản ghi dự phòng SHHS1 ở mục 3.1, dòng A5
ở Bảng 3, ô E1 không đo ở Bảng 5, số liệu N3 của E3, hai cách ước lượng tiên nghiệm EM và mẫu đánh giá can thiệp,
độ thu hồi N3 của quy tắc có cổng ở Bảng 9 (+0.325), phân tích telemetry, chiều tác động mô hình đơn so với tổ hợp
ở mục Hạn chế và đóng góp của Ngô Nhật Quân. [PDF tiếng Việt](../output/pdf/SleepTCN_BSPC_Ban_dich_Tieng_Viet.pdf)
đã dựng lại, gồm 21 trang. Mọi số thập phân trong cả chín bảng và toàn bài (521 số) khớp với bản Anh.

> **Cập nhật 09-12-2026 (rà soát theo góp ý v3):** đồng bộ đáp ứng của bộ lọc lấy mẫu lại ở mục 3.1, 3.8 và
> 4.4, phạm vi một cặp nguồn và đích cùng điều kiện hiệu chuẩn microvolt ở đóng góp (2) và (3), mục 5.2 (trường
> tiếp nhận của TCN và cấu trúc bản ghi telemetry), mục 5.3, Hạn chế, Kết luận và Tóm tắt rút gọn. Mọi số thập
> phân thêm vào và khóa `\ref`/`\cite` khớp bản Anh (`revision_20261209`).

> **Cập nhật 08-12-2026 (kết quả A6):** thêm mục 3.8 (đối chứng lấy mẫu lại và thêm seed cho E2), dòng E2RS
> trong Bảng 8, đoạn kết quả ở mục 4.5, năm seed E2 ở mục 4.3 và Hình 2b, 3, cùng các câu tương ứng ở Tóm tắt,
> Thảo luận và Hạn chế. Mọi số thập phân (trừ hai thông số dàn trang) và khóa `\ref`/`\cite` khớp bản Anh
> (`revision_20261208`); 20 trang.

> **Cập nhật 06-12-2026 (góp ý của thầy):** đồng bộ Hình 1, 3, 4, 5 (ma trận nhầm lẫn trên 500 người giữ lại),
> AUC ở mục 4.6, Bảng 9 tóm tắt các can thiệp, chú thích E5 dưới Bảng 2, cột tốc độ của E4 trong Bảng chi phí,
> phân tích telemetry theo giai đoạn với E1, cách viết khoảng tin cậy [a, b], Hạn chế và Tuyên bố AI. Mọi số
> thập phân (trừ hai thông số dàn trang) và khóa `\ref`/`\cite` khớp bản Anh (`revision_20261206`).

> **Cập nhật 20-11-2026 (lần 2):** đồng bộ cột GFLOPs và câu về số phép tính trong Bảng chi phí, câu về sổ
> tay AASM phiên bản 3 (tài liệu tham khảo mới), câu so sánh E3/E0 theo từng mô hình fold và dòng Chỉnh sửa
> của Bảng 3. 422 số thập phân và mọi khóa `\ref`/`\cite` khớp bản Anh (`revision_20261120b`); 18 trang.

> **Cập nhật 20-11-2026:** dịch lại toàn bộ theo `../paper_en/main.tex` hiện hành: bố cục theo chủ đề
> khoa học thay vì theo bản sửa đổi, tiêu đề và tóm tắt mới, Bảng 3 (vai trò từng phân tích), E6R định
> nghĩa cạnh E6, mục 4.5 về hai cạnh của bộ lọc (A4), phân tích hậu kiểm theo đêm giả dược/temazepam, chỉ
> số giấc ngủ và nhóm tuổi/giới/AHI (Mục bổ sung S13). 8 bảng, 5 hình, 18 trang; 411 số thập phân, mọi
> khóa `\ref` và `\cite` khớp bản Anh (`translation_audit.json`, mục `revision_20261120`). Hình 2 lấy
> từ nhánh `production_2` (dải dao động năm seed E4). Các ghi chú bên dưới là lịch sử.

> **Cập nhật 15-10-2026:** thêm Hình 3-5 (đối chiếu xác nhận so với biến thiên giữa hai seed, ma trận
> nhầm lẫn E3 trước/sau chuyển quần thể, quét biên độ và AdaBN) và bỏ Bảng 9 vì số liệu đã có trong
> Hình 5 và Bảng bổ sung S45-S46. Mã nguồn hình: `../paper_en/figure_sources/results_figures.py`. Bảng
> và hình được đặt cố định (`[H]`) để không chen giữa đoạn văn. Mã commit trong mục khả năng tái lập được
> chuyển sang Mục bổ sung S3/S5. Rà soát câu chữ tiếng Việt; dấu phân cách hàng nghìn đổi thành khoảng
> trắng hẹp để không nhầm với dấu thập phân. Thời gian huấn luyện (E3 nhanh hơn E0 10.2 lần trên mười fold)
> được đưa vào Tóm tắt, đóng góp, Bảng 6 mới ở Mục 4.3, Thảo luận và Kết luận. 9 bảng, 5 hình, 20 trang. Bản Anh nhận cùng các thay đổi
> nội dung (hình, bảng, mục tái lập) nhưng giữ cách đặt float kiểu tạp chí.

> **Cập nhật 13-10-2026:** dịch lại toàn bộ theo `../paper_en/main.tex` hiện hành: đánh giá xác nhận
> trên 500 người SHHS1 giữ lại (H1-H3), tương đương E3/E4, bản sửa đổi A1 (quét biên độ, AdaBN), đối
> chiếu E0 với ZleepAnlystNet gốc và các mục khai báo mới. 9 bảng, 2 hình, 17 trang; trình tự số liệu,
> trích dẫn, tham chiếu và nhãn được kiểm tra khớp bản Anh (`translation_audit.json`, mục
> `revision_20261013`). Các ghi chú bên dưới là lịch sử.

Bản dịch để đọc đối chiếu, ngày 30-09-2026; cập nhật đồng bộ câu hỏi nghiên cứu
và phần đóng góp, tài liệu tham khảo, Figure 1 với bản tiếng Anh ngày 01-10-2026. Nguồn là `../paper_en/main.tex`
hiện hành, không phải bản thảo tiếng Việt cũ trong `../paper`.

Cập nhật theo góp ý thầy Trí ngày 01-10-2026: đồng bộ đối chiếu E3/E4 cùng seed,
abstract, phạm vi kết luận, và thêm hai tác giả vào cuối danh sách; giữ tác giả liên hệ.
Ngày 04-10-2026: đồng bộ calibration/EM mười fold và can thiệp weighted TCN đủ
mười fold đã kiểm chứng. Weighted dùng backend hỗn hợp CPU fold 0–5/CUDA fold 6–9,
giữ pilot một fold riêng. ADAST mười fold đã hoàn tất huấn luyện trên CUDA, chấm
cục bộ và kiểm chứng độc lập; độ thu hồi N3 tăng nhưng macro-F1 giảm và không có
dự đoán N1 trên SHHS. Pilot CPU một fold được giữ riêng. Không dùng thời gian CUDA
mới thay benchmark lịch sử. Xem `../COLAB_ADAST_RESULTS_20261004_VI.md`.
Hai thầy cùng affiliation Khoa Hệ thống Thông tin theo xác nhận của tác giả.
Xem `../TEACHER_REVISION_IMPLEMENTATION_20261001_VI.md` cho trạng thái xác nhận CRediT
và tài nguyên; bản PDF đọc đối chiếu không phải chứng nhận sẵn sàng nộp.

- PDF: `../output/pdf/SleepTCN_BSPC_Ban_dich_Tieng_Viet.pdf`.
- Dịch toàn bộ bài chính, 8 bảng, chú thích và nhãn của 2 hình hiện hành.
- Giữ nguyên dữ liệu số, mã cấu hình, khóa trích dẫn và tham chiếu.
- Tên công trình trong danh mục tham khảo giữ nguyên ngôn ngữ gốc để tra cứu.
- Tài liệu bổ sung chưa dịch; các liên kết tới bảng bổ sung trỏ tới PDF bổ sung tiếng Anh.
- Không chèn biểu đồ SHHS mới đang ở giai đoạn xem trước.
- Figure 1 đã được thay bằng sơ đồ cấu hình và quy trình đánh giá sau khi tác giả duyệt.
  Nhãn trong sơ đồ và chú thích đều có bản tiếng Việt; Figure 2 giữ nguyên.
- Lần dịch ban đầu không thay đổi bản tiếng Anh. Lần cập nhật ngày 01-10-2026
  sửa đồng bộ ba câu hỏi nghiên cứu và viết lại phần đóng góp thành ba ý trong
  cả hai bản theo yêu cầu tác giả.
- Rà soát reference ngày 01-10-2026: sửa metadata, link và cách trình bày; bổ sung
  trích dẫn nền tảng PhysioNet theo yêu cầu hiện tại của kho dữ liệu. Danh mục có
  26 mục, thứ tự và nội dung giống bản Anh; giữ nguyên ngôn ngữ gốc để tra cứu.

Đã xem toàn bộ 15 trang xuất ra sau khi thay Figure 1; không có chữ bị cắt hoặc chồng, tham chiếu chưa
giải quyết hay cảnh báo tràn dòng. `translation_audit.json` ghi mã băm nguồn và
kiểm tra chuỗi giá trị số trong bảng, trích dẫn và tham chiếu.

Các nguồn LaTeX nằm trong thư mục này. Dựng Figure 1 bằng
`python ../paper_en/figure_sources/study_design.py --language vi --output-dir figures`;
Figure 2 giữ nguồn XeLaTeX `figures/speedup_vi.tex`. Dựng `main.tex` hai lần bằng
XeLaTeX. Cần giữ thư mục `../paper_en` để đọc `main.bbl` và
`supplement.aux`. Font chữ tiếng Việt: Times New Roman.
