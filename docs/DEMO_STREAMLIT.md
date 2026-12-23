# SleepTCN — demo bảo vệ khóa luận

Demo để hội đồng tự kiểm chứng ba điều trên một đêm ngủ thật: mô hình chấm được gì từ một kênh EEG, sai ở đâu so với chuyên gia, và tín hiệu đi qua từng bước mô hình ra sao. Nó không thay thế báo cáo và không trình bày kiểm định; chênh lệch giữa hai mô hình trên một đêm chỉ để minh họa. Trên giao diện, E3 mang tên **Lọc+cắt** và E0 mang tên **Đối chứng**.

## Trang mở đầu

Mở ứng dụng là vào trang mở đầu, năm cảnh lấy từ chính bản ghi đang mở:

1. EEG gốc chạy đúng tốc độ lúc ghi, nền là giai đoạn mô hình chấm.
2. Mười lăm giây đầu của một đoạn thật cho mỗi giai đoạn, cùng thang đo. Đoạn ví dụ được chọn tự động trong số đoạn mà chuyên gia và cả hai mô hình chấm giống nhau: xác suất trung bình cao nhất; riêng Thức bỏ đoạn cử động mạnh, riêng N2 lấy đoạn có dao động lớn nhất trong một giây để thấy phức hợp K.
3. Cả đêm thành từng ô 30 giây, mỗi ô giữ đúng cực tiểu và cực đại của sóng.
4. Các ô được tô màu theo dự đoán đã lưu, với tốc độ đo ở bảng thời gian CPU trong khóa luận (một mô hình fold, một luồng, chỉ tính suy luận: 676 đoạn/giây với Lọc+cắt, 216 với Đối chứng). Đây là phát lại, không phải suy luận đang chạy.
5. Chỉ các đoạn lệch với chuyên gia sáng lên, rồi mọi ô bay về đúng vị trí của nó trên hypnogram.

Đi tiếp bằng nút **Tiếp theo**, phím cách, mũi tên phải hoặc lăn chuột; mũi tên trái để lùi; **Bỏ qua giới thiệu** hoặc Esc để bỏ qua. Bấm chữ **SleepTCN** để xem lại. Bản ghi chưa có nhãn chuyên gia thì không có trang mở đầu.

## Ba màn hình

Mọi thứ nằm trên cùng một trục thời gian. Hình thang nối trang sóng với phổ đồ chỉ đúng khoảng đang xem trong đêm.

1. **Phân loại toàn đêm.** Trang EEG gốc (µV) có nền là giai đoạn mô hình dự đoán, bên dưới là phổ đồ, hypnogram, năm xác suất và thời lượng từng giai đoạn. Bấm **Phát lại** để hypnogram được vẽ dần theo đêm.
2. **Đối chiếu chuyên gia.** Hypnogram của chuyên gia nằm trên, hai mô hình nằm dưới. Đoạn khớp chuyển về màu trung tính, đoạn lệch sáng màu đỏ cam, nối từ mức chuyên gia chấm (vạch đậm) tới mức mô hình chấm. Bấm một kiểu nhầm ở bên phải, chẳng hạn "N2 dự đoán thành REM", để lọc và đi qua từng đoạn đó. Khi phát, tỷ lệ khớp và số đoạn nhầm chỉ tính tới vị trí hiện tại.
3. **Quá trình suy luận.** Cùng một đoạn 30 giây đi song song qua hai mô hình: tín hiệu vào, đặc trưng, ngữ cảnh, năm xác suất. Hình là kích hoạt thật; độ đậm co giãn riêng từng lớp nên không so sánh giữa các lớp, và đây không phải bằng chứng nhân quả cho quyết định của mô hình. Bấm tên cột để phóng to.

Vạch màu dưới mỗi tab là dữ liệu của màn đó: các giai đoạn trong đêm, những chỗ lệch, năm xác suất của đoạn đang xem. Góc phải là nút đổi mô hình và nút chọn đêm; mỗi đêm hiện bằng dải màu giai đoạn do chuyên gia chấm, cùng một thang thời gian.

Cách vẽ:

- Khi dừng, trang sóng vẽ đủ 3.000 mẫu của đoạn; khi thu nhỏ, mỗi cột giữ đúng cực tiểu và cực đại. Mẫu vượt thang đo có vạch ở mép, không bị ép cho vừa.
- Phổ đồ là Welch (cửa sổ 4 giây) của từng đoạn 30 giây trên EEG gốc, trục tần số theo căn bậc hai, thang dB. Khi nhiều đoạn chung một cột điểm ảnh, cột đó là trung bình dB.
- Bản phát là phát lại dự đoán đã tính trên cả đêm, không phải chấm theo thời gian thực: TCN và BiLSTM đều dùng cả các đoạn phía sau.

Giao diện có tiếng Việt và tiếng Anh. Nút chuyển là chữ **EN**/**VI** nhạt cạnh tên SleepTCN, hoặc phím **L**; chuyển ngôn ngữ giữ nguyên vị trí và màn đang xem. Câu chữ nằm trong `demo/theatre/web/words.js` và các lời gọi `tr(...)` trong `demo/app.py`; thuật ngữ theo khóa luận (tiếng Việt) và bài báo (tiếng Anh).

Phím tắt: phím cách để phát hoặc dừng; 1, 2, 3 để đổi màn; mũi tên trái/phải để đi từng đoạn (giữ Shift để đi 20 đoạn); mũi tên lên/xuống để tới đoạn lệch trước/sau; Esc để rời màn thứ ba.

Cuộn xuống dưới có phần **Tra cứu theo epoch**: bảng thống kê, hypnogram và EEG phóng to được, bộ lọc theo giai đoạn và theo đúng/sai.

## Hai nguồn bản ghi

- **Bản ghi mẫu:** dùng bốn bản ghi Sleep-EDF và prediction artifact test đã khóa. Chọn một trong hai model E3/E0; mọi giai đoạn trên màn hình là **dự đoán của model đã chọn**.
- **Tải lên tệp EDF:** nhận EDF có `EEG Fpz-Cz`, 100 Hz và đơn vị µV; chọn E3 hoặc E0 trước khi chạy. Có thể tải thêm tệp Hypnogram EDF để đối chiếu. Các biểu đồ chính hiển thị **dự đoán**; nhãn chuyên gia được ghi riêng trong phần đối chiếu, không phải kết quả chẩn đoán.

## Tải nhãn chuyên gia

1. Tải tệp EEG trước, chẳng hạn `SC4001E0-PSG.edf`.
2. Trong ô **Nhãn chuyên gia, tùy chọn**, chọn tệp tương ứng, chẳng hạn `SC4001EC-Hypnogram.edf`.
3. Bấm **Phân tích bản ghi**. Ứng dụng chạy mô hình mà không nhận nhãn chuyên gia; nhãn chỉ được gắn vào kết quả sau suy luận để tính tỷ lệ khớp và đối chiếu từng đoạn.
4. Bấm **Chạy thêm** mô hình còn lại nếu muốn so hai mô hình trên bản ghi này.
5. Dùng bộ lọc **Dự đoán đúng** hoặc **Dự đoán sai** để tìm ví dụ. Có thể thêm, thay hoặc bỏ tệp nhãn sau khi chạy mà không phải suy luận lại.

Phiên bản này hỗ trợ chú giải Sleep-EDF Expanded: W, 1, 2, 3, 4, R, Movement time và ?. Giai đoạn 3 và 4 được gộp thành N3 theo giao thức năm lớp của dự án. Nhãn vận động, chưa chấm và khoảng trống chú giải được đặt là không hợp lệ, không đưa vào mẫu số đánh giá. Chú giải sau khi tín hiệu đã kết thúc không được dùng. Chưa hỗ trợ CSV hoặc tệp chú giải SHHS.

Ứng dụng kiểm tra mã bản ghi trong tên Sleep Cassette, yêu cầu thời điểm bắt đầu trong hai tiêu đề EDF khớp nhau và chú giải nằm đúng ranh giới 30 giây. Tệp sai thời gian, nhãn lạ, chú giải chồng lấn hoặc không có nhãn hợp lệ bị từ chối, không tự dịch hoặc làm tròn nhãn. Nếu đã đổi tên tệp, người dùng phải bảo đảm chúng thuộc cùng người và lần ghi; chỉ trùng thời gian không chứng minh được nguồn gốc.

Tỷ lệ khớp chỉ mô tả các đoạn có nhãn hợp lệ của bản ghi tải lên. Dù có nhãn, ứng dụng vẫn suy luận trên toàn bộ đoạn hoàn chỉnh, không cắt biên theo nhãn, nên không coi kết quả này là tái lập trực tiếp chỉ số trong khóa luận.

Nguồn mô tả tệp và chú giải: [Sleep-EDF Expanded trên PhysioNet](https://physionet.org/content/sleep-edfx/1.0.0/).

Với bản ghi mẫu, có thể bật **Đối chiếu với nhãn chuyên gia** để xem nhãn tham chiếu bên cạnh dự đoán tại cùng một đoạn. Bộ lọc cho phép tìm đoạn dự đoán đúng hoặc sai; đoạn không có nhãn hợp lệ không được đưa vào hai nhóm này. Đối chiếu tại một đoạn không thay thế đánh giá trên toàn bộ tập kiểm tra.

Không có lựa chọn tệp mô hình hoặc bảng thống kê nghiên cứu trong giao diện. Các phần đó thuộc báo cáo khóa luận. Kết quả lưu sẵn và suy luận trực tiếp được ghi rõ để tránh nhầm lẫn.

## Chuẩn bị và chạy

Khuyến nghị Python 3.11:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[demo,test]"
python -m streamlit run demo/app.py
```

Chuẩn bị prediction artifact và checkpoint local đã xác minh SHA-256 (cần cho E3/E0):

```powershell
python scripts/prepare_demo_assets.py --ref run-in-docker --fold 0 --seed 123
```

`demo/assets/` bị Git ignore; không commit checkpoint, prediction hoặc dữ liệu người tham gia.

## Kịch bản trình bày 2 đến 3 phút

1. Trang mở đầu: đi qua năm cảnh để nêu bài toán, rồi bấm **Mở ứng dụng**.
2. Màn **Phân loại toàn đêm**: bấm **Phát lại** ở tốc độ cao nhất (cả đêm trong 1 phút). Nói: từ một kênh EEG, mô hình ra hypnogram và thời lượng từng giai đoạn. Chỉ vào vùng Delta đậm lên khi ngủ sâu.
3. Màn **Đối chiếu chuyên gia**: để các đoạn lệch sáng lên, chỉ tỷ lệ khớp của hai mô hình, rồi bấm một kiểu nhầm để xem sóng và xác suất tại đúng đoạn đó. Nhắc rằng một đêm chỉ để minh họa.
4. Màn **Quá trình suy luận**: cùng đoạn vừa xem đi qua hai mô hình. Chỉ khác biệt ở tín hiệu vào và cách nhìn ngữ cảnh.
5. Nếu còn thời gian, bấm nút chọn đêm, chọn **Tải lên tệp EDF** và chạy trực tiếp. Thời gian hiển thị chỉ tính suy luận, không gồm nạp mô hình và tiền xử lý.

## Kiểm tra trước buổi bảo vệ

- Chạy thử trên đúng máy trình diễn, không phụ thuộc Internet sau khi đã chuẩn bị môi trường, mô hình và dữ liệu.
- Chuẩn bị một EDF được phép sử dụng, đúng kênh, tần số và đơn vị; không đưa dữ liệu người tham gia lên dịch vụ công khai.
- Mở thử trên Chrome hoặc Edge ở đúng độ phân giải máy chiếu.
- Kiểm tra cả E3 và E0, bộ lọc đúng/sai, giai đoạn không có đoạn phù hợp và tệp hỏng.
- Khi chưa tải nhãn chuyên gia, ứng dụng không hiển thị độ chính xác đối chiếu. Có hoặc không có nhãn đều không áp dụng cắt biên theo nhãn như giao thức thực nghiệm.
- Đoạn cuối chưa đủ 30 giây bị bỏ và ứng dụng thông báo số mẫu tín hiệu bị bỏ.
- Chuẩn bị video ngắn hoặc ảnh minh họa dự phòng, ghi rõ đó là bản ghi lại nếu cần sử dụng.

Demo là công cụ trực quan hóa nghiên cứu, không phải thiết bị y tế hoặc hệ thống chẩn đoán.
