# SleepTCN Explorer — demo bảo vệ khóa luận

Demo để hội đồng nhìn trực tiếp một đêm ngủ EEG và hiểu mối liên hệ giữa **giai đoạn ngủ**, **epoch 30 giây** và **đường sóng EEG**. Nó không thay thế báo cáo và không trình bày các so sánh, kiểm định. Trên giao diện, E3 mang tên **Lọc+cắt** và E0 mang tên **Đối chứng**.

## Màn hình chính: một đêm ngủ

1. **Dãy núi** dựng từ phổ công suất của từng đoạn 30 giây, tính bằng Welch trên EEG gốc. Trục tần số theo căn bậc hai, độ cao tăng theo dB. Màu là giai đoạn mô hình dự đoán, màu trời theo giờ ghi trong tiêu đề EDF.
2. **Giấy ghi sóng** vẽ EEG gốc (µV). Khi xem gần, mọi mẫu đều được vẽ; khi thu nhỏ, mỗi cột giữ đúng cực tiểu và cực đại. Mẫu vượt thang đo có vạch đỏ ở mép, không bị ép cho vừa.
3. **Hypnogram** kèm tỷ lệ, thời lượng từng giai đoạn và năm xác suất theo thời gian. Kéo để tới một đoạn. Bật **Nhãn chuyên gia** để thấy chỗ khác nhau và nhảy giữa các đoạn sai.
4. **Phát** bay dọc theo đêm. Đây là bản phát lại dự đoán đã tính trên cả đêm, không phải chấm giai đoạn theo thời gian thực: TCN và BiLSTM đều dùng cả các đoạn phía sau.
5. **Vào trong mô hình** chạy mô hình cho đoạn đang chọn và lần lượt cho thấy tín hiệu vào, kích hoạt của bộ mã hóa, phần ngữ cảnh và năm xác suất. Màu kích hoạt được co giãn theo từng lớp nên không so sánh độ sáng giữa các lớp.

Phím tắt: phím cách để phát hoặc dừng, mũi tên trái/phải để đi từng đoạn (giữ Shift để đi 20 đoạn), Esc để ra khỏi mô hình.

Cuộn xuống dưới có phần **Tra cứu từng đoạn**: bảng thống kê, hypnogram và EEG phóng to được, bộ lọc theo giai đoạn và theo đúng/sai.

## Hai nguồn bản ghi

- **Bản ghi mẫu:** dùng bốn bản ghi Sleep-EDF và prediction artifact test đã khóa. Chọn một trong hai model E3/E0; mọi giai đoạn trên màn hình là **dự đoán của model đã chọn**.
- **Tải EDF:** nhận EDF có `EEG Fpz-Cz`, 100 Hz và đơn vị µV; chọn E3 hoặc E0 trước khi chạy. Có thể tải thêm tệp Hypnogram EDF để đối chiếu. Các biểu đồ chính hiển thị **dự đoán**; nhãn chuyên gia được ghi riêng trong phần đối chiếu, không phải kết quả chẩn đoán.

## Tải nhãn chuyên gia

1. Tải tệp EEG trước, chẳng hạn `SC4001E0-PSG.edf`.
2. Trong ô **Tải nhãn chuyên gia (tùy chọn)**, chọn tệp tương ứng, chẳng hạn `SC4001EC-Hypnogram.edf`.
3. Bấm **Phân tích bản ghi**. Ứng dụng chạy mô hình mà không nhận nhãn chuyên gia; nhãn chỉ được gắn vào kết quả sau suy luận để tính tỷ lệ khớp và đối chiếu từng đoạn.
4. Dùng bộ lọc **Dự đoán đúng** hoặc **Dự đoán sai** để tìm ví dụ. Có thể thêm, thay hoặc bỏ tệp nhãn sau khi chạy mà không phải suy luận lại.

Phiên bản này hỗ trợ chú giải Sleep-EDF Expanded: W, 1, 2, 3, 4, R, Movement time và ?. Giai đoạn 3 và 4 được gộp thành N3 theo giao thức năm lớp của dự án. Nhãn vận động, chưa chấm và khoảng trống chú giải được đặt là không hợp lệ, không đưa vào mẫu số đánh giá. Chú giải sau khi tín hiệu đã kết thúc không được dùng. Chưa hỗ trợ CSV hoặc tệp chú giải SHHS.

Ứng dụng kiểm tra mã bản ghi trong tên Sleep Cassette, yêu cầu thời điểm bắt đầu trong hai tiêu đề EDF khớp nhau và chú giải nằm đúng ranh giới 30 giây. Tệp sai thời gian, nhãn lạ, chú giải chồng lấn hoặc không có nhãn hợp lệ bị từ chối, không tự dịch hoặc làm tròn nhãn. Nếu đã đổi tên tệp, người dùng phải bảo đảm chúng thuộc cùng người và lần ghi; chỉ trùng thời gian không chứng minh được nguồn gốc.

Tỷ lệ khớp chỉ mô tả các đoạn có nhãn hợp lệ của bản ghi tải lên. Dù có nhãn, ứng dụng vẫn suy luận trên toàn bộ đoạn hoàn chỉnh, không cắt biên theo nhãn, nên không coi kết quả này là tái lập trực tiếp chỉ số trong khóa luận.

Nguồn mô tả tệp và chú giải: [Sleep-EDF Expanded trên PhysioNet](https://physionet.org/content/sleep-edfx/1.0.0/).

Với bản ghi mẫu, có thể bật **Đối chiếu với nhãn chuyên gia** để xem nhãn tham chiếu bên cạnh dự đoán tại cùng một đoạn. Bộ lọc cho phép tìm đoạn dự đoán đúng hoặc sai; đoạn không có nhãn hợp lệ không được đưa vào hai nhóm này. Đối chiếu tại một đoạn không thay thế đánh giá trên toàn bộ tập kiểm tra.

Không có lựa chọn tệp mô hình, so sánh đồng thời nhiều mô hình hoặc bảng thống kê nghiên cứu trong giao diện. Các phần đó thuộc báo cáo khóa luận. Kết quả lưu sẵn và suy luận trực tiếp được ghi rõ để tránh nhầm lẫn.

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

1. Mở demo, để cảnh cả đêm tự dựng. Chỉ vào hypnogram và tỷ lệ các giai đoạn.
2. Bấm vào khoảng giữa đêm, chọn **Cả đêm trong 1 phút** rồi **Phát**. Chỉ vào vùng Delta: núi cao lên khi ngủ sâu và thấp xuống ở REM.
3. Bấm **Dừng**, rồi **Vào trong mô hình** để đi qua bốn bước từ sóng tới xác suất.
4. Đổi sang **Đối chứng**: cùng một đêm được tô lại bằng dự đoán của mô hình kia, sóng giữ nguyên.
5. Bật **Nhãn chuyên gia**, bấm **Đoạn sai sau** và giải thích giới hạn của mô hình trên ví dụ đó.
6. Nếu còn thời gian, chuyển sang **Tải EDF** và chạy trực tiếp. Thời gian hiển thị chỉ tính suy luận, không gồm nạp mô hình và tiền xử lý.

## Kiểm tra trước buổi bảo vệ

- Chạy thử trên đúng máy trình diễn, không phụ thuộc Internet sau khi đã chuẩn bị môi trường, mô hình và dữ liệu.
- Chuẩn bị một EDF được phép sử dụng, đúng kênh, tần số và đơn vị; không đưa dữ liệu người tham gia lên dịch vụ công khai.
- Mở thử trên trình duyệt có WebGL 2 (Chrome, Edge) và bật tăng tốc phần cứng.
- Kiểm tra cả E3 và E0, bộ lọc đúng/sai, giai đoạn không có đoạn phù hợp và tệp hỏng.
- Khi chưa tải nhãn chuyên gia, ứng dụng không hiển thị độ chính xác đối chiếu. Có hoặc không có nhãn đều không áp dụng cắt biên theo nhãn như giao thức thực nghiệm.
- Đoạn cuối chưa đủ 30 giây bị bỏ và ứng dụng thông báo số mẫu tín hiệu bị bỏ.
- Chuẩn bị video ngắn hoặc ảnh minh họa dự phòng, ghi rõ đó là bản ghi lại nếu cần sử dụng.

Demo là công cụ trực quan hóa nghiên cứu, không phải thiết bị y tế hoặc hệ thống chẩn đoán.
