/* Every word on screen, in Vietnamese and in English. Terms follow the thesis and the paper. */
"use strict";
window.Words = (function () {
  const TABLE = {
    /* Stages and models */
    stages: [["Thức", "N1", "N2", "N3", "REM"], ["Wake", "N1", "N2", "N3", "REM"]],
    noLabel: ["Không\ncó nhãn", "Not\nscored"],
    unscored: ["không có nhãn", "not scored"],
    models: [{ E3: "Lọc+cắt", E0: "Đối chứng" }, { E3: "Filter+clip", E0: "Baseline" }],
    summaries: [
      { E3: "ResNet-1D và TCN, lọc 0,5–30 Hz", E0: "15 CNN và BiLSTM, tín hiệu không lọc" },
      { E3: "ResNet-1D and TCN, filtered 0.5–30 Hz", E0: "15 CNNs and BiLSTM, unfiltered signal" },
    ],
    /* Header */
    home: ["Xem lại phần giới thiệu", "Replay the introduction"],
    language: ["Switch to English (L)", "Chuyển sang tiếng Việt (L)"],
    tabs: [["Phân loại toàn đêm", "Đối chiếu chuyên gia", "Quá trình suy luận"], ["Whole-night staging", "Expert comparison", "Model inference"]],
    needLabels: ["Cần tệp nhãn chuyên gia để đối chiếu", "Expert labels are required for this comparison"],
    recording: [(k) => `Bản ghi ${k}`, (k) => `Recording ${k}`],
    uploaded: ["Tệp tải lên", "Uploaded file"],
    open: [" đang mở", " open"],
    upload: ["Tải lên tệp EDF", "Upload an EDF file"],
    uploadNote: ["Suy luận trực tiếp trên một bản ghi khác", "Run inference on another recording"],
    duration: [(h, m, long) => h === null ? `${m} phút` : `${h} giờ ${m}${long ? " phút" : ""}`, (h, m) => h === null ? `${m} min` : `${h} h ${m} min`],
    hour: [(h) => `${h} giờ`, (h) => `${h} h`],
    /* Controls */
    play: ["Phát lại", "Play"], pause: ["Tạm dừng", "Pause"], restart: ["Từ đầu bản ghi", "From the start"], whole: ["Hiện toàn bộ", "Show full night"],
    speed: [(v) => `Phát lại nhanh gấp ${v} lần thời gian thực`, (v) => `Replay at ${v} times real time`],
    errors: [(m) => `Lỗi của ${m}`, (m) => `${m} errors`],
    disagree: ["Hai mô hình bất đồng", "Models disagree"],
    before: ["Epoch trước", "Previous epoch"], after: ["Epoch sau", "Next epoch"],
    /* Labels around the drawing */
    epoch: [(i, n) => `Epoch ${i}/${n}`, (i, n) => `Epoch ${i}/${n}`],
    expert: ["Chuyên gia", "Expert"], expertNote: ["nhãn tham chiếu", "reference labels"],
    spectrogram: ["Phổ đồ", "Spectrogram"], spectrogramNote: ["Welch, EEG không lọc", "Welch, unfiltered EEG"],
    power: ["Mật độ phổ công suất", "Power spectral density"],
    probability: ["Xác suất", "Probability"],
    note: [(m, a, b) => `${m} dự đoán ${a}, nhãn chuyên gia ${b}`, (m, a, b) => `${m} predicts ${a}, expert label ${b}`],
    match: ["khớp", "agrees"], mismatch: ["không khớp", "disagrees"],
    accuracy: ["độ chính xác", "accuracy"], accuracySoFar: ["độ chính xác tới đây", "accuracy so far"],
    pair: [(l, p, n, short) => `${l} ${short ? "thành" : "dự đoán thành"} ${p}: ${n}`, (l, p, n, short) => `${l} ${short ? "as" : "predicted as"} ${p}: ${n}`],
    pairTitle: [(m, l, p) => `Nhãn chuyên gia ${l}, ${m} dự đoán ${p}. Chọn để duyệt các epoch này.`, (m, l, p) => `Expert label ${l}, ${m} predicts ${p}. Select to step through these epochs.`],
    keyWrong: ["Không khớp", "Disagreement"], keyLevel: ["Mức chuyên gia chấm", "Expert stage"],
    caution: ["Chỉ để minh họa; kết luận dựa trên toàn bộ tập kiểm tra.", "Illustrative only; conclusions rest on the full test set."],
    /* Inference view */
    running: [(t) => `Đang suy luận cho epoch lúc ${t}…`, (t) => `Running inference for the epoch at ${t}…`],
    traceError: ["Không nạp được kích hoạt của mô hình. ", "Model activations could not be loaded. "],
    enlarge: ["Phóng to cột này", "Enlarge this column"],
    columns: [
      [["Tín hiệu đầu vào", "Cùng một epoch 30 giây, hai cách tiền xử lý."], ["Trích xuất đặc trưng", "Đầu ra của bộ mã hóa, thang màu riêng cho từng lớp."], ["Mô hình hóa ngữ cảnh", "Kết hợp thông tin từ các epoch lân cận."], ["Phân loại", "Xác suất softmax, chọn lớp có giá trị lớn nhất."]],
      [["Input signal", "The same 30 s epoch under two preprocessing schemes."], ["Feature extraction", "Encoder outputs, colour scaled per layer."], ["Temporal context", "Combines information from neighbouring epochs."], ["Classification", "Softmax probabilities, the largest is selected."]],
    ],
    laneWrong: [(s) => `Không khớp, chuyên gia: ${s}`, (s) => `Disagrees, expert: ${s}`], laneRight: ["Khớp nhãn chuyên gia", "Agrees with the expert"],
    filtered: [["Nhạt: không lọc. Đậm: lọc thông dải 0,5–30 Hz", "Lọc thông dải 0,5–30 Hz"], ["Pale: unfiltered. Dark: band-pass 0.5–30 Hz", "Band-pass 0.5–30 Hz"]],
    three: [["Trước", "Hiện tại", "Sau"], ["Previous", "Current", "Next"]],
    threeNote: [["Epoch trước, hiện tại, sau, không lọc", "Ba epoch, không lọc"], ["Previous, current, next epoch, unfiltered", "Three epochs, unfiltered"]],
    channels: ["kênh", "ch."],
    resnet: [["ResNet-1D, vector 128 đặc trưng", "128 đặc trưng"], ["ResNet-1D, 128 features", "128 features"]],
    fifteen: [["15 CNN × 5 xác suất = 75 đặc trưng", "15 CNN, 75 đặc trưng"], ["15 CNNs × 5 probabilities = 75 features", "15 CNNs, 75 features"]],
    block: [(k) => k ? `Khối ${k}` : "Đặc trưng", (k) => k ? `Block ${k}` : "Features"],
    tcn: [(m) => [`TCN, trường tiếp nhận ±${m} phút`, `TCN, ±${m} phút`], (m) => [`TCN, receptive field ±${m} min`, `TCN, ±${m} min`]],
    passes: [["75 đặc trưng mỗi epoch", "Chiều thuận", "Chiều nghịch"], ["75 features per epoch", "Forward pass", "Backward pass"]],
    bilstm: [["BiLSTM hai chiều trên toàn đêm", "BiLSTM, toàn đêm"], ["BiLSTM over the whole night", "BiLSTM, whole night"]],
    /* The opening */
    about: [
      ["Nhịp alpha khi nhắm mắt, tần số cao khi mở mắt", "Biên độ thấp, tần số hỗn hợp, chủ yếu 4–7 Hz", "Phức hợp K và thoi ngủ, khoảng 11–16 Hz", "Sóng chậm 0,5–2 Hz, biên độ lớn", "Biên độ thấp, tần số hỗn hợp"],
      ["Alpha rhythm with eyes closed, faster activity with eyes open", "Low-amplitude, mixed-frequency activity, mainly 4–7 Hz", "K-complexes and sleep spindles, about 11–16 Hz", "High-amplitude slow waves, 0.5–2 Hz", "Low-amplitude, mixed-frequency activity"],
    ],
    scale: ["1 s, 50 µV", "1 s, 50 µV"],
    begin: ["Bắt đầu", "Start"], next: ["Tiếp theo", "Next"], enter: ["Mở ứng dụng", "Open the application"], skip: ["Bỏ qua giới thiệu", "Skip introduction"], toErrors: ["Xem các epoch không khớp", "View the disagreements"],
    part: [(i) => `Phần ${i}`, (i) => `Part ${i}`],
    beats: [
      (d) => [
        ["Phân giai đoạn giấc\u00a0ngủ từ EEG đơn\u00a0kênh", `Bản ghi ${d.name}, kênh Fpz-Cz, hiển thị theo thời gian thực. Màu nền là giai đoạn mà mô hình ${d.model} (${d.network}) dự đoán cho từng epoch 30 giây.`],
        ["Đặc điểm EEG của năm giai đoạn", "Mười lăm giây đầu của một epoch tiêu biểu cho mỗi giai đoạn, cùng thang thời gian và biên độ."],
        [`Một bản ghi gồm ${d.count} epoch cần phân loại`, `Mỗi ô là một epoch 30 giây trong bản ghi dài ${d.long}. Khi chấm thủ công, chuyên gia gán giai đoạn cho từng epoch, việc này mất nhiều giờ.`],
        [`Suy luận toàn đêm trong khoảng ${d.seconds} giây`, `Dự đoán đã lưu được phát lại theo thông lượng đo được: ${d.rate} epoch/giây với một mô hình fold trên một luồng CPU, không tính tiền xử lý.`],
        [`${d.bad} epoch không khớp nhãn chuyên gia`, `Độ chính xác của ${d.model} trên bản ghi này là ${d.accuracy}. Ứng dụng cho phép khảo sát từng epoch không khớp và các biểu diễn trung gian của mô hình.`],
      ],
      (d) => [
        ["Sleep staging from single-channel EEG", `Recording ${d.name}, Fpz-Cz derivation, shown in real time. The background is the stage that the ${d.model} model (${d.network}) predicts for each 30 s epoch.`],
        ["EEG characteristics of the five stages", "The first fifteen seconds of one representative epoch per stage, on common time and amplitude scales."],
        [`One recording contains ${d.count} epochs to classify`, `Each tile is one 30 s epoch of a recording lasting ${d.long}. In manual scoring, an expert assigns a stage to every epoch, which takes hours.`],
        [`Whole-night inference in about ${d.seconds} seconds`, `Stored predictions are replayed at the measured throughput: ${d.rate} epochs per second for one fold model on one CPU thread, excluding preprocessing.`],
        [`${d.bad} epochs disagree with the expert labels`, `On this recording, ${d.model} reaches an accuracy of ${d.accuracy}. The application lets you examine each disagreement and the model's intermediate representations.`],
      ],
    ],
    /* For screen readers */
    aria: [
      { stage: "Phân giai đoạn một đêm ngủ", models: "Mô hình", board: "Vị trí trong bản ghi", odds: "Xác suất từng giai đoạn", speeds: "Tốc độ phát lại", finds: "Nhóm epoch cần duyệt", story: "Phần giới thiệu" },
      { stage: "Staging of one night", models: "Model", board: "Position in the recording", odds: "Probability of each stage", speeds: "Replay speed", finds: "Epochs to step through", story: "Introduction" },
    ],
  };
  let at = 0;
  const t = (key, ...values) => { const v = TABLE[key][at]; return typeof v === "function" ? v(...values) : v; };
  return {
    t,
    get lang() { return at ? "en" : "vi"; }, set lang(v) { at = v === "en" ? 1 : 0; document.documentElement.lang = at ? "en" : "vi"; },
    number: (v, d) => v.toLocaleString(at ? "en-US" : "vi-VN", { minimumFractionDigits: d, maximumFractionDigits: d }),
  };
})();
