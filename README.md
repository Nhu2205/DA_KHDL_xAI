# LIME giải thích mô hình dự đoán item tiếp theo

Repository phục vụ cho đồ án cơ sở trong KHDL, gồm các notebook huấn luyện mô hình và sử dụng LIME để giải thích kết quả dự đoán trên các bộ dữ liệu giao dịch.

## Cấu trúc thư mục `src`

- `01_lime_lstm/`: Huấn luyện và dùng LIME giải thích kết quả của mô hình LSTM trên dữ liệu game VNG.
- `02_lime_gru/`: Huấn luyện và dùng LIME giải thích kết quả của mô hình GRU4Rec trên dữ liệu game VNG.
- `03_lime_lstm_cosmestic/`: Tiền xử lý, huấn luyện và dùng LIME giải thích kết quả của mô hình LSTM trên dữ liệu eCommerce (Cosmetics).
- `cosmestic_preprocessing/`: Notebook tiền xử lý dữ liệu eCommerce.

## Dữ liệu

Các notebook thuộc `01_lime_lstm` và `02_lime_gru` sử dụng dữ liệu trong `data/data_VNG/`.

Dữ liệu eCommerce nằm trong `data/data_cosmetics_raw/` và thư mục `processed/` bên trong.

## Cài đặt

Khuyến nghị sử dụng Python 3.10 hoặc 3.11 và môi trường ảo:

```bash
python -m venv .venv
```

Kích hoạt môi trường ảo trên Windows:

```powershell
.venv\Scripts\activate
```

Trên Linux/macOS:

```bash
source .venv/bin/activate
```

Cài thư viện:

```bash
pip install -r requirements.txt
```

Mở notebook bằng Jupyter:

```bash
jupyter lab
```

Chạy các notebook theo thứ tự phù hợp với từng pipeline: preprocessing (nếu cần), train model, rồi LIME explain. Đường dẫn dữ liệu và model được thiết lập tương đối theo project; hãy chạy notebook từ project đã giải nén.
