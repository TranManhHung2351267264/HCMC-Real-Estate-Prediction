# HCMC-Real-Estate-Prediction
# Dự Đoán Giá Bất Động Sản TP. Hồ Chí Minh

Xây dựng mô hình dự đoán giá BĐS (Nhà riêng, Đất, Căn hộ chung cư)
từ dữ liệu tin đăng trên các trang web BĐS tại TP.HCM.

---

## Cấu Trúc Thư Mục

```
project/
|-- data/
|   |-- raw.csv           Dữ liệu gốc (chưa xử lý)
|   `-- processed.csv     Dữ liệu sau tiền xử lý
|
|-- notebooks/
|   `-- eda.ipynb         Phân tích khám phá dữ liệu (EDA)
|
|-- src/
|   |-- preprocess.py     Tiền xử lý dữ liệu
|   |-- train.py          Huấn luyện mô hình
|   `-- evaluate.py       Đánh giá kết quả
|
|-- model/
|   |-- xgb_dat.joblib    Mô hình XGBoost cho Đất
|   |-- xgb_nha.joblib    Mô hình XGBoost cho Nhà riêng
|   |-- xgb_canhо.joblib  Mô hình XGBoost cho Căn hộ
|   |-- lgb_dat.txt        Mô hình LightGBM cho Đất
|   |-- lgb_nha.txt        Mô hình LightGBM cho Nhà riêng
|   |-- lgb_canho.txt      Mô hình LightGBM cho Căn hộ
|   `-- so_sanh_r2_rmse.png  Biểu đồ so sánh
|
|-- main.py               File chạy chính (chạy toàn bộ pipeline)
|-- requirements.txt      Danh sách thư viện
`-- README.md             File này
```

---

## Cách Cài Đặt

```bash
# Bước 1: Cài đặt các thư viện cần thiết
pip install -r requirements.txt
```

---

## Cách Chạy

### Chạy toàn bộ pipeline (khuyến dùng)
```bash
python main.py
```
Pipeline sẽ chạy theo thứ tự:
1. Tiền xử lý dữ liệu: `data/raw.csv` → `data/processed.csv`
2. Huấn luyện 5 phương án mô hình
3. Lưu mô hình vào `model/` và in bảng so sánh

---

### Chạy từng bước riêng lẻ

**Chỉ tiền xử lý dữ liệu:**
```bash
python src/preprocess.py
```

**Chỉ huấn luyện mô hình** (cần chạy preprocess trước):
```bash
python src/train.py
```

---

## Mô Tả Dữ Liệu

- Nguồn: Dữ liệu tin đăng BĐS TP.HCM (web scraping)
- File gốc: `data/raw.csv` (51,304 bản ghi, 28 cột)
- 3 loại BĐS: Nhà riêng, Đất, Căn hộ chung cư
- Target: Giá bán (đơn vị: triệu VND)

---

## Các Mô Hình

| Mô hình         | Mô tả                                              |
|-----------------|-----------------------------------------------------|
| Baseline        | XGBoost chỉ dùng 4 cột thô, không tiền xử lý       |
| XGBoost gốc     | XGBoost với 13 features đã xử lý                   |
| XGBoost tuned   | XGBoost fine-tuned với early stopping               |
| LightGBM gốc    | LightGBM với features đã xử lý + category gốc      |
| LightGBM tuned  | LightGBM fine-tuned với early stopping              |

---

## Kết Quả Tiêu Biểu

- Căn hộ: R2 ~ 0.82 (mô hình học tốt nhất)
- Nhà riêng: R2 ~ 0.63
- Đất: R2 ~ 0.63

Tiền xử lý cải thiện đáng kể so với Baseline (chưa xử lý).
