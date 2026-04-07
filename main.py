# =============================================================
# main.py
# File chạy chính — chạy toàn bộ pipeline từ đầu đến cuối:
#   1. Tiền xử lý dữ liệu (raw.csv -> processed.csv)
#   2. Huấn luyện mô hình (XGBoost, LightGBM, Baseline)
#   3. Đánh giá và lưu kết quả
#
# Cách chạy: python main.py
# =============================================================

import os
import sys

# Thêm thư mục src vào sys.path để import được các module
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))

from preprocess import chay_tien_xu_ly
from train      import chay_train
from evaluate   import chay_danh_gia


def main():
    print("=" * 60)
    print("PIPELINE DỰ ĐOÁN GIÁ BẤT ĐỘNG SẢN TP.HCM")
    print("=" * 60)

    # Bước 1: Tiền xử lý dữ liệu
    # Đọc từ data/raw.csv, xử lý và lưu ra data/processed.csv
    print("\nBƯỚC 1: TIỀN XỬ LÝ DỮ LIỆU")
    chay_tien_xu_ly(
        duong_dan_vao=os.path.join(BASE_DIR, "data", "raw.csv"),
        duong_dan_ra =os.path.join(BASE_DIR, "data", "processed.csv"),
    )

    # Bước 2: Huấn luyện mô hình
    # Train Baseline, XGBoost gốc/tuned, LightGBM gốc/tuned
    # Lưu mô hình fine-tuned vào thư mục model/
    print("\nBƯỚC 2: HUẤN LUYỆN MÔ HÌNH")
    ket_qua = chay_train(
        duong_dan_data=os.path.join(BASE_DIR, "data", "processed.csv")
    )

    # Bước 3: Đánh giá kết quả
    # In bảng so sánh R2/MAE/RMSE, lưu biểu đồ vào model/
    print("\nBƯỚC 3: ĐÁNH GIÁ KẾT QUẢ")
    df_ket_qua = chay_danh_gia(ket_qua)

    print("\nHOÀN TẤT PIPELINE!")
    print(f"  Dữ liệu sạch : data/processed.csv")
    print(f"  Mô hình lưu  : model/")
    print(f"  Biểu đồ lưu  : model/so_sanh_r2_rmse.png")
    print("=" * 60)


if __name__ == "__main__":
    main()
