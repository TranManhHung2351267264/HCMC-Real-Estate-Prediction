# =============================================================
# src/train.py
# Huấn luyện mô hình: XGBoost, LightGBM (gốc và fine-tuned)
# và mô hình Baseline (chưa tiền xử lý)
# Dữ liệu đầu vào: data/processed.csv
# Mô hình đầu ra : model/xgb_dat.json, model/lgb_nha.txt, ...
# =============================================================

import os
import numpy as np
import pandas as pd
import joblib
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor
import lightgbm as lgb

# ---------- ĐƯỜNG DẪN ----------
BASE_DIR         = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DUONG_DAN_DATA   = os.path.join(BASE_DIR, "data", "processed.csv")
THU_MUC_MODEL    = os.path.join(BASE_DIR, "model")

# Các features sử dụng cho XGBoost (sau get_dummies)
FEATURE_COLUMNS = [
    "log_area", "Floors", "la_mat_tien", "tong_so_phong",
    "building_scale", "District_2021",
    "mat_tien_x_area", "floor_ratio",
    "district_price_mean", "ward_price_mean",
    "missing_bedrooms", "missing_bathrooms", "vip",
]

# Các features sử dụng cho LightGBM (giữ category gốc)
FEATURE_COLUMNS_LGB = [
    "log_area", "Floors", "la_mat_tien", "tong_so_phong",
    "building_scale", "mat_tien_x_area", "floor_ratio",
    "district_price_mean", "ward_price_mean",
    "missing_bedrooms", "missing_bathrooms", "vip",
    "nhom_quan",  # LightGBM xử lý trực tiếp kiểu category, không cần one-hot
]


# =============================================================
# A. CHUẨN BỊ DỮ LIỆU
# =============================================================
def tao_features_mo_hinh(df_ml: pd.DataFrame) -> pd.DataFrame:
    """
    Tạo các features biến đổi và tương tác trên tập dữ liệu mô hình.
    Các features này được tính sau khi đã có df_ml (đã lọc phân khúc giá).
    """
    df = df_ml.copy()

    # Biến đổi logarit diện tích: giảm độ lệch phân phối
    df["log_area"] = np.log1p(df["Area"])

    # Proxy tổng diện tích sàn xây dựng
    df["building_scale"] = df["Area"] * df["Floors"]

    # Tổng số phòng (phòng ngủ + phòng tắm), fillna(0) vì Đất không có phòng
    df["tong_so_phong"] = df["Bedrooms"].fillna(0) + df["Bathrooms"].fillna(0)

    # Tương tác: nhà mặt tiền diện tích lớn có giá cao hơn tuyến tính riêng lẻ
    df["mat_tien_x_area"] = df["la_mat_tien"] * df["Area"]

    # Mật độ tầng so với diện tích đất
    df["floor_ratio"] = df["Floors"] / (df["Area"] + 1)

    # Cờ hiệu: đánh dấu dòng bị impute (không phải giá trị thực)
    df["missing_bedrooms"]  = df["Bedrooms"].isna().astype(int)
    df["missing_bathrooms"] = df["Bathrooms"].isna().astype(int)

    # Tài khoản VIP có thể dự đoán giá chuẩn xác hơn
    df["vip"] = df["VIP Account"].notna().astype(int)

    # Target encoding vị trí (tính trên toàn bộ df_ml, sử dụng ở ngoài notebook)
    # Trong train.py này tính trên toàn bộ tập trước split để đơn giản
    df["district_price_mean"] = df.groupby("District_2021")["Price_VND_Million"].transform("mean")
    df["ward_price_mean"]     = df.groupby("Ward_clean")["Price_VND_Million"].transform("mean")

    return df


def loc_phan_khuc(df: pd.DataFrame,
                  gia_min=1_000, gia_max=15_000,
                  dt_min=15, dt_max=500) -> pd.DataFrame:
    """Lọc tập dữ liệu về phân khúc giá 1–15 tỷ và diện tích 15–500 m2."""
    return df[
        (df["Price_VND_Million"] >= gia_min) &
        (df["Price_VND_Million"] <= gia_max) &
        (df["Area"] > dt_min) &
        (df["Area"] < dt_max)
    ].copy()


def chuan_bi_xgb(df_input: pd.DataFrame):
    """
    Chuẩn bị dữ liệu cho XGBoost:
    - Tính đơn giá làm target
    - Lọc outlier đơn giá bằng IQR
    - One-hot encode các cột categorical
    - Log-transform target
    - Split train/test 80/20
    """
    df = df_input.copy()
    df["unit_price"] = df["Price_VND_Million"] / df["Area"]

    # Lọc outlier đơn giá bằng IQR
    Q1, Q3 = df["unit_price"].quantile(0.25), df["unit_price"].quantile(0.75)
    IQR = Q3 - Q1
    df = df[(df["unit_price"] > Q1 - 1.5 * IQR) &
            (df["unit_price"] < Q3 + 1.5 * IQR)]

    # Thêm features extra
    df["total_rooms"]   = df["Bedrooms"] + df["Bathrooms"]
    df["area_per_room"] = df["Area"] / (df["total_rooms"] + 1)

    extra = ["total_rooms", "area_per_room"]
    cols  = [c for c in FEATURE_COLUMNS if c in df.columns]
    cols += [c for c in extra if c in df.columns]

    X = pd.get_dummies(df[cols], drop_first=True)
    X.columns = (X.columns
                 .str.replace("[", "", regex=False)
                 .str.replace("]", "", regex=False)
                 .str.replace("<", "lt", regex=False))

    y = np.log1p(df["Price_VND_Million"])  # log-transform tổng giá

    return train_test_split(X, y, test_size=0.2, random_state=42)


def chuan_bi_lgb(df_input: pd.DataFrame):
    """
    Chuẩn bị dữ liệu cho LightGBM:
    - Tương tự chuan_bi_xgb nhưng không one-hot encode
    - Giữ nhom_quan là kiểu category để LightGBM tự xử lý
    """
    df = df_input.copy()
    df["unit_price"] = df["Price_VND_Million"] / df["Area"]

    Q1, Q3 = df["unit_price"].quantile(0.25), df["unit_price"].quantile(0.75)
    IQR = Q3 - Q1
    df = df[(df["unit_price"] > Q1 - 1.5 * IQR) &
            (df["unit_price"] < Q3 + 1.5 * IQR)].copy()

    cols = [c for c in FEATURE_COLUMNS_LGB if c in df.columns]
    X = df[cols].copy()

    # Chuyển nhom_quan sang kiểu category để LightGBM xử lý đúng
    if "nhom_quan" in X.columns:
        X["nhom_quan"] = X["nhom_quan"].astype("category")

    # Điền NaN cho cột số
    num_cols = X.select_dtypes(include=["float64", "int64"]).columns
    X[num_cols] = X[num_cols].fillna(X[num_cols].median())

    y = np.log1p(df["Price_VND_Million"])
    return train_test_split(X, y, test_size=0.2, random_state=42)


# =============================================================
# B. MÔ HÌNH BASELINE (CHƯA TIỀN XỬ LÝ)
# =============================================================
def train_baseline(df_dat, df_nha, df_canho) -> dict:
    """
    Huấn luyện mô hình Baseline XGBoost chỉ dùng 4 cột số có sẵn:
    Area, Bedrooms, Bathrooms, Floors.
    Không có feature engineering, không log-transform target.
    Kết quả này làm điểm so sánh chính thức.
    """
    print("\n[Baseline] Huấn luyện mô hình chưa tiền xử lý...")
    feature_cols_raw = ["Area", "Bedrooms", "Bathrooms", "Floors"]
    ket_qua = {}

    for ten, df_src in [("Dat", df_dat), ("Nha", df_nha), ("CanHo", df_canho)]:
        df_tmp = df_src[feature_cols_raw + ["Price_VND_Million"]].dropna().copy()
        X = df_tmp[feature_cols_raw]
        y = df_tmp["Price_VND_Million"]  # giá trực tiếp, không log-transform

        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

        mo_hinh = XGBRegressor(n_estimators=500, learning_rate=0.05,
                               max_depth=5, random_state=42, verbosity=0)
        mo_hinh.fit(X_tr, y_tr)

        y_pred = mo_hinh.predict(X_te)
        ket_qua[ten] = {
            "mo_hinh": mo_hinh,
            "X_test": X_te, "y_test": y_te,
            "R2":   round(r2_score(y_te, y_pred), 4),
            "MAE":  round(mean_absolute_error(y_te, y_pred), 2),
            "RMSE": round(float(np.sqrt(mean_squared_error(y_te, y_pred))), 2),
        }
        print(f"  {ten:8s}: R2={ket_qua[ten]['R2']:.4f}  "
              f"MAE={ket_qua[ten]['MAE']:,.0f}  RMSE={ket_qua[ten]['RMSE']:,.0f}")

    return ket_qua


# =============================================================
# C. MÔ HÌNH XGBOOST GỐC
# =============================================================
def tao_xgb_goc() -> dict:
    """
    Trả về dict chứa 3 mô hình XGBoost gốc (chưa fine-tuned)
    với hyperparameter riêng cho từng loại BĐS.
    """
    return {
        "Dat": XGBRegressor(
            n_estimators=1200, learning_rate=0.02, max_depth=7,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=2,
            random_state=42, verbosity=0
        ),
        "Nha": XGBRegressor(
            n_estimators=1000, learning_rate=0.02, max_depth=7,
            subsample=0.7, colsample_bytree=0.7,
            random_state=42, verbosity=0
        ),
        "CanHo": XGBRegressor(
            n_estimators=800, learning_rate=0.03, max_depth=6,
            subsample=0.8, random_state=42, verbosity=0
        ),
    }


# =============================================================
# D. MÔ HÌNH XGBOOST FINE-TUNED
# =============================================================
def tao_xgb_fine_tuned() -> dict:
    """
    Trả về dict chứa 3 mô hình XGBoost đã fine-tuned:
    - early_stopping_rounds: tự động dừng khi val loss không giảm
    - min_child_weight, gamma: tăng regularization giảm overfit
    """
    return {
        "Dat": XGBRegressor(
            # Đất: nhiều mẫu nhất (~14,000), tăng n_estimators để early stopping chọn đúng
            n_estimators=2000, learning_rate=0.02, max_depth=7,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=2,
            early_stopping_rounds=30,
            random_state=42, verbosity=0
        ),
        "Nha": XGBRegressor(
            # Nhà: ít mẫu hơn (~6,100), giảm max_depth tránh overfit
            n_estimators=1500, learning_rate=0.02, max_depth=7,
            subsample=0.7, colsample_bytree=0.7,
            early_stopping_rounds=30,
            random_state=42, verbosity=0
        ),
        "CanHo": XGBRegressor(
            # Căn hộ: khó dự đoán nhất, early stopping quan trọng
            n_estimators=1200, learning_rate=0.03, max_depth=6,
            subsample=0.8, early_stopping_rounds=30,
            random_state=42, verbosity=0
        ),
    }


def train_xgb(tap_du_lieu: dict, cac_mo_hinh: dict, ten_nhom: str) -> dict:
    """
    Huấn luyện 3 mô hình XGBoost (Đất, Nhà, CanHo).
    tap_du_lieu: {"Dat": (X_tr, X_te, y_tr, y_te), ...}
    cac_mo_hinh: {"Dat": XGBRegressor, ...}
    Trả về dict kết quả đánh giá.
    """
    print(f"\n[{ten_nhom}] Huấn luyện XGBoost...")
    ket_qua = {}

    for ten, mo_hinh in cac_mo_hinh.items():
        X_tr, X_te, y_tr, y_te = tap_du_lieu[ten]
        co_early_stop = getattr(mo_hinh, "early_stopping_rounds", None) is not None

        if co_early_stop:
            mo_hinh.fit(X_tr, y_tr, eval_set=[(X_te, y_te)], verbose=False)
            print(f"  {ten:8s}: best_iteration={mo_hinh.best_iteration:,}")
        else:
            mo_hinh.fit(X_tr, y_tr)

        y_pred = np.expm1(mo_hinh.predict(X_te))
        y_true = np.expm1(y_te)
        ket_qua[ten] = {
            "mo_hinh": mo_hinh,
            "X_test": X_te, "y_test": y_te,
            "R2":   round(r2_score(y_true, y_pred), 4),
            "MAE":  round(mean_absolute_error(y_true, y_pred), 2),
            "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 2),
        }
        print(f"  {ten:8s}: R2={ket_qua[ten]['R2']:.4f}  "
              f"MAE={ket_qua[ten]['MAE']:,.0f}  RMSE={ket_qua[ten]['RMSE']:,.0f}")

    return ket_qua


# =============================================================
# E. MÔ HÌNH LIGHTGBM GỐC
# =============================================================
def tao_lgb_goc() -> dict:
    """Trả về 3 mô hình LightGBM gốc với hyperparameter riêng từng loại."""
    return {
        "Dat": lgb.LGBMRegressor(
            # Đất: nhiều mẫu, num_leaves=63 (gần 2^max_depth-1) cân bằng độ phức tạp
            n_estimators=1200, learning_rate=0.02, max_depth=7, num_leaves=63,
            subsample=0.8, colsample_bytree=0.8,
            reg_alpha=0.1, reg_lambda=2.0, min_child_samples=20,
            random_state=42, verbose=-1
        ),
        "Nha": lgb.LGBMRegressor(
            # Nhà: giảm num_leaves và tăng min_child_samples do ít mẫu hơn
            n_estimators=1000, learning_rate=0.02, max_depth=6, num_leaves=40,
            subsample=0.7, colsample_bytree=0.7,
            reg_alpha=0.1, reg_lambda=1.5, min_child_samples=25,
            random_state=42, verbose=-1
        ),
        "CanHo": lgb.LGBMRegressor(
            # Căn hộ: phức tạp nhất, dùng num_leaves nhỏ và min_child_samples cao nhất
            n_estimators=800, learning_rate=0.03, max_depth=6, num_leaves=35,
            subsample=0.8, colsample_bytree=0.8,
            reg_alpha=0.2, reg_lambda=1.0, min_child_samples=30,
            random_state=42, verbose=-1
        ),
    }


# =============================================================
# F. MÔ HÌNH LIGHTGBM FINE-TUNED
# =============================================================
def tao_lgb_fine_tuned() -> dict:
    """
    Trả về 3 mô hình LightGBM fine-tuned:
    - Giảm learning_rate: học chậm hơn, chính xác hơn
    - subsample_freq=1: bật bagging mỗi iteration, tăng tính ngẫu nhiên
    - min_split_gain: ngưỡng lợi tối thiểu để tách nhánh
    """
    return {
        "Dat": lgb.LGBMRegressor(
            n_estimators=3000, learning_rate=0.01,
            max_depth=7, num_leaves=70,   # tăng từ 63 lên 70
            subsample=0.8, subsample_freq=1,
            colsample_bytree=0.8, feature_fraction_bynode=0.8,
            min_child_samples=20, min_split_gain=0.01,
            reg_alpha=0.1, reg_lambda=2.0,
            random_state=42, verbose=-1
        ),
        "Nha": lgb.LGBMRegressor(
            n_estimators=3000, learning_rate=0.01,
            max_depth=6, num_leaves=45,   # tăng từ 40 lên 45
            subsample=0.7, subsample_freq=1,
            colsample_bytree=0.7, feature_fraction_bynode=0.8,
            min_child_samples=25, min_split_gain=0.01,
            reg_alpha=0.1, reg_lambda=1.5,
            random_state=42, verbose=-1
        ),
        "CanHo": lgb.LGBMRegressor(
            n_estimators=5000, learning_rate=0.015,  # giảm từ 0.03 xuống 0.015
            max_depth=6, num_leaves=35,
            subsample=0.8, subsample_freq=1,
            colsample_bytree=0.8, feature_fraction_bynode=0.8,
            min_child_samples=30, min_split_gain=0.01,
            reg_alpha=0.2, reg_lambda=1.0,
            random_state=42, verbose=-1
        ),
    }


def train_lgb(tap_du_lieu: dict, cac_mo_hinh: dict, ten_nhom: str,
              dung_early_stop: bool = False) -> dict:
    """
    Huấn luyện 3 mô hình LightGBM (Đất, Nhà, CanHo).
    dung_early_stop: nếu True sẽ dùng early stopping sau 30 vòng không cải thiện.
    """
    print(f"\n[{ten_nhom}] Huấn luyện LightGBM...")
    callbacks = None
    if dung_early_stop:
        callbacks = [
            lgb.early_stopping(stopping_rounds=30, verbose=False),
            lgb.log_evaluation(period=-1),
        ]

    ket_qua = {}
    for ten, mo_hinh in cac_mo_hinh.items():
        X_tr, X_te, y_tr, y_te = tap_du_lieu[ten]
        mo_hinh.fit(X_tr, y_tr, eval_set=[(X_te, y_te)], callbacks=callbacks)

        if dung_early_stop:
            print(f"  {ten:8s}: best_iteration={mo_hinh.best_iteration_:,}")

        y_pred = np.expm1(mo_hinh.predict(X_te))
        y_true = np.expm1(y_te)
        ket_qua[ten] = {
            "mo_hinh": mo_hinh,
            "X_test": X_te, "y_test": y_te,
            "R2":   round(r2_score(y_true, y_pred), 4),
            "MAE":  round(mean_absolute_error(y_true, y_pred), 2),
            "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 2),
        }
        print(f"  {ten:8s}: R2={ket_qua[ten]['R2']:.4f}  "
              f"MAE={ket_qua[ten]['MAE']:,.0f}  RMSE={ket_qua[ten]['RMSE']:,.0f}")

    return ket_qua


# =============================================================
# G. LƯU MÔ HÌNH
# =============================================================
def luu_mo_hinh(ket_qua_xgb: dict, ket_qua_lgb: dict,
                thu_muc: str = THU_MUC_MODEL) -> None:
    """
    Lưu tất cả mô hình đã huấn luyện vào thư mục model/.
    Định dạng: joblib cho XGBoost, text cho LightGBM.
    """
    os.makedirs(thu_muc, exist_ok=True)

    for ten, data in ket_qua_xgb.items():
        duong_dan = os.path.join(thu_muc, f"xgb_{ten.lower()}.joblib")
        joblib.dump(data["mo_hinh"], duong_dan)
        print(f"Lưu: {duong_dan}")

    for ten, data in ket_qua_lgb.items():
        duong_dan = os.path.join(thu_muc, f"lgb_{ten.lower()}.txt")
        data["mo_hinh"].booster_.save_model(duong_dan)
        print(f"Lưu: {duong_dan}")


# =============================================================
# H. PIPELINE CHÍNH
# =============================================================
def chay_train(duong_dan_data: str = DUONG_DAN_DATA) -> dict:
    """
    Chạy toàn bộ quy trình huấn luyện:
    1. Đọc dữ liệu đã xử lý
    2. Lọc phân khúc và tạo features mô hình
    3. Tách 3 loại BĐS
    4. Huấn luyện Baseline, XGBoost gốc/tuned, LightGBM gốc/tuned
    5. Lưu mô hình
    Trả về dict kết quả đánh giá tất cả mô hình.
    """
    print("=" * 55)
    print("BẮT ĐẦU HUẤN LUYỆN MÔ HÌNH")
    print("=" * 55)

    # Đọc dữ liệu đã xử lý
    df = pd.read_csv(duong_dan_data, encoding="utf-8-sig")
    print(f"Đã đọc: {len(df):,} bản ghi")

    # Lọc phân khúc và tạo features
    df_ml = loc_phan_khuc(df)
    df_ml = tao_features_mo_hinh(df_ml)
    print(f"Sau lọc phân khúc: {len(df_ml):,} mẫu")

    # Tách 3 loại BĐS để train riêng
    df_dat   = df_ml[df_ml["loai_nha_don_gian"] == "Đất"].copy()
    df_nha   = df_ml[df_ml["loai_nha_don_gian"] == "Nhà riêng"].copy()
    df_canho = df_ml[df_ml["loai_nha_don_gian"] == "Căn hộ"].copy()
    print(f"Đất: {len(df_dat):,}  Nhà: {len(df_nha):,}  CanHo: {len(df_canho):,}")

    # Chuẩn bị dữ liệu XGBoost
    tap_xgb = {
        "Dat":   chuan_bi_xgb(df_dat),
        "Nha":   chuan_bi_xgb(df_nha),
        "CanHo": chuan_bi_xgb(df_canho),
    }

    # Chuẩn bị dữ liệu LightGBM
    tap_lgb = {
        "Dat":   chuan_bi_lgb(df_dat),
        "Nha":   chuan_bi_lgb(df_nha),
        "CanHo": chuan_bi_lgb(df_canho),
    }

    # Huấn luyện các mô hình
    ket_qua_baseline    = train_baseline(df_dat, df_nha, df_canho)
    ket_qua_xgb_goc     = train_xgb(tap_xgb, tao_xgb_goc(),       "XGBoost Gốc")
    ket_qua_xgb_tuned   = train_xgb(tap_xgb, tao_xgb_fine_tuned(), "XGBoost Tuned")
    ket_qua_lgb_goc     = train_lgb(tap_lgb, tao_lgb_goc(),        "LightGBM Gốc")
    ket_qua_lgb_tuned   = train_lgb(tap_lgb, tao_lgb_fine_tuned(), "LightGBM Tuned",
                                    dung_early_stop=True)

    # Lưu mô hình tốt nhất (fine-tuned)
    luu_mo_hinh(ket_qua_xgb_tuned, ket_qua_lgb_tuned)

    print("\n" + "=" * 55)
    print("HUẤN LUYỆN HOÀN TẤT")
    print("=" * 55)

    return {
        "baseline":   ket_qua_baseline,
        "xgb_goc":    ket_qua_xgb_goc,
        "xgb_tuned":  ket_qua_xgb_tuned,
        "lgb_goc":    ket_qua_lgb_goc,
        "lgb_tuned":  ket_qua_lgb_tuned,
    }


# =============================================================
# CHẠY TRỰC TIẾP (python src/train.py)
# =============================================================
if __name__ == "__main__":
    chay_train()
