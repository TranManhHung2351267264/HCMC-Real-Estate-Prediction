# =============================================================
# src/evaluate.py
# Đánh giá kết quả các mô hình: R2, MAE, RMSE, biểu đồ so sánh
# =============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg") 

from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# ---------- ĐƯỜNG DẪN ----------
BASE_DIR     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
THU_MUC_KQ   = os.path.join(BASE_DIR, "model")  # Lưu biểu đồ vào thư mục model


# =============================================================
# A. TÍNH METRICS
# =============================================================
def tinh_metrics(ten_mo_hinh: str, ten_loai: str,
                 y_true: np.ndarray, y_pred: np.ndarray,
                 da_log: bool = True) -> dict:
    """
    Tính R2, MAE, RMSE.
    da_log=True: y_true và y_pred đang ở không gian log, cần expm1 trước.
    da_log=False: Baseline dùng giá gốc trực tiếp, không cần chuyển đổi.
    """
    if da_log:
        y_true = np.expm1(y_true)
        y_pred = np.expm1(y_pred)

    r2   = r2_score(y_true, y_pred)
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))

    return {
        "Mô hình": ten_mo_hinh,
        "Loại":    ten_loai,
        "R2":      round(r2,   4),
        "MAE":     round(mae,  2),
        "RMSE":    round(rmse, 2),
    }


def danh_gia_tat_ca(ket_qua_dict: dict) -> pd.DataFrame:
    """
    Tổng hợp kết quả đánh giá từ dict kết quả của train.py.
    ket_qua_dict có dạng:
      {"baseline": {"Đất": {...}, ...}, "xgb_goc": {...}, ...}
    Trả về DataFrame kết quả đầy đủ.
    """
    cac_dong = []

    for ten_nhom, ket_qua in ket_qua_dict.items():
        # Baseline dùng giá gốc (da_log=False)
        la_baseline = (ten_nhom == "baseline")

        for ten_loai, data in ket_qua.items():
            if la_baseline:
                y_pred = data["mo_hinh"].predict(data["X_test"])
                y_true = data["y_test"].values
            else:
                y_pred = data["mo_hinh"].predict(data["X_test"])
                y_true = data["y_test"].values

            dong = tinh_metrics(
                ten_mo_hinh=ten_nhom,
                ten_loai=ten_loai,
                y_true=y_true,
                y_pred=y_pred,
                da_log=not la_baseline,
            )
            cac_dong.append(dong)

    df_kq = pd.DataFrame(cac_dong)
    return df_kq


# =============================================================
# B. IN KẾT QUẢ
# =============================================================
def in_bang_so_sanh(df_kq: pd.DataFrame) -> None:
    """In bảng so sánh đầy đủ các mô hình ra console."""
    print("\n" + "=" * 70)
    print("BẢNG SO SÁNH TẤT CẢ MÔ HÌNH".center(70))
    print("=" * 70)
    print(df_kq.to_string(index=False))
    print("=" * 70)

    # Tìm mô hình tốt nhất theo từng loại BĐS
    print("\nMÔ HÌNH TỐT NHẤT (R2 cao nhất) THEO TỪNG LOẠI:")
    for loai in df_kq["Loại"].unique():
        sub   = df_kq[df_kq["Loại"] == loai]
        best  = sub.loc[sub["R2"].idxmax()]
        print(f"  {loai:8s}: {best['Mô hình']:18s}  "
              f"R2={best['R2']:.4f}  MAE={best['MAE']:,.0f}  RMSE={best['RMSE']:,.0f}")


# =============================================================
# C. VẼ BIỂU ĐỒ SO SÁNH
# =============================================================
def ve_bieu_do_r2_rmse(df_kq: pd.DataFrame,
                        duong_dan_luu: str = None) -> None:
    """
    Vẽ biểu đồ cột so sánh R2 và RMSE trung bình các loại BĐS
    giữa các mô hình. Nếu duong_dan_luu được cung cấp thì lưu file PNG.
    """
    # Tính trung bình theo từng mô hình (bỏ baseline ra để biểu đồ rõ hơn)
    df_avg = df_kq.groupby("Mô hình")[["R2", "RMSE"]].mean().reset_index()

    ten_mo_hinh = df_avg["Mô hình"].tolist()
    r2_vals     = df_avg["R2"].tolist()
    rmse_vals   = df_avg["RMSE"].tolist()
    mau = ["#95a5a6", "#3498db", "#e67e22", "#2ecc71", "#9b59b6"][:len(ten_mo_hinh)]
    x   = range(len(ten_mo_hinh))

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Biểu đồ R2
    bars1 = axes[0].bar(x, r2_vals, color=mau, alpha=0.85, edgecolor="black", width=0.6)
    axes[0].set_title("R2 Score trung bình (cao hơn tốt hơn)", fontsize=13, fontweight="bold")
    axes[0].set_xticks(list(x))
    axes[0].set_xticklabels(ten_mo_hinh, rotation=15, ha="right")
    axes[0].set_ylabel("R2 Score")
    for bar, val in zip(bars1, r2_vals):
        axes[0].text(bar.get_x() + bar.get_width() / 2,
                     bar.get_height() + 0.003,
                     f"{val:.4f}", ha="center", va="bottom",
                     fontsize=9, fontweight="bold")

    # Biểu đồ RMSE
    bars2 = axes[1].bar(x, rmse_vals, color=mau, alpha=0.85, edgecolor="black", width=0.6)
    axes[1].set_title("RMSE trung bình (thấp hơn tốt hơn)", fontsize=13, fontweight="bold")
    axes[1].set_xticks(list(x))
    axes[1].set_xticklabels(ten_mo_hinh, rotation=15, ha="right")
    axes[1].set_ylabel("RMSE (triệu VND)")
    for bar, val in zip(bars2, rmse_vals):
        axes[1].text(bar.get_x() + bar.get_width() / 2,
                     bar.get_height() + 20,
                     f"{val:,.0f}", ha="center", va="bottom",
                     fontsize=9, fontweight="bold")

    plt.suptitle("So Sánh Hiệu Suất Các Mô Hình (Trung Bình 3 Loại BĐS)",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()

    if duong_dan_luu:
        plt.savefig(duong_dan_luu, dpi=150, bbox_inches="tight")
        print(f"Đã lưu biểu đồ: {duong_dan_luu}")
    plt.close()


def ve_predicted_vs_actual(ket_qua_tuned: dict,
                            duong_dan_luu: str = None) -> None:
    """
    Vẽ biểu đồ Giá dự đoán vs Giá thực của mô hình fine-tuned tốt nhất
    cho từng loại BĐS. Giúp phát hiện xu hướng underestimate/overestimate.
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    mau_loai  = {"Đất": "#3498db", "Nhà": "#2ecc71", "CanHo": "#e74c3c"}

    for idx, (ten, data) in enumerate(ket_qua_tuned.items()):
        y_pred = np.expm1(data["mo_hinh"].predict(data["X_test"]))
        y_true = np.expm1(data["y_test"])

        axes[idx].scatter(y_true, y_pred, alpha=0.3, s=8,
                          color=mau_loai.get(ten, "#7f8c8d"))
        gio_han = max(float(y_true.max()), float(y_pred.max())) * 1.05
        axes[idx].plot([0, gio_han], [0, gio_han], "k--", linewidth=1.5)
        axes[idx].set_title(f"{ten}  (R2={data['R2']:.3f})",
                            fontsize=12, fontweight="bold")
        axes[idx].set_xlabel("Giá thực (triệu VND)")
        axes[idx].set_ylabel("Giá dự đoán (triệu VND)")

    plt.suptitle("Giá Dự Đoán vs Giá Thực — Mô Hình Fine-Tuned",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()

    if duong_dan_luu:
        plt.savefig(duong_dan_luu, dpi=150, bbox_inches="tight")
        print(f"Đã lưu biểu đồ: {duong_dan_luu}")
    plt.close()


# =============================================================
# D. PIPELINE CHÍNH
# =============================================================
def chay_danh_gia(ket_qua_dict: dict) -> pd.DataFrame:
    """
    Chạy toàn bộ quy trình đánh giá:
    1. Tổng hợp kết quả
    2. In bảng so sánh
    3. Lưu biểu đồ vào thư mục model/
    Trả về DataFrame kết quả.
    """
    print("=" * 55)
    print("BẮT ĐẦU ĐÁNH GIÁ MÔ HÌNH")
    print("=" * 55)

    df_kq = danh_gia_tat_ca(ket_qua_dict)
    in_bang_so_sanh(df_kq)

    os.makedirs(THU_MUC_KQ, exist_ok=True)

    ve_bieu_do_r2_rmse(
        df_kq,
        duong_dan_luu=os.path.join(THU_MUC_KQ, "so_sanh_r2_rmse.png")
    )

    # Vẽ predicted vs actual cho mô hình fine-tuned (XGB hoặc LGB tùy kết quả)
    if "xgb_tuned" in ket_qua_dict:
        ve_predicted_vs_actual(
            ket_qua_dict["xgb_tuned"],
            duong_dan_luu=os.path.join(THU_MUC_KQ, "predicted_vs_actual.png")
        )

    print("\n" + "=" * 55)
    print("ĐÁNH GIÁ HOÀN TẤT")
    print("=" * 55)

    return df_kq


# =============================================================
# CHẠY TRỰC TIẾP (python src/evaluate.py)
# =============================================================
if __name__ == "__main__":
    # Khi chạy độc lập, cần kết quả từ train.py
    print("Vui lòng chạy qua main.py để có kết quả huấn luyện trước.")
