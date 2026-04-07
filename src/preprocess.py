# =============================================================
# src/preprocess.py
# Xử lý dữ liệu: làm sạch, chuẩn hóa, feature engineering
# Dữ liệu đầu vào : data/raw.csv
# Dữ liệu đầu ra  : data/processed.csv
# =============================================================

import pandas as pd
import numpy as np
import re
import os

# ---------- ĐƯỜNG DẪN ----------
# Lấy thư mục gốc của project 
BASE_DIR       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DUONG_DAN_RAW  = os.path.join(BASE_DIR, "data", "raw.csv")
DUONG_DAN_OUT  = os.path.join(BASE_DIR, "data", "processed.csv")


# =============================================================
# 1. LOAD DỮ LIỆU
# =============================================================
def load_du_lieu(duong_dan: str) -> pd.DataFrame:
    """
    Đọc file CSV từ đường dẫn cho trước.
    Trả về DataFrame gốc chưa qua xử lý.
    """
    df = pd.read_csv(duong_dan, encoding="utf-8-sig")
    print(f"Đã load: {len(df):,} bản ghi, {len(df.columns)} cột")
    return df


# =============================================================
# 2. XÓA KÝ TỰ ĐẶC BIỆT VÀ ICON
# =============================================================
def lam_sach_van_ban(df: pd.DataFrame) -> pd.DataFrame:
    """
    Loại bỏ emoji, icon, ký tự đặc biệt khỏi các cột văn bản.
    Chỉ giữ lại chữ, số, tiếng Việt và dấu câu cơ bản.
    """
    def _xu_ly(text):
        if not isinstance(text, str):
            return text
        # Chỉ giữ lại chữ cái, số, tiếng Việt, khoảng trắng và dấu câu cơ bản
        text = re.sub(
            r"[^\w\s,.\-\/()"
            r"àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ"
            r"ÀÁẠẢÃÂẦẤẬẨẪĂẰẮẶẲẴÈÉẸẺẼÊỀẾỆỂỄÌÍỊỈĨÒÓỌỎÕÔỒỐỘỔỖƠỜỚỢỞỠÙÚỤỦŨƯỪỨỰỬỮỲÝỴỶỸĐ]+",
            "", text
        )
        return re.sub(r"\s+", " ", text).strip()

    for col in ["Title", "Description", "Location"]:
        if col in df.columns:
            df[col] = df[col].apply(_xu_ly)

    print("Đã làm sạch ký tự đặc biệt.")
    return df


# =============================================================
# 3. LỌC LOẠI HÌNH BẤT ĐỘNG SẢN
# =============================================================
def loc_loai_bds(df: pd.DataFrame) -> pd.DataFrame:
    """
    Chỉ giữ lại 3 loại BĐS có ý nghĩa cho bài toán dự đoán giá nhà ở:
    'Nhà riêng', 'Đất', 'Căn hộ chung cư'.
    Các loại còn lại (Kho, Nhà xưởng, Khách sạn...) có đặc trưng giá
    hoàn toàn khác nên loại bỏ.
    """
    cac_loai = ["Nhà riêng", "Đất", "Căn hộ chung cư"]
    df = df[df["Property Type"].isin(cac_loai)].copy()
    print(f"Sau lọc loại BĐS: {len(df):,} bản ghi")
    print(df["Property Type"].value_counts().to_string())
    return df


# =============================================================
# 4. XỬ LÝ CỘT KÍCH THƯỚC (Width, Length, Area)
# =============================================================
def _trich_kich_thuoc_tu_van_ban(text: str):
    """
    Tìm mẫu 'số x số' trong text (ví dụ: '5x20', '4.5 x 12')
    để lấy chiều rộng và chiều dài.
    Trả về (width, length) hoặc (None, None) nếu không tìm thấy.
    """
    if not isinstance(text, str):
        return None, None
    match = re.search(r"(\d+(?:\.\d+)?)\s*x\s*(\d+(?:\.\d+)?)", text)
    if match:
        return float(match.group(1)), float(match.group(2))
    return None, None


def xu_ly_kich_thuoc(df: pd.DataFrame) -> pd.DataFrame:
    """
    Xử lý 3 lớp để điền đầy đủ Width, Length, Area:
    Lớp 1: Trích xuất từ văn bản (Title + Description)
    Lớp 2: Tính từ công thức: Width = Area/Length hoặc Length = Area/Width
    Lớp 3: Điền median theo nhóm Property Type (chỉ Nhà riêng và Đất)
    Lớp 4: Tính lại Area = Width x Length nếu Area vẫn còn trống

    Căn hộ chung cư không có ý nghĩa kích thước mặt bằng nên gán 0.
    """
    # Tạo cột text tạm thời để tìm kích thước
    df["_text"] = (df["Title"].fillna("") + " " + df["Description"].fillna("")).str.lower()

    # --- Lớp 1: trích xuất từ văn bản ---
    sizes = df["_text"].apply(_trich_kich_thuoc_tu_van_ban)
    df["Width_extracted"]  = sizes.apply(lambda x: x[0])
    df["Length_extracted"] = sizes.apply(lambda x: x[1])

    la_nha_dat = df["Property Type"] != "Căn hộ chung cư"
    df.loc[la_nha_dat, "Width"]  = df.loc[la_nha_dat, "Width"].fillna(df["Width_extracted"])
    df.loc[la_nha_dat, "Length"] = df.loc[la_nha_dat, "Length"].fillna(df["Length_extracted"])

    # --- Lớp 2: tính từ công thức ---
    def _tinh_width(row):
        if (row["Property Type"] != "Căn hộ chung cư"
                and pd.isnull(row["Width"])
                and pd.notnull(row["Area"])
                and pd.notnull(row["Length"])
                and row["Length"] != 0):
            return round(row["Area"] / row["Length"], 2)
        return row["Width"]

    def _tinh_length(row):
        if (row["Property Type"] != "Căn hộ chung cư"
                and pd.isnull(row["Length"])
                and pd.notnull(row["Area"])
                and pd.notnull(row["Width"])
                and row["Width"] != 0):
            return round(row["Area"] / row["Width"], 2)
        return row["Length"]

    df["Width"]  = df.apply(_tinh_width,  axis=1)
    df["Length"] = df.apply(_tinh_length, axis=1)

    # --- Lớp 3: điền median theo nhóm loại nhà ---
    df.loc[la_nha_dat, "Width"] = df.loc[la_nha_dat, "Width"].fillna(
        df[la_nha_dat].groupby("Property Type")["Width"].transform("median")
    )
    df.loc[la_nha_dat, "Length"] = df.loc[la_nha_dat, "Length"].fillna(
        df[la_nha_dat].groupby("Property Type")["Length"].transform("median")
    )

    # Căn hộ chung cư: Width và Length không có ý nghĩa, gán 0
    df.loc[~la_nha_dat, ["Width", "Length"]] = 0

    # --- Lớp 4: tính lại Area ---
    def _tinh_area(row):
        if (pd.isnull(row["Area"])
                and pd.notnull(row["Width"])
                and pd.notnull(row["Length"])):
            return row["Width"] * row["Length"]
        return row["Area"]

    df["Area"] = df.apply(_tinh_area, axis=1)

    # Xóa các cột tạm
    df.drop(columns=["_text", "Width_extracted", "Length_extracted"], inplace=True, errors="ignore")

    print(f"Missing sau xử lý kích thước: {df[['Width','Length','Area']].isnull().sum().to_dict()}")
    return df


# =============================================================
# 5. XỬ LÝ CỘT PHÒNG (Bedrooms, Bathrooms, Floors)
# =============================================================
def _trich_so_phong_ngu(text: str):
    """Tìm số phòng ngủ trong văn bản (ví dụ: '3pn', '3 phòng ngủ', '3bed')."""
    if not isinstance(text, str):
        return None
    for mau in [r"(\d+)\s*pn", r"(\d+)\s*phòng ngủ", r"(\d+)\s*bed", r"(\d+)\s*br"]:
        m = re.search(mau, text)
        if m:
            return int(m.group(1))
    return None


def _trich_so_wc(text: str):
    """Tìm số phòng vệ sinh trong văn bản (ví dụ: '2wc', '2 toilet')."""
    if not isinstance(text, str):
        return None
    for mau in [r"(\d+)\s*wc", r"(\d+)\s*toilet", r"(\d+)\s*phòng tắm", r"(\d+)\s*vs"]:
        m = re.search(mau, text)
        if m:
            return int(m.group(1))
    return None


def _trich_so_tang(text: str):
    """Tìm số tầng trong văn bản (ví dụ: '4 tầng', '3 lầu', '3floor')."""
    if not isinstance(text, str):
        return None
    for mau in [r"(\d+)\s*tầng", r"(\d+)\s*lầu", r"(\d+)\s*floor"]:
        m = re.search(mau, text)
        if m:
            return int(m.group(1))
    return None


def xu_ly_phong(df: pd.DataFrame) -> pd.DataFrame:
    """
    Điền missing values cho Bedrooms, Bathrooms, Floors theo 2 lớp:
    Lớp 1: trích xuất từ văn bản (Title + Description)
    Lớp 2: điền median theo nhóm Property Type
    """
    # Tạo cột text tạm
    df["_text"] = (df["Title"].fillna("") + " " + df["Description"].fillna("")).str.lower()

    # Lớp 1: trích xuất
    df["Bedrooms"]  = df["Bedrooms"].fillna(df["_text"].apply(_trich_so_phong_ngu))
    df["Bathrooms"] = df["Bathrooms"].fillna(df["_text"].apply(_trich_so_wc))
    df["Floors"]    = df["Floors"].fillna(df["_text"].apply(_trich_so_tang))

    # Lớp 2: điền median theo nhóm loại nhà
    for col in ["Bedrooms", "Bathrooms", "Floors"]:
        df[col] = df[col].fillna(
            df.groupby("Property Type")[col].transform("median")
        )

    # Xóa cột tạm và các cột trung gian cũ
    df.drop(columns=["_text", "Bedrooms_extracted", "Bathrooms_extracted",
                     "Floors_extracted", "area_check"], inplace=True, errors="ignore")

    missing = df[["Bedrooms", "Bathrooms", "Floors"]].isnull().sum().to_dict()
    print(f"Missing sau xử lý phòng: {missing}")
    return df


# =============================================================
# 6. CHUẨN HÓA CÁC CỘT GIÁ TRỊ SỐ
# =============================================================
def chuan_hoa_gia_tri_so(df: pd.DataFrame) -> pd.DataFrame:
    """
    Chuyển các cột Bedrooms, Bathrooms, Floors sang kiểu số nguyên.
    Tạo thêm các cột *_num để tính tương thích với các phiên bản cũ.
    """
    df["Bedrooms_num"]      = pd.to_numeric(df["Bedrooms"],  errors="coerce")
    df["Toilets_num"]       = pd.to_numeric(df["Bathrooms"], errors="coerce")
    df["Total_Floors_num"]  = pd.to_numeric(df["Floors"],    errors="coerce")
    return df


# =============================================================
# 7. TÁCH ĐỊA CHỈ
# =============================================================
def _tach_dia_chi(location_str: str):
    """
    Tách chuỗi địa chỉ theo dấu phẩy.
    Trả về (phường, quận) hoặc (None, None) nếu không đủ dữ liệu.
    """
    if pd.isna(location_str):
        return None, None
    parts = str(location_str).split(",")
    if len(parts) >= 3:
        return parts[0].strip(), parts[1].strip()
    if len(parts) == 2:
        return parts[0].strip(), parts[1].strip()
    return None, location_str.strip()


def tach_dia_chi(df: pd.DataFrame) -> pd.DataFrame:
    """Tách Location thành 2 cột Ward (phường) và District (quận)."""
    df[["Ward", "District"]] = df["Location"].apply(
        lambda x: pd.Series(_tach_dia_chi(x))
    )
    return df


# =============================================================
# 8. CHUẨN HÓA CỘT GIÁ VÀ DIỆN TÍCH
# =============================================================
def chuan_hoa_gia_dien_tich(df: pd.DataFrame) -> pd.DataFrame:
    """
    Tạo thêm các cột Price_VND_Million, Land_Area_m2, Dimensions
    để đặt tên rõ ràng và dễ dùng ở các bước sau.
    """
    df["Price_VND_Million"] = df["Price"]
    df["Land_Area_m2"]      = df["Area"]
    df["Dimensions"]        = df["Width"].astype(str) + " x " + df["Length"].astype(str)
    return df


# =============================================================
# 9. FEATURE ENGINEERING CƠ BẢN
# =============================================================
WARD_TO_DISTRICT = {
    # ---- Quận 1 ----
    'bến thành': 'Quận 1', 'bến nghé': 'Quận 1', 'đa kao': 'Quận 1', 'đakao': 'Quận 1',
    'nguyễn thái bình': 'Quận 1', 'cô giang': 'Quận 1', 'cầu kho': 'Quận 1',
    'cầu ông lãnh': 'Quận 1', 'phạm ngũ lão': 'Quận 1', 'tân định': 'Quận 1',
    'nguyễn cư trinh': 'Quận 1',
    # ---- Quận 3 ----
    'võ thị sáu': 'Quận 3',
    **{f'phường {i} q3': 'Quận 3' for i in [1, 2, 3, 4, 5, 9, 10, 11, 12, 13, 14]},
    # ---- Quận 4 ----
    **{f'phường {i} q4': 'Quận 4' for i in [1, 2, 3, 4, 6, 8, 9, 10, 13, 14, 15, 16, 18]},
    # ---- Quận 5 ----
    **{f'phường {i} q5': 'Quận 5' for i in range(1, 15)},
    # ---- Quận 6 ----
    **{f'phường {i} q6': 'Quận 6' for i in range(1, 15)},
    # ---- Quận 7 ----
    'tân phong': 'Quận 7', 'tân hưng': 'Quận 7', 'tân kiểng': 'Quận 7',
    'tân quy': 'Quận 7', 'tân thuận đông': 'Quận 7', 'tân thuận tây': 'Quận 7',
    'phú mỹ': 'Quận 7', 'bình thuận': 'Quận 7', 'phú thuận': 'Quận 7',
    'phường tân phú q7': 'Quận 7',
    # ---- Quận 8 ----
    **{f'phường {i} q8': 'Quận 8' for i in range(1, 17)},
    'rạch ông': 'Quận 8', 'hưng phú': 'Quận 8', 'xóm củi': 'Quận 8',
    # ---- Quận 10 ----
    **{f'phường {i} q10': 'Quận 10' for i in range(1, 16)},
    # ---- Quận 11 ----
    **{f'phường {i} q11': 'Quận 11' for i in range(1, 17)},
    # ---- Quận 12 ----
    'thạnh lộc': 'Quận 12', 'thạnh xuân': 'Quận 12', 'an phú đông': 'Quận 12',
    'trung mỹ tây': 'Quận 12', 'tân thới nhất': 'Quận 12', 'tân thới hiệp': 'Quận 12',
    'tân chánh hiệp': 'Quận 12', 'hiệp thành': 'Quận 12',
    'tân hưng thuận': 'Quận 12', 'đông hưng thuận': 'Quận 12',
    # ---- Quận Bình Tân ----
    'bình trị đông': 'Quận Bình Tân', 'bình trị đông a': 'Quận Bình Tân',
    'bình trị đông b': 'Quận Bình Tân', 'bình hưng hòa': 'Quận Bình Tân',
    'bình hưng hòa a': 'Quận Bình Tân', 'bình hưng hòa b': 'Quận Bình Tân',
    'tân tạo': 'Quận Bình Tân', 'tân tạo a': 'Quận Bình Tân',
    'an lạc': 'Quận Bình Tân', 'an lạc a': 'Quận Bình Tân',
    # ---- Quận Bình Thạnh ----
    **{f'phường {i} bình thạnh': 'Quận Bình Thạnh'
       for i in [1, 2, 3, 5, 6, 7, 11, 12, 13, 14, 15, 17, 19, 21, 22, 24, 25, 26, 27, 28]},
    **{f'phường {i}': 'Quận Bình Thạnh' for i in [24, 25, 26, 27, 28]},
    # ---- Quận Gò Vấp ----
    **{f'phường {i} gò vấp': 'Quận Gò Vấp'
       for i in [1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]},
    # ---- Quận Phú Nhuận ----
    **{f'phường {i} phú nhuận': 'Quận Phú Nhuận'
       for i in [1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 13, 15, 17]},
    # ---- Quận Tân Bình ----
    **{f'phường {i} tân bình': 'Quận Tân Bình' for i in range(1, 16)},
    # ---- Quận Tân Phú ----
    'tân sơn nhì': 'Quận Tân Phú', 'tây thạnh': 'Quận Tân Phú',
    'sơn kỳ': 'Quận Tân Phú', 'tân quý': 'Quận Tân Phú',
    'tân thành': 'Quận Tân Phú', 'phú thọ hòa': 'Quận Tân Phú',
    'phú thạnh': 'Quận Tân Phú', 'phú trung': 'Quận Tân Phú',
    'hòa thạnh': 'Quận Tân Phú', 'hiệp tân': 'Quận Tân Phú',
    'tân thới hòa': 'Quận Tân Phú',
    # ---- Thành phố Thủ Đức (gộp Quận 2, 9, Thủ Đức cũ) ----
    'thảo điền': 'Thành phố Thủ Đức', 'an khánh': 'Thành phố Thủ Đức',
    'cát lái': 'Thành phố Thủ Đức', 'thạnh mỹ lợi': 'Thành phố Thủ Đức',
    'thủ thiêm': 'Thành phố Thủ Đức', 'an lợi đông': 'Thành phố Thủ Đức',
    'bình an': 'Thành phố Thủ Đức', 'bình khánh q2': 'Thành phố Thủ Đức',
    'an phú q2': 'Thành phố Thủ Đức', 'long trường': 'Thành phố Thủ Đức',
    'long phước': 'Thành phố Thủ Đức', 'hiệp phú': 'Thành phố Thủ Đức',
    'phước long a': 'Thành phố Thủ Đức', 'phước long b': 'Thành phố Thủ Đức',
    'long bình': 'Thành phố Thủ Đức', 'long thạnh mỹ': 'Thành phố Thủ Đức',
    'phường tân phú thủ đức': 'Thành phố Thủ Đức',
    'tăng nhơn phú a': 'Thành phố Thủ Đức', 'tăng nhơn phú b': 'Thành phố Thủ Đức',
    'trường thạnh': 'Thành phố Thủ Đức', 'phú hữu': 'Thành phố Thủ Đức',
    'phước bình': 'Thành phố Thủ Đức', 'linh trung': 'Thành phố Thủ Đức',
    'linh xuân': 'Thành phố Thủ Đức', 'linh chiểu': 'Thành phố Thủ Đức',
    'linh đông': 'Thành phố Thủ Đức', 'linh tây': 'Thành phố Thủ Đức',
    'tam bình': 'Thành phố Thủ Đức', 'tam phú': 'Thành phố Thủ Đức',
    'hiệp bình chánh': 'Thành phố Thủ Đức', 'hiệp bình phước': 'Thành phố Thủ Đức',
    'bình chiểu': 'Thành phố Thủ Đức', 'bình thọ': 'Thành phố Thủ Đức',
    'trường thọ': 'Thành phố Thủ Đức',
    # ---- Huyện Bình Chánh ----
    'thị trấn tân túc': 'Huyện Bình Chánh', 'vĩnh lộc a': 'Huyện Bình Chánh',
    'vĩnh lộc b': 'Huyện Bình Chánh', 'phạm văn hai': 'Huyện Bình Chánh',
    'bình lợi': 'Huyện Bình Chánh', 'lê minh xuân': 'Huyện Bình Chánh',
    'tân nhựt': 'Huyện Bình Chánh', 'tân kiên': 'Huyện Bình Chánh',
    'xã bình chánh': 'Huyện Bình Chánh', 'an phú tây': 'Huyện Bình Chánh',
    'tân quý tây': 'Huyện Bình Chánh', 'hưng long': 'Huyện Bình Chánh',
    'phong phú': 'Huyện Bình Chánh', 'bình hưng': 'Huyện Bình Chánh',
    'đa phước': 'Huyện Bình Chánh', 'quy đức': 'Huyện Bình Chánh',
    # ---- Huyện Cần Giờ ----
    'thị trấn cần thạnh': 'Huyện Cần Giờ', 'bình khánh cần giờ': 'Huyện Cần Giờ',
    'tam thôn hiệp': 'Huyện Cần Giờ', 'an thới đông': 'Huyện Cần Giờ',
    'thạnh an': 'Huyện Cần Giờ', 'long hòa': 'Huyện Cần Giờ', 'lý nhơn': 'Huyện Cần Giờ',
    # ---- Huyện Củ Chi ----
    'thị trấn củ chi': 'Huyện Củ Chi', 'phú mỹ hưng': 'Huyện Củ Chi',
    'an phú củ chi': 'Huyện Củ Chi', 'trung lập thượng': 'Huyện Củ Chi',
    'an nhơn tây': 'Huyện Củ Chi', 'nhuận đức': 'Huyện Củ Chi',
    'phạm văn cội': 'Huyện Củ Chi', 'phú hòa đông': 'Huyện Củ Chi',
    'trung lập hạ': 'Huyện Củ Chi', 'trung an': 'Huyện Củ Chi',
    'phước thạnh': 'Huyện Củ Chi', 'phước hiệp': 'Huyện Củ Chi',
    'tân an hội': 'Huyện Củ Chi', 'phước vĩnh an': 'Huyện Củ Chi',
    'thái mỹ': 'Huyện Củ Chi', 'tân thạnh tây': 'Huyện Củ Chi',
    'hòa phú': 'Huyện Củ Chi', 'tân thạnh đông': 'Huyện Củ Chi',
    'bình mỹ': 'Huyện Củ Chi', 'tân phú trung': 'Huyện Củ Chi',
    # ---- Huyện Hóc Môn ----
    'thị trấn hóc môn': 'Huyện Hóc Môn', 'tân hiệp': 'Huyện Hóc Môn',
    'nhị bình': 'Huyện Hóc Môn', 'đông thạnh': 'Huyện Hóc Môn',
    'tân thới nhì': 'Huyện Hóc Môn', 'thới tam thôn': 'Huyện Hóc Môn',
    'xuân thới sơn': 'Huyện Hóc Môn', 'tân xuân': 'Huyện Hóc Môn',
    'xuân thới thượng': 'Huyện Hóc Môn', 'bà điểm': 'Huyện Hóc Môn',
    'trung chánh': 'Huyện Hóc Môn', 'xuân thới đông': 'Huyện Hóc Môn',
    # ---- Huyện Nhà Bè ----
    'thị trấn nhà bè': 'Huyện Nhà Bè', 'phước kiển': 'Huyện Nhà Bè',
    'phước lộc': 'Huyện Nhà Bè', 'nhơn đức': 'Huyện Nhà Bè',
    'phú xuân': 'Huyện Nhà Bè', 'long thới': 'Huyện Nhà Bè',
    'hiệp phước': 'Huyện Nhà Bè',
}


def _trich_quan(loc: str) -> str:
    """Trích xuất tên quận/huyện từ chuỗi địa chỉ bằng regex."""
    if pd.isna(loc):
        return "Không rõ"
    loc = str(loc)
    m = re.search(r"(Quận\s+\d+|Huyện\s+[\w\s]+|Thành phố\s+Thủ Đức)", loc)
    if m:
        d = m.group(0).strip()
        d = re.sub(r"\(Cũ\)|Đường\s+", "", d).strip()
        return d.replace("Thành phố Thủ Đức", "Thủ Đức")
    if "Phước Long" in loc or "Tăng Nhơn Phú" in loc:
        return "Quận 9"
    if "Hiệp Bình" in loc or "Linh Chiểu" in loc:
        return "Thủ Đức"
    if "An Phú" in loc or "Thảo Điền" in loc:
        return "Quận 2"
    if "Bến Thành" in loc or "Đa Kao" in loc:
        return "Quận 1"
    return "Không rõ"


def _map_quan_2021(row) -> str:
    """
    Ánh xạ (phường, quận) sang tên quận chính thức năm 2021
    (gộp Quận 2, Quận 9, Quận Thủ Đức -> Thành phố Thủ Đức).
    """
    d = row["District_clean"]
    w = row["Ward_clean"]
    d_short = d.replace("quận ", "q").replace(" ", "")
    w_combined = f"{w} {d_short}"

    if w_combined in WARD_TO_DISTRICT:
        return WARD_TO_DISTRICT[w_combined]
    if w in WARD_TO_DISTRICT:
        return WARD_TO_DISTRICT[w]
    for key, val in WARD_TO_DISTRICT.items():
        if key in w and not any(c.isdigit() for c in key):
            return val

    # Xử lý theo District_clean
    mapping = {
        "quận 2": "Thành phố Thủ Đức",
        "quận 9": "Thành phố Thủ Đức",
        "thủ đức": "Thành phố Thủ Đức",
        "quận 1": "Quận 1",   "quận 3": "Quận 3",
        "quận 4": "Quận 4",   "quận 5": "Quận 5",
        "quận 6": "Quận 6",   "quận 7": "Quận 7",
        "quận 8": "Quận 8",   "quận 10": "Quận 10",
        "quận 11": "Quận 11", "quận 12": "Quận 12",
    }
    if d in mapping:
        return mapping[d]
    for ten_phan, ket_qua in [
        ("bình thạnh", "Quận Bình Thạnh"), ("gò vấp", "Quận Gò Vấp"),
        ("phú nhuận", "Quận Phú Nhuận"),  ("tân bình", "Quận Tân Bình"),
        ("tân phú", "Quận Tân Phú"),       ("bình tân", "Quận Bình Tân"),
        ("hóc môn", "Huyện Hóc Môn"),      ("củ chi", "Huyện Củ Chi"),
        ("nhà bè", "Huyện Nhà Bè"),         ("cần giờ", "Huyện Cần Giờ"),
        ("bình chánh", "Huyện Bình Chánh"),
    ]:
        if ten_phan in d:
            return ket_qua
    return "Khác"


def _nhom_quan(district: str) -> str:
    """
    Phân nhóm quận theo mức độ phát triển và mức giá BĐS:
    1-Trung tâm, 2-Nội thành 1, 3-Nội thành 2, 4-Cận nội thành, 5-Ngoại thành.
    """
    d = str(district).replace("Quận ", "").replace("Huyện ", "").strip()
    if d in ["1", "3", "10", "Phú Nhuận"]:
        return "1. Trung tâm"
    if d in ["4", "5", "Tân Bình", "Bình Thạnh", "7"]:
        return "2. Nội thành 1"
    if d in ["Thành phố Thủ Đức", "6", "8", "11", "Gò Vấp", "Tân Phú"]:
        return "3. Nội thành 2"
    if d in ["Bình Tân", "12"]:
        return "4. Cận nội thành"
    if d in ["Hóc Môn", "Bình Chánh", "Nhà Bè", "Củ Chi", "Cần Giờ"]:
        return "5. Ngoại thành"
    return "6. Khác"


def tao_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Tạo các features chính phục vụ mô hình:
    - la_mat_tien    : nhà mặt đường chính (1) hay trong hẻm (0)
    - loai_nha_don_gian: gộp 7 loại gốc thành 3 nhóm (Đất, Nhà, Căn hộ)
    - District_2021  : quận/huyện theo đơn vị hành chính 2021
    - nhom_quan      : nhóm quận theo vị trí địa lý và giá trị
    - la_trung_tam   : nhà ở trung tâm hoặc nội thành 1 (1) hay không (0)
    """
    # Feature nhà mặt tiền
    df["la_mat_tien"] = (df["Position"] == "Đường chính").astype(int)

    # Feature loại nhà giản lược
    def _phan_loai(t):
        if pd.isna(t):
            return "Khác"
        t = str(t).lower()
        if "nhà riêng" in t:
            return "Nhà riêng"
        if "đất" in t:
            return "Đất"
        if "căn hộ" in t or "chung cư" in t:
            return "Căn hộ"
        return "Khác"

    df["loai_nha_don_gian"] = df["Property Type"].apply(_phan_loai)

    # Chuẩn hóa quận theo đơn vị 2021
    df["District_clean"] = df["Location"].apply(_trich_quan).str.lower().str.strip()
    df["Ward_clean"]     = df["Location"].apply(
        lambda x: str(x).split(",")[0].strip().lower() if pd.notna(x) else ""
    )
    df["District_2021"] = df.apply(_map_quan_2021, axis=1)
    df["nhom_quan"]     = df["District_2021"].apply(_nhom_quan)
    df["la_trung_tam"]  = df["nhom_quan"].isin(
        ["1. Trung tâm", "2. Nội thành 1"]
    ).astype(int)

    print("Đã tạo features cơ bản.")
    return df


# =============================================================
# 10. LỌC OUTLIER GIÁ
# =============================================================
def loc_outlier_gia(df: pd.DataFrame,
                    gia_min: float = 100.0,
                    gia_max: float = 500_000.0) -> pd.DataFrame:
    """
    Loại bỏ các tin BĐS có giá phi thực tế:
    - Giá < 100 triệu: thường là giá đặt cọc, không phải giá bán
    - Giá > 500 tỷ: phi thực tế, gây nhiễu mô hình

    Ngưỡng được xác định theo thực tế thị trường BĐS TP.HCM.
    """
    n_truoc = len(df)
    df = df[(df["Price"].notna())
            & (df["Price"] >= gia_min)
            & (df["Price"] <= gia_max)].copy()
    print(f"Lọc outlier giá: {n_truoc - len(df):,} dòng bị loại, còn {len(df):,}")
    return df


# =============================================================
# 11. LỌC DỮ LIỆU MÔ HÌNH
# =============================================================
def loc_du_lieu_mo_hinh(df: pd.DataFrame,
                         gia_min: float = 1_000.0,
                         gia_max: float = 15_000.0,
                         dien_tich_min: float = 15.0,
                         dien_tich_max: float = 500.0) -> pd.DataFrame:
    """
    Lọc tập dữ liệu cuối cho mô hình:
    Giữ lại phân khúc 1–15 tỷ và diện tích 15–500 m2.
    Đây là phân khúc ổn định nhất, chiếm đa số giao dịch thực tế.
    """
    n_truoc = len(df)
    df = df[
        (df["Price_VND_Million"] >= gia_min) &
        (df["Price_VND_Million"] <= gia_max) &
        (df["Area"] > dien_tich_min) &
        (df["Area"] < dien_tich_max)
    ].copy()
    print(f"Lọc dữ liệu mô hình: {n_truoc - len(df):,} dòng bị loại, còn {len(df):,}")
    return df


# =============================================================
# 12. PIPELINE CHÍNH
# =============================================================
def chay_tien_xu_ly(duong_dan_vao: str = DUONG_DAN_RAW,
                    duong_dan_ra:  str = DUONG_DAN_OUT) -> pd.DataFrame:
    """
    Chạy toàn bộ pipeline tiền xử lý theo thứ tự:
    Load -> Làm sạch văn bản -> Lọc loại BĐS -> Xử lý kích thước ->
    Xử lý phòng -> Chuẩn hóa số -> Tách địa chỉ -> Chuẩn hóa giá/DT ->
    Tạo features -> Lọc outlier giá -> Lưu file.

    Trả về df đã xử lý hoàn chỉnh.
    """
    print("=" * 55)
    print("BẮT ĐẦU TIỀN XỬ LÝ DỮ LIỆU")
    print("=" * 55)

    df = load_du_lieu(duong_dan_vao)
    df = lam_sach_van_ban(df)
    df = loc_loai_bds(df)
    df = xu_ly_kich_thuoc(df)
    df = xu_ly_phong(df)
    df = chuan_hoa_gia_tri_so(df)
    df = tach_dia_chi(df)
    df = chuan_hoa_gia_dien_tich(df)
    df = tao_features(df)
    df = loc_outlier_gia(df)

    # Lưu dữ liệu đã xử lý
    os.makedirs(os.path.dirname(duong_dan_ra), exist_ok=True)
    df.to_csv(duong_dan_ra, index=False, encoding="utf-8-sig")
    print(f"\nĐã lưu dữ liệu sạch: {duong_dan_ra}")
    print(f"Tổng: {len(df):,} bản ghi, {len(df.columns)} cột")
    print("=" * 55)

    return df


# =============================================================
# CHẠY TRỰC TIẾP (python src/preprocess.py)
# =============================================================
if __name__ == "__main__":
    chay_tien_xu_ly()
