"""Generate notebooks/DDI_Hybrid_CDSS_Colab.ipynb cleanly using nbformat v4."""

from __future__ import annotations

import argparse
from pathlib import Path
import nbformat as nbf

DEFAULT_NB_PATH = (
    Path(__file__).resolve().parent.parent / "notebooks" / "DDI_Hybrid_CDSS_Colab.ipynb"
)


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def code(src: str):
    return nbf.v4.new_code_cell(src.strip() + "\n")


def build_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    }

    nb.cells = [
        md(
            """
# Đồ án Kết thúc Học phần AI: Dự báo Tương tác Thuốc (DDI) & Hệ thống CDSS Lai (SQL Server + Google Colab)

**Học phần:** *AI & AI tạo sinh trong Public Health* — Trường Đại học Y tế Công cộng (HUPH)  
**Điểm xuất phát:** Câu 5 / **Lesson 2 Classwork 10** (`kiem_tra`, `frozenset`, 3 cặp hạt giống: `warfarin + ibuprofen`, `enalapril + spironolactone`, `simvastatin + clarithromycin`).  
**Khung học máy kế thừa:** **Lesson 2 Classwork 6–11** (`LogisticRegression` vs `GradientBoostingClassifier`, `GridSearchCV`, `Calibration`, `DCA`, `Risk Stratification`, `Subgroup Audit`), mở rộng thêm **`PR-AUC`** và **`SHAP TreeExplainer`**.

> **Ranh giới phạm vi (Strict Out-of-Scope):** Đề tài chỉ giải quyết bài toán **Tương tác thuốc – thuốc (DDI)** theo cặp không phụ thuộc thứ tự (`kiem_tra_ddi(don)`). Vế **chống chỉ định theo chức năng thận (`metformin` khi `eGFR < 30`)** thuộc phần của thành viên khác nên được loại trừ hoàn toàn.

> **Khuyến cáo lâm sàng:** Nguyên mẫu phục vụ nghiên cứu/học tập dựa trên dữ liệu công khai **DDInter** (Xiong et al., *Nucleic Acids Research* 2022) & thuộc tính PK/PD đối chiếu **FDA/WHO ATC**. Hệ thống chỉ mang tính **hỗ trợ ra quyết định**, không thay thế bác sĩ/dược sĩ.
            """
        ),
        md(
            """
## 0. Thiết lập môi trường & Nạp dữ liệu 3 chế độ (`snapshot` | `mssql_local` | `mssql_remote`)
- Trên **Google Colab**, bỏ chú thích dòng `pip install` để cài đặt nhanh các thư viện mở rộng (`shap`, `sqlalchemy`, `pymssql`).
- **Mặc định (`DATA_SOURCE = "snapshot"`):** Đọc bản xuất đồng nhất từ `dbo.vw_DDI_Pair_Features` (chạy ngay trên Colab mà không cần mở cổng mạng, giữ nguyên 24 chuỗi `"None"` khớp 100% SQL Server).
- **Cục bộ (`DATA_SOURCE = "mssql_local"`):** Kết nối trực tiếp tới SQL Server `MSSQLSERVER` trên Windows bằng `pyodbc` + `ODBC Driver 18`.
- **Tùy chọn từ Colab / Codespaces về SQL Server (`DATA_SOURCE = "mssql_remote"`):** Lưu `DB_HOST`, `DB_PORT`, `DB_NAME`, `DB_USER`, `DB_PASS` trong **Colab Secrets** hoặc biến môi trường.
            """
        ),
        code(
            """
# Trên Google Colab (nếu thiếu gói), chạy dòng sau:
# !pip install -q shap sqlalchemy pymssql

import os
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

warnings.filterwarnings("ignore")
plt.rcParams["figure.dpi"] = 110
plt.rcParams["font.size"] = 10

# Tự động định vị thư mục gốc dự án (hoạt động trên Jupyter cục bộ, Codespaces và Colab)
CANDIDATES = [
    Path.cwd(),
    Path.cwd().parent,
    Path("/workspaces/du_bao_tuong_tac_thuoc"),
    Path("/content/du_bao_tuong_tac_thuoc"),
    Path("/content/drive/MyDrive/du_bao_tuong_tac_thuoc"),
]
PROJECT_DIR = next((p for p in CANDIDATES if (p / "src" / "ddi_core.py").exists()), None)
if PROJECT_DIR is None:
    raise FileNotFoundError(
        "Không tìm thấy src/ddi_core.py. Trên Colab, hãy upload thư mục du_bao_tuong_tac_thuoc/ vào /content/du_bao_tuong_tac_thuoc."
    )
if str(PROJECT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR / "src"))

import ddi_core as core

# Tự động chọn nguồn dữ liệu:
# - Trên GitHub Codespaces: mặc định DDI_DEFAULT_SOURCE="mssql_remote" (SQL Server 2022 sống!)
# - Trên Google Colab / ngoại tuyến: mặc định "snapshot"
# - Trên Jupyter cục bộ Windows: đổi thủ công sang "mssql_local"
DATA_SOURCE = os.environ.get("DDI_DEFAULT_SOURCE", "snapshot")

ds = core.load_ddi_dataset(source=DATA_SOURCE, data_dir=PROJECT_DIR / "data")
drugs_df = ds["drugs"]
aliases_df = ds["aliases"]
rules_df = ds["rules"]
pairs_df = ds["pairs"]
features_df = ds["features_df"]

print(f"Nguồn dữ liệu: {ds['source']}")
if ds["engine"] is not None:
    from sqlalchemy import text
    with ds["engine"].connect() as conn:
        sql_ver = conn.execute(text("SELECT @@VERSION")).scalar().splitlines()[0]
    print(f"Kết nối sống thành công: {sql_ver}")
print(f"Số thuốc: {len(drugs_df)} | Aliases: {len(aliases_df)} | Luật Mức 1: {len(rules_df)} | Tổng số cặp: {len(features_df)}")
print(f"Số đặc trưng Tập A: {len(core.FEATURE_SET_A_COLS)} | Tập B: {len(core.FEATURE_SET_B_COLS)}")
print(f"Kiểm tra phạm vi (không có metformin): {'metformin' not in set(drugs_df['generic_name'].str.lower())}")
            """
        ),
        md(
            """
## 1. Khám phá & Kiểm toán Chất lượng Dữ liệu (EDA — theo Bài 1 *"Dữ liệu trước, AI sau"*)
Dữ liệu nhãn thực được trích xuất từ **7 tệp ATC của DDInter** (`A, B, C, J, M, N, R`) và ánh xạ chuẩn về **34 thuốc ngoại trú → $\\binom{34}{2} = 561$ cặp không thứ tự**:
- Nhãn nhị phân: `has_ddi = 1` nếu `severity_label ∈ {Major, Moderate}`; `has_ddi = 0` nếu `severity_label ∈ {Minor, Unknown, None}`.
- Toàn bộ 3 cặp hạt giống Câu 5 đều được kiểm chứng ở mức `Major` trong DDInter.
- **Lưu ý minh bạch dữ liệu kiểu Positive–Unlabeled (PU):** Trong DDInter, nhãn **`Unknown` (291/561 cặp = 51,9% dữ liệu, chiếm 86,9% lớp `has_ddi = 0`)** có nghĩa là *cặp thuốc có xuất hiện trong CSDL DDInter nhưng chưa được phân mức độ*, **không đồng nghĩa "an toàn tuyệt đối"** (ví dụ `enalapril + lisinopril` — phối hợp kép 2 thuốc ức chế men chuyển có nguy cơ tăng kali máu/suy thận trên lâm sàng nhưng DDInter ghi `Unknown`, nên bị gán `has_ddi = 0`). Vì vậy, kết quả dự đoán `has_ddi = 0` chỉ diễn giải là *"không thuộc nhóm tương tác Major/Moderate đã ghi nhận trong DDInter"*, không phải chứng nhận an toàn tuyệt đối.
            """
        ),
        code(
            """
# Kiểm tra chất lượng dữ liệu (missing, trùng lặp, chuẩn hóa thứ tự drug_id_1 < drug_id_2)
print("Missing trong bảng Drugs:", int(drugs_df.isna().sum().sum()))
print(
    "Missing trong bảng LabeledPairs (trừ mechanism_summary rỗng của cặp âm):",
    int(pairs_df.drop(columns=["mechanism_summary"]).isna().sum().sum()),
)
print("Mọi cặp đều chuẩn hóa drug_id_1 < drug_id_2:", bool((pairs_df["drug_id_1"] < pairs_df["drug_id_2"]).all()))

sev_counts = pairs_df["severity_label"].value_counts().reindex(
    ["Major", "Moderate", "Minor", "Unknown", "None"], fill_value=0
)
pos_rate = pairs_df["has_ddi"].mean()
print(f"Phân bố 5 mức độ (tổng = {int(sev_counts.sum())}/{len(pairs_df)}): {sev_counts.to_dict()}")
print(f"Tỷ lệ dương tính nhị phân (Major + Moderate): {int(pairs_df['has_ddi'].sum())}/{len(pairs_df)} = {pos_rate:.1%}")
print(f"Tỷ lệ nhãn 'Unknown' (Positive-Unlabeled) trong lớp âm: {int(sev_counts['Unknown'])}/{int((pairs_df['has_ddi'] == 0).sum())} = {sev_counts['Unknown'] / (pairs_df['has_ddi'] == 0).sum():.1%}")

fig, axes = plt.subplots(1, 2, figsize=(13.2, 6.4), gridspec_kw={"width_ratios": [1.0, 1.25]})
colors = ["#c0392b", "#e67e22", "#f1c40f", "#95a5a6", "#2ecc71"]
axes[0].bar(sev_counts.index, sev_counts.values, color=colors, edgecolor="#333", linewidth=0.6)
for i, v in enumerate(sev_counts.values):
    axes[0].text(i, v + 5, str(v), ha="center", va="bottom", fontweight="bold")
axes[0].set_ylim(0, int(sev_counts.max()) * 1.13)
axes[0].set_title("Phân bố mức độ DDI trên 561 cặp (Nguồn: DDInter)")
axes[0].set_ylabel("Số lượng cặp thuốc")
axes[0].grid(axis="y", alpha=0.3)

class_counts = drugs_df["pharmacological_class"].value_counts().sort_values()
axes[1].barh(class_counts.index, class_counts.values, color="#3498db", edgecolor="#333", linewidth=0.5)
axes[1].set_xlim(0, int(class_counts.max()) + 0.6)
axes[1].tick_params(axis="y", labelsize=9)
axes[1].set_title("Phân bố 34 thuốc theo 24 nhóm dược lý")
axes[1].set_xlabel("Số hoạt chất")
axes[1].grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.show()
            """
        ),
        md(
            """
## 2. Mức 1: Hệ luật Xác định (`frozenset` / Câu 5 / Lesson 2 Classwork 10)
Dưới đây ta chạy lại đúng tinh thần **Classwork 10** (đã loại bỏ `metformin` và `egfr`) trên:
1. 3 cặp hạt giống (kiểm chứng bất biến thứ tự & ánh xạ tên biệt dược `Coumadin`, `Ibuprofen`).
2. Đơn mẫu gốc của Classwork 10 còn lại: `["enalapril", "spironolactone", "ibuprofen"]` — **phơi bày ngay điểm mù âm tính giả của hệ luật cứng**!
            """
        ),
        code(
            """
print("=== 1. Kiểm chứng bất biến thứ tự & chuẩn hóa tên biệt dược ===")
for don_test in [["warfarin", "ibuprofen"], ["ibuprofen", "Coumadin"], ["clarithromycin", "simvastatin"]]:
    res = core.kiem_tra_ddi_level1(don_test, rules_df, drugs_df, aliases_df)
    for r in res:
        print(f"  Input {r['input_pair']} -> {r['pair']} | {r['final_alert_level']} | {r['clinical_effect']}")

print("\\n=== 2. Đơn mẫu Classwork 10 (đã bỏ metformin/eGFR): ['enalapril', 'spironolactone', 'ibuprofen'] ===")
don_cw10 = ["enalapril", "spironolactone", "ibuprofen"]
alerts_cw10 = core.kiem_tra_ddi_level1(don_cw10, rules_df, drugs_df, aliases_df)
for r in alerts_cw10:
    a, b = r["pair"]
    gt = pairs_df[
        ((pairs_df["drug_name_1"] == a) & (pairs_df["drug_name_2"] == b))
        | ((pairs_df["drug_name_1"] == b) & (pairs_df["drug_name_2"] == a))
    ]["severity_label"].iloc[0]
    print(f"  Cặp {r['pair']}: Mức 1 = {r['final_alert_level']:12s} | Nhãn thực DDInter = {gt}")
            """
        ),
        md(
            """
## 3. Mức 2: Mô hình Học máy — Khung Lesson 2 Classwork 6 & Kiểm định Chống Rò rỉ
Ta kiểm định **2 bộ đặc trưng đối xứng** (chứng minh vai trò của toán tử tương tác sinh học chéo):
- **Tập A (`FEATURE_SET_A_COLS`, 104 đặc trưng):** Gộp đối xứng thuần (`sum`, `max`, `min`, `abs_diff`) + nhóm dược lý.
- **Tập B (`FEATURE_SET_B_COLS`, 123 đặc trưng):** Tập A + 19 toán tử chéo PK/PD tổng quát (`pk_cyp3a4_inh_sub`, `pd_both_raise_k`, `pd_bleeding_prod`, ... — **không gắn tên thuốc**, tránh rò rỉ mục tiêu).

Và đánh giá trên **3 chế độ nghiêm ngặt**:
- **C1 (`StratifiedKFold`, 5 fold, `n = 561`):** Dự đoán cặp bị thiếu giữa các thuốc đã biết.
- **C2 (`Warm–Cold`, `n = 924` lượt đánh giá trên 462 cặp khác fold):** 1 thuốc đã thấy + **1 thuốc hoàn toàn mới** chưa có trong tập train. Vì chia 5 fold theo đỉnh trên 34 thuốc (kích thước 7, 7, 7, 7, 6), mỗi trong **462 cặp khác fold** được đánh giá **2 lần** (1 lần thuốc A làm cold, 1 lần thuốc B làm cold → `462 × 2 = 924` lượt).
- **C3 (`Cold–Cold`, `n = 99` cặp cùng fold):** **Cả 2 thuốc hoàn toàn mới** (bài kiểm tra tổng quát hóa khắt khe nhất, không rò rỉ đỉnh thuốc). Lưu ý **cỡ mẫu C3 nhỏ** (`99` cặp gồm `43` dương tính và chỉ **`11` cặp `Major`** → ví dụ `major_recall = 0.909` tương ứng `10/11` cặp), nên các chỉ số C3 có khoảng tin cậy rộng và cần đọc song song với C2 (`n = 924`).
            """
        ),
        code(
            """
# Kiểm chứng toán học bất biến thứ tự đặc trưng: Phi(A, B) == Phi(B, A)
d_idx = drugs_df.set_index("generic_name")
sym_ok = all(
    core.compute_pair_features(d_idx.loc[a], d_idx.loc[b]) == core.compute_pair_features(d_idx.loc[b], d_idx.loc[a])
    for a, b in [("warfarin", "ibuprofen"), ("verapamil", "paracetamol"), ("enalapril", "spironolactone")]
)
print("Bất biến thứ tự đặc trưng Phi(A, B) == Phi(B, A):", sym_ok)
print("Kiểm tra verapamil + paracetamol không bị báo giả CYP3A4:",
      core.compute_pair_features(d_idx.loc["verapamil"], d_idx.loc["paracetamol"])["pk_cyp3a4_inh_sub"] == 0)

# Kiểm chứng quy mô chia đỉnh C2 / C3
v_folds = core.vertex_level_drug_kfold(features_df, drugs_df, n_splits=5, random_state=42)
c2_all_pos = [int(i) for f in v_folds for i in f["c2_idx"]]
c3_all_pos = [int(i) for f in v_folds for i in f["c3_idx"]]
c3_maj = int((features_df.iloc[c3_all_pos]["severity_label"] == "Major").sum())
c3_pos = int(features_df.iloc[c3_all_pos]["has_ddi"].sum())
print(f"C2 Warm-Cold: {len(c2_all_pos)} lượt đánh giá = {len(set(c2_all_pos))} cặp khác fold × 2 chiều")
print(f"C3 Cold-Cold: {len(c3_all_pos)} cặp duy nhất ({c3_pos} dương tính, chỉ {c3_maj} cặp Major -> khoảng tin cậy rộng)")

# Chạy Feature Ablation: Tập A vs Tập B (Logistic Regression vs Gradient Boosting có GridSearchCV)
res_setA = core.train_and_compare_models(
    features_df, drugs_df=drugs_df, feature_cols=core.FEATURE_SET_A_COLS,
    n_splits=5, random_state=42, tune_gb=True, tune_lr=True, threshold=0.5
)
res_setB = core.train_and_compare_models(
    features_df, drugs_df=drugs_df, feature_cols=core.FEATURE_SET_B_COLS,
    n_splits=5, random_state=42, tune_gb=True, tune_lr=True, threshold=0.5
)

sumA = res_setA["summary"].assign(feature_set="Set_A_Profile")
sumB = res_setB["summary"].assign(feature_set="Set_B_CrossPKPD")
ablation_df = pd.concat([sumA, sumB], ignore_index=True)

display_cols = ["feature_set", "regime", "model", "n", "roc_auc", "pr_auc", "recall", "precision", "f1", "f2", "major_recall", "brier", "oe_ratio"]
print("\\n=== BẢNG TỔNG HỢP ABLATION: TẬP A VS TẬP B (TRÊN C1 / C2 / C3) ===")
ablation_df[display_cols].round(3)
            """
        ),
        code(
            """
# Biểu đồ ROC & Precision-Recall trên Tập B (kế thừa CW6 tr. 47 + mở rộng PR-AUC từ Bài 1 tr. 11)
y_all = features_df["has_ddi"].astype(int).values
fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.8))

for col_idx, (title, y_true, probs_dict) in enumerate([
    ("C1 — Cặp chưa thấy (Thuốc đã biết)", y_all, res_setB["oof_c1"]),
    ("C2 — Warm-Cold (1 thuốc hoàn toàn mới)", res_setB["oof_c2"]["LogisticRegression"][0],
     {m: res_setB["oof_c2"][m][1] for m in ["LogisticRegression", "GradientBoosting"]}),
]):
    ax_roc, ax_pr = axes[0, col_idx], axes[1, col_idx]
    for m, color in [("LogisticRegression", "#1f77b4"), ("GradientBoosting", "#d62728")]:
        p = probs_dict[m]
        fpr, tpr, _ = roc_curve(y_true, p)
        auc = roc_auc_score(y_true, p)
        ax_roc.plot(fpr, tpr, lw=2, color=color, label=f"{m} (AUC={auc:.3f})")

        prec, rec, _ = precision_recall_curve(y_true, p)
        ap = average_precision_score(y_true, p)
        ax_pr.plot(rec, prec, lw=2, color=color, label=f"{m} (PR-AUC={ap:.3f})")

    ax_roc.plot([0, 1], [0, 1], "--", color="gray", lw=1)
    ax_roc.set_title(f"ROC Curve — {title}")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate (Recall)")
    ax_roc.legend(loc="lower right")
    ax_roc.grid(alpha=0.3)

    ax_pr.axhline(y_true.mean(), ls="--", color="gray", lw=1, label=f"Baseline={y_true.mean():.2f}")
    ax_pr.set_title(f"PR Curve — {title}")
    ax_pr.set_xlabel("Recall (Độ nhạy)")
    ax_pr.set_ylabel("Precision (Độ chính xác dương)")
    ax_pr.legend(loc="lower left")
    ax_pr.grid(alpha=0.3)

plt.tight_layout()
plt.show()
            """
        ),
        md(
            """
## 4. Đánh giá Lâm sàng Nâng cao (Lesson 2 CW7, CW8, CW9, CW11)
- **CW7 (Calibration):** Kiểm tra độ khớp giữa xác suất dự báo và tỷ lệ DDI thực tế trên chế độ khắt khe `C2 Warm-Cold` (Brier score, O/E ratio, biểu đồ 5 nhóm phân vị).
- **CW8 (DCA — Net Benefit):** So sánh lợi ích ròng của LR và GB với 2 chiến lược cực đoan *Cảnh báo tất cả (Treat All)* và *Không cảnh báo (Treat None)*.
- **Kiểm định chuyển giao ngưỡng (Threshold Transfer Audit `C1 → C2 → C3`):** Vì ngưỡng `tau_high` ưu tiên `Recall >= 0.85` được tối ưu trên `C1 OOF`, việc đánh giá ngược lại trên chính `C1 OOF` mang độ lạc quan chọn ngưỡng; do đó ta kiểm chứng ngay mức suy giảm Recall/FPR khi mang cùng ngưỡng đó sang **C2 Warm-Cold** và **C3 Cold-Cold**.
- **CW11 (Subgroup Audit — Phân nhóm ĐỘC LẬP với đặc trưng đầu vào):** Kiểm toán hiệu năng theo các lát cắt không phụ thuộc feature đầu vào:
  1. **Mức độ nghiêm trọng DDInter:** `Major`, `Moderate`, và tách riêng các nhóm lớp âm (`Minor`, `Unknown` kiểu PU, `None`).
  2. **Nhóm giải phẫu – điều trị WHO ATC bậc 1 (`atc_code[0]`):** lấy từ mã ATC độc lập (không nằm trong 123 đặc trưng Tập A/B) và nhóm dược lý `pharmacological_class`.
  - *Lưu ý chống rò rỉ vòng tròn (Circularity):* Cột `mechanism_summary` (`PK` / `PK+PD` / `PD/Other`) trong CSV được suy xác định từ các thuộc tính PK/PD của bảng `Drugs` (không phải nhãn cơ chế độc lập trích từ DDInter — ví dụ `simvastatin + amlodipine` là tương tác `Major` qua CYP3A4 nhưng bị gắn `PD/Other` do `amlodipine` có `cyp3a4_inhibitor = 0`). Vì vậy `mechanism_summary` **không** được dùng làm tiêu chuẩn phân nhóm chính trong CW11 mà chỉ ghi chú chẩn đoán phụ.
            """
        ),
        code(
            """
# Dùng dự báo ngoài fold C2 (Warm-Cold) để kiểm tra hiệu chuẩn & DCA khắt khe hơn
y_c2 = res_setB["oof_c2"]["LogisticRegression"][0]
p_lr_c2 = res_setB["oof_c2"]["LogisticRegression"][1]
p_gb_c2 = res_setB["oof_c2"]["GradientBoosting"][1]

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

# CW7: Calibration Curve
for name, p, color in [("LogisticRegression", p_lr_c2, "#1f77b4"), ("GradientBoosting", p_gb_c2, "#d62728")]:
    frac_pos, mean_pred = calibration_curve(y_c2, p, n_bins=5, strategy="quantile")
    brier = np.mean((p - y_c2) ** 2)
    oe = y_c2.mean() / p.mean()
    axes[0].plot(mean_pred, frac_pos, "o-", lw=2, color=color, label=f"{name} (Brier={brier:.3f}, O/E={oe:.2f})")
axes[0].plot([0, 1], [0, 1], "--", color="gray", lw=1, label="Hiệu chuẩn hoàn hảo")
axes[0].set_title("CW7 — Đường cong Hiệu chuẩn (C2 Warm-Cold)")
axes[0].set_xlabel("Xác suất dự báo trung bình")
axes[0].set_ylabel("Tỷ lệ DDI thực tế")
axes[0].legend(loc="upper left", fontsize=8.5)
axes[0].grid(alpha=0.3)

# CW8: Decision Curve Analysis (Net Benefit)
pts = np.linspace(0.05, 0.70, 27)
nb_lr = [core.net_benefit(y_c2, p_lr_c2, pt) for pt in pts]
nb_gb = [core.net_benefit(y_c2, p_gb_c2, pt) for pt in pts]
prev = y_c2.mean()
nb_all = [prev - (1 - prev) * (pt / (1 - pt)) for pt in pts]
axes[1].plot(pts, nb_lr, lw=2, color="#1f77b4", label="LogisticRegression")
axes[1].plot(pts, nb_gb, lw=2, color="#d62728", label="GradientBoosting")
axes[1].plot(pts, nb_all, "--", color="#7f8c8d", lw=1.3, label="Cảnh báo tất cả (Treat All)")
axes[1].axhline(0, ls=":", color="black", lw=1.2, label="Không cảnh báo (Treat None)")
axes[1].set_ylim(-0.08, prev + 0.06)
axes[1].set_title("CW8 — Decision Curve Analysis (C2 Warm-Cold)")
axes[1].set_xlabel("Ngưỡng xác suất lâm sàng (pt)")
axes[1].set_ylabel("Net Benefit (Lợi ích ròng)")
axes[1].legend(loc="upper right", fontsize=8.5)
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.show()

# Chọn mô hình tốt hơn theo PR-AUC trên C2 Warm-Cold & tối ưu ngưỡng Recall >= 0.85 trên C1 OOF
best_model_name = "GradientBoosting" if (
    res_setB["summary"].query("regime=='C2_WarmCold' & model=='GradientBoosting'")["pr_auc"].iloc[0]
    >= res_setB["summary"].query("regime=='C2_WarmCold' & model=='LogisticRegression'")["pr_auc"].iloc[0]
) else "LogisticRegression"
print(f"Mô hình tốt hơn theo PR-AUC (C2 Warm-Cold): {best_model_name}")

tau_high_lr = core.select_threshold_for_recall(y_all, res_setB["oof_c1"]["LogisticRegression"], min_recall=0.85)
tau_high_gb = core.select_threshold_for_recall(y_all, res_setB["oof_c1"]["GradientBoosting"], min_recall=0.85)
print(f"Ngưỡng chọn trên C1 OOF để đạt Recall >= 0.85: LR tau={tau_high_lr:.2f} | GB tau={tau_high_gb:.2f}")

# 4.1 Kiểm định chuyển giao ngưỡng từ C1 sang C2 và C3 (đo độ lạc quan chọn ngưỡng)
transfer_rows = []
sev_all = features_df["severity_label"].astype(str).values
for m, tau in [("LogisticRegression", tau_high_lr), ("GradientBoosting", tau_high_gb)]:
    for reg_name, yt, yp, sv in [
        ("C1_Pair_CV (tập chọn tau)", y_all, res_setB["oof_c1"][m], sev_all),
        ("C2_WarmCold (1 thuốc mới)", *res_setB["oof_c2"][m]),
        ("C3_ColdCold (2 thuốc mới, n=99)", *res_setB["oof_c3"][m]),
    ]:
        met = core.evaluate_binary_metrics(yt, yp, threshold=tau, severity_labels=sv)
        transfer_rows.append({
            "model": m, "regime": reg_name, "tau": round(tau, 2), "n": int(met["n"]),
            "recall": round(met["recall"], 3), "precision": round(met["precision"], 3),
            "fpr": round(met["fpr"], 3), "major_recall": round(met["major_recall"], 3),
        })
print("\\n=== KIỂM ĐỊNH CHUYỂN GIAO NGƯỠNG (C1 -> C2 -> C3) ===")
display(pd.DataFrame(transfer_rows))

# 4.2 CW11 — Kiểm toán phân nhóm ĐỘC LẬP với feature đầu vào:
# (a) Mức độ DDInter (Major, Moderate, Minor, Unknown-PU, None)
# (b) Chương WHO ATC bậc 1 (atc_code[0], KHÔNG nằm trong 123 đặc trưng đầu vào)
atc_by_id = dict(zip(drugs_df["drug_id"].astype(int), drugs_df["atc_code"].astype(str).str[0]))
atc1 = features_df["drug_id_1"].astype(int).map(atc_by_id)
atc2 = features_df["drug_id_2"].astype(int).map(atc_by_id)
atc_labels = {
    "B": "ATC B — Huyết học / Chống đông (dương tính)",
    "C": "ATC C — Tim mạch (dương tính)",
    "J": "ATC J — Kháng sinh / Kháng nấm (dương tính)",
    "M": "ATC M — Cơ-xương-khớp / NSAID (dương tính)",
    "N": "ATC N — Thần kinh / Giảm đau (dương tính)",
    "A": "ATC A — Tiêu hóa / PPI (dương tính)",
    "R": "ATC R — Hô hấp / Kháng histamin (dương tính)",
}

audit_rows = []
for m, tau in [("LogisticRegression", tau_high_lr), ("GradientBoosting", tau_high_gb)]:
    p = res_setB["oof_c1"][m]
    # Nhóm theo mức độ DDInter (hoàn toàn độc lập feature)
    for grp_name, mask, is_neg in [
        ("DDInter: Major", features_df["severity_label"] == "Major", False),
        ("DDInter: Moderate", features_df["severity_label"] == "Moderate", False),
        ("DDInter âm: Minor", features_df["severity_label"] == "Minor", True),
        ("DDInter âm: Unknown (PU)", features_df["severity_label"] == "Unknown", True),
        ("DDInter âm: None", features_df["severity_label"] == "None", True),
    ]:
        sub_p = p[mask.values]
        metric_name = "FPR (báo giả)" if is_neg else "Recall (bắt đúng)"
        audit_rows.append({
            "model": m, "subgroup_independent": grp_name, "n": int(mask.sum()),
            "metric": metric_name, "value": round(float((sub_p >= tau).mean()), 3),
            "mean_prob": round(float(sub_p.mean()), 3),
        })
    # Nhóm theo chương WHO ATC bậc 1 trên các cặp dương tính
    for code, label in atc_labels.items():
        mask = (features_df["has_ddi"] == 1) & ((atc1 == code) | (atc2 == code))
        sub_p = p[mask.values]
        audit_rows.append({
            "model": m, "subgroup_independent": label, "n": int(mask.sum()),
            "metric": "Recall (bắt đúng)", "value": round(float((sub_p >= tau).mean()), 3),
            "mean_prob": round(float(sub_p.mean()), 3),
        })

print("\\n=== CW11 — KIỂM TOÁN PHÂN NHÓM ĐỘC LẬP FEATURE (DDInter Severity & WHO ATC, C1 OOF) ===")
display(pd.DataFrame(audit_rows))

# Ghi chú chẩn đoán phụ (minh bạch nguồn gốc mechanism_summary để tránh rò rỉ vòng tròn)
pk_derived_mask = (features_df["has_ddi"] == 1) & (features_df["mechanism_summary"].fillna("").str.contains("PK"))
pd_derived_mask = (features_df["has_ddi"] == 1) & (features_df["mechanism_summary"].fillna("") == "PD/Other")
p_gb = res_setB["oof_c1"]["GradientBoosting"]
print(
    "\\n[Chẩn đoán phụ — KHÔNG dùng làm kiểm toán độc lập]: "
    f"Trên lát cắt suy từ thuộc tính PK bảng Drugs (mechanism_summary chứa 'PK', n={int(pk_derived_mask.sum())}), "
    f"GB Recall={float((p_gb[pk_derived_mask.values] >= tau_high_gb).mean()):.3f} vs nhóm 'PD/Other' (n={int(pd_derived_mask.sum())}): "
    f"{float((p_gb[pd_derived_mask.values] >= tau_high_gb).mean()):.3f}. "
    "Lưu ý cột này tổng hợp từ chính feature đầu vào (không lấy từ DDInter; vd. simvastatin + amlodipine là Major CYP3A4 nhưng bị gắn 'PD/Other' vì amlodipine có cyp3a4_inhibitor=0)."
)
            """
        ),
        md(
            """
## 5. Đối đầu Trực tiếp Mức 1 vs Mức 2 & Kiểm thử Đối chứng Cùng nhóm
1. **Seed-Rule Blindfold (nhấn mạnh giá trị thực của ML ở C2/C3):**
   - Kho luật Mức 1 chỉ nạp **3 cặp hạt giống Câu 5** (Mức 1 đạt 100% trên 3 cặp này nhưng **Recall = 0%** trên 558 cặp ngoài luật).
   - **Lưu ý phương pháp:** Trong chế độ `C1 OOF`, mô hình ML được huấn luyện trên ~449 cặp gắn nhãn DDInter mỗi fold (gồm cả 3 cặp hạt giống trong 4/5 fold), nên so sánh 3 luật vs ~449 nhãn chỉ minh họa khả năng **bổ khuyết kho luật chưa đầy đủ**. Bằng chứng thuyết phục nhất cho giá trị tổng quát hóa của ML so với kho luật tĩnh là chế độ **`C2 Warm-Cold` (1 thuốc hoàn toàn mới)** và **`C3 Cold-Cold` (2 thuốc hoàn toàn mới)** được trình bày song song ngay trong bảng dưới.
2. **Kiểm thử các cặp đối chứng cùng nhóm (dự báo ngoài fold C1):** So sánh các cặp dương tính với các cặp chưa ghi nhận Major/Moderate (`DDInter = Unknown`, lưu ý bản chất Positive–Unlabeled — gồm cả trường hợp đặc biệt `enalapril + lisinopril` kép 2 ACEi).
            """
        ),
        code(
            """
# 5.1 Seed-Rule Blindfold: Level 1 (3 luật Câu 5) vs Level 2 (C1 ngoài luật, C2 Warm-Cold, C3 Cold-Cold)
seed_set = {frozenset({r["drug_name_1"], r["drug_name_2"]}) for _, r in rules_df.iterrows()}
is_seed = features_df.apply(lambda r: frozenset({r["drug_name_1"], r["drug_name_2"]}) in seed_set, axis=1).values

unseen_mask = ~is_seed
y_unseen = features_df.loc[unseen_mask, "has_ddi"].astype(int).values
sev_unseen = features_df.loc[unseen_mask, "severity_label"].astype(str).values

blindfold_rows = [
    {"slice": "3 cặp trong luật Câu 5", "system": "Mức 1 (SQL Rules)", "n": 3, "recall": 1.0, "precision": 1.0, "f1": 1.0, "major_recall": 1.0},
    {"slice": "558 cặp ngoài luật (C1)", "system": "Mức 1 (SQL Rules)", "n": 558, "recall": 0.0, "precision": 0.0, "f1": 0.0, "major_recall": 0.0},
]
for m, tau in [("LogisticRegression", tau_high_lr), ("GradientBoosting", tau_high_gb)]:
    p_unseen = res_setB["oof_c1"][m][unseen_mask]
    met = core.evaluate_binary_metrics(y_unseen, p_unseen, threshold=tau, severity_labels=sev_unseen)
    blindfold_rows.append({
        "slice": "558 cặp ngoài luật (C1)",
        "system": f"Mức 2 ({m}, tau={tau:.2f})",
        "n": int(met["n"]),
        "recall": round(met["recall"], 3),
        "precision": round(met["precision"], 3),
        "f1": round(met["f1"], 3),
        "major_recall": round(met["major_recall"], 3),
    })

# Bổ sung kết quả C2 Warm-Cold và C3 Cold-Cold (giá trị tổng quát hóa thật của ML với thuốc mới)
for reg_label, oof_dict in [
    ("C2 Warm-Cold (1 thuốc mới)", res_setB["oof_c2"]),
    ("C3 Cold-Cold (2 thuốc mới)", res_setB["oof_c3"]),
]:
    for m, tau in [("LogisticRegression", tau_high_lr), ("GradientBoosting", tau_high_gb)]:
        yt, yp, sv = oof_dict[m]
        met = core.evaluate_binary_metrics(yt, yp, threshold=tau, severity_labels=sv)
        blindfold_rows.append({
            "slice": reg_label,
            "system": f"Mức 2 ({m}, tau={tau:.2f})",
            "n": int(met["n"]),
            "recall": round(met["recall"], 3),
            "precision": round(met["precision"], 3),
            "f1": round(met["f1"], 3),
            "major_recall": round(met["major_recall"], 3),
        })

blindfold_df = pd.DataFrame(blindfold_rows)
print("=== SO SÁNH SEED-RULE BLINDFOLD & TỔNG QUÁT HÓA THUỐC MỚI (C1 / C2 / C3) ===")
display(blindfold_df)

# Biểu đồ trực quan: Mức 1 (0% ngoài luật) vs Mức 2 GB trên C1 ngoài luật, C2 Warm-Cold & C3 Cold-Cold
plot_rows = [
    ("Mức 1 (3 luật)\\n558 cặp ngoài luật", blindfold_df.query("slice=='558 cặp ngoài luật (C1)' & system=='Mức 1 (SQL Rules)'").iloc[0]),
    (f"Mức 2 LR (tau={tau_high_lr:.2f})\\n558 cặp ngoài luật (C1)", blindfold_df.query("slice=='558 cặp ngoài luật (C1)' & system.str.contains('Logistic')").iloc[0]),
    (f"Mức 2 GB (tau={tau_high_gb:.2f})\\n558 cặp ngoài luật (C1)", blindfold_df.query("slice=='558 cặp ngoài luật (C1)' & system.str.contains('Gradient')").iloc[0]),
    (f"Mức 2 GB (tau={tau_high_gb:.2f})\\nC2 Warm-Cold (1 thuốc mới)", blindfold_df.query("slice=='C2 Warm-Cold (1 thuốc mới)' & system.str.contains('Gradient')").iloc[0]),
    (f"Mức 2 GB (tau={tau_high_gb:.2f})\\nC3 Cold-Cold (2 thuốc mới)", blindfold_df.query("slice=='C3 Cold-Cold (2 thuốc mới)' & system.str.contains('Gradient')").iloc[0]),
]
plot_df = pd.DataFrame({k: v[["recall", "precision", "f1", "major_recall"]] for k, v in plot_rows}).T.astype(float)
ax = plot_df.plot(kind="bar", figsize=(11.2, 4.6), colormap="Set2", edgecolor="#333", linewidth=0.6)
ax.set_title("Mức 1 (Điểm mù 0% ngoài luật) vs Mức 2 ML trên C1 ngoài luật & Thuốc hoàn toàn mới (C2, C3)")
ax.set_ylabel("Điểm số (0–1)")
ax.set_ylim(0, 1.10)
ax.set_xticklabels(ax.get_xticklabels(), rotation=10, ha="right")
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()

# 5.2 Kiểm thử các cặp đối chứng cùng nhóm (dùng dự báo ngoài fold C1 để tránh lạc quan in-sample)
check_pairs = [
    ("warfarin", "ibuprofen", "Dương tính (Seed)"),
    ("warfarin", "naproxen", "Dương tính (Ngoài luật)"),
    ("enalapril", "spironolactone", "Dương tính (Seed)"),
    ("enalapril", "ibuprofen", "Dương tính (CW10 bỏ sót!)"),
    ("spironolactone", "ibuprofen", "Dương tính (CW10 bỏ sót!)"),
    ("simvastatin", "clarithromycin", "Dương tính (Seed)"),
    ("atorvastatin", "erythromycin", "Dương tính (Ngoài luật)"),
    ("omeprazole", "clopidogrel", "Dương tính PK CYP2C19"),
    ("pantoprazole", "clopidogrel", "Lưu ý: DDInter=Moderate (lâm sàng thường chọn thay omeprazole)"),
    ("enalapril", "lisinopril", "Lưu ý PU: Kép 2 ACEi có nguy cơ tăng K+ nhưng DDInter=Unknown"),
    ("pravastatin", "azithromycin", "Chưa ghi nhận Major/Moderate (DDInter=Unknown, cùng nhóm Statin+Macrolide)"),
    ("paracetamol", "enalapril", "Chưa ghi nhận Major/Moderate (DDInter=Unknown, vs NSAID+ACEi)"),
    ("paracetamol", "ibuprofen", "Chưa ghi nhận Major/Moderate (DDInter=Unknown, giảm đau)"),
    ("cetirizine", "simvastatin", "Chưa ghi nhận Major/Moderate (DDInter=Unknown, ngoại trú)"),
]

ctrl_rows = []
for a, b, note in check_pairs:
    mask = ((features_df["drug_name_1"] == a) & (features_df["drug_name_2"] == b)) | (
        (features_df["drug_name_1"] == b) & (features_df["drug_name_2"] == a)
    )
    i = features_df.index[mask][0]
    row = features_df.loc[i]
    ctrl_rows.append({
        "pair": f"{a} + {b}",
        "role": note,
        "ddinter_level": row["severity_label"],
        "has_ddi": int(row["has_ddi"]),
        "P_LR_oof": round(float(res_setB["oof_c1"]["LogisticRegression"][i]), 3),
        "P_GB_oof": round(float(res_setB["oof_c1"]["GradientBoosting"][i]), 3),
    })

print("\\n=== KIỂM THỬ CÁC CẶP ĐỐI CHỨNG CÙNG NHÓM (DỰ BÁO NGOÀI FOLD C1) ===")
pd.DataFrame(ctrl_rows)
            """
        ),
        md(
            """
## 6. Giải thích Mô hình (xAI) & Lưu ý Đa cộng tuyến trên Cỡ mẫu 34 Thuốc
- **Trong giáo trình:** Trọng số chuẩn hóa `coef_[0]` của `LogisticRegression` (Bài 2 CW4 tr. 44; Bài 3 CW13 tr. 59).
- **Mở rộng ngoài giáo trình:** **SHAP `TreeExplainer`** cho `GradientBoostingClassifier` — giải thích cả mức toàn cục lẫn cục bộ (top-3 thuộc tính dược lý đẩy xác suất của từng cặp thuốc).
- **Thận trọng khi diễn giải xAI (Đa cộng tuyến & Nhãn PU):**
  1. **Đa cộng tuyến cao trong 123 đặc trưng Tập B trên 34 thuốc:** Vì `sum = max + min`, `abs_diff = max - min` và một số thuộc tính chỉ xuất hiện ở 1 hoạt chất, Tập B có **3 cột hằng số (= 0)** (`cyp3a4_inducer_min`, `cyp2c9_inducer_min`, `pd_both_lower_k`), nhiều cặp cột trùng giá trị 100% (hạng ma trận thực `62/123`), nên trọng số LR và giá trị SHAP bị chia nhỏ giữa các biến tương quan cao; ở cỡ mẫu 34 thuốc, một số biến chênh lệch như `cns_depression_risk_abs_diff` có thể đóng vai trò biến đại diện gián tiếp (proxy) cho các thuốc ít tương tác như `cetirizine` thay vì cơ chế sinh học trực tiếp.
  2. **Hiện tượng đảo dấu `pk_cyp2c9_ind_sub` ở Logistic Regression:** Trọng số chuẩn hóa âm (~`-0.18`) là hệ quả của **nhãn Positive–Unlabeled** — `carbamazepine` là chất cảm ứng CYP2C9 duy nhất trong 34 thuốc, và 5/6 cặp cơ chất CYP2C9 + `carbamazepine` (`ibuprofen`, `naproxen`, `celecoxib`, `losartan`, `rosuvastatin`) mang nhãn `Unknown` (`has_ddi = 0`) trong DDInter, chỉ có `warfarin + carbamazepine` là `Moderate` (`1`).
            """
        ),
        code(
            """
lr_final = res_setB["final_models"]["LogisticRegression"]
gb_final = res_setB["final_models"]["GradientBoosting"]
X_full = features_df[core.FEATURE_SET_B_COLS].astype(float)
X_setA = features_df[core.FEATURE_SET_A_COLS].astype(float)

# Chẩn đoán nhanh đa cộng tuyến & nguyên nhân đảo dấu pk_cyp2c9_ind_sub
const_cols = [c for c in core.FEATURE_SET_B_COLS if X_full[c].nunique() <= 1]
rank_a = int(np.linalg.matrix_rank(X_setA.values))
rank_b = int(np.linalg.matrix_rank(X_full.values))
cyp2c9_ind_rows = features_df[features_df["pk_cyp2c9_ind_sub"] > 0]
print(f"Cột hằng số (=0) trong Tập B ({len(const_cols)}): {const_cols}")
print(f"Hạng ma trận đặc trưng: Tập A = {rank_a}/{X_setA.shape[1]} | Tập B = {rank_b}/{X_full.shape[1]}")
print(
    f"Kiểm chứng PU trên pk_cyp2c9_ind_sub > 0: chỉ {int(cyp2c9_ind_rows['has_ddi'].sum())}/{len(cyp2c9_ind_rows)} cặp có has_ddi=1 "
    f"({cyp2c9_ind_rows['severity_label'].value_counts().to_dict()}) -> giải thích trọng số âm ở LR."
)

# 6.1 Top hệ số Logistic Regression (theo Lesson 2 CW4 / Lesson 3 CW13)
coefs = pd.Series(lr_final.named_steps["clf"].coef_[0], index=core.FEATURE_SET_B_COLS)
top_coef = pd.concat([coefs.nlargest(8), coefs.nsmallest(8)]).sort_values()

fig, ax = plt.subplots(figsize=(9.5, 5.2))
bar_colors = ["#c0392b" if v > 0 else "#2980b9" for v in top_coef.values]
ax.barh(top_coef.index, top_coef.values, color=bar_colors, edgecolor="#333", linewidth=0.5)
ax.axvline(0, color="black", lw=0.8)
ax.set_title("Logistic Regression — Top Hệ số Chuẩn hóa (Đỏ: Tăng nguy cơ DDI | Xanh: Giảm nguy cơ)")
ax.set_xlabel("Trọng số coef_ (trên đặc trưng đã chuẩn hóa StandardScaler)")
ax.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.show()

# 6.2 SHAP TreeExplainer cho GradientBoostingClassifier (mở rộng ngoài giáo trình)
import shap

gb_clf = gb_final.named_steps["clf"]
X_gb_imp = pd.DataFrame(
    gb_final.named_steps["imputer"].transform(X_full),
    columns=core.FEATURE_SET_B_COLS,
)
explainer = shap.TreeExplainer(gb_clf)
shap_values = explainer.shap_values(X_gb_imp)
if isinstance(shap_values, list):
    shap_values = shap_values[1]

mean_abs_shap = pd.Series(np.abs(shap_values).mean(axis=0), index=core.FEATURE_SET_B_COLS).sort_values(ascending=False)
top15_shap = mean_abs_shap.head(15).sort_values()

fig, ax = plt.subplots(figsize=(9.5, 5.0))
ax.barh(top15_shap.index, top15_shap.values, color="#e67e22", edgecolor="#333", linewidth=0.5)
ax.set_title("Gradient Boosting — Top 15 Đặc trưng Dược lý Quan trọng Nhất (SHAP Mean |Value|)")
ax.set_xlabel("Đóng góp tuyệt đối trung bình vào log-odds DDI")
ax.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.show()

def shap_explain_row(x_row: pd.DataFrame, top_k: int = 3):
    xr = pd.DataFrame(gb_final.named_steps["imputer"].transform(x_row), columns=core.FEATURE_SET_B_COLS)
    sv = explainer.shap_values(xr)
    if isinstance(sv, list):
        sv = sv[1]
    vals = sv[0]
    order = np.argsort(np.abs(vals))[::-1][:top_k]
    return [(core.FEATURE_SET_B_COLS[k], round(float(vals[k]), 3)) for k in order]

print("Ví dụ giải thích SHAP cục bộ (hiển thị song song P_final in-sample và P_OOF C1):")
for a, b in [("enalapril", "ibuprofen"), ("warfarin", "naproxen"), ("pravastatin", "azithromycin")]:
    mask = ((features_df["drug_name_1"] == a) & (features_df["drug_name_2"] == b)) | (
        (features_df["drug_name_1"] == b) & (features_df["drug_name_2"] == a)
    )
    i = features_df.index[mask][0]
    xr = X_full.iloc[[i]]
    prob_in = float(gb_final.predict_proba(xr)[0, 1])
    prob_oof = float(res_setB["oof_c1"]["GradientBoosting"][i])
    print(f"  {a} + {b}: P_final(in-sample)={prob_in:.1%} | P_OOF(C1)={prob_oof:.1%} | SHAP top-3: {shap_explain_row(xr)}")
            """
        ),
        md(
            """
## 7. Demo Kiến trúc Lai 2 Tầng `kiem_tra_ddi_hybrid(don)` & Nhật ký Kiểm toán
Mô phỏng đầy đủ luồng sản phẩm nghiên cứu trên 5 kịch bản:
1. Đơn mẫu **Classwork 10** (đã bỏ `metformin`): `["enalapril", "spironolactone", "ibuprofen"]`
2. Cặp ngoài luật cùng nhóm với cặp hạt giống: `["warfarin", "naproxen"]`
3. Cặp đảo ngược thứ tự + tên biệt dược: `["Advil", "Coumadin"]`
4. Cặp chưa ghi nhận Major/Moderate cùng nhóm: `["pravastatin", "azithromycin"]`
5. Kịch bản **an toàn biên** có thuốc chưa có trong CSDL: `["warfarin", "thuoc_la_xyz"]` → trả về **`Unknown_Drug`**, tuyệt đối không báo "An toàn"!

> **Minh bạch In-Sample vs OOF khi Demo:** Mô hình triển khai `active_model` (`gb_final`) được huấn luyện trên toàn bộ 561 cặp nên có độ khớp in-sample rất cao (`ROC-AUC ≈ 0.993`). Để tránh nhầm lẫn độ khớp trên tập huấn luyện với khả năng tổng quát hóa ngoài mẫu, với mọi cặp nằm trong tập 561 cặp, output dưới đây hiển thị **song song xác suất ngoài fold `P_OOF(C1)`** (và tầng cảnh báo OOF tương ứng) ngay bên cạnh `P_deploy(in-sample)`.
            """
        ),
        code(
            """
active_model = gb_final if best_model_name == "GradientBoosting" else lr_final
active_tau_high = tau_high_gb if best_model_name == "GradientBoosting" else tau_high_lr
active_tau_low = max(0.15, round(active_tau_high * 0.55, 2))
active_explainer = shap_explain_row if best_model_name == "GradientBoosting" else None
active_version = f"{best_model_name}_SetB_v1"

in_sample_probs = active_model.predict_proba(X_full)[:, 1]
in_sample_auc = roc_auc_score(y_all, in_sample_probs)
print(
    f"Cấu hình Tầng 2 ML: {active_version} | tau_low={active_tau_low:.2f} | tau_high={active_tau_high:.2f} "
    f"| (Lưu ý: in-sample ROC-AUC={in_sample_auc:.3f} trên 561 cặp train)\\n"
)

# Bảng tra cứu xác suất OOF C1 & nhãn DDInter để đối chiếu minh bạch khi demo
oof_c1_lookup = {
    frozenset({str(r["drug_name_1"]), str(r["drug_name_2"])}): (
        float(res_setB["oof_c1"][best_model_name][idx]),
        str(r["severity_label"]),
    )
    for idx, r in features_df.iterrows()
}

def _tier_label(prob: float, t_low: float, t_high: float) -> str:
    if prob >= t_high:
        return "TIER2_HIGH"
    if prob >= t_low:
        return "TIER3_MONITOR"
    return "LOW_RISK"

scenarios = [
    ("Kịch bản 1 — Đơn CW10 (bỏ metformin)", ["enalapril", "spironolactone", "ibuprofen"]),
    ("Kịch bản 2 — Cặp ngoài luật", ["warfarin", "naproxen"]),
    ("Kịch bản 3 — Đảo thứ tự + biệt dược", ["Advil", "Coumadin"]),
    ("Kịch bản 4 — Chưa ghi nhận Major/Moderate cùng nhóm", ["pravastatin", "azithromycin"]),
    ("Kịch bản 5 — Thuốc ngoài CSDL (an toàn biên)", ["warfarin", "thuoc_la_xyz"]),
]

all_logs = []
for title, don in scenarios:
    out = core.kiem_tra_ddi_hybrid(
        don=don,
        rules_df=rules_df,
        drugs_df=drugs_df,
        aliases_df=aliases_df,
        model=active_model,
        feature_cols=core.FEATURE_SET_B_COLS,
        model_version=active_version,
        tau_low=active_tau_low,
        tau_high=active_tau_high,
        explainer_fn=active_explainer,
    )
    print(f"=== {title}: {don} ===")
    for r in out["results"]:
        p_txt = f"{r['ml_probability']:.1%}" if r["ml_probability"] is not None else "—"
        oof_txt = ""
        if r["resolved_layer"] == "Level2_ML" and r["pair"] is not None:
            info = oof_c1_lookup.get(frozenset(r["pair"]))
            if info is not None:
                p_oof, sev_gt = info
                oof_txt = f" | P_OOF(C1)={p_oof:.1%} ({_tier_label(p_oof, active_tau_low, active_tau_high)}, DDInter={sev_gt})"
        drv = f" | Top-3: {r['top_drivers']}" if r["top_drivers"] else ""
        print(f"  [{r['resolved_layer']}] {r['input_pair']} -> {r['final_alert_level']} | P_in={p_txt}{oof_txt}{drv}")
        print(f"     -> {r['management_advice']}")
    all_logs.extend(out["audit_logs"])
    print()

print("KHUYẾN CÁO:", core.CLINICAL_DISCLAIMER)
print("\\n=== NHẬT KÝ KIỂM TOÁN (dbo.InteractionLogs format) ===")
pd.DataFrame(all_logs)[["input_drug_a", "input_drug_b", "resolved_layer", "final_alert_level", "ml_probability", "ml_model_version"]]
            """
        ),
        code(
            """
# Tùy chọn: Nếu đang kết nối SQL Server (mssql_local / mssql_remote, ds['engine'] != None), ghi audit logs trực tiếp vào dbo.InteractionLogs:
if ds["engine"] is not None:
    n_saved = core.save_audit_logs_to_sql(all_logs, ds["engine"])
    print(f"Đã ghi {n_saved} bản ghi kiểm toán vào dbo.InteractionLogs!")
    display(pd.read_sql(
        "SELECT TOP 10 log_id, input_drug_a, input_drug_b, resolved_layer, final_alert_level, ml_probability, queried_at "
        "FROM dbo.InteractionLogs ORDER BY log_id DESC",
        ds["engine"],
    ))
else:
    print("Đang ở chế độ snapshot ngoại tuyến — chạy trên GitHub Codespaces (hoặc mssql_local) để ghi thật vào dbo.InteractionLogs.")
            """
        ),
        md(
            """
## 8. Hàm Kiểm tra Nhanh Để Demo Khi Thuyết trình
Khi giảng viên đọc bất kỳ đơn thuốc nào (2–5 hoạt chất, kể cả tên biệt dược như `Advil`, `Coumadin`, `Panadol` hoặc thuốc lạ), chỉ cần sửa danh sách `don_demo` và chạy lại cell dưới. Hàm sẽ in **song song `P_in` (mô hình triển khai train 100%) và `P_OOF(C1)` (ngoài fold)** — lưu ý các cặp nhạy ngưỡng như `warfarin + omeprazole` hay `ibuprofen + omeprazole` có thể chênh lệch rõ giữa xác suất in-sample và OOF:
            """
        ),
        code(
            """
def kiem_tra_nhanh(don_thuoc):
    out = core.kiem_tra_ddi_hybrid(
        don=don_thuoc,
        rules_df=rules_df,
        drugs_df=drugs_df,
        aliases_df=aliases_df,
        model=active_model,
        feature_cols=core.FEATURE_SET_B_COLS,
        model_version=active_version,
        tau_low=active_tau_low,
        tau_high=active_tau_high,
        explainer_fn=active_explainer,
    )
    print(f"Đơn thuốc: {don_thuoc}")
    for r in out["results"]:
        p_txt = f"{r['ml_probability']:.1%}" if r["ml_probability"] is not None else "—"
        oof_txt = ""
        if r["resolved_layer"] == "Level2_ML" and r["pair"] is not None:
            info = oof_c1_lookup.get(frozenset(r["pair"]))
            if info is not None:
                p_oof, sev_gt = info
                oof_txt = f" | P_OOF(C1)={p_oof:.1%} ({_tier_label(p_oof, active_tau_low, active_tau_high)}, DDInter={sev_gt})"
        drv = f" | Top-3: {r['top_drivers']}" if r["top_drivers"] else ""
        print(f"  [{r['resolved_layer']}] {r['input_pair']} -> {r['final_alert_level']} | P_in={p_txt}{oof_txt}{drv}")
        print(f"     -> {r['management_advice']}")
    if ds["engine"] is not None:
        core.save_audit_logs_to_sql(out["audit_logs"], ds["engine"])
        print("  (Đã tự động lưu nhật ký vào dbo.InteractionLogs)")
    return out

# Sửa danh sách thuốc dưới đây để thử trực tiếp lúc thuyết trình:
kiem_tra_nhanh(["warfarin", "ibuprofen", "omeprazole"])
            """
        ),
    ]
    return nb


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate DDI_Hybrid_CDSS_Colab.ipynb.")
    parser.add_argument("--output", type=Path, default=DEFAULT_NB_PATH)
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    nb = build_notebook()
    nbf.validate(nb)
    nbf.write(nb, args.output)
    print(f"Notebook written & validated: {args.output} ({len(nb.cells)} cells)")


if __name__ == "__main__":
    main()
