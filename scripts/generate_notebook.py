"""Generate notebooks/DDI_Hybrid_CDSS_Colab.ipynb cleanly using nbformat v4."""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf

NB_PATH = Path(r"c:\Users\murak\Downloads\AI\ddi_project\notebooks\DDI_Hybrid_CDSS_Colab.ipynb")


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
- **Mặc định (`DATA_SOURCE = "snapshot"`):** Đọc bản xuất đồng nhất từ `dbo.vw_DDI_Pair_Features` (chạy ngay trên Colab mà không cần mở cổng mạng).
- **Cục bộ (`DATA_SOURCE = "mssql_local"`):** Kết nối trực tiếp tới SQL Server `MSSQLSERVER` trên Windows bằng `pyodbc` + `ODBC Driver 18`.
- **Tùy chọn từ Colab về SQL Server cục bộ (`DATA_SOURCE = "mssql_remote"`):** Qua TCP tunnel (vd. `ngrok`), lưu `DB_HOST`, `DB_PORT`, `DB_NAME`, `DB_USER`, `DB_PASS` trong **Colab Secrets** (biểu tượng chìa khóa).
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
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")
plt.rcParams["figure.dpi"] = 110
plt.rcParams["font.size"] = 10

# Tự động định vị thư mục gốc dự án (hoạt động trên cả Jupyter cục bộ và Colab)
CANDIDATES = [
    Path.cwd(),
    Path.cwd().parent,
    Path("/workspaces/ddi-hybrid-cdss-ai"),
    Path("/content/ddi_project"),
    Path("/content/drive/MyDrive/ddi_project"),
]
PROJECT_DIR = next((p for p in CANDIDATES if (p / "src" / "ddi_core.py").exists()), None)
if PROJECT_DIR is None:
    raise FileNotFoundError(
        "Không tìm thấy src/ddi_core.py. Trên Colab, hãy upload thư mục ddi_project/ vào /content/ddi_project."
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
- Toàn bộ 3 cặp hạt giống Câu 5 đều được giữ ở mức `Major` trong DDInter.
            """
        ),
        code(
            """
# Kiểm tra chất lượng dữ liệu (missing, trùng lặp, chuẩn hóa thứ tự drug_id_1 < drug_id_2)
print("Missing trong bảng Drugs:", int(drugs_df.isna().sum().sum()))
print("Missing trong bảng LabeledPairs (trừ mechanism_summary rỗng của cặp âm):",
      int(pairs_df.drop(columns=["mechanism_summary"]).isna().sum().sum()))
print("Mọi cặp đều chuẩn hóa drug_id_1 < drug_id_2:", bool((pairs_df["drug_id_1"] < pairs_df["drug_id_2"]).all()))

sev_counts = pairs_df["severity_label"].value_counts().reindex(
    ["Major", "Moderate", "Minor", "Unknown", "None"], fill_value=0
)
pos_rate = pairs_df["has_ddi"].mean()
print(f"\\nTỷ lệ dương tính nhị phân (Major + Moderate): {int(pairs_df['has_ddi'].sum())}/{len(pairs_df)} = {pos_rate:.1%}")

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
colors = ["#c0392b", "#e67e22", "#f1c40f", "#95a5a6", "#2ecc71"]
axes[0].bar(sev_counts.index, sev_counts.values, color=colors, edgecolor="#333", linewidth=0.6)
for i, v in enumerate(sev_counts.values):
    axes[0].text(i, v + 4, str(v), ha="center", fontweight="bold")
axes[0].set_title("Phân bố mức độ DDI trên 561 cặp (Nguồn: DDInter)")
axes[0].set_ylabel("Số lượng cặp thuốc")
axes[0].grid(axis="y", alpha=0.3)

class_counts = drugs_df["pharmacological_class"].value_counts().sort_values()
axes[1].barh(class_counts.index, class_counts.values, color="#3498db", edgecolor="#333", linewidth=0.5)
axes[1].set_title("Phân bố 34 thuốc theo nhóm dược lý")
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
- **Tập A (`FEATURE_SET_A_COLS`):** Gộp đối xứng thuần (`sum`, `max`, `min`, `abs_diff`) + nhóm dược lý.
- **Tập B (`FEATURE_SET_B_COLS`):** Tập A + các toán tử chéo PK/PD tổng quát (`pk_cyp3a4_inh_sub`, `pd_both_raise_k`, `pd_bleeding_prod`, ... — **không gắn tên thuốc**, tránh rò rỉ mục tiêu).

Và đánh giá trên **3 chế độ nghiêm ngặt**:
- **C1 (`StratifiedKFold`, 5 fold):** Dự đoán cặp bị thiếu giữa các thuốc đã biết.
- **C2 (`Warm–Cold`):** 1 thuốc đã thấy + **1 thuốc hoàn toàn mới** chưa có trong tập train.
- **C3 (`Cold–Cold`):** **Cả 2 thuốc hoàn toàn mới** (bài kiểm tra tổng quát hóa khắt khe nhất, không rò rỉ đỉnh thuốc!).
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
- **CW7 (Calibration):** Kiểm tra độ khớp giữa xác suất dự báo và tỷ lệ DDI thực tế (Brier score, O/E ratio, biểu đồ 5 nhóm phân vị).
- **CW8 (DCA — Net Benefit):** So sánh lợi ích ròng của LR và GB với 2 chiến lược cực đoan *Cảnh báo tất cả (Treat All)* và *Không cảnh báo (Treat None)*.
- **CW11 (Subgroup Audit):** Kiểm toán độ nhạy theo mức độ nghiêm trọng (`Major` vs `Moderate`) và theo nhóm thuốc/cơ chế PK–PD để đảm bảo chỉ số trung bình không che lấp điểm yếu cục bộ.
            """
        ),
        code(
            """
# Dùng dự báo ngoài fold C2 (Warm-Cold) để kiểm tra hiệu chuẩn & DCA khắt khe hơn
y_c2 = res_setB["oof_c2"]["LogisticRegression"][0]
p_lr_c2 = res_setB["oof_c2"]["LogisticRegression"][1]
p_gb_c2 = res_setB["oof_c2"]["GradientBoosting"][1]
s_c2 = res_setB["oof_c2"]["LogisticRegression"][2]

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

# Tối ưu ngưỡng phân loại ưu tiên độ nhạy (Recall >= 0.85) trên C1 OOF
best_model_name = "GradientBoosting" if (
    res_setB["summary"].query("regime=='C2_WarmCold' & model=='GradientBoosting'")["pr_auc"].iloc[0]
    >= res_setB["summary"].query("regime=='C2_WarmCold' & model=='LogisticRegression'")["pr_auc"].iloc[0]
) else "LogisticRegression"
print(f"Mô hình tốt hơn theo PR-AUC (C2 Warm-Cold): {best_model_name}")

tau_high_lr = core.select_threshold_for_recall(y_all, res_setB["oof_c1"]["LogisticRegression"], min_recall=0.85)
tau_high_gb = core.select_threshold_for_recall(y_all, res_setB["oof_c1"]["GradientBoosting"], min_recall=0.85)
print(f"Ngưỡng tối ưu đạt Recall >= 0.85 (C1 OOF): LR tau={tau_high_lr:.2f} | GB tau={tau_high_gb:.2f}")

# CW11: Kiểm toán theo mức độ (Major vs Moderate) & cơ chế (PK vs PD/Other)
audit_rows = []
for m in ["LogisticRegression", "GradientBoosting"]:
    p = res_setB["oof_c1"][m]
    tau = tau_high_lr if m == "LogisticRegression" else tau_high_gb
    for grp_name, mask in [
        ("Major", features_df["severity_label"] == "Major"),
        ("Moderate", features_df["severity_label"] == "Moderate"),
        ("Cơ chế có PK (inh/ind)", (features_df["has_ddi"] == 1) & (features_df["mechanism_summary"].str.contains("PK"))),
        ("Cơ chế PD/Khác", (features_df["has_ddi"] == 1) & (features_df["mechanism_summary"] == "PD/Other")),
        ("Cặp âm (Minor/Unknown/None)", features_df["has_ddi"] == 0),
    ]:
        sub_p = p[mask.values]
        if grp_name.startswith("Cặp âm"):
            rate_name, rate_val = "FPR (báo giả)", float((sub_p >= tau).mean())
        else:
            rate_name, rate_val = "Recall (bắt đúng)", float((sub_p >= tau).mean())
        audit_rows.append({"model": m, "subgroup": grp_name, "n": int(mask.sum()), "metric": rate_name, "value": round(rate_val, 3), "mean_prob": round(float(sub_p.mean()), 3)})

print("\\n=== CW11 — KIỂM TOÁN PHÂN NHÓM (C1 OOF, NGƯỠNG ƯU TIÊN RECALL >= 0.85) ===")
pd.DataFrame(audit_rows)
            """
        ),
        md(
            """
## 5. Đối đầu Trực tiếp Mức 1 vs Mức 2 & Kiểm thử Đối chứng Âm tính cùng nhóm
1. **Seed-Rule Blindfold:** Kho luật Mức 1 chỉ chứa 3 cặp hạt giống Câu 5; so sánh hiệu năng trên:
   - *(a)* 3 cặp trong luật (Mức 1 đạt 100%).
   - *(b)* **558 cặp ngoài luật** (Mức 1 có **Recall = 0%** — điểm mù tuyệt đối; Mức 2 thu hồi được phần lớn tương tác!).
2. **Intra-Class Negative Control Check:** Kiểm tra các cặp an toàn cùng nhóm (`pravastatin + azithromycin`, `paracetamol + enalapril`, `paracetamol + ibuprofen`, `cetirizine + simvastatin`) đối chiếu cặp dương tính tương ứng.
            """
        ),
        code(
            """
# 5.1 Seed-Rule Blindfold: Level 1 (3 luật Câu 5) vs Level 2 (LR, GB) trên 558 cặp ngoài luật
seed_set = {frozenset({r["drug_name_1"], r["drug_name_2"]}) for _, r in rules_df.iterrows()}
is_seed = features_df.apply(lambda r: frozenset({r["drug_name_1"], r["drug_name_2"]}) in seed_set, axis=1).values

unseen_mask = ~is_seed
y_unseen = features_df.loc[unseen_mask, "has_ddi"].astype(int).values
sev_unseen = features_df.loc[unseen_mask, "severity_label"].astype(str).values

blindfold_rows = [
    {"slice": "3 cặp trong luật Câu 5", "system": "Mức 1 (SQL Rules)", "recall": 1.0, "precision": 1.0, "f1": 1.0, "major_recall": 1.0},
    {"slice": "558 cặp ngoài luật", "system": "Mức 1 (SQL Rules)", "recall": 0.0, "precision": 0.0, "f1": 0.0, "major_recall": 0.0},
]
for m, tau in [("LogisticRegression", tau_high_lr), ("GradientBoosting", tau_high_gb)]:
    p_unseen = res_setB["oof_c1"][m][unseen_mask]
    met = core.evaluate_binary_metrics(y_unseen, p_unseen, threshold=tau, severity_labels=sev_unseen)
    blindfold_rows.append({
        "slice": "558 cặp ngoài luật",
        "system": f"Mức 2 ({m}, tau={tau:.2f})",
        "recall": round(met["recall"], 3),
        "precision": round(met["precision"], 3),
        "f1": round(met["f1"], 3),
        "major_recall": round(met["major_recall"], 3),
    })

blindfold_df = pd.DataFrame(blindfold_rows)
print("=== SO SÁNH SEED-RULE BLINDFOLD: MỨC 1 VS MỨC 2 ===")
display(blindfold_df)

# Biểu đồ trực quan trên 558 cặp ngoài luật
plot_df = blindfold_df[blindfold_df["slice"] == "558 cặp ngoài luật"].set_index("system")[["recall", "precision", "f1", "major_recall"]]
ax = plot_df.plot(kind="bar", figsize=(9.5, 4.2), colormap="Set2", edgecolor="#333", linewidth=0.6)
ax.set_title("Hiệu năng trên 558 cặp NGOÀI KHO LUẬT: Mức 1 (Điểm mù 0%) vs Mức 2 (ML)")
ax.set_ylabel("Điểm số (0–1)")
ax.set_ylim(0, 1.08)
ax.set_xticklabels(ax.get_xticklabels(), rotation=10, ha="right")
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()

# 5.2 Intra-class Negative Control Check (dùng dự báo ngoài fold C1 để không bị lạc quan quá mức!)
check_pairs = [
    ("warfarin", "ibuprofen", "Dương tính (Seed)"),
    ("warfarin", "naproxen", "Dương tính (Ngoài luật)"),
    ("enalapril", "spironolactone", "Dương tính (Seed)"),
    ("enalapril", "ibuprofen", "Dương tính (CW10 bỏ sót!)"),
    ("spironolactone", "ibuprofen", "Dương tính (CW10 bỏ sót!)"),
    ("simvastatin", "clarithromycin", "Dương tính (Seed)"),
    ("atorvastatin", "erythromycin", "Dương tính (Ngoài luật)"),
    ("omeprazole", "clopidogrel", "Dương tính PK CYP2C19"),
    ("pantoprazole", "clopidogrel", "Lưu ý DDInter=Moderate"),
    ("pravastatin", "azithromycin", "Đối chứng âm cùng nhóm Statin+Macrolide"),
    ("paracetamol", "enalapril", "Đối chứng âm vs NSAID+ACEi"),
    ("paracetamol", "ibuprofen", "Đối chứng âm giảm đau"),
    ("cetirizine", "simvastatin", "Đối chứng âm ngoại trú"),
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
## 6. Giải thích Mô hình (xAI)
- **Trong giáo trình:** Trọng số chuẩn hóa `coef_[0]` của `LogisticRegression` (Bài 2 CW4 tr. 44; Bài 3 CW13 tr. 59).
- **Mở rộng ngoài giáo trình:** **SHAP `TreeExplainer`** cho `GradientBoostingClassifier` — giải thích cả mức toàn cục lẫn cục bộ (top-3 thuộc tính dược lý đẩy xác suất của từng cặp thuốc).
            """
        ),
        code(
            """
lr_final = res_setB["final_models"]["LogisticRegression"]
gb_final = res_setB["final_models"]["GradientBoosting"]
X_full = features_df[core.FEATURE_SET_B_COLS].astype(float)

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

print("Ví dụ giải thích SHAP cục bộ (top-3 yếu tố đẩy nguy cơ DDI):")
for a, b in [("enalapril", "ibuprofen"), ("warfarin", "naproxen"), ("pravastatin", "azithromycin")]:
    mask = ((features_df["drug_name_1"] == a) & (features_df["drug_name_2"] == b)) | (
        (features_df["drug_name_1"] == b) & (features_df["drug_name_2"] == a)
    )
    i = features_df.index[mask][0]
    xr = X_full.iloc[[i]]
    prob = float(gb_final.predict_proba(xr)[0, 1])
    print(f"  {a} + {b}: P(DDI)={prob:.1%} | SHAP top-3: {shap_explain_row(xr)}")
            """
        ),
        md(
            """
## 7. Demo Kiến trúc Lai 2 Tầng `kiem_tra_ddi_hybrid(don)` & Nhật ký Kiểm toán
Mô phỏng đầy đủ luồng sản phẩm nghiên cứu trên 5 kịch bản:
1. Đơn mẫu **Classwork 10** (đã bỏ `metformin`): `["enalapril", "spironolactone", "ibuprofen"]`
2. Cặp ngoài luật cùng nhóm với cặp hạt giống: `["warfarin", "naproxen"]`
3. Cặp đảo ngược thứ tự + tên biệt dược: `["Advil", "Coumadin"]`
4. Cặp đối chứng âm tính an toàn: `["pravastatin", "azithromycin"]`
5. Kịch bản **an toàn biên** có thuốc chưa có trong CSDL: `["warfarin", "thuoc_la_xyz"]` → trả về **`Unknown_Drug`**, tuyệt đối không báo "An toàn"!
            """
        ),
        code(
            """
active_model = gb_final if best_model_name == "GradientBoosting" else lr_final
active_tau_high = tau_high_gb if best_model_name == "GradientBoosting" else tau_high_lr
active_tau_low = max(0.15, round(active_tau_high * 0.55, 2))
active_explainer = shap_explain_row if best_model_name == "GradientBoosting" else None
active_version = f"{best_model_name}_SetB_v1"

print(f"Cấu hình Tầng 2 ML: {active_version} | tau_low={active_tau_low:.2f} | tau_high={active_tau_high:.2f}\\n")

scenarios = [
    ("Kịch bản 1 — Đơn CW10 (bỏ metformin)", ["enalapril", "spironolactone", "ibuprofen"]),
    ("Kịch bản 2 — Cặp ngoài luật", ["warfarin", "naproxen"]),
    ("Kịch bản 3 — Đảo thứ tự + biệt dược", ["Advil", "Coumadin"]),
    ("Kịch bản 4 — Đối chứng âm tính cùng nhóm", ["pravastatin", "azithromycin"]),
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
        drv = f" | Top-3: {r['top_drivers']}" if r["top_drivers"] else ""
        print(f"  [{r['resolved_layer']}] {r['input_pair']} -> {r['final_alert_level']} | P={p_txt}{drv}")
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
Khi giảng viên đọc bất kỳ đơn thuốc nào (2–5 hoạt chất, kể cả tên biệt dược như `Advil`, `Coumadin`, `Panadol` hoặc thuốc lạ), chỉ cần sửa danh sách `don_demo` và chạy lại cell dưới:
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
        drv = f" | Top-3: {r['top_drivers']}" if r["top_drivers"] else ""
        print(f"  [{r['resolved_layer']}] {r['input_pair']} -> {r['final_alert_level']} | P={p_txt}{drv}")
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
    NB_PATH.parent.mkdir(parents=True, exist_ok=True)
    nb = build_notebook()
    nbf.validate(nb)
    nbf.write(nb, NB_PATH)
    print(f"Notebook written & validated: {NB_PATH} ({len(nb.cells)} cells)")


if __name__ == "__main__":
    main()
