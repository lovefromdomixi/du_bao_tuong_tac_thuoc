# DDI Hybrid CDSS — Dự báo Tương tác Thuốc (DDI) trên SQL Server 2022 & ML

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/lovefromdomixi/ddi-hybrid-cdss-ai?quickstart=1)

- **Mức 1 (Hệ luật xác định trên SQL Server):** Kế thừa **Câu 5 / Lesson 2 Classwork 10** (`frozenset`, bất biến thứ tự cặp thuốc), triển khai bằng ràng buộc chuẩn hóa `CHECK (drug_id_1 < drug_id_2)` và stored procedure `dbo.usp_CheckDDI_Level1`.
- **Mức 2 (Học máy tổng quát hóa trên Google Colab):** Kế thừa khung **Lesson 2 Classwork 6–11** (`LogisticRegression` vs `GradientBoostingClassifier`, `GridSearchCV`, `Calibration`, `DCA`, `Risk Stratification`, `Subgroup Audit`), mở rộng thêm **`PR-AUC`** và **`SHAP TreeExplainer`**.

> **Ranh giới phạm vi:** Đề tài chỉ giải quyết bài toán **tương tác thuốc – thuốc (DDI)** theo cặp (`kiem_tra_ddi_level1(don)` / `kiem_tra_ddi_hybrid(don)`).
---

## 1. Cấu trúc thư mục

```text
ddi_project/
├── .devcontainer/
│   ├── devcontainer.json                  # Cấu hình GitHub Codespaces (SQL Server 2022 + Python 3.12)
│   ├── docker-compose.yml                 # Chạy song song container app & mcr.microsoft.com/mssql/server:2022
│   └── init_codespace.sh                  # Tự cài thư viện & nạp 4 file SQL vào DDI_CDSS
├── data/
│   ├── drugs_catalog.csv                  # 34 thuốc ngoại trú + hồ sơ PK/PD (FDA/WHO ATC)
│   ├── drug_aliases.csv                   # 43 tên biệt dược / USAN / INN thường gặp
│   ├── drug_rules_ddi.csv                 # 3 luật hạt giống Câu 5 (Mức 1)
│   ├── ddi_labeled_pairs.csv              # 561 cặp không thứ tự gắn nhãn thực từ DDInter
│   └── vw_ddi_pair_features_snapshot.csv  # Snapshot 123 đặc trưng đối xứng khớp SQL View
├── sql/
│   ├── 01_schema.sql                      # Lược đồ 5 bảng (SQL Server 2019+/2022)
│   ├── 02_seed_data.sql                   # Dữ liệu khởi tạo (34 thuốc, 43 aliases, 3 luật, 561 cặp)
│   ├── 03_views_procs.sql                 # vw_DDI_Pair_Features, fn_GetPairFeatures, usp_CheckDDI_Level1
│   └── 04_verify_queries.sql              # Truy vấn kiểm tra nhanh trên SSMS
├── scripts/
│   ├── build_dataset.py                   # Script ETL tái lập từ 7 tệp ATC của DDInter
│   ├── generate_notebook.py               # Script sinh notebook chuẩn nbformat v4
│   └── init_sqlserver.py                  # Tự chờ SQL Server 2022 & chạy 4 file SQL (GO batches)
├── src/
│   └── ddi_core.py                        # Thư viện lõi (feature parity, C1/C2/C3, ML, Hybrid CDSS, SQL logger)
├── notebooks/
│   └── DDI_Hybrid_CDSS_Colab.ipynb        # Notebook đã thực thi đầy đủ bảng, biểu đồ & hàm demo nhanh
├── tests/
│   └── test_ddi_system.py                 # Kiểm thử tự động (phạm vi, parity, chống rò rỉ, Codespaces)
├── requirements.txt
└── README.md
```

---

## 2. Nguồn dữ liệu & Thống kê

- **Nhãn DDI thực tế:** 7 tệp ATC (`A, B, C, J, M, N, R`) từ cơ sở dữ liệu mở **DDInter** (Xiong et al., *Nucleic Acids Research*, 2022).
- **Thuộc tính dược lý PK/PD:** Đối chiếu **FDA Table of CYP/Transporter Substrates, Inhibitors, and Inducers**, **WHO ATC**, và DrugBank/DailyMed.
- **Quy mô:** **34 hoạt chất** → $\binom{34}{2} = \mathbf{561}$ cặp duy nhất (không có `metformin`):
  - `Major`: **59** | `Moderate`: **167** | `Minor`: **20** | `Unknown`: **291** | `None`: **24**
  - Nhãn nhị phân (`has_ddi = 1` nếu `Major`/`Moderate`): **226 / 561 (40,3%)**.
  - 3 cặp hạt giống Câu 5 đều được kiểm chứng là `Major` trong DDInter (`warfarin + ibuprofen`, `enalapril + spironolactone`, `simvastatin + clarithromycin`).

## 3. Khuyến cáo An toàn Lâm sàng
Nguyên mẫu chỉ phục vụ mục đích học tập và nghiên cứu **DDI theo cặp thuốc**; không bao gồm yếu tố cá thể hóa người bệnh (eGFR, chức năng gan, liều dùng, dị ứng, tương tác ≥ 3 thuốc) và **không thay thế** quyết định chuyên môn của bác sĩ/dược sĩ.
