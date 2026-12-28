# DDI Hybrid CDSS — Dự báo Tương tác Thuốc (DDI) trên SQL Server 2022 & ML

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/lovefromdomixi/du_bao_tuong_tac_thuoc?quickstart=1)

Đồ án học phần **AI & AI tạo sinh trong Public Health** (Trường Đại học Y tế Công cộng — HUPH), xây dựng nguyên mẫu hệ hỗ trợ ra quyết định lâm sàng lai 2 tầng (**Hybrid CDSS**) cho bài toán **Tương tác Thuốc – Thuốc (Drug–Drug Interaction, DDI)**:

- **Mức 1 — Hệ luật xác định trên SQL Server:** Kế thừa **Câu 5 / Lesson 2 Classwork 10** (`frozenset`, bất biến thứ tự cặp thuốc), triển khai với ràng buộc chuẩn hóa `CHECK (drug_id_1 < drug_id_2)`, bảng luật `dbo.DrugRules_DDI`, và stored procedure `dbo.usp_CheckDDI_Level1`.
- **Mức 2 — Học máy tổng quát hóa (Python / Google Colab):** Kế thừa khung **Lesson 2 Classwork 6–11** (`LogisticRegression` vs `GradientBoostingClassifier`, `GridSearchCV`, `Calibration`, `DCA`, `Subgroup Audit`), mở rộng **`PR-AUC`** và **`SHAP TreeExplainer`**, đánh giá chống rò rỉ đỉnh thuốc theo 3 chế độ **C1 / C2 (Warm–Cold) / C3 (Cold–Cold)**.

> **Ranh giới phạm vi:** Đề tài **chỉ** giải quyết bài toán **tương tác thuốc – thuốc (DDI)** theo cặp (`kiem_tra_ddi_level1(don)` / `kiem_tra_ddi_hybrid(don)`). Chống chỉ định theo chức năng thận của người bệnh (`metformin` khi `eGFR < 30`) được loại trừ hoàn toàn.

---

## 1. Kiến trúc Hybrid CDSS 2 tầng

```text
Đơn thuốc đầu vào (tên hoạt chất / biệt dược)
        │
        ▼
[1] Chuẩn hóa tên & biệt dược (dbo.Drugs + dbo.DrugAliases)
    Chuẩn hóa cặp bất biến thứ tự (drug_id_1 < drug_id_2) & khử trùng lặp
        │
        ├── Có thuốc ngoài CSDL ──► Unknown_Drug (UNKNOWN_DRUG — không kết luận an toàn)
        │
        ▼
[2] Tầng 1 — Hệ luật xác định (dbo.DrugRules_DDI / dbo.usp_CheckDDI_Level1)
        │
        ├── Khớp luật Mức 1 ──────► Level1_Rule (TIER1_MAJOR / TIER1_MODERATE / ...)
        │
        ▼ (Không có trong kho luật — điểm mù Mức 1)
[3] Tầng 2 — Dự báo Học máy ML (ml_enabled=True; nếu tắt -> ML_Disabled_Fallback / ML_DISABLED)
    Tính 123 đặc trưng PK/PD đối xứng (dbo.fn_GetPairFeatures <-> compute_pair_features)
    Chấm điểm P(DDI) + giải thích cục bộ (SHAP / hệ số chuẩn hóa)
        │
        ├── P >= tau_high ────────► Level2_ML (TIER2_HIGH — nghi ngờ nguy cơ cao)
        ├── tau_low <= P < tau_high► Level2_ML (TIER3_MONITOR — theo dõi bổ sung)
        └── P < tau_low ──────────► Level2_ML (LOW_RISK — dự đoán nguy cơ thấp)
        │
        ▼
[4] Nhật ký kiểm toán lâm sàng (dbo.InteractionLogs)
```

---

## 2. Cấu trúc thư mục

```text
du_bao_tuong_tac_thuoc/
├── .devcontainer/
│   ├── devcontainer.json                  # Cấu hình GitHub Codespaces (SQL Server 2022 + Python 3.12)
│   ├── docker-compose.yml                 # Chạy song song container app & mcr.microsoft.com/mssql/server:2022
│   └── init_codespace.sh                  # Tự cài thư viện, đăng ký Jupyter kernel & nạp 4 file SQL
├── data/
│   ├── drugs_catalog.csv                  # 34 thuốc ngoại trú + hồ sơ PK/PD (FDA/WHO ATC)
│   ├── drug_aliases.csv                   # 43 tên biệt dược / USAN / INN thường gặp
│   ├── drug_rules_ddi.csv                 # 3 luật hạt giống Câu 5 (Mức 1)
│   ├── ddi_labeled_pairs.csv              # 561 cặp không thứ tự gắn nhãn thực từ DDInter
│   └── vw_ddi_pair_features_snapshot.csv  # Snapshot 133 cột (10 metadata + 123 đặc trưng) khớp SQL View
├── sql/
│   ├── 01_schema.sql                      # Lược đồ 5 bảng (SQL Server 2019+/2022)
│   ├── 02_seed_data.sql                   # Dữ liệu khởi tạo (34 thuốc, 43 aliases, 3 luật, 561 cặp)
│   ├── 03_views_procs.sql                 # vw_DDI_Pair_Features, fn_GetPairFeatures, usp_CheckDDI_Level1
│   └── 04_verify_queries.sql              # Truy vấn kiểm tra nhanh trên SSMS
├── scripts/
│   ├── build_dataset.py                   # Script ETL tái lập dữ liệu từ 7 tệp ATC của DDInter
│   ├── generate_notebook.py               # Script sinh notebook chuẩn nbformat v4
│   └── init_sqlserver.py                  # Chờ SQL Server 2022, chạy 4 file SQL & kiểm chứng sau nạp
├── src/
│   └── ddi_core.py                        # Thư viện lõi (feature parity, C1/C2/C3, ML, Hybrid CDSS, SQL logger)
├── notebooks/
│   └── DDI_Hybrid_CDSS_Colab.ipynb        # Notebook đã thực thi đầy đủ bảng, biểu đồ & hàm demo nhanh
├── tests/
│   └── test_ddi_system.py                 # Kiểm thử tự động (phạm vi, parity, chống rò rỉ, Codespaces)
├── .gitattributes                         # Giữ nguyên chuẩn LF cho shell script khi clone trên Windows
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 3. Hướng dẫn Cài đặt & Chạy nhanh

### Cách 1 — Chạy nhanh cục bộ (Offline `snapshot` + `pytest`)

Không cần cài SQL Server để chạy kiểm thử và xem/chạy lại toàn bộ thực nghiệm ML:

```bash
git clone https://github.com/lovefromdomixi/du_bao_tuong_tac_thuoc.git
cd du_bao_tuong_tac_thuoc
pip install -r requirements.txt
pytest -v
```

Mở `notebooks/DDI_Hybrid_CDSS_Colab.ipynb` bằng Jupyter / VS Code (mặc định `DATA_SOURCE = "snapshot"` đọc từ `data/`).

### Cách 2 — Chạy trên GitHub Codespaces (SQL Server 2022 sống, 1-click)

1. Nhấn nút **Open in GitHub Codespaces** ở đầu trang.
2. Container tự động chạy `.devcontainer/init_codespace.sh` và `python scripts/init_sqlserver.py` để khởi tạo database `DDI_CDSS` trên SQL Server 2022.
3. Mở `notebooks/DDI_Hybrid_CDSS_Colab.ipynb` và chọn kernel **`Python 3 (DDI CDSS)`** — biến `DDI_DEFAULT_SOURCE=mssql_remote` được đặt sẵn để đọc trực tiếp từ `dbo.vw_DDI_Pair_Features` và ghi nhật ký thật vào `dbo.InteractionLogs`.

> **Lưu ý môi trường dev:** Mật khẩu mặc định `DdiCdss@2026!` trong `.devcontainer/docker-compose.yml` và `scripts/init_sqlserver.py` **chỉ dùng cho demo cục bộ/Codespaces**, không tái sử dụng cho máy chủ công khai. Nếu chạy Docker cục bộ trên Windows đang có sẵn SQL Server chiếm cổng `1433`, đổi mapping host trong `docker-compose.yml` (vd. `"14330:1433"`).

### Cách 3 — Chạy với SQL Server cục bộ (SSMS) hoặc Google Colab

**A. Khởi tạo SQL Server trên SSMS (SQL Server 2019+/2022):**
Mở và chạy lần lượt 4 tệp trong `sql/` theo đúng thứ tự:
1. `sql/01_schema.sql` — tạo CSDL `DDI_CDSS` và 5 bảng với ràng buộc `CHECK` / `FK`.
2. `sql/02_seed_data.sql` — nạp 34 thuốc, 43 aliases, 3 luật Mức 1 và 561 cặp nhãn DDInter.
3. `sql/03_views_procs.sql` — tạo `dbo.vw_DDI_Pair_Features`, `dbo.fn_GetPairFeatures` (hỗ trợ cả thuốc cold-start mới thêm vào `dbo.Drugs`) và `dbo.usp_CheckDDI_Level1`.
4. `sql/04_verify_queries.sql` — kiểm tra số dòng, tính đối xứng, alias và stored procedure.

*(Hoặc chạy tự động qua `pymssql`: `DB_HOST=localhost DB_PASS=<sa_password> python scripts/init_sqlserver.py`.)*

**B. 3 chế độ nạp dữ liệu trong Notebook (`DATA_SOURCE`):**

| Chế độ | Khi nào dùng | Yêu cầu / Biến môi trường |
| :--- | :--- | :--- |
| `snapshot` *(mặc định)* | Chạy offline cục bộ hoặc Google Colab | Chỉ cần thư mục `data/` trong repo |
| `mssql_local` | Jupyter trên Windows kết nối SQL Server local | Cài thêm `pip install pyodbc>=5.0` & **ODBC Driver 18 for SQL Server**; tùy chọn `DB_SERVER` (mặc định `localhost`), `DB_NAME` (`DDI_CDSS`) |
| `mssql_remote` | Codespaces hoặc Google Colab nối SQL Server qua TCP | Thiết lập env hoặc **Colab Secrets**: `DB_HOST`, `DB_PORT` (`1433`), `DB_NAME` (`DDI_CDSS`), `DB_USER`, `DB_PASS` |

**C. Tái lập dữ liệu & sinh lại notebook (tùy chọn):**

```bash
python scripts/build_dataset.py      # Tải 7 tệp ATC DDInter, sinh lại data/*.csv & sql/02_seed_data.sql
python scripts/generate_notebook.py  # Sinh lại notebooks/DDI_Hybrid_CDSS_Colab.ipynb
```

---

## 4. Nguồn dữ liệu & Thống kê

- **Nhãn DDI thực tế:** Trích xuất từ 7 tệp ATC (`A, B, C, J, M, N, R`) của cơ sở dữ liệu mở **DDInter** (Xiong et al., *Nucleic Acids Research*, 2022).
- **Hồ sơ dược lý PK/PD:** Đối chiếu **FDA Table of CYP/Transporter Substrates, Inhibitors, and Inducers**, **WHO ATC**, và DrugBank/DailyMed.
- **Quy mô:** **34 hoạt chất ngoại trú** → $\binom{34}{2} = \mathbf{561}$ cặp duy nhất (không có `metformin`):
  - `Major`: **59** | `Moderate`: **167** | `Minor`: **20** | `Unknown`: **291** | `None`: **24**
  - Nhãn nhị phân (`has_ddi = 1` nếu `Major`/`Moderate`): **226 / 561 (40,3%)**.
  - 3 cặp hạt giống Câu 5 đều được xác nhận `Major` trong DDInter (`warfarin + ibuprofen`, `enalapril + spironolactone`, `simvastatin + clarithromycin`).
  - **Train–Serve Parity:** 123 đặc trưng đối xứng trong `dbo.vw_DDI_Pair_Features` và `dbo.fn_GetPairFeatures` khớp tuyệt đối 100% (`74.613 / 74.613` ô) với `data/vw_ddi_pair_features_snapshot.csv` và `src/ddi_core.py::compute_pair_features()`.

---

## 5. Tóm tắt Kết quả Thực nghiệm (Tập B — 123 đặc trưng, 5-fold CV)

| Chế độ đánh giá | Cỡ mẫu (`n`) | Mô hình | ROC-AUC | PR-AUC | F1 (`t=0.5`) | Major Recall (`t=0.5`) | Brier |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **C1** (Pair CV — thuốc đã biết) | 561 | LogisticRegression | 0.862 | 0.838 | 0.751 | 0.831 | 0.139 |
| **C1** (Pair CV — thuốc đã biết) | 561 | **GradientBoosting** | **0.917** | **0.893** | **0.825** | **0.898** | **0.107** |
| **C2** (Warm–Cold — 1 thuốc mới)* | 924 | LogisticRegression | 0.791 | 0.746 | 0.689 | 0.781 | 0.183 |
| **C2** (Warm–Cold — 1 thuốc mới)* | 924 | **GradientBoosting** | **0.896** | **0.854** | **0.765** | **0.875** | **0.123** |
| **C3** (Cold–Cold — cả 2 thuốc mới)** | 99 | LogisticRegression | 0.722 | 0.735 | 0.636 | 0.909 | 0.237 |
| **C3** (Cold–Cold — cả 2 thuốc mới)** | 99 | **GradientBoosting** | **0.844** | **0.843** | **0.757** | **0.909** | **0.152** |

*\*C2 gồm 462 cặp khác fold được đánh giá 2 chiều (`n = 924`). \*\*C3 chỉ có `n = 99` cặp (11 cặp `Major`), độ dao động cao hơn C1/C2.*

- **Đối đầu Seed-Rule Blindfold (558 cặp ngoài 3 luật Câu 5):** Mức 1 có điểm mù tuyệt đối (**Recall = 0,0%** trên 558 cặp ngoài luật), trong khi Mức 2 (`GradientBoosting`, ngưỡng tối ưu `tau = 0.28` theo C1 OOF) đạt **Recall = 85,2%**, **Precision = 73,6%**, **F1 = 0,790** và **Major Recall = 94,6%** (và vẫn giữ năng lực tổng quát hóa trên thuốc mới ở C2/C3).
- Chi tiết biểu đồ ROC/PR, Ablation Tập A vs Tập B, Calibration (CW7), DCA (CW8), Subgroup Audit (CW11), SHAP và hàm demo trực tiếp `kiem_tra_nhanh(don_thuoc)` xem trong [`notebooks/DDI_Hybrid_CDSS_Colab.ipynb`](notebooks/DDI_Hybrid_CDSS_Colab.ipynb).

---

## 6. Giới hạn Nghiên cứu, Minh bạch Dữ liệu & Khuyến cáo Lâm sàng

- **Bản chất Positive–Unlabeled của DDInter:** Có **291 / 561 cặp (51,9%)** mang nhãn `Unknown` trong DDInter được gán `has_ddi = 0` khi huấn luyện phân loại nhị phân. Nhãn `0` mang nghĩa *"chưa có bằng chứng tương tác được ghi nhận trong DDInter"*, **không** đồng nghĩa an toàn tuyệt đối (ví dụ một số cặp trùng cơ chế như `enalapril + lisinopril` được xếp `Unknown`).
- **Quy mô mẫu & diễn giải đặc trưng:** Tập dữ liệu gồm 34 hoạt chất (`C3` chỉ có 99 cặp); các tổng hợp đối xứng (`sum`, `max`, `min`, `abs_diff`) có đa cộng tuyến tuyến tính (và 3 cột hằng số `0`), nên cần thận trọng khi diễn giải trọng số `coef_` và SHAP.
- **Minh bạch cột `mechanism_summary`:** Giá trị `PK`/`PD/Other`/`PK+PD` trong bảng nhãn được suy dẫn từ thuộc tính PK/PD của bảng `Drugs` (không phải nhãn cơ chế độc lập từ DDInter), vì vậy kiểm toán phân nhóm chính (CW11) trong notebook đánh giá trên các trục độc lập (`Major`/`Moderate`, nhóm dược lý, và so sánh C1/C2/C3).
- **Khuyến cáo An toàn Lâm sàng:** Nguyên mẫu chỉ phục vụ mục đích học tập và nghiên cứu **DDI theo cặp thuốc**; không bao gồm yếu tố cá thể hóa người bệnh (eGFR, chức năng gan, liều dùng, dị ứng, tương tác ≥ 3 thuốc) và **không thay thế** quyết định chuyên môn của bác sĩ/dược sĩ.
