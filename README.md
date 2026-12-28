# DDI Hybrid CDSS — Dự báo Tương tác Thuốc (DDI) trên SQL Server 2022 & ML

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/lovefromdomixi/ddi-hybrid-cdss-ai?quickstart=1)

Đồ án kết thúc học phần **AI & AI tạo sinh trong Public Health** (Trường Đại học Y tế Công cộng — HUPH), xây dựng hệ thống hỗ trợ ra quyết định lâm sàng **2 mức**:
- **Mức 1 (Hệ luật xác định trên SQL Server):** Kế thừa **Câu 5 / Lesson 2 Classwork 10** (`frozenset`, bất biến thứ tự cặp thuốc), triển khai bằng ràng buộc chuẩn hóa `CHECK (drug_id_1 < drug_id_2)` và stored procedure `dbo.usp_CheckDDI_Level1`.
- **Mức 2 (Học máy tổng quát hóa trên Google Colab):** Kế thừa khung **Lesson 2 Classwork 6–11** (`LogisticRegression` vs `GradientBoostingClassifier`, `GridSearchCV`, `Calibration`, `DCA`, `Risk Stratification`, `Subgroup Audit`), mở rộng thêm **`PR-AUC`** và **`SHAP TreeExplainer`**.

> **Ranh giới phạm vi:** Đề tài chỉ giải quyết bài toán **tương tác thuốc – thuốc (DDI)** theo cặp (`kiem_tra_ddi_level1(don)` / `kiem_tra_ddi_hybrid(don)`). Vế **chống chỉ định theo chức năng thận (`metformin` khi `eGFR < 30`)** thuộc phần phụ trách của thành viên khác nên được **loại trừ hoàn toàn** khỏi CSDL, dữ liệu huấn luyện và mã nguồn.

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

---

## 3. Kết quả Thực nghiệm Nổi bật (Từ Notebook đã chạy)

### 3.1. Feature Ablation: Tập A (104 đặc trưng gộp thuần) vs Tập B (123 đặc trưng + toán tử chéo PK/PD)

| Tập đặc trưng | Chế độ kiểm định | Mô hình | Số mẫu (n) | ROC-AUC | PR-AUC | Recall | Precision | F1 | Major Recall | Brier | O/E |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Set A (Profile) | C1 (Pair 5-Fold) | LogisticRegression | 561 | 0.846 | 0.811 | 0.633 | 0.781 | 0.699 | 0.763 | 0.153 | 1.011 |
| Set A (Profile) | C1 (Pair 5-Fold) | GradientBoosting | 561 | 0.916 | 0.884 | 0.730 | 0.851 | 0.786 | 0.881 | 0.111 | 1.030 |
| Set A (Profile) | C2 (Warm–Cold) | LogisticRegression | 924 | 0.748 | 0.704 | 0.615 | 0.636 | 0.625 | 0.688 | 0.214 | 0.947 |
| Set A (Profile) | C2 (Warm–Cold) | GradientBoosting | 924 | 0.876 | 0.839 | 0.694 | 0.814 | 0.749 | 0.812 | 0.134 | 1.008 |
| Set A (Profile) | C3 (Cold–Cold) | LogisticRegression | 99 | 0.656 | 0.721 | 0.535 | 0.575 | 0.554 | 0.545 | 0.282 | 1.004 |
| Set A (Profile) | C3 (Cold–Cold) | GradientBoosting | 99 | 0.799 | 0.820 | 0.558 | 0.800 | 0.658 | 0.636 | 0.172 | 1.145 |
| **Set B (Cross PK/PD)** | **C1 (Pair 5-Fold)** | LogisticRegression | 561 | 0.862 | 0.838 | 0.686 | 0.829 | 0.751 | 0.831 | 0.139 | 1.010 |
| **Set B (Cross PK/PD)** | **C1 (Pair 5-Fold)** | **GradientBoosting** | 561 | **0.917** | **0.893** | **0.761** | **0.901** | **0.825** | **0.898** | **0.107** | **1.025** |
| **Set B (Cross PK/PD)** | **C2 (Warm–Cold)** | LogisticRegression | 924 | 0.791 | 0.746 | 0.667 | 0.713 | 0.689 | 0.781 | 0.183 | 0.944 |
| **Set B (Cross PK/PD)** | **C2 (Warm–Cold)** | **GradientBoosting** | 924 | **0.896** | **0.854** | **0.724** | **0.810** | **0.765** | **0.875** | **0.123** | **1.016** |
| **Set B (Cross PK/PD)** | **C3 (Cold–Cold)** | LogisticRegression | 99 | 0.722 | 0.735 | 0.651 | 0.622 | 0.636 | 0.909 | 0.237 | 0.937 |
| **Set B (Cross PK/PD)** | **C3 (Cold–Cold)** | **GradientBoosting** | 99 | **0.844** | **0.843** | **0.651** | **0.903** | **0.757** | **0.909** | **0.152** | **1.148** |

### 3.2. Seed-Rule Blindfold: Mức 1 (3 luật Câu 5) vs Mức 2 (Ngưỡng ưu tiên Recall ≥ 0.85)

| Tập đánh giá | Hệ thống | Recall | Precision | F1 | Major Recall |
| :--- | :--- | :---: | :---: | :---: | :---: |
| 3 cặp trong luật Câu 5 | Mức 1 (SQL Rules) | 1.000 | 1.000 | 1.000 | 1.000 |
| **558 cặp ngoài luật** | Mức 1 (SQL Rules) | **0.000** | 0.000 | 0.000 | **0.000** |
| **558 cặp ngoài luật** | Mức 2 (LogisticRegression, τ=0.22) | **0.857** | 0.614 | 0.715 | **0.946** |
| **558 cặp ngoài luật** | Mức 2 (GradientBoosting, τ=0.28) | **0.852** | **0.736** | **0.790** | **0.946** |

> *Điểm sáng lâm sàng (Dự báo ngoài fold C1 — GB Set B):* Bắt đúng các cặp mà đơn mẫu CW10 bỏ sót (`enalapril + ibuprofen`: **96.5%**, `spironolactone + ibuprofen`: **70.7%**), cặp tương tự ngoài luật (`warfarin + naproxen`: **94.3%**, `atorvastatin + erythromycin`: **98.0%**, `omeprazole + clopidogrel`: **78.0%**), đồng thời giữ điểm thấp trên các cặp đối chứng âm tính cùng nhóm (`pravastatin + azithromycin`: **9.6%**, `paracetamol + enalapril`: **3.1%**, `cetirizine + simvastatin`: **14.5%**). *(Lưu ý hạn chế: `pantoprazole + clopidogrel` trong DDInter xếp `Moderate` nhưng mô hình chấm thấp **10.9%** vì pantoprazole không ức chế mạnh CYP2C19 — rất đáng nêu ở phần thảo luận sai số!)*

---

## 4. Hướng dẫn Chạy (Khuyên dùng: GitHub Codespaces — 0 cài đặt!)

### 4.1. Thuyết trình trên MỌI máy tính bằng GitHub Codespaces (SQL Server 2022 sống)
1. Mở repo trên trình duyệt rồi bấm nút **Open in GitHub Codespaces** ở đầu trang (hoặc truy cập trực tiếp `https://codespaces.new/lovefromdomixi/ddi-hybrid-cdss-ai?quickstart=1`).
2. Chờ ~2–3 phút lần đầu để Codespace tự:
   - Khởi động **Microsoft SQL Server 2022** thật (`mssql:1433`).
   - Cài thư viện Python & đăng ký kernel Jupyter.
   - Chạy tự động 4 file `01_schema.sql` → `02_seed_data.sql` → `03_views_procs.sql` → `04_verify_queries.sql` vào DB `DDI_CDSS`.
3. Mở [notebooks/DDI_Hybrid_CDSS_Colab.ipynb](notebooks/DDI_Hybrid_CDSS_Colab.ipynb) → bấm **Run All**:
   - Notebook tự nhận diện biến môi trường `DDI_DEFAULT_SOURCE=mssql_remote` → **đọc trực tiếp `dbo.vw_DDI_Pair_Features` và ghi thật nhật ký vào `dbo.InteractionLogs`** trên SQL Server 2022!
   - Dùng cell cuối (`kiem_tra_nhanh(["warfarin", "ibuprofen", "omeprazole"])`) để demo bất kỳ đơn thuốc nào lúc bảo vệ.
   - *(Ghi chú: Thông tin kết nối SQL nội bộ của container chỉ dùng để học tập/demo: host `mssql`, port `1433`, db `DDI_CDSS`, user `sa`.)*

### 4.2. Khởi tạo CSDL trên SQL Server cục bộ (`MSSQLSERVER` / SSMS)
1. Mở **SQL Server Configuration Manager** hoặc Services, khởi động dịch vụ `SQL Server (MSSQLSERVER)`.
2. Mở SSMS và bấm **Execute** lần lượt đúng 4 file (đã bật sẵn `CREATE DATABASE DDI_CDSS` và `USE DDI_CDSS`):
   1. `sql/01_schema.sql`
   2. `sql/02_seed_data.sql`
   3. `sql/03_views_procs.sql`
   4. `sql/04_verify_queries.sql` *(kiểm chứng 34 thuốc, 3 luật, 561 cặp, bất biến thứ tự & Audit Log)*

### 4.3. Mở & Chạy Notebook trên Google Colab (tùy chọn dự phòng)
1. Upload cả thư mục `ddi_project/` lên Google Drive (`/content/drive/MyDrive/ddi_project`) hoặc `/content/ddi_project`.
2. Mở `notebooks/DDI_Hybrid_CDSS_Colab.ipynb` bằng Google Colab.
3. Ở cell đầu tiên, bỏ comment `# !pip install -q shap sqlalchemy pymssql` và giữ `DATA_SOURCE = "snapshot"` (hoặc `"mssql_local"` nếu chạy Jupyter cục bộ trên Windows).
4. Chọn **Runtime → Run all**.

### 4.4. Tái lập Dữ liệu & Chạy Kiểm thử Tự động (Cục bộ)
```powershell
python scripts/build_dataset.py --cache-dir <thu_muc_cache_ngoai_du_an>
pytest -v
```

---

## 5. Khuyến cáo An toàn Lâm sàng
Nguyên mẫu chỉ phục vụ mục đích học tập và nghiên cứu **DDI theo cặp thuốc**; không bao gồm yếu tố cá thể hóa người bệnh (eGFR, chức năng gan, liều dùng, dị ứng, tương tác ≥ 3 thuốc) và **không thay thế** quyết định chuyên môn của bác sĩ/dược sĩ.
