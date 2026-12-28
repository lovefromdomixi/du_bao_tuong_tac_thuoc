"""Build reproducible 34-drug DDI dataset grounded in DDInter & FDA/WHO ATC.

Strict scope boundary:
    Pairwise Drug-Drug Interactions (DDI) ONLY.
    Renal contraindication rules (metformin / eGFR < 30) are intentionally excluded.

Outputs (inside <output-dir>):
    data/drugs_catalog.csv
    data/drug_aliases.csv
    data/drug_rules_ddi.csv
    data/ddi_labeled_pairs.csv
    data/vw_ddi_pair_features_snapshot.csv
    sql/02_seed_data.sql
"""

from __future__ import annotations

import argparse
import csv
import io
import itertools
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

ATC_LETTERS = ["A", "B", "C", "J", "M", "N", "R"]
DDINTER_BASE_URL = (
    "https://ddinter.scbdd.com/static/media/download/ddinter_downloads_code_{code}.csv"
)
SEVERITY_RANK = {"Major": 3, "Moderate": 2, "Minor": 1, "Unknown": 0}
DEFAULT_PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CACHE_DIR = DEFAULT_PROJECT_DIR / "data" / "raw_ddinter"

# ---------------------------------------------------------------------------
# 34 curated outpatient drugs (metformin intentionally excluded)
# Ordinal PK potency: 0=None, 1=Minor/Moderate, 2=Sensitive sub / Strong inh / Strong ind
# potassium_effect: -1 lowers K+, 0 neutral, +1 raises K+
# bleeding_risk_score: 0..3 | qt_prolongation_risk: 0..2 | nephrotoxicity_risk: 0..2
# ---------------------------------------------------------------------------
DRUG_COLUMNS = [
    "drug_id",
    "generic_name",
    "ddinter_name",
    "atc_code",
    "pharmacological_class",
    "primary_excretion_route",
    "cyp3a4_substrate",
    "cyp3a4_inhibitor",
    "cyp3a4_inducer",
    "cyp2c9_substrate",
    "cyp2c9_inhibitor",
    "cyp2c9_inducer",
    "cyp2d6_substrate",
    "cyp2d6_inhibitor",
    "cyp2c19_substrate",
    "cyp2c19_inhibitor",
    "pgp_substrate",
    "pgp_inhibitor",
    "protein_binding_high",
    "narrow_therapeutic_index",
    "potassium_effect",
    "bleeding_risk_score",
    "gi_ulcer_risk",
    "myopathy_risk",
    "qt_prolongation_risk",
    "nephrotoxicity_risk",
    "hypotension_risk",
    "serotonergic_risk",
    "cns_depression_risk",
    "reference_source",
]

PK_PD_DEFAULTS: Dict[str, int] = {
    "cyp3a4_substrate": 0,
    "cyp3a4_inhibitor": 0,
    "cyp3a4_inducer": 0,
    "cyp2c9_substrate": 0,
    "cyp2c9_inhibitor": 0,
    "cyp2c9_inducer": 0,
    "cyp2d6_substrate": 0,
    "cyp2d6_inhibitor": 0,
    "cyp2c19_substrate": 0,
    "cyp2c19_inhibitor": 0,
    "pgp_substrate": 0,
    "pgp_inhibitor": 0,
    "protein_binding_high": 0,
    "narrow_therapeutic_index": 0,
    "potassium_effect": 0,
    "bleeding_risk_score": 0,
    "gi_ulcer_risk": 0,
    "myopathy_risk": 0,
    "qt_prolongation_risk": 0,
    "nephrotoxicity_risk": 0,
    "hypotension_risk": 0,
    "serotonergic_risk": 0,
    "cns_depression_risk": 0,
}

FDA_SRC = "FDA CYP/Transporter Table; WHO ATC; DrugBank/DailyMed"

DRUG_SPECS: List[Dict[str, object]] = [
    # Anticoagulants / Antiplatelets (4)
    dict(
        generic_name="warfarin",
        ddinter_name="Warfarin",
        atc_code="B01AA03",
        pharmacological_class="Anticoagulant_VKA",
        primary_excretion_route="Hepatic",
        cyp2c9_substrate=2,
        cyp3a4_substrate=1,
        protein_binding_high=1,
        narrow_therapeutic_index=1,
        bleeding_risk_score=3,
    ),
    dict(
        generic_name="rivaroxaban",
        ddinter_name="Rivaroxaban",
        atc_code="B01AF01",
        pharmacological_class="Anticoagulant_DOAC",
        primary_excretion_route="Mixed",
        cyp3a4_substrate=2,
        pgp_substrate=1,
        protein_binding_high=1,
        bleeding_risk_score=3,
    ),
    dict(
        generic_name="aspirin",
        ddinter_name="Acetylsalicylic acid",
        atc_code="B01AC06",
        pharmacological_class="Antiplatelet_NSAID",
        primary_excretion_route="Renal",
        protein_binding_high=1,
        bleeding_risk_score=2,
        gi_ulcer_risk=1,
        nephrotoxicity_risk=1,
    ),
    dict(
        generic_name="clopidogrel",
        ddinter_name="Clopidogrel",
        atc_code="B01AC04",
        pharmacological_class="Antiplatelet_P2Y12",
        primary_excretion_route="Mixed",
        cyp2c19_substrate=2,
        cyp3a4_substrate=1,
        protein_binding_high=1,
        bleeding_risk_score=2,
    ),
    # NSAIDs & Non-NSAID analgesic control (4)
    dict(
        generic_name="ibuprofen",
        ddinter_name="Ibuprofen",
        atc_code="M01AE01",
        pharmacological_class="NSAID",
        primary_excretion_route="Renal",
        cyp2c9_substrate=1,
        cyp2c9_inhibitor=1,
        protein_binding_high=1,
        bleeding_risk_score=2,
        gi_ulcer_risk=1,
        nephrotoxicity_risk=1,
    ),
    dict(
        generic_name="naproxen",
        ddinter_name="Naproxen",
        atc_code="M01AE02",
        pharmacological_class="NSAID",
        primary_excretion_route="Renal",
        cyp2c9_substrate=1,
        protein_binding_high=1,
        bleeding_risk_score=2,
        gi_ulcer_risk=1,
        nephrotoxicity_risk=1,
    ),
    dict(
        generic_name="celecoxib",
        ddinter_name="Celecoxib",
        atc_code="M01AH01",
        pharmacological_class="NSAID_COX2",
        primary_excretion_route="Hepatic",
        cyp2c9_substrate=2,
        cyp2d6_inhibitor=1,
        protein_binding_high=1,
        bleeding_risk_score=1,
        gi_ulcer_risk=1,
        nephrotoxicity_risk=1,
    ),
    dict(
        generic_name="paracetamol",
        ddinter_name="Acetaminophen",
        atc_code="N02BE01",
        pharmacological_class="Analgesic_NonNSAID",
        primary_excretion_route="Hepatic",
    ),
    # ACE inhibitors & ARB (3)
    dict(
        generic_name="enalapril",
        ddinter_name="Enalapril",
        atc_code="C09AA02",
        pharmacological_class="ACE_Inhibitor",
        primary_excretion_route="Renal",
        potassium_effect=1,
        hypotension_risk=1,
        nephrotoxicity_risk=1,
    ),
    dict(
        generic_name="lisinopril",
        ddinter_name="Lisinopril",
        atc_code="C09AA03",
        pharmacological_class="ACE_Inhibitor",
        primary_excretion_route="Renal",
        potassium_effect=1,
        hypotension_risk=1,
        nephrotoxicity_risk=1,
    ),
    dict(
        generic_name="losartan",
        ddinter_name="Losartan",
        atc_code="C09CA01",
        pharmacological_class="ARB",
        primary_excretion_route="Mixed",
        cyp2c9_substrate=2,
        cyp3a4_substrate=1,
        protein_binding_high=1,
        potassium_effect=1,
        hypotension_risk=1,
        nephrotoxicity_risk=1,
    ),
    # Diuretics (3)
    dict(
        generic_name="spironolactone",
        ddinter_name="Spironolactone",
        atc_code="C03DA01",
        pharmacological_class="K_Sparing_Diuretic",
        primary_excretion_route="Mixed",
        protein_binding_high=1,
        potassium_effect=1,
        hypotension_risk=1,
    ),
    dict(
        generic_name="amiloride",
        ddinter_name="Amiloride",
        atc_code="C03DB01",
        pharmacological_class="K_Sparing_Diuretic",
        primary_excretion_route="Renal",
        potassium_effect=1,
        hypotension_risk=1,
    ),
    dict(
        generic_name="furosemide",
        ddinter_name="Furosemide",
        atc_code="C03CA01",
        pharmacological_class="Loop_Diuretic",
        primary_excretion_route="Renal",
        protein_binding_high=1,
        potassium_effect=-1,
        hypotension_risk=1,
        nephrotoxicity_risk=1,
    ),
    # Statins (4)
    dict(
        generic_name="simvastatin",
        ddinter_name="Simvastatin",
        atc_code="C10AA01",
        pharmacological_class="Statin",
        primary_excretion_route="Hepatic",
        cyp3a4_substrate=2,
        pgp_substrate=1,
        protein_binding_high=1,
        myopathy_risk=1,
    ),
    dict(
        generic_name="atorvastatin",
        ddinter_name="Atorvastatin",
        atc_code="C10AA05",
        pharmacological_class="Statin",
        primary_excretion_route="Biliary",
        cyp3a4_substrate=1,
        pgp_substrate=1,
        protein_binding_high=1,
        myopathy_risk=1,
    ),
    dict(
        generic_name="pravastatin",
        ddinter_name="Pravastatin",
        atc_code="C10AA03",
        pharmacological_class="Statin",
        primary_excretion_route="Mixed",
        cyp3a4_substrate=0,
        protein_binding_high=0,
        myopathy_risk=1,
    ),
    dict(
        generic_name="rosuvastatin",
        ddinter_name="Rosuvastatin",
        atc_code="C10AA07",
        pharmacological_class="Statin",
        primary_excretion_route="Biliary",
        cyp2c9_substrate=1,
        protein_binding_high=0,
        myopathy_risk=1,
    ),
    # Macrolides & Azole Antifungal (4)
    dict(
        generic_name="clarithromycin",
        ddinter_name="Clarithromycin",
        atc_code="J01FA09",
        pharmacological_class="Macrolide",
        primary_excretion_route="Mixed",
        cyp3a4_substrate=1,
        cyp3a4_inhibitor=2,
        pgp_inhibitor=1,
        qt_prolongation_risk=2,
    ),
    dict(
        generic_name="erythromycin",
        ddinter_name="Erythromycin",
        atc_code="J01FA01",
        pharmacological_class="Macrolide",
        primary_excretion_route="Biliary",
        cyp3a4_substrate=1,
        cyp3a4_inhibitor=2,
        pgp_inhibitor=1,
        qt_prolongation_risk=2,
    ),
    dict(
        generic_name="azithromycin",
        ddinter_name="Azithromycin",
        atc_code="J01FA10",
        pharmacological_class="Macrolide",
        primary_excretion_route="Biliary",
        cyp3a4_inhibitor=0,
        pgp_substrate=1,
        qt_prolongation_risk=1,
    ),
    dict(
        generic_name="fluconazole",
        ddinter_name="Fluconazole",
        atc_code="J02AC01",
        pharmacological_class="Azole_Antifungal",
        primary_excretion_route="Renal",
        cyp2c9_inhibitor=2,
        cyp2c19_inhibitor=2,
        cyp3a4_inhibitor=1,
        qt_prolongation_risk=2,
    ),
    # PPIs (2)
    dict(
        generic_name="omeprazole",
        ddinter_name="Omeprazole",
        atc_code="A02BC01",
        pharmacological_class="PPI",
        primary_excretion_route="Hepatic",
        cyp2c19_substrate=2,
        cyp2c19_inhibitor=2,
        cyp3a4_substrate=1,
        protein_binding_high=1,
    ),
    dict(
        generic_name="pantoprazole",
        ddinter_name="Pantoprazole",
        atc_code="A02BC02",
        pharmacological_class="PPI",
        primary_excretion_route="Hepatic",
        cyp2c19_substrate=1,
        cyp2c19_inhibitor=0,
        protein_binding_high=1,
    ),
    # SSRIs (2)
    dict(
        generic_name="fluoxetine",
        ddinter_name="Fluoxetine",
        atc_code="N06AB03",
        pharmacological_class="SSRI",
        primary_excretion_route="Hepatic",
        cyp2d6_substrate=1,
        cyp2d6_inhibitor=2,
        cyp2c19_inhibitor=2,
        cyp2c9_inhibitor=1,
        protein_binding_high=1,
        bleeding_risk_score=1,
        qt_prolongation_risk=1,
        serotonergic_risk=1,
        cns_depression_risk=1,
    ),
    dict(
        generic_name="sertraline",
        ddinter_name="Sertraline",
        atc_code="N06AB06",
        pharmacological_class="SSRI",
        primary_excretion_route="Hepatic",
        cyp2c19_substrate=1,
        cyp2d6_inhibitor=1,
        protein_binding_high=1,
        bleeding_risk_score=1,
        qt_prolongation_risk=1,
        serotonergic_risk=1,
        cns_depression_risk=1,
    ),
    # Other Cardiovascular (4)
    dict(
        generic_name="amlodipine",
        ddinter_name="Amlodipine",
        atc_code="C08CA01",
        pharmacological_class="CCB_DHP",
        primary_excretion_route="Hepatic",
        cyp3a4_substrate=1,
        protein_binding_high=1,
        hypotension_risk=1,
    ),
    dict(
        generic_name="verapamil",
        ddinter_name="Verapamil",
        atc_code="C08DA01",
        pharmacological_class="CCB_NonDHP",
        primary_excretion_route="Hepatic",
        cyp3a4_substrate=2,
        cyp3a4_inhibitor=2,
        pgp_inhibitor=1,
        protein_binding_high=1,
        hypotension_risk=1,
    ),
    dict(
        generic_name="metoprolol",
        ddinter_name="Metoprolol",
        atc_code="C07AB02",
        pharmacological_class="Beta_Blocker",
        primary_excretion_route="Hepatic",
        cyp2d6_substrate=2,
        hypotension_risk=1,
    ),
    dict(
        generic_name="amiodarone",
        ddinter_name="Amiodarone",
        atc_code="C01BD01",
        pharmacological_class="Antiarrhythmic_III",
        primary_excretion_route="Biliary",
        cyp3a4_substrate=1,
        cyp3a4_inhibitor=2,
        cyp2c9_inhibitor=2,
        cyp2d6_inhibitor=2,
        pgp_inhibitor=1,
        protein_binding_high=1,
        narrow_therapeutic_index=1,
        qt_prolongation_risk=2,
        hypotension_risk=1,
    ),
    # Fluoroquinolone / Opioid / Inducer / Low-DDI Control (4)
    dict(
        generic_name="ciprofloxacin",
        ddinter_name="Ciprofloxacin",
        atc_code="J01MA02",
        pharmacological_class="Fluoroquinolone",
        primary_excretion_route="Renal",
        cyp3a4_inhibitor=1,
        qt_prolongation_risk=2,
        nephrotoxicity_risk=1,
    ),
    dict(
        generic_name="tramadol",
        ddinter_name="Tramadol",
        atc_code="N02AX02",
        pharmacological_class="Opioid_Analgesic",
        primary_excretion_route="Renal",
        cyp2d6_substrate=2,
        cyp3a4_substrate=1,
        qt_prolongation_risk=1,
        serotonergic_risk=1,
        cns_depression_risk=1,
    ),
    dict(
        generic_name="carbamazepine",
        ddinter_name="Carbamazepine",
        atc_code="N03AF01",
        pharmacological_class="Anticonvulsant",
        primary_excretion_route="Hepatic",
        cyp3a4_substrate=2,
        cyp3a4_inducer=2,
        cyp2c9_inducer=2,
        narrow_therapeutic_index=1,
        cns_depression_risk=1,
    ),
    dict(
        generic_name="cetirizine",
        ddinter_name="Cetirizine",
        atc_code="R06AE07",
        pharmacological_class="Antihistamine_2G",
        primary_excretion_route="Renal",
        protein_binding_high=1,
        cns_depression_risk=1,
    ),
]

# Common VN/EN brand names, USAN/INN variants, and minor spelling variants from classwork
ALIAS_MAP: List[Tuple[str, str]] = [
    ("coumadin", "warfarin"),
    ("xarelto", "rivaroxaban"),
    ("acetylsalicylic acid", "aspirin"),
    ("asa", "aspirin"),
    ("plavix", "clopidogrel"),
    ("advil", "ibuprofen"),
    ("motrin", "ibuprofen"),
    ("brufen", "ibuprofen"),
    ("aleve", "naproxen"),
    ("celebrex", "celecoxib"),
    ("acetaminophen", "paracetamol"),
    ("panadol", "paracetamol"),
    ("tylenol", "paracetamol"),
    ("efferalgan", "paracetamol"),
    ("renitec", "enalapril"),
    ("zestril", "lisinopril"),
    ("cozaar", "losartan"),
    ("aldactone", "spironolactone"),
    ("lasix", "furosemide"),
    ("zocor", "simvastatin"),
    ("lipitor", "atorvastatin"),
    ("pravachol", "pravastatin"),
    ("crestor", "rosuvastatin"),
    ("klacid", "clarithromycin"),
    ("biaxin", "clarithromycin"),
    ("erythrocin", "erythromycin"),
    ("zithromax", "azithromycin"),
    ("diflucan", "fluconazole"),
    ("losec", "omeprazole"),
    ("prilosec", "omeprazole"),
    ("pantoloc", "pantoprazole"),
    ("protonix", "pantoprazole"),
    ("prozac", "fluoxetine"),
    ("zoloft", "sertraline"),
    ("amlodipin", "amlodipine"),
    ("norvasc", "amlodipine"),
    ("isoptin", "verapamil"),
    ("betaloc", "metoprolol"),
    ("cordarone", "amiodarone"),
    ("cipro", "ciprofloxacin"),
    ("ultram", "tramadol"),
    ("tegretol", "carbamazepine"),
    ("zyrtec", "cetirizine"),
]

# 3 seed rules strictly from Cau 5 / AI_Lesson_2.pdf p. 30 & p. 53 (no metformin/eGFR rule)
SEED_RULES: List[Dict[str, object]] = [
    dict(
        drug_a="warfarin",
        drug_b="ibuprofen",
        severity="Major",
        mechanism_type="Mixed",
        clinical_effect="Tăng nguy cơ xuất huyết nghiêm trọng (đặc biệt xuất huyết tiêu hóa).",
        management_advice=(
            "Tránh phối hợp; cân nhắc thuốc giảm đau thay thế không thuộc NSAID "
            "và theo dõi sát INR nếu bắt buộc dùng đồng thời."
        ),
        evidence_source="AI_Lesson_2.pdf tr. 30 & 53 (CW10); DDInter",
        is_seed_rule=1,
        rule_version="v1.0",
    ),
    dict(
        drug_a="enalapril",
        drug_b="spironolactone",
        severity="Major",
        mechanism_type="Pharmacodynamic",
        clinical_effect="Tăng kali máu (ghi chú: giáo trình bài 2 tr. 30 xếp 'Trung bình', DDInter xếp 'Major').",
        management_advice=(
            "Theo dõi sát kali máu và chức năng thận khi bắt đầu hoặc chỉnh liều; "
            "thận trọng ở người cao tuổi hoặc suy thận."
        ),
        evidence_source="AI_Lesson_2.pdf tr. 30 & 53 (CW10); DDInter",
        is_seed_rule=1,
        rule_version="v1.0",
    ),
    dict(
        drug_a="simvastatin",
        drug_b="clarithromycin",
        severity="Major",
        mechanism_type="Pharmacokinetic",
        clinical_effect="Tăng mạnh nồng độ simvastatin do ức chế CYP3A4 → nguy cơ tiêu cơ vân (rhabdomyolysis).",
        management_advice=(
            "Chống chỉ định phối hợp; tạm ngưng simvastatin trong thời gian dùng clarithromycin "
            "hoặc đổi sang kháng sinh không ức chế CYP3A4 (vd. azithromycin) / statin khác."
        ),
        evidence_source="AI_Lesson_2.pdf tr. 30 & 53 (CW10); DDInter",
        is_seed_rule=1,
        rule_version="v1.0",
    ),
]

# Multi-hot pharmacological class groups encoded in SQL View & Python parity
CLASS_GROUPS = [
    ("anticoag_antiplatelet", {"Anticoagulant_VKA", "Anticoagulant_DOAC", "Antiplatelet_NSAID", "Antiplatelet_P2Y12"}),
    ("nsaid_family", {"NSAID", "NSAID_COX2", "Antiplatelet_NSAID"}),
    ("raas_blocker", {"ACE_Inhibitor", "ARB"}),
    ("diuretic_family", {"K_Sparing_Diuretic", "Loop_Diuretic"}),
    ("statin_family", {"Statin"}),
    ("macrolide_azole", {"Macrolide", "Azole_Antifungal"}),
    ("ppi_family", {"PPI"}),
    ("ssri_family", {"SSRI"}),
    ("cardiac_other", {"CCB_DHP", "CCB_NonDHP", "Beta_Blocker", "Antiarrhythmic_III"}),
]

AGG_NUM_FIELDS = [
    "cyp3a4_substrate",
    "cyp3a4_inhibitor",
    "cyp3a4_inducer",
    "cyp2c9_substrate",
    "cyp2c9_inhibitor",
    "cyp2c9_inducer",
    "cyp2d6_substrate",
    "cyp2d6_inhibitor",
    "cyp2c19_substrate",
    "cyp2c19_inhibitor",
    "pgp_substrate",
    "pgp_inhibitor",
    "protein_binding_high",
    "narrow_therapeutic_index",
    "potassium_effect",
    "bleeding_risk_score",
    "gi_ulcer_risk",
    "myopathy_risk",
    "qt_prolongation_risk",
    "nephrotoxicity_risk",
    "hypotension_risk",
    "serotonergic_risk",
    "cns_depression_risk",
]


def build_drug_rows() -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for idx, spec in enumerate(DRUG_SPECS, start=1):
        row: Dict[str, object] = {"drug_id": idx, **PK_PD_DEFAULTS, "reference_source": FDA_SRC}
        row.update(spec)
        if row["generic_name"] == "metformin":
            raise ValueError("Scope violation: metformin must not be included.")
        rows.append(row)
    return rows


def download_ddinter_csv(code: str, cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = cache_dir / f"ddinter_downloads_code_{code}.csv"
    if dest.exists() and dest.stat().st_size > 1024:
        return dest
    url = DDINTER_BASE_URL.format(code=code)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (academic DDI research)"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = resp.read()
    dest.write_bytes(data)
    return dest


def fetch_all_ddinter_pairs(
    drugs: List[Dict[str, object]], cache_dir: Path
) -> Tuple[Dict[Tuple[int, int], Dict[str, str]], Dict[int, str]]:
    """Fetch 7 ATC CSVs in parallel and extract all matching pairs."""
    ddinter_to_id = {str(d["ddinter_name"]).strip().lower(): int(d["drug_id"]) for d in drugs}
    pair_records: Dict[Tuple[int, int], Dict[str, str]] = {}
    ddinter_ids: Dict[int, str] = {}

    csv_paths: List[Tuple[str, Path]] = []
    with ThreadPoolExecutor(max_workers=len(ATC_LETTERS)) as pool:
        futs = {pool.submit(download_ddinter_csv, c, cache_dir): c for c in ATC_LETTERS}
        for fut in as_completed(futs):
            c = futs[fut]
            csv_paths.append((c, fut.result()))

    for code, path in sorted(csv_paths):
        text = path.read_text(encoding="utf-8-sig")
        reader = csv.DictReader(io.StringIO(text))
        for r in reader:
            name_a = r["Drug_A"].strip().lower()
            name_b = r["Drug_B"].strip().lower()
            if name_a in ddinter_to_id:
                ddinter_ids[ddinter_to_id[name_a]] = r["DDInterID_A"].strip()
            if name_b in ddinter_to_id:
                ddinter_ids[ddinter_to_id[name_b]] = r["DDInterID_B"].strip()
            if name_a in ddinter_to_id and name_b in ddinter_to_id:
                id_a = ddinter_to_id[name_a]
                id_b = ddinter_to_id[name_b]
                if id_a == id_b:
                    continue
                id1, id2 = (id_a, id_b) if id_a < id_b else (id_b, id_a)
                dd1 = r["DDInterID_A"].strip() if id_a < id_b else r["DDInterID_B"].strip()
                dd2 = r["DDInterID_B"].strip() if id_a < id_b else r["DDInterID_A"].strip()
                lvl = r["Level"].strip()
                if lvl not in SEVERITY_RANK:
                    lvl = "Unknown"
                key = (id1, id2)
                if key not in pair_records or SEVERITY_RANK[lvl] > SEVERITY_RANK[pair_records[key]["severity_label"]]:
                    pair_records[key] = {
                        "severity_label": lvl,
                        "ddinter_id_1": dd1,
                        "ddinter_id_2": dd2,
                        "source_file": f"ddinter_downloads_code_{code}.csv",
                    }
    return pair_records, ddinter_ids


def compute_symmetric_features(d1: Dict[str, object], d2: Dict[str, object]) -> Dict[str, int]:
    """Exact mirror of SQL View dbo.vw_DDI_Pair_Features (Train-Serve Parity)."""
    f: Dict[str, int] = {}
    # Set A: pure symmetric aggregations (sum, max, min, abs_diff)
    for col in AGG_NUM_FIELDS:
        a = int(d1[col])
        b = int(d2[col])
        f[f"{col}_sum"] = a + b
        f[f"{col}_max"] = a if a >= b else b
        f[f"{col}_min"] = a if a <= b else b
        f[f"{col}_abs_diff"] = abs(a - b)

    f["same_class"] = 1 if d1["pharmacological_class"] == d2["pharmacological_class"] else 0
    f["same_excretion_route"] = 1 if d1["primary_excretion_route"] == d2["primary_excretion_route"] else 0
    f["both_renal_excretion"] = (
        1 if (d1["primary_excretion_route"] == "Renal" and d2["primary_excretion_route"] == "Renal") else 0
    )

    for grp_name, members in CLASS_GROUPS:
        c1 = 1 if d1["pharmacological_class"] in members else 0
        c2 = 1 if d2["pharmacological_class"] in members else 0
        f[f"cnt_{grp_name}"] = c1 + c2

    # Set B extras: generic, drug-agnostic PK/PD cross-entity operators
    for enz in ["cyp3a4", "cyp2c9", "cyp2d6", "cyp2c19"]:
        p1 = int(d1[f"{enz}_inhibitor"]) * int(d2[f"{enz}_substrate"])
        p2 = int(d2[f"{enz}_inhibitor"]) * int(d1[f"{enz}_substrate"])
        f[f"pk_{enz}_inh_sub"] = p1 if p1 >= p2 else p2

    for enz in ["cyp3a4", "cyp2c9"]:
        p1 = int(d1[f"{enz}_inducer"]) * int(d2[f"{enz}_substrate"])
        p2 = int(d2[f"{enz}_inducer"]) * int(d1[f"{enz}_substrate"])
        f[f"pk_{enz}_ind_sub"] = p1 if p1 >= p2 else p2

    pgp1 = int(d1["pgp_inhibitor"]) * int(d2["pgp_substrate"])
    pgp2 = int(d2["pgp_inhibitor"]) * int(d1["pgp_substrate"])
    f["pk_pgp_inh_sub"] = pgp1 if pgp1 >= pgp2 else pgp2

    f["pk_total_inh_sub"] = (
        f["pk_cyp3a4_inh_sub"]
        + f["pk_cyp2c9_inh_sub"]
        + f["pk_cyp2d6_inh_sub"]
        + f["pk_cyp2c19_inh_sub"]
        + f["pk_pgp_inh_sub"]
    )
    f["pk_total_ind_sub"] = f["pk_cyp3a4_ind_sub"] + f["pk_cyp2c9_ind_sub"]

    f["pd_both_raise_k"] = 1 if (int(d1["potassium_effect"]) == 1 and int(d2["potassium_effect"]) == 1) else 0
    f["pd_both_lower_k"] = 1 if (int(d1["potassium_effect"]) == -1 and int(d2["potassium_effect"]) == -1) else 0
    f["pd_bleeding_prod"] = int(d1["bleeding_risk_score"]) * int(d2["bleeding_risk_score"])
    f["pd_nephro_prod"] = int(d1["nephrotoxicity_risk"]) * int(d2["nephrotoxicity_risk"])
    f["pd_qt_prod"] = int(d1["qt_prolongation_risk"]) * int(d2["qt_prolongation_risk"])
    f["pd_both_protein_bound"] = int(d1["protein_binding_high"]) * int(d2["protein_binding_high"])
    f["pd_both_hypotension"] = int(d1["hypotension_risk"]) * int(d2["hypotension_risk"])
    f["pd_both_serotonergic"] = int(d1["serotonergic_risk"]) * int(d2["serotonergic_risk"])
    f["pd_both_cns"] = int(d1["cns_depression_risk"]) * int(d2["cns_depression_risk"])

    mod_a = max(
        int(d1["cyp3a4_inhibitor"]),
        int(d1["cyp3a4_inducer"]),
        int(d1["cyp2c9_inhibitor"]),
        int(d1["cyp2c9_inducer"]),
        int(d1["cyp2d6_inhibitor"]),
        int(d1["cyp2c19_inhibitor"]),
        int(d1["pgp_inhibitor"]),
    )
    mod_b = max(
        int(d2["cyp3a4_inhibitor"]),
        int(d2["cyp3a4_inducer"]),
        int(d2["cyp2c9_inhibitor"]),
        int(d2["cyp2c9_inducer"]),
        int(d2["cyp2d6_inhibitor"]),
        int(d2["cyp2c19_inhibitor"]),
        int(d2["pgp_inhibitor"]),
    )
    n1 = int(d1["narrow_therapeutic_index"]) * mod_b
    n2 = int(d2["narrow_therapeutic_index"]) * mod_a
    f["pk_nti_with_mod"] = n1 if n1 >= n2 else n2
    return f


def sql_str(val: object) -> str:
    if val is None or val == "":
        return "NULL"
    escaped = str(val).replace("'", "''")
    return f"N'{escaped}'"


def write_csv(path: Path, fieldnames: List[str], rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def write_seed_sql(
    path: Path,
    drugs: List[Dict[str, object]],
    aliases: List[Dict[str, object]],
    rules: List[Dict[str, object]],
    pairs: List[Dict[str, object]],
) -> None:
    lines: List[str] = [
        "-- =============================================================================",
        "-- 02_seed_data.sql — Seed data for DDI Hybrid CDSS (34 drugs, 3 seed rules, 561 pairs)",
        "-- Generated reproducibly by scripts/build_dataset.py from DDInter + FDA/WHO ATC",
        "-- Strict scope: DDI only (excludes metformin / eGFR renal contraindication).",
        "-- =============================================================================",
        "SET NOCOUNT ON;",
        "GO",
        "USE DDI_CDSS;",
        "GO",
        "",
        "DELETE FROM dbo.InteractionLogs;",
        "DELETE FROM dbo.DrugRules_DDI;",
        "DELETE FROM dbo.DDI_LabeledPairs;",
        "DELETE FROM dbo.DrugAliases;",
        "DELETE FROM dbo.Drugs;",
        "-- Reseed IDENTITY only if rows were previously inserted (avoids 0-based ID on brand-new tables)",
        "IF EXISTS (SELECT 1 FROM sys.identity_columns WHERE object_id = OBJECT_ID(N'dbo.DrugRules_DDI') AND last_value IS NOT NULL)",
        "    DBCC CHECKIDENT ('dbo.DrugRules_DDI', RESEED, 0);",
        "IF EXISTS (SELECT 1 FROM sys.identity_columns WHERE object_id = OBJECT_ID(N'dbo.DDI_LabeledPairs') AND last_value IS NOT NULL)",
        "    DBCC CHECKIDENT ('dbo.DDI_LabeledPairs', RESEED, 0);",
        "GO",
        "",
        "-- 1. dbo.Drugs (34 outpatient drugs)",
        "SET IDENTITY_INSERT dbo.Drugs ON;",
        "INSERT INTO dbo.Drugs (",
        "    " + ", ".join(DRUG_COLUMNS),
        ") VALUES",
    ]
    drug_tuples = []
    for d in drugs:
        vals = []
        for col in DRUG_COLUMNS:
            v = d[col]
            if isinstance(v, int):
                vals.append(str(v))
            else:
                vals.append(sql_str(v))
        drug_tuples.append("(" + ", ".join(vals) + ")")
    lines.append(",\n".join(drug_tuples) + ";")
    lines.append("SET IDENTITY_INSERT dbo.Drugs OFF;")
    lines.append("GO\n")

    lines.append("-- 2. dbo.DrugAliases")
    lines.append("INSERT INTO dbo.DrugAliases (alias_name, drug_id) VALUES")
    lines.append(
        ",\n".join(f"({sql_str(a['alias_name'])}, {a['drug_id']})" for a in aliases) + ";"
    )
    lines.append("GO\n")

    lines.append("-- 3. dbo.DrugRules_DDI (3 seed rules from Cau 5 / Lesson 2 CW10)")
    lines.append(
        "INSERT INTO dbo.DrugRules_DDI ("
        "drug_id_1, drug_id_2, severity, mechanism_type, clinical_effect, "
        "management_advice, evidence_source, is_seed_rule, rule_version, is_active"
        ") VALUES"
    )
    rule_tuples = [
        (
            f"({r['drug_id_1']}, {r['drug_id_2']}, {sql_str(r['severity'])}, "
            f"{sql_str(r['mechanism_type'])}, {sql_str(r['clinical_effect'])}, "
            f"{sql_str(r['management_advice'])}, {sql_str(r['evidence_source'])}, "
            f"{r['is_seed_rule']}, {sql_str(r['rule_version'])}, 1)"
        )
        for r in rules
    ]
    lines.append(",\n".join(rule_tuples) + ";")
    lines.append("GO\n")

    lines.append("-- 4. dbo.DDI_LabeledPairs (561 unique unordered pairs from DDInter)")
    # Batch inserts of 100 rows for wide T-SQL compatibility
    for start in range(0, len(pairs), 100):
        chunk = pairs[start : start + 100]
        lines.append(
            "INSERT INTO dbo.DDI_LabeledPairs ("
            "drug_id_1, drug_id_2, has_ddi, severity_label, ddinter_id_1, ddinter_id_2, "
            "mechanism_summary, reference_source"
            ") VALUES"
        )
        tuples = [
            (
                f"({p['drug_id_1']}, {p['drug_id_2']}, {p['has_ddi']}, "
                f"{sql_str(p['severity_label'])}, {sql_str(p['ddinter_id_1'])}, "
                f"{sql_str(p['ddinter_id_2'])}, {sql_str(p['mechanism_summary'])}, "
                f"{sql_str(p['reference_source'])})"
            )
            for p in chunk
        ]
        lines.append(",\n".join(tuples) + ";")
        lines.append("GO\n")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 34-drug DDInter DDI dataset & SQL seed.")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_PROJECT_DIR)
    args = parser.parse_args()

    drugs = build_drug_rows()
    by_id = {int(d["drug_id"]): d for d in drugs}
    id_by_name = {str(d["generic_name"]): int(d["drug_id"]) for d in drugs}

    print(f"Downloading/loading DDInter CSVs ({', '.join(ATC_LETTERS)})...")
    ddinter_pairs, ddinter_ids = fetch_all_ddinter_pairs(drugs, args.cache_dir)

    missing = [d["generic_name"] for d in drugs if int(d["drug_id"]) not in ddinter_ids]
    if missing:
        raise RuntimeError(f"Drugs missing from DDInter CSVs: {missing}")

    # Aliases table
    aliases: List[Dict[str, object]] = [
        {"alias_name": alias.lower(), "drug_id": id_by_name[canon]}
        for alias, canon in ALIAS_MAP
        if alias.lower() != canon.lower()
    ]

    # Seed rules (normalized drug_id_1 < drug_id_2)
    rules: List[Dict[str, object]] = []
    for r in SEED_RULES:
        id_a = id_by_name[str(r["drug_a"])]
        id_b = id_by_name[str(r["drug_b"])]
        id1, id2 = (id_a, id_b) if id_a < id_b else (id_b, id_a)
        rules.append(
            {
                "rule_id": len(rules) + 1,
                "drug_id_1": id1,
                "drug_id_2": id2,
                "drug_name_1": by_id[id1]["generic_name"],
                "drug_name_2": by_id[id2]["generic_name"],
                "severity": r["severity"],
                "mechanism_type": r["mechanism_type"],
                "clinical_effect": r["clinical_effect"],
                "management_advice": r["management_advice"],
                "evidence_source": r["evidence_source"],
                "is_seed_rule": r["is_seed_rule"],
                "rule_version": r["rule_version"],
            }
        )

    # All 561 unique unordered pairs
    labeled_pairs: List[Dict[str, object]] = []
    feature_rows: List[Dict[str, object]] = []
    counts: Dict[str, int] = {}
    for pair_idx, (id1, id2) in enumerate(itertools.combinations(sorted(by_id.keys()), 2), start=1):
        d1, d2 = by_id[id1], by_id[id2]
        rec = ddinter_pairs.get((id1, id2))
        if rec:
            sev = rec["severity_label"]
            dd1, dd2 = rec["ddinter_id_1"], rec["ddinter_id_2"]
            src = f"DDInter ({rec['source_file']})"
        else:
            sev = "None"
            dd1, dd2 = ddinter_ids[id1], ddinter_ids[id2]
            src = "DDInter (not listed among A/B/C/J/M/N/R)"

        has_ddi = 1 if sev in {"Major", "Moderate", "Contraindicated"} else 0
        counts[sev] = counts.get(sev, 0) + 1

        feats = compute_symmetric_features(d1, d2)
        # NOTE: mechanism_summary is a heuristic PK/PD tag derived deterministically from the
        # Drugs table's PK/PD attributes (NOT an independent mechanism label from DDInter).
        # Do NOT use this column as an independent ground-truth subgroup label in ML audits.
        mech_hint = (
            "PK+PD"
            if (feats["pk_total_inh_sub"] > 0 or feats["pk_total_ind_sub"] > 0)
            and (
                feats["pd_both_raise_k"] > 0
                or feats["pd_bleeding_prod"] > 0
                or feats["pd_qt_prod"] > 0
                or feats["pd_nephro_prod"] > 0
                or feats["pd_both_serotonergic"] > 0
            )
            else (
                "PK"
                if (feats["pk_total_inh_sub"] > 0 or feats["pk_total_ind_sub"] > 0)
                else "PD/Other"
            )
        )

        labeled_pairs.append(
            {
                "pair_id": pair_idx,
                "drug_id_1": id1,
                "drug_id_2": id2,
                "drug_name_1": d1["generic_name"],
                "drug_name_2": d2["generic_name"],
                "has_ddi": has_ddi,
                "severity_label": sev,
                "ddinter_id_1": dd1,
                "ddinter_id_2": dd2,
                "mechanism_summary": mech_hint if has_ddi else "",
                "reference_source": src,
            }
        )

        feat_row: Dict[str, object] = {
            "pair_id": pair_idx,
            "drug_id_1": id1,
            "drug_id_2": id2,
            "drug_name_1": d1["generic_name"],
            "drug_name_2": d2["generic_name"],
            "class_1": d1["pharmacological_class"],
            "class_2": d2["pharmacological_class"],
            "has_ddi": has_ddi,
            "severity_label": sev,
            "mechanism_summary": mech_hint if has_ddi else "",
        }
        feat_row.update(feats)
        feature_rows.append(feat_row)

    data_dir = args.output_dir / "data"
    sql_dir = args.output_dir / "sql"
    write_csv(data_dir / "drugs_catalog.csv", DRUG_COLUMNS, drugs)
    write_csv(data_dir / "drug_aliases.csv", ["alias_name", "drug_id"], aliases)
    write_csv(
        data_dir / "drug_rules_ddi.csv",
        list(rules[0].keys()),
        rules,
    )
    write_csv(
        data_dir / "ddi_labeled_pairs.csv",
        list(labeled_pairs[0].keys()),
        labeled_pairs,
    )
    write_csv(
        data_dir / "vw_ddi_pair_features_snapshot.csv",
        list(feature_rows[0].keys()),
        feature_rows,
    )
    write_seed_sql(sql_dir / "02_seed_data.sql", drugs, aliases, rules, labeled_pairs)

    n_pos = sum(int(p["has_ddi"]) for p in labeled_pairs)
    print(f"Done! Drugs={len(drugs)}, Aliases={len(aliases)}, Rules={len(rules)}, Pairs={len(labeled_pairs)}")
    print(f"Severity breakdown: {counts}")
    print(f"Binary positive rate (Major/Moderate): {n_pos}/{len(labeled_pairs)} ({n_pos/len(labeled_pairs):.3f})")


if __name__ == "__main__":
    main()
