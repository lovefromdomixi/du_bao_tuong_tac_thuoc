"""Core library for DDI Hybrid CDSS (SQL Server + Google Colab + ML).

Strict scope boundary:
    Pairwise Drug-Drug Interactions (DDI) ONLY.
    Renal contraindication rules (e.g., metformin when eGFR < 30) are excluded.
"""

from __future__ import annotations

import inspect
import itertools
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

_LR_SUPPORTS_ALPHA: bool = (
    "alpha" in inspect.signature(LogisticRegression.__init__).parameters
)
_GB_GLOBAL_IMPORTANCE_NOTE = (
    "[global importance - truyền explainer_fn để xem SHAP cục bộ]"
)

# ---------------------------------------------------------------------------
# Feature Schema (100% Parity with sql/03_views_procs.sql::vw_DDI_Pair_Features)
# ---------------------------------------------------------------------------
AGG_NUM_FIELDS: List[str] = [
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

CLASS_GROUPS: List[Tuple[str, set[str]]] = [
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

FEATURE_SET_A_COLS: List[str] = (
    [f"{col}_{agg}" for col in AGG_NUM_FIELDS for agg in ("sum", "max", "min", "abs_diff")]
    + ["same_class", "same_excretion_route", "both_renal_excretion"]
    + [f"cnt_{name}" for name, _ in CLASS_GROUPS]
)

CROSS_OPERATOR_COLS: List[str] = [
    "pk_cyp3a4_inh_sub",
    "pk_cyp2c9_inh_sub",
    "pk_cyp2d6_inh_sub",
    "pk_cyp2c19_inh_sub",
    "pk_cyp3a4_ind_sub",
    "pk_cyp2c9_ind_sub",
    "pk_pgp_inh_sub",
    "pk_total_inh_sub",
    "pk_total_ind_sub",
    "pd_both_raise_k",
    "pd_both_lower_k",
    "pd_bleeding_prod",
    "pd_nephro_prod",
    "pd_qt_prod",
    "pd_both_protein_bound",
    "pd_both_hypotension",
    "pd_both_serotonergic",
    "pd_both_cns",
    "pk_nti_with_mod",
]

FEATURE_SET_B_COLS: List[str] = FEATURE_SET_A_COLS + CROSS_OPERATOR_COLS

CLINICAL_DISCLAIMER = (
    "Nguyên mẫu hỗ trợ nghiên cứu tương tác thuốc (DDI) theo cặp phục vụ học tập; "
    "chưa bao gồm yếu tố cá thể hóa người bệnh (chức năng thận/eGFR, gan, liều dùng, dị ứng, "
    "tương tác >= 3 thuốc) và không thay thế phán đoán chuyên môn của bác sĩ/dược sĩ."
)


# ---------------------------------------------------------------------------
# 1. Symmetric Feature Computation (Order-Invariant ~ frozenset)
# ---------------------------------------------------------------------------
def compute_pair_features(
    d1: Mapping[str, Any], d2: Mapping[str, Any]
) -> Dict[str, int]:
    """Compute strictly symmetric pairwise features matching dbo.vw_DDI_Pair_Features."""
    f: Dict[str, int] = {}
    for col in AGG_NUM_FIELDS:
        a = int(d1[col])
        b = int(d2[col])
        f[f"{col}_sum"] = a + b
        f[f"{col}_max"] = a if a >= b else b
        f[f"{col}_min"] = a if a <= b else b
        f[f"{col}_abs_diff"] = abs(a - b)

    f["same_class"] = 1 if d1["pharmacological_class"] == d2["pharmacological_class"] else 0
    f["same_excretion_route"] = (
        1 if d1["primary_excretion_route"] == d2["primary_excretion_route"] else 0
    )
    f["both_renal_excretion"] = (
        1
        if (
            d1["primary_excretion_route"] == "Renal"
            and d2["primary_excretion_route"] == "Renal"
        )
        else 0
    )

    for grp_name, members in CLASS_GROUPS:
        c1 = 1 if d1["pharmacological_class"] in members else 0
        c2 = 1 if d2["pharmacological_class"] in members else 0
        f[f"cnt_{grp_name}"] = c1 + c2

    # Generic, drug-agnostic PK/PD cross-entity operators (Set B)
    for enz in ("cyp3a4", "cyp2c9", "cyp2d6", "cyp2c19"):
        p1 = int(d1[f"{enz}_inhibitor"]) * int(d2[f"{enz}_substrate"])
        p2 = int(d2[f"{enz}_inhibitor"]) * int(d1[f"{enz}_substrate"])
        f[f"pk_{enz}_inh_sub"] = p1 if p1 >= p2 else p2

    for enz in ("cyp3a4", "cyp2c9"):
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

    f["pd_both_raise_k"] = (
        1 if (int(d1["potassium_effect"]) == 1 and int(d2["potassium_effect"]) == 1) else 0
    )
    f["pd_both_lower_k"] = (
        1 if (int(d1["potassium_effect"]) == -1 and int(d2["potassium_effect"]) == -1) else 0
    )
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


# ---------------------------------------------------------------------------
# 2. Multi-Mode Dataset Loader (snapshot | mssql_local | mssql_remote)
# ---------------------------------------------------------------------------
def _get_secret(key: str, default: Optional[str] = None) -> Optional[str]:
    """Read credential from Google Colab userdata if available, else env var."""
    try:
        from google.colab import userdata  # type: ignore

        val = userdata.get(key)
        if val:
            return str(val)
    except Exception:
        pass
    return os.environ.get(key, default)


def load_ddi_dataset(
    source: str = "snapshot",
    data_dir: Optional[Path] = None,
    server: Optional[str] = None,
    port: Optional[int] = None,
    database: Optional[str] = None,
    username: Optional[str] = None,
    password: Optional[str] = None,
) -> Dict[str, Any]:
    """Load DDI dataset from CSV snapshot, local SQL Server, or remote SQL Server (TCP tunnel).

    Returns dict with keys: drugs, aliases, rules, pairs, features_df, source, engine.
    """
    if source == "snapshot":
        root = Path(data_dir) if data_dir else Path(__file__).resolve().parent.parent / "data"
        # Preserve literal 'None' in severity_label (matches SQL VARCHAR); only empty strings become NaN
        csv_kw: Dict[str, Any] = {"keep_default_na": False, "na_values": [""]}
        return {
            "drugs": pd.read_csv(root / "drugs_catalog.csv", **csv_kw),
            "aliases": pd.read_csv(root / "drug_aliases.csv", **csv_kw),
            "rules": pd.read_csv(root / "drug_rules_ddi.csv", **csv_kw),
            "pairs": pd.read_csv(root / "ddi_labeled_pairs.csv", **csv_kw),
            "features_df": pd.read_csv(root / "vw_ddi_pair_features_snapshot.csv", **csv_kw),
            "source": "snapshot",
            "engine": None,
        }

    from urllib.parse import quote_plus
    from sqlalchemy import create_engine

    if source == "mssql_remote":
        host = server or _get_secret("DB_HOST")
        db_port = port or int(_get_secret("DB_PORT", "1433") or "1433")
        db = database or _get_secret("DB_NAME", "DDI_CDSS")
        usr = username or _get_secret("DB_USER")
        pwd = password or _get_secret("DB_PASS")
        if not all([host, db, usr, pwd]):
            raise ValueError(
                "mssql_remote requires DB_HOST, DB_NAME, DB_USER, DB_PASS (and optional DB_PORT) "
                "(set via Colab Secrets or environment variables)."
            )
        conn_url = (
            f"mssql+pymssql://{quote_plus(usr)}:{quote_plus(pwd)}"
            f"@{host}:{db_port}/{quote_plus(db)}?charset=utf8"
        )
        engine = create_engine(conn_url, pool_pre_ping=True)
    elif source == "mssql_local":
        srv = server or _get_secret("DB_SERVER", "localhost")
        db = database or _get_secret("DB_NAME", "DDI_CDSS")
        odbc = (
            f"DRIVER={{ODBC Driver 18 for SQL Server}};"
            f"SERVER={srv};DATABASE={db};Trusted_Connection=yes;TrustServerCertificate=yes;"
        )
        engine = create_engine(f"mssql+pyodbc:///?odbc_connect={quote_plus(odbc)}")
    else:
        raise ValueError(f"Unsupported source={source!r}. Use 'snapshot', 'mssql_local', or 'mssql_remote'.")

    drugs = pd.read_sql("SELECT * FROM dbo.Drugs ORDER BY drug_id", engine)
    aliases = pd.read_sql("SELECT alias_name, drug_id FROM dbo.DrugAliases", engine)
    rules = pd.read_sql(
        """
        SELECT r.*, d1.generic_name AS drug_name_1, d2.generic_name AS drug_name_2
        FROM dbo.DrugRules_DDI r
        JOIN dbo.Drugs d1 ON d1.drug_id = r.drug_id_1
        JOIN dbo.Drugs d2 ON d2.drug_id = r.drug_id_2
        WHERE r.is_active = 1
        ORDER BY r.rule_id
        """,
        engine,
    )
    pairs = pd.read_sql(
        """
        SELECT p.*, d1.generic_name AS drug_name_1, d2.generic_name AS drug_name_2
        FROM dbo.DDI_LabeledPairs p
        JOIN dbo.Drugs d1 ON d1.drug_id = p.drug_id_1
        JOIN dbo.Drugs d2 ON d2.drug_id = p.drug_id_2
        ORDER BY p.pair_id
        """,
        engine,
    )
    features_df = pd.read_sql("SELECT * FROM dbo.vw_DDI_Pair_Features ORDER BY pair_id", engine)
    return {
        "drugs": drugs,
        "aliases": aliases,
        "rules": rules,
        "pairs": pairs,
        "features_df": features_df,
        "source": source,
        "engine": engine,
    }


# ---------------------------------------------------------------------------
# 3. Name Normalization & Level 1 Deterministic Rule Checker (Cau 5 / CW10)
# ---------------------------------------------------------------------------
def _build_name_resolver(
    drugs_df: pd.DataFrame, aliases_df: Optional[pd.DataFrame] = None
) -> Dict[str, Tuple[int, str]]:
    resolver: Dict[str, Tuple[int, str]] = {}
    id_to_name = {}
    for _, row in drugs_df.iterrows():
        did = int(row["drug_id"])
        gname = str(row["generic_name"]).strip().lower()
        resolver[gname] = (did, gname)
        id_to_name[did] = gname
    if aliases_df is not None:
        for _, row in aliases_df.iterrows():
            alias = str(row["alias_name"]).strip().lower()
            did = int(row["drug_id"])
            # Generic name takes priority over alias (matches SQL COALESCE(Drugs, DrugAliases))
            if did in id_to_name and alias not in resolver:
                resolver[alias] = (did, id_to_name[did])
    return resolver


def kiem_tra_ddi_level1(
    don: Sequence[str],
    rules_df: pd.DataFrame,
    drugs_df: pd.DataFrame,
    aliases_df: Optional[pd.DataFrame] = None,
) -> List[Dict[str, Any]]:
    """Order-independent Level 1 DDI rule checker using frozenset (NO egfr parameter)."""
    if isinstance(don, (str, bytes)):
        raise TypeError("don must be a sequence of drug names (e.g. list[str]), not str/bytes.")

    resolver = _build_name_resolver(drugs_df, aliases_df)
    rule_map: Dict[frozenset[int], Mapping[str, Any]] = {}
    for _, r in rules_df.iterrows():
        if "is_active" in r and int(r["is_active"]) == 0:
            continue
        rule_map[frozenset({int(r["drug_id_1"]), int(r["drug_id_2"])})] = r

    seen_pairs: set[frozenset[Tuple[str, Any]]] = set()
    results: List[Dict[str, Any]] = []
    for raw_a, raw_b in itertools.combinations(don, 2):
        norm_a = "" if raw_a is None else str(raw_a).strip().lower()
        norm_b = "" if raw_b is None else str(raw_b).strip().lower()
        res_a = resolver.get(norm_a) if norm_a else None
        res_b = resolver.get(norm_b) if norm_b else None

        tok_a: Tuple[str, Any] = ("id", res_a[0]) if res_a is not None else ("unk", norm_a)
        tok_b: Tuple[str, Any] = ("id", res_b[0]) if res_b is not None else ("unk", norm_b)
        if tok_a == tok_b:
            continue
        pair_key = frozenset((tok_a, tok_b))
        if pair_key in seen_pairs:
            continue
        seen_pairs.add(pair_key)

        if res_a is None or res_b is None:
            results.append(
                {
                    "input_pair": (raw_a, raw_b),
                    "pair": None,
                    "resolved_layer": "Unknown_Drug",
                    "rule_id": None,
                    "final_alert_level": "UNKNOWN_DRUG",
                    "clinical_effect": "Thuốc chưa có trong CSDL — không thể kết luận an toàn.",
                    "management_advice": "Tra cứu Dược thư/Drugs.com hoặc hỏi ý kiến dược sĩ.",
                    "evidence_source": None,
                }
            )
            continue

        id_a, name_a = res_a
        id_b, name_b = res_b
        canon_pair = tuple(sorted((name_a, name_b)))
        key = frozenset({id_a, id_b})
        if key in rule_map:
            r = rule_map[key]
            results.append(
                {
                    "input_pair": (raw_a, raw_b),
                    "pair": canon_pair,
                    "resolved_layer": "Level1_Rule",
                    "rule_id": int(r["rule_id"]),
                    "final_alert_level": str(r["severity"]),
                    "clinical_effect": str(r["clinical_effect"]),
                    "management_advice": str(r["management_advice"]),
                    "evidence_source": str(r["evidence_source"]),
                }
            )
        else:
            results.append(
                {
                    "input_pair": (raw_a, raw_b),
                    "pair": canon_pair,
                    "resolved_layer": "Level1_Rule",
                    "rule_id": None,
                    "final_alert_level": "NOT_IN_RULES",
                    "clinical_effect": "Chưa có luật DDI xác định cho cặp thuốc này.",
                    "management_advice": "Chuyển sang Tầng 2 ML hoặc tra cứu chuyên gia.",
                    "evidence_source": None,
                }
            )
    return results


# ---------------------------------------------------------------------------
# 4. Leak-Free Validation Splits & Clinical Metrics (CW6-CW11 + PR-AUC)
# ---------------------------------------------------------------------------
def vertex_level_drug_kfold(
    pairs_df: pd.DataFrame,
    drugs_df: pd.DataFrame,
    n_splits: int = 5,
    random_state: int = 42,
) -> List[Dict[str, Any]]:
    """5-fold vertex-level split over drugs (zero drug overlap between train and held-out).

    Produces index labels matching ``pairs_df.index`` (use with ``.loc``):
      - train_idx: pairs where BOTH drugs are NOT in held_out_drugs
      - c2_idx   : Warm-Cold pairs where EXACTLY ONE drug is in held_out_drugs
      - c3_idx   : Cold-Cold pairs where BOTH drugs are in held_out_drugs
    """
    drug_ids = drugs_df["drug_id"].astype(int).values
    classes = drugs_df["pharmacological_class"].astype(str).values

    # Group rare classes (< n_splits) into 'Other_Rare' only for balanced drug partitioning
    vc = pd.Series(classes).value_counts()
    strat_labels = np.array([c if vc[c] >= n_splits else "Other_Rare" for c in classes])
    if pd.Series(strat_labels).value_counts().min() < n_splits:
        strat_labels = np.zeros(len(drug_ids), dtype=int)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    d1 = pairs_df["drug_id_1"].astype(int).values
    d2 = pairs_df["drug_id_2"].astype(int).values
    idx_all = pairs_df.index.values

    folds: List[Dict[str, Any]] = []
    for fold_num, (_, test_drug_pos) in enumerate(skf.split(drug_ids, strat_labels)):
        held = set(int(x) for x in drug_ids[test_drug_pos])
        in1 = np.isin(d1, list(held))
        in2 = np.isin(d2, list(held))
        train_idx = idx_all[(~in1) & (~in2)]
        c2_idx = idx_all[in1 ^ in2]
        c3_idx = idx_all[in1 & in2]
        folds.append(
            {
                "fold": fold_num,
                "held_out_drugs": sorted(held),
                "train_idx": train_idx,
                "c2_idx": c2_idx,
                "c3_idx": c3_idx,
            }
        )
    return folds


def evaluate_binary_metrics(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    threshold: float = 0.5,
    severity_labels: Optional[Sequence[str]] = None,
) -> Dict[str, float]:
    """Compute clinical & imbalance-aware binary classification metrics."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_prob, dtype=float)
    pred = (yp >= threshold).astype(int)

    has_both = len(np.unique(yt)) == 2
    roc = float(roc_auc_score(yt, yp)) if has_both else float("nan")
    pr = float(average_precision_score(yt, yp)) if yt.sum() > 0 else float("nan")
    fp = int(((pred == 1) & (yt == 0)).sum())
    tn = int(((pred == 0) & (yt == 0)).sum())
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else float("nan")
    oe = float(yt.mean() / yp.mean()) if yp.mean() > 0 else float("nan")

    out: Dict[str, float] = {
        "n": float(len(yt)),
        "prevalence": float(yt.mean()) if len(yt) else float("nan"),
        "roc_auc": roc,
        "pr_auc": pr,
        "recall": float(recall_score(yt, pred, zero_division=0)),
        "precision": float(precision_score(yt, pred, zero_division=0)),
        "f1": float(f1_score(yt, pred, zero_division=0)),
        "f2": float(fbeta_score(yt, pred, beta=2.0, zero_division=0)),
        "fpr": fpr,
        "flag_rate": float(pred.mean()) if len(pred) else float("nan"),
        "brier": float(brier_score_loss(yt, yp)) if len(yt) else float("nan"),
        "oe_ratio": oe,
        "threshold": float(threshold),
    }

    if severity_labels is not None:
        sev = np.asarray(severity_labels, dtype=str)
        maj_mask = sev == "Major"
        if maj_mask.any():
            out["major_recall"] = float(pred[maj_mask].mean())
        else:
            out["major_recall"] = float("nan")
    return out


def net_benefit(y_true: Sequence[int], y_prob: Sequence[float], pt: float) -> float:
    """Decision Curve Analysis (DCA) Net Benefit (mirrors Lesson 2 CW8, p. 51)."""
    yt = np.asarray(y_true, dtype=int)
    pred = (np.asarray(y_prob, dtype=float) >= pt).astype(int)
    n = len(yt)
    if n == 0 or pt >= 1.0:
        return 0.0
    tp = int(((pred == 1) & (yt == 1)).sum())
    fp = int(((pred == 1) & (yt == 0)).sum())
    return (tp / n) - (fp / n) * (pt / (1.0 - pt))


def select_threshold_for_recall(
    y_true: Sequence[int], y_prob: Sequence[float], min_recall: float = 0.85
) -> float:
    """Select threshold in [0.05, 0.90] maximizing precision (ties broken by higher threshold)
    subject to Recall >= min_recall (minimizes Alert Fatigue).

    If no threshold in the grid achieves min_recall, falls back to the threshold achieving
    the highest Recall (ties broken by highest precision, then highest threshold; or 0.05
    if maximum Recall across the grid is 0).
    """
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_prob, dtype=float)
    grid = np.linspace(0.05, 0.90, 86)

    best_t: Optional[float] = None
    best_prec = -1.0

    fallback_t = float(grid[0])
    fallback_key = (-1.0, -1.0, -1.0)  # (recall, precision, threshold)
    max_rec_seen = 0.0

    for t in grid:
        tf = float(t)
        pred = (yp >= tf).astype(int)
        rec = float(recall_score(yt, pred, zero_division=0))
        prec = float(precision_score(yt, pred, zero_division=0))

        if rec > max_rec_seen:
            max_rec_seen = rec
        key = (rec, prec, tf)
        if key > fallback_key:
            fallback_key = key
            fallback_t = tf

        if rec >= min_recall and (prec > best_prec or (prec == best_prec and tf > (best_t or -1.0))):
            best_prec = prec
            best_t = tf

    if best_t is not None:
        return best_t
    return fallback_t if max_rec_seen > 0.0 else float(grid[0])


# ---------------------------------------------------------------------------
# 5. Model Builders & Comparison Harness (Lesson 2 CW6 Upgraded)
# ---------------------------------------------------------------------------
def build_lr_pipeline(C: float = 1.0) -> Pipeline:
    """Logistic Regression Pipeline (prevents scaling/imputation leakage).

    Compatible with scikit-learn 1.4-1.9 (``C``) and 1.10+ (``alpha = 1/C``).
    """
    if C <= 0:
        raise ValueError(f"C must be positive, got {C}")
    lr_kwargs: Dict[str, Any] = {"max_iter": 1000, "random_state": 0}
    if _LR_SUPPORTS_ALPHA:
        lr_kwargs["alpha"] = 1.0 / float(C)
    else:
        lr_kwargs["C"] = float(C)
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(**lr_kwargs)),
        ]
    )


def build_gb_pipeline(
    n_estimators: int = 100,
    learning_rate: float = 0.1,
    max_depth: int = 3,
    min_samples_leaf: int = 5,
    subsample: float = 1.0,
    random_state: int = 0,
) -> Pipeline:
    """Gradient Boosting Pipeline (matches Lesson 2 CW6 defaults + regularization)."""
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "clf",
                GradientBoostingClassifier(
                    n_estimators=n_estimators,
                    learning_rate=learning_rate,
                    max_depth=max_depth,
                    min_samples_leaf=min_samples_leaf,
                    subsample=subsample,
                    random_state=random_state,
                ),
            ),
        ]
    )


def _fit_maybe_tuned_gb(
    X_train: pd.DataFrame, y_train: np.ndarray, tune_gb: bool, random_state: int
) -> Pipeline:
    if not tune_gb:
        pipe = build_gb_pipeline(
            n_estimators=100, learning_rate=0.05, max_depth=3, min_samples_leaf=5, subsample=0.85, random_state=random_state
        )
        pipe.fit(X_train, y_train)
        return pipe

    base = build_gb_pipeline(random_state=random_state)
    param_grid = {
        "clf__n_estimators": [80, 140],
        "clf__learning_rate": [0.05, 0.1],
        "clf__max_depth": [2, 3],
        "clf__min_samples_leaf": [5],
        "clf__subsample": [0.85],
    }
    inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=random_state)
    gs = GridSearchCV(
        base, param_grid=param_grid, scoring="average_precision", cv=inner_cv, n_jobs=1
    )
    gs.fit(X_train, y_train)
    return gs.best_estimator_


def _fit_maybe_tuned_lr(
    X_train: pd.DataFrame, y_train: np.ndarray, tune_lr: bool, random_state: int
) -> Pipeline:
    if not tune_lr:
        pipe = build_lr_pipeline(C=1.0)
        pipe.fit(X_train, y_train)
        return pipe
    inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=random_state)
    c_grid = [0.05, 0.1, 0.3, 1.0, 3.0, 10.0]
    param_grid = (
        {"clf__alpha": [1.0 / c for c in c_grid]}
        if _LR_SUPPORTS_ALPHA
        else {"clf__C": c_grid}
    )
    gs = GridSearchCV(
        build_lr_pipeline(),
        param_grid=param_grid,
        scoring="average_precision",
        cv=inner_cv,
        n_jobs=1,
    )
    gs.fit(X_train, y_train)
    return gs.best_estimator_


def train_and_compare_models(
    features_df: pd.DataFrame,
    drugs_df: Optional[pd.DataFrame] = None,
    feature_cols: Sequence[str] = FEATURE_SET_B_COLS,
    n_splits: int = 5,
    random_state: int = 42,
    tune_gb: bool = True,
    tune_lr: bool = True,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Compare LogisticRegression vs GradientBoosting (CW6 baseline + tuned) on C1 (and C2/C3)."""
    work_df = features_df if features_df.index.is_unique else features_df.reset_index(drop=True)
    X = work_df[list(feature_cols)].astype(float)
    y_ser = work_df["has_ddi"].astype(int)
    sev_ser = work_df["severity_label"].astype(str)
    y = y_ser.values
    sev = sev_ser.values

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    model_names = ["LogisticRegression", "GradientBoosting"]
    oof_c1: Dict[str, np.ndarray] = {m: np.zeros(len(work_df)) for m in model_names}

    for tr_idx, te_idx in skf.split(X, y):
        Xtr, ytr = X.iloc[tr_idx], y[tr_idx]
        Xte = X.iloc[te_idx]

        lr = _fit_maybe_tuned_lr(Xtr, ytr, tune_lr=tune_lr, random_state=random_state)
        gb = _fit_maybe_tuned_gb(Xtr, ytr, tune_gb=tune_gb, random_state=random_state)

        oof_c1["LogisticRegression"][te_idx] = lr.predict_proba(Xte)[:, 1]
        oof_c1["GradientBoosting"][te_idx] = gb.predict_proba(Xte)[:, 1]

    summary_rows: List[Dict[str, Any]] = []
    for m in model_names:
        metrics = evaluate_binary_metrics(y, oof_c1[m], threshold=threshold, severity_labels=sev)
        summary_rows.append({"regime": "C1_Pair_CV", "model": m, **metrics})

    # Optional C2 (Warm-Cold) and C3 (Cold-Cold) vertex-level evaluation
    oof_c2: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    oof_c3: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    if drugs_df is not None:
        folds = vertex_level_drug_kfold(work_df, drugs_df, n_splits=n_splits, random_state=random_state)
        for m in model_names:
            c2_y, c2_p, c2_s = [], [], []
            c3_y, c3_p, c3_s = [], [], []
            for fold in folds:
                tr_idx = fold["train_idx"]
                Xtr, ytr = X.loc[tr_idx], y_ser.loc[tr_idx].values
                if m == "LogisticRegression":
                    clf = _fit_maybe_tuned_lr(Xtr, ytr, tune_lr=tune_lr, random_state=random_state)
                else:
                    clf = _fit_maybe_tuned_gb(Xtr, ytr, tune_gb=tune_gb, random_state=random_state)

                if len(fold["c2_idx"]) > 0:
                    c2_idx = fold["c2_idx"]
                    c2_y.extend(y_ser.loc[c2_idx].values)
                    c2_p.extend(clf.predict_proba(X.loc[c2_idx])[:, 1])
                    c2_s.extend(sev_ser.loc[c2_idx].values)
                if len(fold["c3_idx"]) > 0:
                    c3_idx = fold["c3_idx"]
                    c3_y.extend(y_ser.loc[c3_idx].values)
                    c3_p.extend(clf.predict_proba(X.loc[c3_idx])[:, 1])
                    c3_s.extend(sev_ser.loc[c3_idx].values)

            oof_c2[m] = (np.array(c2_y), np.array(c2_p), np.array(c2_s))
            oof_c3[m] = (np.array(c3_y), np.array(c3_p), np.array(c3_s))
            summary_rows.append(
                {
                    "regime": "C2_WarmCold",
                    "model": m,
                    **evaluate_binary_metrics(c2_y, c2_p, threshold=threshold, severity_labels=c2_s),
                }
            )
            summary_rows.append(
                {
                    "regime": "C3_ColdCold",
                    "model": m,
                    **evaluate_binary_metrics(c3_y, c3_p, threshold=threshold, severity_labels=c3_s),
                }
            )

    # Fit final models on full dataset for live Hybrid CDSS inference demo
    final_lr = _fit_maybe_tuned_lr(X, y, tune_lr=tune_lr, random_state=random_state)
    final_gb = _fit_maybe_tuned_gb(X, y, tune_gb=tune_gb, random_state=random_state)

    return {
        "summary": pd.DataFrame(summary_rows),
        "oof_c1": oof_c1,
        "oof_c2": oof_c2,
        "oof_c3": oof_c3,
        "final_models": {"LogisticRegression": final_lr, "GradientBoosting": final_gb},
    }


# ---------------------------------------------------------------------------
# 6. Two-Layer Hybrid CDSS Inference + Audit Log (NO egfr parameter)
# ---------------------------------------------------------------------------
def _top_linear_drivers(
    model: Pipeline, x_row: pd.DataFrame, top_k: int = 3
) -> List[Tuple[str, float]]:
    if "scaler" in model.named_steps and "clf" in model.named_steps:
        clf = model.named_steps["clf"]
        if hasattr(clf, "coef_"):
            z = model.named_steps["scaler"].transform(model.named_steps["imputer"].transform(x_row))[0]
            contrib = z * clf.coef_[0]
            idx = np.argsort(np.abs(contrib))[::-1][:top_k]
            return [(str(x_row.columns[i]), round(float(contrib[i]), 3)) for i in idx]
    return []


def _top_tree_importance_drivers(
    model: Pipeline, x_row: pd.DataFrame, top_k: int = 3
) -> List[Tuple[str, float]]:
    if "clf" in model.named_steps:
        clf = model.named_steps["clf"]
        if hasattr(clf, "feature_importances_"):
            imp = np.asarray(clf.feature_importances_, dtype=float)
            idx = np.argsort(imp)[::-1][:top_k]
            return [(str(x_row.columns[i]), round(float(imp[i]), 4)) for i in idx]
    return []


def kiem_tra_ddi_hybrid(
    don: Sequence[str],
    rules_df: pd.DataFrame,
    drugs_df: pd.DataFrame,
    aliases_df: Optional[pd.DataFrame],
    model: Optional[Pipeline],
    feature_cols: Sequence[str] = FEATURE_SET_B_COLS,
    model_version: str = "LR_SetB_v1",
    tau_low: float = 0.25,
    tau_high: float = 0.55,
    explainer_fn: Optional[Callable[[pd.DataFrame], List[Tuple[str, float]]]] = None,
    ml_enabled: bool = True,
) -> Dict[str, Any]:
    """Run 2-Layer Hybrid CDSS: Layer 1 SQL Rules -> Layer 2 ML Risk Scorer + Audit Log.

    Supports kill switch via ml_enabled=False (Lesson 3, p. 43).
    """
    if isinstance(don, (str, bytes)):
        raise TypeError("don must be a sequence of drug names (e.g. list[str]), not str/bytes.")
    if not (0.0 <= tau_low <= tau_high <= 1.0):
        raise ValueError(
            f"Invalid thresholds: expected 0.0 <= tau_low <= tau_high <= 1.0, "
            f"got tau_low={tau_low}, tau_high={tau_high}."
        )
    if ml_enabled and model is None:
        raise ValueError("model is required when ml_enabled=True.")

    session_id = str(uuid.uuid4())
    resolver = _build_name_resolver(drugs_df, aliases_df)
    by_id = {int(r["drug_id"]): r for _, r in drugs_df.iterrows()}

    level1_all = kiem_tra_ddi_level1(don, rules_df, drugs_df, aliases_df)
    results: List[Dict[str, Any]] = []
    audit_logs: List[Dict[str, Any]] = []
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

    for rec in level1_all:
        raw_a, raw_b = rec["input_pair"]
        log_a = "<NULL>" if raw_a is None else str(raw_a)
        log_b = "<NULL>" if raw_b is None else str(raw_b)

        if rec["resolved_layer"] == "Unknown_Drug":
            out = {**rec, "ml_probability": None, "top_drivers": [], "explanation_note": None}
            results.append(out)
            audit_logs.append(
                {
                    "session_id": session_id,
                    "input_drug_a": log_a,
                    "input_drug_b": log_b,
                    "drug_id_1": None,
                    "drug_id_2": None,
                    "resolved_layer": "Unknown_Drug",
                    "rule_id": None,
                    "ml_model_version": None,
                    "ml_probability": None,
                    "final_alert_level": "UNKNOWN_DRUG",
                    "explanation_json": json.dumps({"reason": rec["clinical_effect"]}, ensure_ascii=False),
                    "queried_at": now_iso,
                }
            )
            continue

        id_a, _ = resolver[str(raw_a).strip().lower()]
        id_b, _ = resolver[str(raw_b).strip().lower()]
        id1, id2 = (id_a, id_b) if id_a < id_b else (id_b, id_a)

        if rec["rule_id"] is not None:
            # Tier 1 confirmed clinical alert (deterministic; matches SQL InteractionLogs)
            tier1_alert = f"TIER1_{rec['final_alert_level'].upper()}"
            out = {
                **rec,
                "final_alert_level": tier1_alert,
                "ml_probability": None,
                "top_drivers": [],
                "explanation_note": None,
            }
            results.append(out)
            audit_logs.append(
                {
                    "session_id": session_id,
                    "input_drug_a": log_a,
                    "input_drug_b": log_b,
                    "drug_id_1": id1,
                    "drug_id_2": id2,
                    "resolved_layer": "Level1_Rule",
                    "rule_id": rec["rule_id"],
                    "ml_model_version": None,
                    "ml_probability": None,
                    "final_alert_level": tier1_alert,
                    "explanation_json": json.dumps(
                        {"effect": rec["clinical_effect"], "source": rec["evidence_source"]},
                        ensure_ascii=False,
                    ),
                    "queried_at": now_iso,
                }
            )
            continue

        # Not in deterministic rules -> Layer 2 ML Fallback (unless kill switch disabled)
        if not ml_enabled:
            ks_effect = "Chưa có luật DDI xác định cho cặp thuốc này; Tầng 2 ML đang tạm tắt."
            ks_advice = (
                "Tầng 2 ML đang tắt (kill switch). "
                "Cần dược sĩ/bác sĩ tra cứu Dược thư/Drugs.com thủ công."
            )
            out = {
                **rec,
                "resolved_layer": "ML_Disabled_Fallback",
                "ml_probability": None,
                "final_alert_level": "ML_DISABLED",
                "clinical_effect": ks_effect,
                "management_advice": ks_advice,
                "top_drivers": [],
                "explanation_note": None,
            }
            results.append(out)
            audit_logs.append(
                {
                    "session_id": session_id,
                    "input_drug_a": log_a,
                    "input_drug_b": log_b,
                    "drug_id_1": id1,
                    "drug_id_2": id2,
                    "resolved_layer": "ML_Disabled_Fallback",
                    "rule_id": None,
                    "ml_model_version": None,
                    "ml_probability": None,
                    "final_alert_level": "ML_DISABLED",
                    "explanation_json": json.dumps(
                        {"reason": "ML layer disabled via kill switch (ml_enabled=False)"},
                        ensure_ascii=False,
                    ),
                    "queried_at": now_iso,
                }
            )
            continue

        assert model is not None
        feats = compute_pair_features(by_id[id1], by_id[id2])
        x_row = pd.DataFrame([{c: feats[c] for c in feature_cols}], dtype=float)
        prob = float(model.predict_proba(x_row)[0, 1])

        driver_note: Optional[str] = None
        if explainer_fn is not None:
            drivers = explainer_fn(x_row)
        else:
            drivers = _top_linear_drivers(model, x_row, top_k=3)
            if not drivers:
                drivers = _top_tree_importance_drivers(model, x_row, top_k=3)
                if drivers:
                    driver_note = _GB_GLOBAL_IMPORTANCE_NOTE

        if prob >= tau_high:
            alert = "TIER2_HIGH"
            advice = "Nghi ngờ tương tác nguy cơ cao (ngoài kho luật). Cần dược sĩ/bác sĩ kiểm tra trước khi kê đơn."
        elif prob >= tau_low:
            alert = "TIER3_MONITOR"
            advice = "Nguy cơ trung bình theo mô hình ML. Theo dõi lâm sàng / tra cứu bổ sung (không chặn đơn)."
        else:
            alert = "LOW_RISK"
            advice = "Nguy cơ tương tác dự đoán thấp (chưa ghi nhận trong kho luật; không bảo đảm tuyệt đối an toàn)."

        effect_txt = f"Dự báo ML ({model_version}): P(DDI) = {prob:.1%}"
        if driver_note:
            effect_txt = f"{effect_txt} {driver_note}"

        out = {
            "input_pair": (raw_a, raw_b),
            "pair": rec["pair"],
            "resolved_layer": "Level2_ML",
            "rule_id": None,
            "final_alert_level": alert,
            "ml_probability": round(prob, 4),
            "top_drivers": drivers,
            "explanation_note": driver_note,
            "clinical_effect": effect_txt,
            "management_advice": advice,
            "evidence_source": f"ML Model {model_version} (trained on DDInter + FDA/ATC)",
        }
        results.append(out)
        expl_payload: Dict[str, Any] = {"top_drivers": drivers}
        if driver_note:
            expl_payload["note"] = driver_note
        audit_logs.append(
            {
                "session_id": session_id,
                "input_drug_a": log_a,
                "input_drug_b": log_b,
                "drug_id_1": id1,
                "drug_id_2": id2,
                "resolved_layer": "Level2_ML",
                "rule_id": None,
                "ml_model_version": model_version,
                "ml_probability": round(prob, 4),
                "final_alert_level": alert,
                "explanation_json": json.dumps(expl_payload, ensure_ascii=False),
                "queried_at": now_iso,
            }
        )

    return {
        "session_id": session_id,
        "results": results,
        "audit_logs": audit_logs,
        "disclaimer": CLINICAL_DISCLAIMER,
    }


def save_audit_logs_to_sql(audit_logs: Sequence[Mapping[str, Any]], engine: Any) -> int:
    """Persist audit logs into dbo.InteractionLogs with explicit SQL-safe types (no NaN leaks)."""
    if not audit_logs:
        return 0
    from sqlalchemy import text

    stmt = text(
        """
        INSERT INTO dbo.InteractionLogs (
            session_id, input_drug_a, input_drug_b, drug_id_1, drug_id_2,
            resolved_layer, rule_id, ml_model_version, ml_probability,
            final_alert_level, explanation_json, queried_at
        ) VALUES (
            :session_id, :input_drug_a, :input_drug_b, :drug_id_1, :drug_id_2,
            :resolved_layer, :rule_id, :ml_model_version, :ml_probability,
            :final_alert_level, :explanation_json, :queried_at
        )
        """
    )

    def _opt_int(val: Any) -> Optional[int]:
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return None
        return int(val)

    def _opt_float(val: Any) -> Optional[float]:
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return None
        return float(val)

    rows = [
        {
            "session_id": str(r["session_id"]),
            "input_drug_a": str(r["input_drug_a"]),
            "input_drug_b": str(r["input_drug_b"]),
            "drug_id_1": _opt_int(r.get("drug_id_1")),
            "drug_id_2": _opt_int(r.get("drug_id_2")),
            "resolved_layer": str(r["resolved_layer"]),
            "rule_id": _opt_int(r.get("rule_id")),
            "ml_model_version": None if r.get("ml_model_version") is None else str(r["ml_model_version"]),
            "ml_probability": _opt_float(r.get("ml_probability")),
            "final_alert_level": str(r["final_alert_level"]),
            "explanation_json": None if r.get("explanation_json") is None else str(r["explanation_json"]),
            "queried_at": str(r["queried_at"]),
        }
        for r in audit_logs
    ]

    with engine.begin() as conn:
        conn.execute(stmt, rows)
    return len(rows)
