"""Unit & integration tests for the DDI Hybrid CDSS project (TDD).

Run via pytest from project root:
    pytest -v
"""

from __future__ import annotations

import inspect
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
SQL_DIR = PROJECT_DIR / "sql"
SRC_DIR = PROJECT_DIR / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import ddi_core as core  # noqa: E402


@pytest.fixture(scope="module")
def dataset():
    return core.load_ddi_dataset(source="snapshot", data_dir=DATA_DIR)


@pytest.fixture(scope="module")
def trained_models(dataset):
    return core.train_and_compare_models(
        dataset["features_df"],
        feature_cols=core.FEATURE_SET_B_COLS,
        n_splits=5,
        random_state=42,
        tune_gb=False,
        tune_lr=True,
    )


# ---------------------------------------------------------------------------
# 1. Strict Scope Boundary Tests (NO metformin / NO eGFR parameter)
# ---------------------------------------------------------------------------
def test_no_metformin_anywhere_in_data_or_sql():
    for folder in (DATA_DIR, SQL_DIR):
        for fp in folder.iterdir():
            if fp.suffix.lower() in {".csv", ".sql"}:
                content = fp.read_text(encoding="utf-8").lower()
                # Allow exclusion comment in SQL headers, forbid actual drug rows/INSERTs
                if fp.suffix.lower() == ".csv":
                    assert "metformin" not in content, f"Unexpected 'metformin' in {fp.name}"
                elif fp.name != "04_verify_queries.sql":
                    non_comment = "\n".join(
                        line for line in content.splitlines() if not line.strip().startswith("--")
                    )
                    assert "metformin" not in non_comment, f"Unexpected 'metformin' in SQL body of {fp.name}"


def test_functions_have_no_egfr_parameter():
    for fn in (core.kiem_tra_ddi_level1, core.kiem_tra_ddi_hybrid):
        sig = inspect.signature(fn)
        assert "egfr" not in sig.parameters, f"{fn.__name__} must not accept egfr"


# ---------------------------------------------------------------------------
# 2. Data Integrity & Seed Rules Tests
# ---------------------------------------------------------------------------
def test_dataset_dimensions_and_canonical_order(dataset):
    drugs = dataset["drugs"]
    pairs = dataset["pairs"]
    rules = dataset["rules"]
    assert len(drugs) == 34
    assert len(pairs) == 34 * 33 // 2 == 561
    assert len(rules) == 3
    assert (pairs["drug_id_1"] < pairs["drug_id_2"]).all()
    assert pairs[["drug_id_1", "drug_id_2"]].drop_duplicates().shape[0] == 561
    assert pairs["has_ddi"].isin([0, 1]).all()
    assert drugs.isna().sum().sum() == 0
    assert pairs["severity_label"].isna().sum() == 0
    assert int((pairs["severity_label"] == "None").sum()) == 24
    assert int((dataset["features_df"]["severity_label"] == "None").sum()) == 24
    assert pairs["severity_label"].isin({"Major", "Moderate", "Minor", "Unknown", "None"}).all()
    assert pairs["reference_source"].str.len().min() > 0


def test_three_cau5_seed_rules_present_and_positive(dataset):
    pairs = dataset["pairs"]
    rules = dataset["rules"]
    expected = {
        frozenset({"warfarin", "ibuprofen"}),
        frozenset({"enalapril", "spironolactone"}),
        frozenset({"simvastatin", "clarithromycin"}),
    }
    actual_rules = {
        frozenset({r["drug_name_1"], r["drug_name_2"]}) for _, r in rules.iterrows()
    }
    assert actual_rules == expected
    assert (rules["is_seed_rule"] == 1).all()

    for pair_set in expected:
        a, b = sorted(pair_set)
        row = pairs[
            ((pairs["drug_name_1"] == a) & (pairs["drug_name_2"] == b))
            | ((pairs["drug_name_1"] == b) & (pairs["drug_name_2"] == a))
        ]
        assert len(row) == 1
        assert int(row["has_ddi"].iloc[0]) == 1


# ---------------------------------------------------------------------------
# 3. Feature Symmetry & SQL-Python Parity Tests
# ---------------------------------------------------------------------------
def test_compute_pair_features_order_invariance(dataset):
    drugs = dataset["drugs"].set_index("generic_name")
    test_pairs = [
        ("warfarin", "ibuprofen"),
        ("enalapril", "spironolactone"),
        ("simvastatin", "clarithromycin"),
        ("verapamil", "paracetamol"),
        ("fluoxetine", "metoprolol"),
    ]
    for a, b in test_pairs:
        fa = core.compute_pair_features(drugs.loc[a], drugs.loc[b])
        fb = core.compute_pair_features(drugs.loc[b], drugs.loc[a])
        assert fa == fb, f"Asymmetric features for ({a}, {b})"


def test_verapamil_paracetamol_no_false_cyp_self_interaction(dataset):
    drugs = dataset["drugs"].set_index("generic_name")
    f = core.compute_pair_features(drugs.loc["verapamil"], drugs.loc["paracetamol"])
    # Verapamil is BOTH CYP3A4 substrate and inhibitor; paracetamol is neither
    assert f["pk_cyp3a4_inh_sub"] == 0
    assert f["pk_total_inh_sub"] == 0


def test_snapshot_sql_python_feature_parity(dataset):
    drugs = dataset["drugs"].set_index("drug_id")
    snap = dataset["features_df"]
    assert len(snap) == 561

    # Verify every column expected by Feature Set A and B exists
    for col in core.FEATURE_SET_B_COLS:
        assert col in snap.columns, f"Missing feature column {col} in snapshot"

    # Verify exact numerical parity across all 561 rows
    for _, row in snap.iterrows():
        d1 = drugs.loc[int(row["drug_id_1"])]
        d2 = drugs.loc[int(row["drug_id_2"])]
        py_f = core.compute_pair_features(d1, d2)
        for col in core.FEATURE_SET_B_COLS:
            assert int(row[col]) == int(py_f[col]), (
                f"Mismatch on pair ({row['drug_name_1']}, {row['drug_name_2']}) col={col}"
            )

    # Verify SQL View defines every single feature column
    view_sql = (SQL_DIR / "03_views_procs.sql").read_text(encoding="utf-8")
    for col in core.FEATURE_SET_B_COLS:
        assert re.search(rf"\bAS\s+{re.escape(col)}\b", view_sql), (
            f"SQL View missing column alias: {col}"
        )


# ---------------------------------------------------------------------------
# 4. Level 1 & Classwork 10 Blind-Spot Tests
# ---------------------------------------------------------------------------
def test_level1_order_invariance_and_alias_normalization(dataset):
    r1 = core.kiem_tra_ddi_level1(["warfarin", "ibuprofen"], dataset["rules"], dataset["drugs"], dataset["aliases"])
    r2 = core.kiem_tra_ddi_level1(["Ibuprofen", "Coumadin"], dataset["rules"], dataset["drugs"], dataset["aliases"])
    assert len(r1) == 1 and len(r2) == 1
    assert r1[0]["final_alert_level"] == "Major"
    assert r2[0]["final_alert_level"] == "Major"
    assert r1[0]["pair"] == r2[0]["pair"]


def test_cw10_prescription_reveals_level1_blind_spot(dataset):
    don = ["enalapril", "spironolactone", "ibuprofen"]
    alerts = core.kiem_tra_ddi_level1(don, dataset["rules"], dataset["drugs"], dataset["aliases"])
    flagged_sets = {frozenset(a["pair"]) for a in alerts if a["final_alert_level"] in {"Major", "Moderate", "Contraindicated"}}
    assert flagged_sets == {frozenset({"enalapril", "spironolactone"})}
    # enalapril+ibuprofen and spironolactone+ibuprofen are NOT in 3 seed rules
    not_in_rules = {frozenset(a["pair"]) for a in alerts if a["final_alert_level"] == "NOT_IN_RULES"}
    assert frozenset({"enalapril", "ibuprofen"}) in not_in_rules
    assert frozenset({"spironolactone", "ibuprofen"}) in not_in_rules


# ---------------------------------------------------------------------------
# 5. Leak-Free Vertex-Level C2 / C3 Split Tests
# ---------------------------------------------------------------------------
def test_vertex_level_drug_kfold_no_drug_leakage(dataset):
    folds = core.vertex_level_drug_kfold(dataset["features_df"], dataset["drugs"], n_splits=5, random_state=42)
    assert len(folds) == 5
    seen_c3 = set()
    for fold in folds:
        tr = fold["train_idx"]
        c2 = fold["c2_idx"]
        c3 = fold["c3_idx"]
        held = set(fold["held_out_drugs"])

        df = dataset["features_df"]
        train_drugs = set(df.loc[tr, "drug_id_1"]) | set(df.loc[tr, "drug_id_2"])
        assert train_drugs.isdisjoint(held), "Drug leaked into train set!"
        assert set(tr).isdisjoint(set(c2))
        assert set(tr).isdisjoint(set(c3))
        assert set(c2).isdisjoint(set(c3))

        for i in c2:
            in_held = int(df.loc[i, "drug_id_1"] in held) + int(df.loc[i, "drug_id_2"] in held)
            assert in_held == 1
        for i in c3:
            in_held = int(df.loc[i, "drug_id_1"] in held) + int(df.loc[i, "drug_id_2"] in held)
            assert in_held == 2
        seen_c3 |= set(c3)
    assert len(seen_c3) > 0


# ---------------------------------------------------------------------------
# 6. ML Symmetry, Hybrid CDSS & Unknown_Drug Safety Tests
# ---------------------------------------------------------------------------
def test_ml_prediction_symmetry_and_hybrid_unknown_drug(dataset, trained_models):
    lr_model = trained_models["final_models"]["LogisticRegression"]
    gb_model = trained_models["final_models"]["GradientBoosting"]
    drugs = dataset["drugs"].set_index("generic_name")

    for a, b in [("enalapril", "ibuprofen"), ("warfarin", "naproxen"), ("pravastatin", "azithromycin")]:
        fa = pd.DataFrame([core.compute_pair_features(drugs.loc[a], drugs.loc[b])])[core.FEATURE_SET_B_COLS]
        fb = pd.DataFrame([core.compute_pair_features(drugs.loc[b], drugs.loc[a])])[core.FEATURE_SET_B_COLS]
        assert abs(lr_model.predict_proba(fa)[0, 1] - lr_model.predict_proba(fb)[0, 1]) < 1e-12
        assert abs(gb_model.predict_proba(fa)[0, 1] - gb_model.predict_proba(fb)[0, 1]) < 1e-12

    hybrid_out = core.kiem_tra_ddi_hybrid(
        ["enalapril", "spironolactone", "ibuprofen", "thuoc_la_xyz"],
        dataset["rules"],
        dataset["drugs"],
        dataset["aliases"],
        model=lr_model,
        feature_cols=core.FEATURE_SET_B_COLS,
        model_version="LR_SetB_test",
        tau_low=0.25,
        tau_high=0.55,
    )
    layers = {r["resolved_layer"] for r in hybrid_out["results"]}
    assert "Level1_Rule" in layers
    assert "Level2_ML" in layers
    assert "Unknown_Drug" in layers
    assert len(hybrid_out["audit_logs"]) == len(hybrid_out["results"])
    for res_row, log_row in zip(hybrid_out["results"], hybrid_out["audit_logs"]):
        assert res_row["final_alert_level"] == log_row["final_alert_level"]
        if res_row["resolved_layer"] == "Level2_ML":
            assert res_row["final_alert_level"] in {"TIER2_HIGH", "TIER3_MONITOR", "LOW_RISK"}
        elif res_row["resolved_layer"] == "Level1_Rule":
            assert res_row["final_alert_level"].startswith("TIER1_")
    assert "không thay thế" in hybrid_out["disclaimer"].lower()


# ---------------------------------------------------------------------------
# 7. SQL Script Structural Checks
# ---------------------------------------------------------------------------
def test_sql_scripts_structure():
    schema_sql = (SQL_DIR / "01_schema.sql").read_text(encoding="utf-8")
    seed_sql = (SQL_DIR / "02_seed_data.sql").read_text(encoding="utf-8")
    views_sql = (SQL_DIR / "03_views_procs.sql").read_text(encoding="utf-8")
    verify_sql = (SQL_DIR / "04_verify_queries.sql").read_text(encoding="utf-8")

    for tbl in ["dbo.Drugs", "dbo.DrugAliases", "dbo.DrugRules_DDI", "dbo.DDI_LabeledPairs", "dbo.InteractionLogs"]:
        assert tbl in schema_sql
    assert "CHECK (drug_id_1 < drug_id_2)" in schema_sql
    assert "SET IDENTITY_INSERT dbo.Drugs ON;" in seed_sql
    assert "dbo.vw_DDI_Pair_Features" in views_sql
    assert "dbo.fn_GetPairFeatures" in views_sql
    assert "dbo.usp_CheckDDI_Level1" in views_sql
    assert "fn_GetPairFeatures" in verify_sql


# ---------------------------------------------------------------------------
# 8. GitHub Codespaces, T-SQL Batch Splitter & SQL DateTime Compatibility
# ---------------------------------------------------------------------------
def test_codespaces_config_and_tsql_batch_splitter():
    import json

    devcontainer_path = PROJECT_DIR / ".devcontainer" / "devcontainer.json"
    compose_path = PROJECT_DIR / ".devcontainer" / "docker-compose.yml"
    init_sh_path = PROJECT_DIR / ".devcontainer" / "init_codespace.sh"
    assert devcontainer_path.exists()
    assert compose_path.exists()
    assert init_sh_path.exists()

    dc = json.loads(devcontainer_path.read_text(encoding="utf-8"))
    assert dc["service"] == "app"
    assert dc["dockerComposeFile"] == "docker-compose.yml"

    compose_txt = compose_path.read_text(encoding="utf-8")
    assert "mcr.microsoft.com/mssql/server:2022-latest" in compose_txt
    assert "DDI_DEFAULT_SOURCE: mssql_remote" in compose_txt

    scripts_dir = PROJECT_DIR / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import init_sqlserver  # noqa: E402

    for name in ("01_schema.sql", "02_seed_data.sql", "03_views_procs.sql", "04_verify_queries.sql"):
        batches = init_sqlserver.split_tsql_batches((SQL_DIR / name).read_text(encoding="utf-8"))
        assert len(batches) > 0, f"No batches parsed for {name}"
        for b in batches:
            assert not re.match(r"(?im)^\s*GO\s*$", b)


def test_audit_log_datetime_format_sql_compatible(dataset, trained_models):
    out = core.kiem_tra_ddi_hybrid(
        ["warfarin", "ibuprofen", "thuoc_la_xyz"],
        dataset["rules"],
        dataset["drugs"],
        dataset["aliases"],
        model=trained_models["final_models"]["LogisticRegression"],
        feature_cols=core.FEATURE_SET_B_COLS,
    )
    assert len(out["audit_logs"]) == 3
    for row in out["audit_logs"]:
        ts = row["queried_at"]
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}", ts), (
            f"Timestamp {ts!r} not SQL DATETIME2-safe"
        )


# ---------------------------------------------------------------------------
# 9. QC Regression & Edge-Case Tests (Non-RangeIndex, Threshold, Kill Switch, Dedup, GB xAI)
# ---------------------------------------------------------------------------
def test_c2_c3_training_handles_non_range_index_dataframe(dataset):
    sliced_df = dataset["features_df"].iloc[10:].copy()
    assert sliced_df.index[0] == 10

    res = core.train_and_compare_models(
        sliced_df,
        drugs_df=dataset["drugs"],
        feature_cols=core.FEATURE_SET_B_COLS,
        n_splits=5,
        random_state=42,
        tune_gb=False,
        tune_lr=False,
    )
    regimes = set(res["summary"]["regime"])
    assert {"C1_Pair_CV", "C2_WarmCold", "C3_ColdCold"}.issubset(regimes)
    assert len(res["oof_c1"]["LogisticRegression"]) == len(sliced_df)
    assert len(res["oof_c2"]["LogisticRegression"][0]) > 0


def test_select_threshold_for_recall_normal_and_fallback(dataset, trained_models):
    y_true = dataset["features_df"]["has_ddi"].astype(int).values
    y_prob_lr = trained_models["oof_c1"]["LogisticRegression"]

    # Normal attainable target
    t_85 = core.select_threshold_for_recall(y_true, y_prob_lr, min_recall=0.85)
    assert (y_prob_lr >= t_85)[y_true == 1].mean() >= 0.85

    # Unattainable min_recall on LR OOF -> must fall back to max-recall threshold (not 0.50!)
    t_99 = core.select_threshold_for_recall(y_true, y_prob_lr, min_recall=0.99)
    assert t_99 < 0.20
    rec_at_t99 = (y_prob_lr >= t_99)[y_true == 1].mean()
    rec_at_005 = (y_prob_lr >= 0.05)[y_true == 1].mean()
    assert abs(rec_at_t99 - rec_at_005) < 1e-12

    # All probabilities below minimum grid value (0.05) -> returns 0.05
    t_tiny = core.select_threshold_for_recall([1, 1, 0, 0], [0.01, 0.02, 0.0, 0.0], min_recall=0.85)
    assert abs(t_tiny - 0.05) < 1e-12


def test_kill_switch_logs_all_pairs_and_updates_advice(dataset):
    out = core.kiem_tra_ddi_hybrid(
        ["warfarin", "ibuprofen", "enalapril", "thuoc_la_xyz"],
        dataset["rules"],
        dataset["drugs"],
        dataset["aliases"],
        model=None,
        ml_enabled=False,
    )
    assert len(out["results"]) == 6
    assert len(out["audit_logs"]) == 6

    disabled_res = [r for r in out["results"] if r["resolved_layer"] == "ML_Disabled_Fallback"]
    disabled_logs = [l for l in out["audit_logs"] if l["resolved_layer"] == "ML_Disabled_Fallback"]
    assert len(disabled_res) == 2
    assert len(disabled_logs) == 2
    for r, l in zip(disabled_res, disabled_logs):
        assert r["final_alert_level"] == "ML_DISABLED"
        assert l["final_alert_level"] == "ML_DISABLED"
        assert r["ml_probability"] is None
        assert "chuyển sang tầng 2 ml" not in r["management_advice"].lower()
        assert "kill switch" in r["management_advice"].lower()


def test_dedup_aliases_self_pairs_and_input_validation(dataset, trained_models):
    lr_model = trained_models["final_models"]["LogisticRegression"]

    # Empty, 1-drug, known self-pairs, alias self-pairs, unknown self-pairs -> []
    for don in ([], ["warfarin"], ["thuoc_la"], ["warfarin", "warfarin"], ["warfarin", "Coumadin"], ["thuoc_la", "  THUOC_LA "]):
        assert core.kiem_tra_ddi_level1(don, dataset["rules"], dataset["drugs"], dataset["aliases"]) == []
        hyb = core.kiem_tra_ddi_hybrid(don, dataset["rules"], dataset["drugs"], dataset["aliases"], model=lr_model)
        assert hyb["results"] == [] and hyb["audit_logs"] == []

    # Duplicate drug via alias + 3rd drug -> only 1 alert & 1 audit log
    don_dup = ["warfarin", "Coumadin", "ibuprofen"]
    l1 = core.kiem_tra_ddi_level1(don_dup, dataset["rules"], dataset["drugs"], dataset["aliases"])
    assert len(l1) == 1
    assert l1[0]["pair"] == ("ibuprofen", "warfarin")

    hyb_dup = core.kiem_tra_ddi_hybrid(don_dup, dataset["rules"], dataset["drugs"], dataset["aliases"], model=lr_model)
    assert len(hyb_dup["results"]) == 1
    assert len(hyb_dup["audit_logs"]) == 1
    assert hyb_dup["results"][0]["final_alert_level"] == "TIER1_MAJOR"
    assert hyb_dup["audit_logs"][0]["final_alert_level"] == "TIER1_MAJOR"

    # Generic name takes precedence over colliding alias
    colliding_aliases = pd.DataFrame([{"alias_name": "warfarin", "drug_id": 5}])
    res_priority = core.kiem_tra_ddi_level1(
        ["warfarin", "ibuprofen"], dataset["rules"], dataset["drugs"], colliding_aliases
    )
    assert len(res_priority) == 1
    assert res_priority[0]["pair"] == ("ibuprofen", "warfarin")

    # Reject bare str/bytes and invalid thresholds
    with pytest.raises(TypeError):
        core.kiem_tra_ddi_level1("warfarin", dataset["rules"], dataset["drugs"], dataset["aliases"])
    with pytest.raises(TypeError):
        core.kiem_tra_ddi_hybrid("warfarin", dataset["rules"], dataset["drugs"], dataset["aliases"], model=lr_model)
    for bad_low, bad_high in [(0.8, 0.2), (-0.1, 0.5), (0.2, 1.2)]:
        with pytest.raises(ValueError):
            core.kiem_tra_ddi_hybrid(
                ["enalapril", "ibuprofen"],
                dataset["rules"],
                dataset["drugs"],
                dataset["aliases"],
                model=lr_model,
                tau_low=bad_low,
                tau_high=bad_high,
            )


def test_gb_hybrid_global_importance_fallback(dataset, trained_models):
    import json

    gb_model = trained_models["final_models"]["GradientBoosting"]
    out = core.kiem_tra_ddi_hybrid(
        ["enalapril", "ibuprofen"],
        dataset["rules"],
        dataset["drugs"],
        dataset["aliases"],
        model=gb_model,
        feature_cols=core.FEATURE_SET_B_COLS,
        model_version="GB_SetB_test",
    )
    assert len(out["results"]) == 1
    row = out["results"][0]
    assert row["resolved_layer"] == "Level2_ML"
    assert row["final_alert_level"] in {"TIER2_HIGH", "TIER3_MONITOR", "LOW_RISK"}
    assert len(row["top_drivers"]) == 3
    assert "global importance" in (row["explanation_note"] or "").lower()
    assert "global importance" in row["clinical_effect"].lower()
    payload = json.loads(out["audit_logs"][0]["explanation_json"])
    assert len(payload["top_drivers"]) == 3
    assert "global importance" in payload["note"].lower()
