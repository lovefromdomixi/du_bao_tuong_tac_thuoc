-- =============================================================================
-- 03_views_procs.sql — Symmetric Pair Feature View, TVF & Level 1 Check SP
-- Compatible with SQL Server 2019+/2022 (uses CASE WHEN, not LEAST/GREATEST)
-- Guarantees Train-Serve Parity with src/ddi_core.py::compute_pair_features()
-- =============================================================================

USE DDI_CDSS;
GO

-- -----------------------------------------------------------------------------
-- 1. dbo.vw_DDI_Pair_Features: Order-invariant Set A + Set B pairwise features
-- -----------------------------------------------------------------------------
CREATE OR ALTER VIEW dbo.vw_DDI_Pair_Features
AS
SELECT
    p.pair_id,
    p.drug_id_1,
    p.drug_id_2,
    d1.generic_name AS drug_name_1,
    d2.generic_name AS drug_name_2,
    d1.pharmacological_class AS class_1,
    d2.pharmacological_class AS class_2,
    CAST(p.has_ddi AS INT) AS has_ddi,
    p.severity_label,
    p.mechanism_summary,

    -- ==================== SET A: Symmetric Aggregations ====================
    -- cyp3a4_substrate
    CAST(d1.cyp3a4_substrate AS INT) + CAST(d2.cyp3a4_substrate AS INT) AS cyp3a4_substrate_sum,
    CASE WHEN d1.cyp3a4_substrate >= d2.cyp3a4_substrate THEN CAST(d1.cyp3a4_substrate AS INT) ELSE CAST(d2.cyp3a4_substrate AS INT) END AS cyp3a4_substrate_max,
    CASE WHEN d1.cyp3a4_substrate <= d2.cyp3a4_substrate THEN CAST(d1.cyp3a4_substrate AS INT) ELSE CAST(d2.cyp3a4_substrate AS INT) END AS cyp3a4_substrate_min,
    ABS(CAST(d1.cyp3a4_substrate AS INT) - CAST(d2.cyp3a4_substrate AS INT)) AS cyp3a4_substrate_abs_diff,

    -- cyp3a4_inhibitor
    CAST(d1.cyp3a4_inhibitor AS INT) + CAST(d2.cyp3a4_inhibitor AS INT) AS cyp3a4_inhibitor_sum,
    CASE WHEN d1.cyp3a4_inhibitor >= d2.cyp3a4_inhibitor THEN CAST(d1.cyp3a4_inhibitor AS INT) ELSE CAST(d2.cyp3a4_inhibitor AS INT) END AS cyp3a4_inhibitor_max,
    CASE WHEN d1.cyp3a4_inhibitor <= d2.cyp3a4_inhibitor THEN CAST(d1.cyp3a4_inhibitor AS INT) ELSE CAST(d2.cyp3a4_inhibitor AS INT) END AS cyp3a4_inhibitor_min,
    ABS(CAST(d1.cyp3a4_inhibitor AS INT) - CAST(d2.cyp3a4_inhibitor AS INT)) AS cyp3a4_inhibitor_abs_diff,

    -- cyp3a4_inducer
    CAST(d1.cyp3a4_inducer AS INT) + CAST(d2.cyp3a4_inducer AS INT) AS cyp3a4_inducer_sum,
    CASE WHEN d1.cyp3a4_inducer >= d2.cyp3a4_inducer THEN CAST(d1.cyp3a4_inducer AS INT) ELSE CAST(d2.cyp3a4_inducer AS INT) END AS cyp3a4_inducer_max,
    CASE WHEN d1.cyp3a4_inducer <= d2.cyp3a4_inducer THEN CAST(d1.cyp3a4_inducer AS INT) ELSE CAST(d2.cyp3a4_inducer AS INT) END AS cyp3a4_inducer_min,
    ABS(CAST(d1.cyp3a4_inducer AS INT) - CAST(d2.cyp3a4_inducer AS INT)) AS cyp3a4_inducer_abs_diff,

    -- cyp2c9_substrate
    CAST(d1.cyp2c9_substrate AS INT) + CAST(d2.cyp2c9_substrate AS INT) AS cyp2c9_substrate_sum,
    CASE WHEN d1.cyp2c9_substrate >= d2.cyp2c9_substrate THEN CAST(d1.cyp2c9_substrate AS INT) ELSE CAST(d2.cyp2c9_substrate AS INT) END AS cyp2c9_substrate_max,
    CASE WHEN d1.cyp2c9_substrate <= d2.cyp2c9_substrate THEN CAST(d1.cyp2c9_substrate AS INT) ELSE CAST(d2.cyp2c9_substrate AS INT) END AS cyp2c9_substrate_min,
    ABS(CAST(d1.cyp2c9_substrate AS INT) - CAST(d2.cyp2c9_substrate AS INT)) AS cyp2c9_substrate_abs_diff,

    -- cyp2c9_inhibitor
    CAST(d1.cyp2c9_inhibitor AS INT) + CAST(d2.cyp2c9_inhibitor AS INT) AS cyp2c9_inhibitor_sum,
    CASE WHEN d1.cyp2c9_inhibitor >= d2.cyp2c9_inhibitor THEN CAST(d1.cyp2c9_inhibitor AS INT) ELSE CAST(d2.cyp2c9_inhibitor AS INT) END AS cyp2c9_inhibitor_max,
    CASE WHEN d1.cyp2c9_inhibitor <= d2.cyp2c9_inhibitor THEN CAST(d1.cyp2c9_inhibitor AS INT) ELSE CAST(d2.cyp2c9_inhibitor AS INT) END AS cyp2c9_inhibitor_min,
    ABS(CAST(d1.cyp2c9_inhibitor AS INT) - CAST(d2.cyp2c9_inhibitor AS INT)) AS cyp2c9_inhibitor_abs_diff,

    -- cyp2c9_inducer
    CAST(d1.cyp2c9_inducer AS INT) + CAST(d2.cyp2c9_inducer AS INT) AS cyp2c9_inducer_sum,
    CASE WHEN d1.cyp2c9_inducer >= d2.cyp2c9_inducer THEN CAST(d1.cyp2c9_inducer AS INT) ELSE CAST(d2.cyp2c9_inducer AS INT) END AS cyp2c9_inducer_max,
    CASE WHEN d1.cyp2c9_inducer <= d2.cyp2c9_inducer THEN CAST(d1.cyp2c9_inducer AS INT) ELSE CAST(d2.cyp2c9_inducer AS INT) END AS cyp2c9_inducer_min,
    ABS(CAST(d1.cyp2c9_inducer AS INT) - CAST(d2.cyp2c9_inducer AS INT)) AS cyp2c9_inducer_abs_diff,

    -- cyp2d6_substrate
    CAST(d1.cyp2d6_substrate AS INT) + CAST(d2.cyp2d6_substrate AS INT) AS cyp2d6_substrate_sum,
    CASE WHEN d1.cyp2d6_substrate >= d2.cyp2d6_substrate THEN CAST(d1.cyp2d6_substrate AS INT) ELSE CAST(d2.cyp2d6_substrate AS INT) END AS cyp2d6_substrate_max,
    CASE WHEN d1.cyp2d6_substrate <= d2.cyp2d6_substrate THEN CAST(d1.cyp2d6_substrate AS INT) ELSE CAST(d2.cyp2d6_substrate AS INT) END AS cyp2d6_substrate_min,
    ABS(CAST(d1.cyp2d6_substrate AS INT) - CAST(d2.cyp2d6_substrate AS INT)) AS cyp2d6_substrate_abs_diff,

    -- cyp2d6_inhibitor
    CAST(d1.cyp2d6_inhibitor AS INT) + CAST(d2.cyp2d6_inhibitor AS INT) AS cyp2d6_inhibitor_sum,
    CASE WHEN d1.cyp2d6_inhibitor >= d2.cyp2d6_inhibitor THEN CAST(d1.cyp2d6_inhibitor AS INT) ELSE CAST(d2.cyp2d6_inhibitor AS INT) END AS cyp2d6_inhibitor_max,
    CASE WHEN d1.cyp2d6_inhibitor <= d2.cyp2d6_inhibitor THEN CAST(d1.cyp2d6_inhibitor AS INT) ELSE CAST(d2.cyp2d6_inhibitor AS INT) END AS cyp2d6_inhibitor_min,
    ABS(CAST(d1.cyp2d6_inhibitor AS INT) - CAST(d2.cyp2d6_inhibitor AS INT)) AS cyp2d6_inhibitor_abs_diff,

    -- cyp2c19_substrate
    CAST(d1.cyp2c19_substrate AS INT) + CAST(d2.cyp2c19_substrate AS INT) AS cyp2c19_substrate_sum,
    CASE WHEN d1.cyp2c19_substrate >= d2.cyp2c19_substrate THEN CAST(d1.cyp2c19_substrate AS INT) ELSE CAST(d2.cyp2c19_substrate AS INT) END AS cyp2c19_substrate_max,
    CASE WHEN d1.cyp2c19_substrate <= d2.cyp2c19_substrate THEN CAST(d1.cyp2c19_substrate AS INT) ELSE CAST(d2.cyp2c19_substrate AS INT) END AS cyp2c19_substrate_min,
    ABS(CAST(d1.cyp2c19_substrate AS INT) - CAST(d2.cyp2c19_substrate AS INT)) AS cyp2c19_substrate_abs_diff,

    -- cyp2c19_inhibitor
    CAST(d1.cyp2c19_inhibitor AS INT) + CAST(d2.cyp2c19_inhibitor AS INT) AS cyp2c19_inhibitor_sum,
    CASE WHEN d1.cyp2c19_inhibitor >= d2.cyp2c19_inhibitor THEN CAST(d1.cyp2c19_inhibitor AS INT) ELSE CAST(d2.cyp2c19_inhibitor AS INT) END AS cyp2c19_inhibitor_max,
    CASE WHEN d1.cyp2c19_inhibitor <= d2.cyp2c19_inhibitor THEN CAST(d1.cyp2c19_inhibitor AS INT) ELSE CAST(d2.cyp2c19_inhibitor AS INT) END AS cyp2c19_inhibitor_min,
    ABS(CAST(d1.cyp2c19_inhibitor AS INT) - CAST(d2.cyp2c19_inhibitor AS INT)) AS cyp2c19_inhibitor_abs_diff,

    -- pgp_substrate
    CAST(d1.pgp_substrate AS INT) + CAST(d2.pgp_substrate AS INT) AS pgp_substrate_sum,
    CASE WHEN d1.pgp_substrate >= d2.pgp_substrate THEN CAST(d1.pgp_substrate AS INT) ELSE CAST(d2.pgp_substrate AS INT) END AS pgp_substrate_max,
    CASE WHEN d1.pgp_substrate <= d2.pgp_substrate THEN CAST(d1.pgp_substrate AS INT) ELSE CAST(d2.pgp_substrate AS INT) END AS pgp_substrate_min,
    ABS(CAST(d1.pgp_substrate AS INT) - CAST(d2.pgp_substrate AS INT)) AS pgp_substrate_abs_diff,

    -- pgp_inhibitor
    CAST(d1.pgp_inhibitor AS INT) + CAST(d2.pgp_inhibitor AS INT) AS pgp_inhibitor_sum,
    CASE WHEN d1.pgp_inhibitor >= d2.pgp_inhibitor THEN CAST(d1.pgp_inhibitor AS INT) ELSE CAST(d2.pgp_inhibitor AS INT) END AS pgp_inhibitor_max,
    CASE WHEN d1.pgp_inhibitor <= d2.pgp_inhibitor THEN CAST(d1.pgp_inhibitor AS INT) ELSE CAST(d2.pgp_inhibitor AS INT) END AS pgp_inhibitor_min,
    ABS(CAST(d1.pgp_inhibitor AS INT) - CAST(d2.pgp_inhibitor AS INT)) AS pgp_inhibitor_abs_diff,

    -- protein_binding_high
    CAST(d1.protein_binding_high AS INT) + CAST(d2.protein_binding_high AS INT) AS protein_binding_high_sum,
    CASE WHEN d1.protein_binding_high >= d2.protein_binding_high THEN CAST(d1.protein_binding_high AS INT) ELSE CAST(d2.protein_binding_high AS INT) END AS protein_binding_high_max,
    CASE WHEN d1.protein_binding_high <= d2.protein_binding_high THEN CAST(d1.protein_binding_high AS INT) ELSE CAST(d2.protein_binding_high AS INT) END AS protein_binding_high_min,
    ABS(CAST(d1.protein_binding_high AS INT) - CAST(d2.protein_binding_high AS INT)) AS protein_binding_high_abs_diff,

    -- narrow_therapeutic_index
    CAST(d1.narrow_therapeutic_index AS INT) + CAST(d2.narrow_therapeutic_index AS INT) AS narrow_therapeutic_index_sum,
    CASE WHEN d1.narrow_therapeutic_index >= d2.narrow_therapeutic_index THEN CAST(d1.narrow_therapeutic_index AS INT) ELSE CAST(d2.narrow_therapeutic_index AS INT) END AS narrow_therapeutic_index_max,
    CASE WHEN d1.narrow_therapeutic_index <= d2.narrow_therapeutic_index THEN CAST(d1.narrow_therapeutic_index AS INT) ELSE CAST(d2.narrow_therapeutic_index AS INT) END AS narrow_therapeutic_index_min,
    ABS(CAST(d1.narrow_therapeutic_index AS INT) - CAST(d2.narrow_therapeutic_index AS INT)) AS narrow_therapeutic_index_abs_diff,

    -- potassium_effect
    CAST(d1.potassium_effect AS INT) + CAST(d2.potassium_effect AS INT) AS potassium_effect_sum,
    CASE WHEN d1.potassium_effect >= d2.potassium_effect THEN CAST(d1.potassium_effect AS INT) ELSE CAST(d2.potassium_effect AS INT) END AS potassium_effect_max,
    CASE WHEN d1.potassium_effect <= d2.potassium_effect THEN CAST(d1.potassium_effect AS INT) ELSE CAST(d2.potassium_effect AS INT) END AS potassium_effect_min,
    ABS(CAST(d1.potassium_effect AS INT) - CAST(d2.potassium_effect AS INT)) AS potassium_effect_abs_diff,

    -- bleeding_risk_score
    CAST(d1.bleeding_risk_score AS INT) + CAST(d2.bleeding_risk_score AS INT) AS bleeding_risk_score_sum,
    CASE WHEN d1.bleeding_risk_score >= d2.bleeding_risk_score THEN CAST(d1.bleeding_risk_score AS INT) ELSE CAST(d2.bleeding_risk_score AS INT) END AS bleeding_risk_score_max,
    CASE WHEN d1.bleeding_risk_score <= d2.bleeding_risk_score THEN CAST(d1.bleeding_risk_score AS INT) ELSE CAST(d2.bleeding_risk_score AS INT) END AS bleeding_risk_score_min,
    ABS(CAST(d1.bleeding_risk_score AS INT) - CAST(d2.bleeding_risk_score AS INT)) AS bleeding_risk_score_abs_diff,

    -- gi_ulcer_risk
    CAST(d1.gi_ulcer_risk AS INT) + CAST(d2.gi_ulcer_risk AS INT) AS gi_ulcer_risk_sum,
    CASE WHEN d1.gi_ulcer_risk >= d2.gi_ulcer_risk THEN CAST(d1.gi_ulcer_risk AS INT) ELSE CAST(d2.gi_ulcer_risk AS INT) END AS gi_ulcer_risk_max,
    CASE WHEN d1.gi_ulcer_risk <= d2.gi_ulcer_risk THEN CAST(d1.gi_ulcer_risk AS INT) ELSE CAST(d2.gi_ulcer_risk AS INT) END AS gi_ulcer_risk_min,
    ABS(CAST(d1.gi_ulcer_risk AS INT) - CAST(d2.gi_ulcer_risk AS INT)) AS gi_ulcer_risk_abs_diff,

    -- myopathy_risk
    CAST(d1.myopathy_risk AS INT) + CAST(d2.myopathy_risk AS INT) AS myopathy_risk_sum,
    CASE WHEN d1.myopathy_risk >= d2.myopathy_risk THEN CAST(d1.myopathy_risk AS INT) ELSE CAST(d2.myopathy_risk AS INT) END AS myopathy_risk_max,
    CASE WHEN d1.myopathy_risk <= d2.myopathy_risk THEN CAST(d1.myopathy_risk AS INT) ELSE CAST(d2.myopathy_risk AS INT) END AS myopathy_risk_min,
    ABS(CAST(d1.myopathy_risk AS INT) - CAST(d2.myopathy_risk AS INT)) AS myopathy_risk_abs_diff,

    -- qt_prolongation_risk
    CAST(d1.qt_prolongation_risk AS INT) + CAST(d2.qt_prolongation_risk AS INT) AS qt_prolongation_risk_sum,
    CASE WHEN d1.qt_prolongation_risk >= d2.qt_prolongation_risk THEN CAST(d1.qt_prolongation_risk AS INT) ELSE CAST(d2.qt_prolongation_risk AS INT) END AS qt_prolongation_risk_max,
    CASE WHEN d1.qt_prolongation_risk <= d2.qt_prolongation_risk THEN CAST(d1.qt_prolongation_risk AS INT) ELSE CAST(d2.qt_prolongation_risk AS INT) END AS qt_prolongation_risk_min,
    ABS(CAST(d1.qt_prolongation_risk AS INT) - CAST(d2.qt_prolongation_risk AS INT)) AS qt_prolongation_risk_abs_diff,

    -- nephrotoxicity_risk
    CAST(d1.nephrotoxicity_risk AS INT) + CAST(d2.nephrotoxicity_risk AS INT) AS nephrotoxicity_risk_sum,
    CASE WHEN d1.nephrotoxicity_risk >= d2.nephrotoxicity_risk THEN CAST(d1.nephrotoxicity_risk AS INT) ELSE CAST(d2.nephrotoxicity_risk AS INT) END AS nephrotoxicity_risk_max,
    CASE WHEN d1.nephrotoxicity_risk <= d2.nephrotoxicity_risk THEN CAST(d1.nephrotoxicity_risk AS INT) ELSE CAST(d2.nephrotoxicity_risk AS INT) END AS nephrotoxicity_risk_min,
    ABS(CAST(d1.nephrotoxicity_risk AS INT) - CAST(d2.nephrotoxicity_risk AS INT)) AS nephrotoxicity_risk_abs_diff,

    -- hypotension_risk
    CAST(d1.hypotension_risk AS INT) + CAST(d2.hypotension_risk AS INT) AS hypotension_risk_sum,
    CASE WHEN d1.hypotension_risk >= d2.hypotension_risk THEN CAST(d1.hypotension_risk AS INT) ELSE CAST(d2.hypotension_risk AS INT) END AS hypotension_risk_max,
    CASE WHEN d1.hypotension_risk <= d2.hypotension_risk THEN CAST(d1.hypotension_risk AS INT) ELSE CAST(d2.hypotension_risk AS INT) END AS hypotension_risk_min,
    ABS(CAST(d1.hypotension_risk AS INT) - CAST(d2.hypotension_risk AS INT)) AS hypotension_risk_abs_diff,

    -- serotonergic_risk
    CAST(d1.serotonergic_risk AS INT) + CAST(d2.serotonergic_risk AS INT) AS serotonergic_risk_sum,
    CASE WHEN d1.serotonergic_risk >= d2.serotonergic_risk THEN CAST(d1.serotonergic_risk AS INT) ELSE CAST(d2.serotonergic_risk AS INT) END AS serotonergic_risk_max,
    CASE WHEN d1.serotonergic_risk <= d2.serotonergic_risk THEN CAST(d1.serotonergic_risk AS INT) ELSE CAST(d2.serotonergic_risk AS INT) END AS serotonergic_risk_min,
    ABS(CAST(d1.serotonergic_risk AS INT) - CAST(d2.serotonergic_risk AS INT)) AS serotonergic_risk_abs_diff,

    -- cns_depression_risk
    CAST(d1.cns_depression_risk AS INT) + CAST(d2.cns_depression_risk AS INT) AS cns_depression_risk_sum,
    CASE WHEN d1.cns_depression_risk >= d2.cns_depression_risk THEN CAST(d1.cns_depression_risk AS INT) ELSE CAST(d2.cns_depression_risk AS INT) END AS cns_depression_risk_max,
    CASE WHEN d1.cns_depression_risk <= d2.cns_depression_risk THEN CAST(d1.cns_depression_risk AS INT) ELSE CAST(d2.cns_depression_risk AS INT) END AS cns_depression_risk_min,
    ABS(CAST(d1.cns_depression_risk AS INT) - CAST(d2.cns_depression_risk AS INT)) AS cns_depression_risk_abs_diff,

    -- Class & excretion symmetries
    CASE WHEN d1.pharmacological_class = d2.pharmacological_class THEN 1 ELSE 0 END AS same_class,
    CASE WHEN d1.primary_excretion_route = d2.primary_excretion_route THEN 1 ELSE 0 END AS same_excretion_route,
    CASE WHEN d1.primary_excretion_route = 'Renal' AND d2.primary_excretion_route = 'Renal' THEN 1 ELSE 0 END AS both_renal_excretion,

    -- Multi-hot pharmacological family counts (0, 1, 2)
    (CASE WHEN d1.pharmacological_class IN ('Anticoagulant_VKA','Anticoagulant_DOAC','Antiplatelet_NSAID','Antiplatelet_P2Y12') THEN 1 ELSE 0 END
     + CASE WHEN d2.pharmacological_class IN ('Anticoagulant_VKA','Anticoagulant_DOAC','Antiplatelet_NSAID','Antiplatelet_P2Y12') THEN 1 ELSE 0 END) AS cnt_anticoag_antiplatelet,
    (CASE WHEN d1.pharmacological_class IN ('NSAID','NSAID_COX2','Antiplatelet_NSAID') THEN 1 ELSE 0 END
     + CASE WHEN d2.pharmacological_class IN ('NSAID','NSAID_COX2','Antiplatelet_NSAID') THEN 1 ELSE 0 END) AS cnt_nsaid_family,
    (CASE WHEN d1.pharmacological_class IN ('ACE_Inhibitor','ARB') THEN 1 ELSE 0 END
     + CASE WHEN d2.pharmacological_class IN ('ACE_Inhibitor','ARB') THEN 1 ELSE 0 END) AS cnt_raas_blocker,
    (CASE WHEN d1.pharmacological_class IN ('K_Sparing_Diuretic','Loop_Diuretic') THEN 1 ELSE 0 END
     + CASE WHEN d2.pharmacological_class IN ('K_Sparing_Diuretic','Loop_Diuretic') THEN 1 ELSE 0 END) AS cnt_diuretic_family,
    (CASE WHEN d1.pharmacological_class = 'Statin' THEN 1 ELSE 0 END
     + CASE WHEN d2.pharmacological_class = 'Statin' THEN 1 ELSE 0 END) AS cnt_statin_family,
    (CASE WHEN d1.pharmacological_class IN ('Macrolide','Azole_Antifungal') THEN 1 ELSE 0 END
     + CASE WHEN d2.pharmacological_class IN ('Macrolide','Azole_Antifungal') THEN 1 ELSE 0 END) AS cnt_macrolide_azole,
    (CASE WHEN d1.pharmacological_class = 'PPI' THEN 1 ELSE 0 END
     + CASE WHEN d2.pharmacological_class = 'PPI' THEN 1 ELSE 0 END) AS cnt_ppi_family,
    (CASE WHEN d1.pharmacological_class = 'SSRI' THEN 1 ELSE 0 END
     + CASE WHEN d2.pharmacological_class = 'SSRI' THEN 1 ELSE 0 END) AS cnt_ssri_family,
    (CASE WHEN d1.pharmacological_class IN ('CCB_DHP','CCB_NonDHP','Beta_Blocker','Antiarrhythmic_III') THEN 1 ELSE 0 END
     + CASE WHEN d2.pharmacological_class IN ('CCB_DHP','CCB_NonDHP','Beta_Blocker','Antiarrhythmic_III') THEN 1 ELSE 0 END) AS cnt_cardiac_other,

    -- ==================== SET B: Symmetric Cross-Entity PK/PD Operators ====================
    x.pk_cyp3a4_inh_sub,
    x.pk_cyp2c9_inh_sub,
    x.pk_cyp2d6_inh_sub,
    x.pk_cyp2c19_inh_sub,
    x.pk_cyp3a4_ind_sub,
    x.pk_cyp2c9_ind_sub,
    x.pk_pgp_inh_sub,
    x.pk_cyp3a4_inh_sub + x.pk_cyp2c9_inh_sub + x.pk_cyp2d6_inh_sub + x.pk_cyp2c19_inh_sub + x.pk_pgp_inh_sub AS pk_total_inh_sub,
    x.pk_cyp3a4_ind_sub + x.pk_cyp2c9_ind_sub AS pk_total_ind_sub,

    CASE WHEN d1.potassium_effect = 1 AND d2.potassium_effect = 1 THEN 1 ELSE 0 END AS pd_both_raise_k,
    CASE WHEN d1.potassium_effect = -1 AND d2.potassium_effect = -1 THEN 1 ELSE 0 END AS pd_both_lower_k,
    CAST(d1.bleeding_risk_score AS INT) * CAST(d2.bleeding_risk_score AS INT) AS pd_bleeding_prod,
    CAST(d1.nephrotoxicity_risk AS INT) * CAST(d2.nephrotoxicity_risk AS INT) AS pd_nephro_prod,
    CAST(d1.qt_prolongation_risk AS INT) * CAST(d2.qt_prolongation_risk AS INT) AS pd_qt_prod,
    CAST(d1.protein_binding_high AS INT) * CAST(d2.protein_binding_high AS INT) AS pd_both_protein_bound,
    CAST(d1.hypotension_risk AS INT) * CAST(d2.hypotension_risk AS INT) AS pd_both_hypotension,
    CAST(d1.serotonergic_risk AS INT) * CAST(d2.serotonergic_risk AS INT) AS pd_both_serotonergic,
    CAST(d1.cns_depression_risk AS INT) * CAST(d2.cns_depression_risk AS INT) AS pd_both_cns,
    x.pk_nti_with_mod
FROM dbo.DDI_LabeledPairs AS p
INNER JOIN dbo.Drugs AS d1 ON d1.drug_id = p.drug_id_1
INNER JOIN dbo.Drugs AS d2 ON d2.drug_id = p.drug_id_2
CROSS APPLY (
    SELECT
        CASE WHEN CAST(d1.cyp3a4_inhibitor AS INT)*CAST(d2.cyp3a4_substrate AS INT) >= CAST(d2.cyp3a4_inhibitor AS INT)*CAST(d1.cyp3a4_substrate AS INT)
             THEN CAST(d1.cyp3a4_inhibitor AS INT)*CAST(d2.cyp3a4_substrate AS INT)
             ELSE CAST(d2.cyp3a4_inhibitor AS INT)*CAST(d1.cyp3a4_substrate AS INT) END AS pk_cyp3a4_inh_sub,
        CASE WHEN CAST(d1.cyp2c9_inhibitor AS INT)*CAST(d2.cyp2c9_substrate AS INT) >= CAST(d2.cyp2c9_inhibitor AS INT)*CAST(d1.cyp2c9_substrate AS INT)
             THEN CAST(d1.cyp2c9_inhibitor AS INT)*CAST(d2.cyp2c9_substrate AS INT)
             ELSE CAST(d2.cyp2c9_inhibitor AS INT)*CAST(d1.cyp2c9_substrate AS INT) END AS pk_cyp2c9_inh_sub,
        CASE WHEN CAST(d1.cyp2d6_inhibitor AS INT)*CAST(d2.cyp2d6_substrate AS INT) >= CAST(d2.cyp2d6_inhibitor AS INT)*CAST(d1.cyp2d6_substrate AS INT)
             THEN CAST(d1.cyp2d6_inhibitor AS INT)*CAST(d2.cyp2d6_substrate AS INT)
             ELSE CAST(d2.cyp2d6_inhibitor AS INT)*CAST(d1.cyp2d6_substrate AS INT) END AS pk_cyp2d6_inh_sub,
        CASE WHEN CAST(d1.cyp2c19_inhibitor AS INT)*CAST(d2.cyp2c19_substrate AS INT) >= CAST(d2.cyp2c19_inhibitor AS INT)*CAST(d1.cyp2c19_substrate AS INT)
             THEN CAST(d1.cyp2c19_inhibitor AS INT)*CAST(d2.cyp2c19_substrate AS INT)
             ELSE CAST(d2.cyp2c19_inhibitor AS INT)*CAST(d1.cyp2c19_substrate AS INT) END AS pk_cyp2c19_inh_sub,
        CASE WHEN CAST(d1.cyp3a4_inducer AS INT)*CAST(d2.cyp3a4_substrate AS INT) >= CAST(d2.cyp3a4_inducer AS INT)*CAST(d1.cyp3a4_substrate AS INT)
             THEN CAST(d1.cyp3a4_inducer AS INT)*CAST(d2.cyp3a4_substrate AS INT)
             ELSE CAST(d2.cyp3a4_inducer AS INT)*CAST(d1.cyp3a4_substrate AS INT) END AS pk_cyp3a4_ind_sub,
        CASE WHEN CAST(d1.cyp2c9_inducer AS INT)*CAST(d2.cyp2c9_substrate AS INT) >= CAST(d2.cyp2c9_inducer AS INT)*CAST(d1.cyp2c9_substrate AS INT)
             THEN CAST(d1.cyp2c9_inducer AS INT)*CAST(d2.cyp2c9_substrate AS INT)
             ELSE CAST(d2.cyp2c9_inducer AS INT)*CAST(d1.cyp2c9_substrate AS INT) END AS pk_cyp2c9_ind_sub,
        CASE WHEN CAST(d1.pgp_inhibitor AS INT)*CAST(d2.pgp_substrate AS INT) >= CAST(d2.pgp_inhibitor AS INT)*CAST(d1.pgp_substrate AS INT)
             THEN CAST(d1.pgp_inhibitor AS INT)*CAST(d2.pgp_substrate AS INT)
             ELSE CAST(d2.pgp_inhibitor AS INT)*CAST(d1.pgp_substrate AS INT) END AS pk_pgp_inh_sub,
        CASE WHEN CAST(d1.narrow_therapeutic_index AS INT) * m.mod_2 >= CAST(d2.narrow_therapeutic_index AS INT) * m.mod_1
             THEN CAST(d1.narrow_therapeutic_index AS INT) * m.mod_2
             ELSE CAST(d2.narrow_therapeutic_index AS INT) * m.mod_1 END AS pk_nti_with_mod
    FROM (
        SELECT
            (SELECT MAX(v) FROM (VALUES (CAST(d1.cyp3a4_inhibitor AS INT)),(CAST(d1.cyp3a4_inducer AS INT)),(CAST(d1.cyp2c9_inhibitor AS INT)),(CAST(d1.cyp2c9_inducer AS INT)),(CAST(d1.cyp2d6_inhibitor AS INT)),(CAST(d1.cyp2c19_inhibitor AS INT)),(CAST(d1.pgp_inhibitor AS INT))) AS t1(v)) AS mod_1,
            (SELECT MAX(v) FROM (VALUES (CAST(d2.cyp3a4_inhibitor AS INT)),(CAST(d2.cyp3a4_inducer AS INT)),(CAST(d2.cyp2c9_inhibitor AS INT)),(CAST(d2.cyp2c9_inducer AS INT)),(CAST(d2.cyp2d6_inhibitor AS INT)),(CAST(d2.cyp2c19_inhibitor AS INT)),(CAST(d2.pgp_inhibitor AS INT))) AS t2(v)) AS mod_2
    ) AS m
) AS x;
GO

-- -----------------------------------------------------------------------------
-- 2. dbo.fn_GetPairFeatures: Live order-independent feature computation
--    Computes all 123 Set A + Set B features directly from dbo.Drugs (d1, d2)
--    so newly added cold-start drugs work without pre-existing rows in
--    dbo.DDI_LabeledPairs; LEFT JOIN attaches ground-truth metadata when present.
-- -----------------------------------------------------------------------------
CREATE OR ALTER FUNCTION dbo.fn_GetPairFeatures (
    @nameA NVARCHAR(100),
    @nameB NVARCHAR(100)
)
RETURNS TABLE
AS
RETURN (
    WITH resolved AS (
        SELECT
            COALESCE(
                (SELECT drug_id FROM dbo.Drugs WHERE generic_name = LOWER(LTRIM(RTRIM(@nameA)))),
                (SELECT drug_id FROM dbo.DrugAliases WHERE alias_name = LOWER(LTRIM(RTRIM(@nameA))))
            ) AS idA,
            COALESCE(
                (SELECT drug_id FROM dbo.Drugs WHERE generic_name = LOWER(LTRIM(RTRIM(@nameB)))),
                (SELECT drug_id FROM dbo.DrugAliases WHERE alias_name = LOWER(LTRIM(RTRIM(@nameB))))
            ) AS idB
    ),
    canon AS (
        SELECT
            CASE WHEN idA < idB THEN idA ELSE idB END AS id1,
            CASE WHEN idA < idB THEN idB ELSE idA END AS id2
        FROM resolved
        WHERE idA IS NOT NULL AND idB IS NOT NULL AND idA <> idB
    )
    SELECT
        p.pair_id,
        d1.drug_id AS drug_id_1,
        d2.drug_id AS drug_id_2,
        d1.generic_name AS drug_name_1,
        d2.generic_name AS drug_name_2,
        d1.pharmacological_class AS class_1,
        d2.pharmacological_class AS class_2,
        CAST(p.has_ddi AS INT) AS has_ddi,
        p.severity_label,
        p.mechanism_summary,

        -- ==================== SET A: Symmetric Aggregations ====================
        -- cyp3a4_substrate
        CAST(d1.cyp3a4_substrate AS INT) + CAST(d2.cyp3a4_substrate AS INT) AS cyp3a4_substrate_sum,
        CASE WHEN d1.cyp3a4_substrate >= d2.cyp3a4_substrate THEN CAST(d1.cyp3a4_substrate AS INT) ELSE CAST(d2.cyp3a4_substrate AS INT) END AS cyp3a4_substrate_max,
        CASE WHEN d1.cyp3a4_substrate <= d2.cyp3a4_substrate THEN CAST(d1.cyp3a4_substrate AS INT) ELSE CAST(d2.cyp3a4_substrate AS INT) END AS cyp3a4_substrate_min,
        ABS(CAST(d1.cyp3a4_substrate AS INT) - CAST(d2.cyp3a4_substrate AS INT)) AS cyp3a4_substrate_abs_diff,

        -- cyp3a4_inhibitor
        CAST(d1.cyp3a4_inhibitor AS INT) + CAST(d2.cyp3a4_inhibitor AS INT) AS cyp3a4_inhibitor_sum,
        CASE WHEN d1.cyp3a4_inhibitor >= d2.cyp3a4_inhibitor THEN CAST(d1.cyp3a4_inhibitor AS INT) ELSE CAST(d2.cyp3a4_inhibitor AS INT) END AS cyp3a4_inhibitor_max,
        CASE WHEN d1.cyp3a4_inhibitor <= d2.cyp3a4_inhibitor THEN CAST(d1.cyp3a4_inhibitor AS INT) ELSE CAST(d2.cyp3a4_inhibitor AS INT) END AS cyp3a4_inhibitor_min,
        ABS(CAST(d1.cyp3a4_inhibitor AS INT) - CAST(d2.cyp3a4_inhibitor AS INT)) AS cyp3a4_inhibitor_abs_diff,

        -- cyp3a4_inducer
        CAST(d1.cyp3a4_inducer AS INT) + CAST(d2.cyp3a4_inducer AS INT) AS cyp3a4_inducer_sum,
        CASE WHEN d1.cyp3a4_inducer >= d2.cyp3a4_inducer THEN CAST(d1.cyp3a4_inducer AS INT) ELSE CAST(d2.cyp3a4_inducer AS INT) END AS cyp3a4_inducer_max,
        CASE WHEN d1.cyp3a4_inducer <= d2.cyp3a4_inducer THEN CAST(d1.cyp3a4_inducer AS INT) ELSE CAST(d2.cyp3a4_inducer AS INT) END AS cyp3a4_inducer_min,
        ABS(CAST(d1.cyp3a4_inducer AS INT) - CAST(d2.cyp3a4_inducer AS INT)) AS cyp3a4_inducer_abs_diff,

        -- cyp2c9_substrate
        CAST(d1.cyp2c9_substrate AS INT) + CAST(d2.cyp2c9_substrate AS INT) AS cyp2c9_substrate_sum,
        CASE WHEN d1.cyp2c9_substrate >= d2.cyp2c9_substrate THEN CAST(d1.cyp2c9_substrate AS INT) ELSE CAST(d2.cyp2c9_substrate AS INT) END AS cyp2c9_substrate_max,
        CASE WHEN d1.cyp2c9_substrate <= d2.cyp2c9_substrate THEN CAST(d1.cyp2c9_substrate AS INT) ELSE CAST(d2.cyp2c9_substrate AS INT) END AS cyp2c9_substrate_min,
        ABS(CAST(d1.cyp2c9_substrate AS INT) - CAST(d2.cyp2c9_substrate AS INT)) AS cyp2c9_substrate_abs_diff,

        -- cyp2c9_inhibitor
        CAST(d1.cyp2c9_inhibitor AS INT) + CAST(d2.cyp2c9_inhibitor AS INT) AS cyp2c9_inhibitor_sum,
        CASE WHEN d1.cyp2c9_inhibitor >= d2.cyp2c9_inhibitor THEN CAST(d1.cyp2c9_inhibitor AS INT) ELSE CAST(d2.cyp2c9_inhibitor AS INT) END AS cyp2c9_inhibitor_max,
        CASE WHEN d1.cyp2c9_inhibitor <= d2.cyp2c9_inhibitor THEN CAST(d1.cyp2c9_inhibitor AS INT) ELSE CAST(d2.cyp2c9_inhibitor AS INT) END AS cyp2c9_inhibitor_min,
        ABS(CAST(d1.cyp2c9_inhibitor AS INT) - CAST(d2.cyp2c9_inhibitor AS INT)) AS cyp2c9_inhibitor_abs_diff,

        -- cyp2c9_inducer
        CAST(d1.cyp2c9_inducer AS INT) + CAST(d2.cyp2c9_inducer AS INT) AS cyp2c9_inducer_sum,
        CASE WHEN d1.cyp2c9_inducer >= d2.cyp2c9_inducer THEN CAST(d1.cyp2c9_inducer AS INT) ELSE CAST(d2.cyp2c9_inducer AS INT) END AS cyp2c9_inducer_max,
        CASE WHEN d1.cyp2c9_inducer <= d2.cyp2c9_inducer THEN CAST(d1.cyp2c9_inducer AS INT) ELSE CAST(d2.cyp2c9_inducer AS INT) END AS cyp2c9_inducer_min,
        ABS(CAST(d1.cyp2c9_inducer AS INT) - CAST(d2.cyp2c9_inducer AS INT)) AS cyp2c9_inducer_abs_diff,

        -- cyp2d6_substrate
        CAST(d1.cyp2d6_substrate AS INT) + CAST(d2.cyp2d6_substrate AS INT) AS cyp2d6_substrate_sum,
        CASE WHEN d1.cyp2d6_substrate >= d2.cyp2d6_substrate THEN CAST(d1.cyp2d6_substrate AS INT) ELSE CAST(d2.cyp2d6_substrate AS INT) END AS cyp2d6_substrate_max,
        CASE WHEN d1.cyp2d6_substrate <= d2.cyp2d6_substrate THEN CAST(d1.cyp2d6_substrate AS INT) ELSE CAST(d2.cyp2d6_substrate AS INT) END AS cyp2d6_substrate_min,
        ABS(CAST(d1.cyp2d6_substrate AS INT) - CAST(d2.cyp2d6_substrate AS INT)) AS cyp2d6_substrate_abs_diff,

        -- cyp2d6_inhibitor
        CAST(d1.cyp2d6_inhibitor AS INT) + CAST(d2.cyp2d6_inhibitor AS INT) AS cyp2d6_inhibitor_sum,
        CASE WHEN d1.cyp2d6_inhibitor >= d2.cyp2d6_inhibitor THEN CAST(d1.cyp2d6_inhibitor AS INT) ELSE CAST(d2.cyp2d6_inhibitor AS INT) END AS cyp2d6_inhibitor_max,
        CASE WHEN d1.cyp2d6_inhibitor <= d2.cyp2d6_inhibitor THEN CAST(d1.cyp2d6_inhibitor AS INT) ELSE CAST(d2.cyp2d6_inhibitor AS INT) END AS cyp2d6_inhibitor_min,
        ABS(CAST(d1.cyp2d6_inhibitor AS INT) - CAST(d2.cyp2d6_inhibitor AS INT)) AS cyp2d6_inhibitor_abs_diff,

        -- cyp2c19_substrate
        CAST(d1.cyp2c19_substrate AS INT) + CAST(d2.cyp2c19_substrate AS INT) AS cyp2c19_substrate_sum,
        CASE WHEN d1.cyp2c19_substrate >= d2.cyp2c19_substrate THEN CAST(d1.cyp2c19_substrate AS INT) ELSE CAST(d2.cyp2c19_substrate AS INT) END AS cyp2c19_substrate_max,
        CASE WHEN d1.cyp2c19_substrate <= d2.cyp2c19_substrate THEN CAST(d1.cyp2c19_substrate AS INT) ELSE CAST(d2.cyp2c19_substrate AS INT) END AS cyp2c19_substrate_min,
        ABS(CAST(d1.cyp2c19_substrate AS INT) - CAST(d2.cyp2c19_substrate AS INT)) AS cyp2c19_substrate_abs_diff,

        -- cyp2c19_inhibitor
        CAST(d1.cyp2c19_inhibitor AS INT) + CAST(d2.cyp2c19_inhibitor AS INT) AS cyp2c19_inhibitor_sum,
        CASE WHEN d1.cyp2c19_inhibitor >= d2.cyp2c19_inhibitor THEN CAST(d1.cyp2c19_inhibitor AS INT) ELSE CAST(d2.cyp2c19_inhibitor AS INT) END AS cyp2c19_inhibitor_max,
        CASE WHEN d1.cyp2c19_inhibitor <= d2.cyp2c19_inhibitor THEN CAST(d1.cyp2c19_inhibitor AS INT) ELSE CAST(d2.cyp2c19_inhibitor AS INT) END AS cyp2c19_inhibitor_min,
        ABS(CAST(d1.cyp2c19_inhibitor AS INT) - CAST(d2.cyp2c19_inhibitor AS INT)) AS cyp2c19_inhibitor_abs_diff,

        -- pgp_substrate
        CAST(d1.pgp_substrate AS INT) + CAST(d2.pgp_substrate AS INT) AS pgp_substrate_sum,
        CASE WHEN d1.pgp_substrate >= d2.pgp_substrate THEN CAST(d1.pgp_substrate AS INT) ELSE CAST(d2.pgp_substrate AS INT) END AS pgp_substrate_max,
        CASE WHEN d1.pgp_substrate <= d2.pgp_substrate THEN CAST(d1.pgp_substrate AS INT) ELSE CAST(d2.pgp_substrate AS INT) END AS pgp_substrate_min,
        ABS(CAST(d1.pgp_substrate AS INT) - CAST(d2.pgp_substrate AS INT)) AS pgp_substrate_abs_diff,

        -- pgp_inhibitor
        CAST(d1.pgp_inhibitor AS INT) + CAST(d2.pgp_inhibitor AS INT) AS pgp_inhibitor_sum,
        CASE WHEN d1.pgp_inhibitor >= d2.pgp_inhibitor THEN CAST(d1.pgp_inhibitor AS INT) ELSE CAST(d2.pgp_inhibitor AS INT) END AS pgp_inhibitor_max,
        CASE WHEN d1.pgp_inhibitor <= d2.pgp_inhibitor THEN CAST(d1.pgp_inhibitor AS INT) ELSE CAST(d2.pgp_inhibitor AS INT) END AS pgp_inhibitor_min,
        ABS(CAST(d1.pgp_inhibitor AS INT) - CAST(d2.pgp_inhibitor AS INT)) AS pgp_inhibitor_abs_diff,

        -- protein_binding_high
        CAST(d1.protein_binding_high AS INT) + CAST(d2.protein_binding_high AS INT) AS protein_binding_high_sum,
        CASE WHEN d1.protein_binding_high >= d2.protein_binding_high THEN CAST(d1.protein_binding_high AS INT) ELSE CAST(d2.protein_binding_high AS INT) END AS protein_binding_high_max,
        CASE WHEN d1.protein_binding_high <= d2.protein_binding_high THEN CAST(d1.protein_binding_high AS INT) ELSE CAST(d2.protein_binding_high AS INT) END AS protein_binding_high_min,
        ABS(CAST(d1.protein_binding_high AS INT) - CAST(d2.protein_binding_high AS INT)) AS protein_binding_high_abs_diff,

        -- narrow_therapeutic_index
        CAST(d1.narrow_therapeutic_index AS INT) + CAST(d2.narrow_therapeutic_index AS INT) AS narrow_therapeutic_index_sum,
        CASE WHEN d1.narrow_therapeutic_index >= d2.narrow_therapeutic_index THEN CAST(d1.narrow_therapeutic_index AS INT) ELSE CAST(d2.narrow_therapeutic_index AS INT) END AS narrow_therapeutic_index_max,
        CASE WHEN d1.narrow_therapeutic_index <= d2.narrow_therapeutic_index THEN CAST(d1.narrow_therapeutic_index AS INT) ELSE CAST(d2.narrow_therapeutic_index AS INT) END AS narrow_therapeutic_index_min,
        ABS(CAST(d1.narrow_therapeutic_index AS INT) - CAST(d2.narrow_therapeutic_index AS INT)) AS narrow_therapeutic_index_abs_diff,

        -- potassium_effect
        CAST(d1.potassium_effect AS INT) + CAST(d2.potassium_effect AS INT) AS potassium_effect_sum,
        CASE WHEN d1.potassium_effect >= d2.potassium_effect THEN CAST(d1.potassium_effect AS INT) ELSE CAST(d2.potassium_effect AS INT) END AS potassium_effect_max,
        CASE WHEN d1.potassium_effect <= d2.potassium_effect THEN CAST(d1.potassium_effect AS INT) ELSE CAST(d2.potassium_effect AS INT) END AS potassium_effect_min,
        ABS(CAST(d1.potassium_effect AS INT) - CAST(d2.potassium_effect AS INT)) AS potassium_effect_abs_diff,

        -- bleeding_risk_score
        CAST(d1.bleeding_risk_score AS INT) + CAST(d2.bleeding_risk_score AS INT) AS bleeding_risk_score_sum,
        CASE WHEN d1.bleeding_risk_score >= d2.bleeding_risk_score THEN CAST(d1.bleeding_risk_score AS INT) ELSE CAST(d2.bleeding_risk_score AS INT) END AS bleeding_risk_score_max,
        CASE WHEN d1.bleeding_risk_score <= d2.bleeding_risk_score THEN CAST(d1.bleeding_risk_score AS INT) ELSE CAST(d2.bleeding_risk_score AS INT) END AS bleeding_risk_score_min,
        ABS(CAST(d1.bleeding_risk_score AS INT) - CAST(d2.bleeding_risk_score AS INT)) AS bleeding_risk_score_abs_diff,

        -- gi_ulcer_risk
        CAST(d1.gi_ulcer_risk AS INT) + CAST(d2.gi_ulcer_risk AS INT) AS gi_ulcer_risk_sum,
        CASE WHEN d1.gi_ulcer_risk >= d2.gi_ulcer_risk THEN CAST(d1.gi_ulcer_risk AS INT) ELSE CAST(d2.gi_ulcer_risk AS INT) END AS gi_ulcer_risk_max,
        CASE WHEN d1.gi_ulcer_risk <= d2.gi_ulcer_risk THEN CAST(d1.gi_ulcer_risk AS INT) ELSE CAST(d2.gi_ulcer_risk AS INT) END AS gi_ulcer_risk_min,
        ABS(CAST(d1.gi_ulcer_risk AS INT) - CAST(d2.gi_ulcer_risk AS INT)) AS gi_ulcer_risk_abs_diff,

        -- myopathy_risk
        CAST(d1.myopathy_risk AS INT) + CAST(d2.myopathy_risk AS INT) AS myopathy_risk_sum,
        CASE WHEN d1.myopathy_risk >= d2.myopathy_risk THEN CAST(d1.myopathy_risk AS INT) ELSE CAST(d2.myopathy_risk AS INT) END AS myopathy_risk_max,
        CASE WHEN d1.myopathy_risk <= d2.myopathy_risk THEN CAST(d1.myopathy_risk AS INT) ELSE CAST(d2.myopathy_risk AS INT) END AS myopathy_risk_min,
        ABS(CAST(d1.myopathy_risk AS INT) - CAST(d2.myopathy_risk AS INT)) AS myopathy_risk_abs_diff,

        -- qt_prolongation_risk
        CAST(d1.qt_prolongation_risk AS INT) + CAST(d2.qt_prolongation_risk AS INT) AS qt_prolongation_risk_sum,
        CASE WHEN d1.qt_prolongation_risk >= d2.qt_prolongation_risk THEN CAST(d1.qt_prolongation_risk AS INT) ELSE CAST(d2.qt_prolongation_risk AS INT) END AS qt_prolongation_risk_max,
        CASE WHEN d1.qt_prolongation_risk <= d2.qt_prolongation_risk THEN CAST(d1.qt_prolongation_risk AS INT) ELSE CAST(d2.qt_prolongation_risk AS INT) END AS qt_prolongation_risk_min,
        ABS(CAST(d1.qt_prolongation_risk AS INT) - CAST(d2.qt_prolongation_risk AS INT)) AS qt_prolongation_risk_abs_diff,

        -- nephrotoxicity_risk
        CAST(d1.nephrotoxicity_risk AS INT) + CAST(d2.nephrotoxicity_risk AS INT) AS nephrotoxicity_risk_sum,
        CASE WHEN d1.nephrotoxicity_risk >= d2.nephrotoxicity_risk THEN CAST(d1.nephrotoxicity_risk AS INT) ELSE CAST(d2.nephrotoxicity_risk AS INT) END AS nephrotoxicity_risk_max,
        CASE WHEN d1.nephrotoxicity_risk <= d2.nephrotoxicity_risk THEN CAST(d1.nephrotoxicity_risk AS INT) ELSE CAST(d2.nephrotoxicity_risk AS INT) END AS nephrotoxicity_risk_min,
        ABS(CAST(d1.nephrotoxicity_risk AS INT) - CAST(d2.nephrotoxicity_risk AS INT)) AS nephrotoxicity_risk_abs_diff,

        -- hypotension_risk
        CAST(d1.hypotension_risk AS INT) + CAST(d2.hypotension_risk AS INT) AS hypotension_risk_sum,
        CASE WHEN d1.hypotension_risk >= d2.hypotension_risk THEN CAST(d1.hypotension_risk AS INT) ELSE CAST(d2.hypotension_risk AS INT) END AS hypotension_risk_max,
        CASE WHEN d1.hypotension_risk <= d2.hypotension_risk THEN CAST(d1.hypotension_risk AS INT) ELSE CAST(d2.hypotension_risk AS INT) END AS hypotension_risk_min,
        ABS(CAST(d1.hypotension_risk AS INT) - CAST(d2.hypotension_risk AS INT)) AS hypotension_risk_abs_diff,

        -- serotonergic_risk
        CAST(d1.serotonergic_risk AS INT) + CAST(d2.serotonergic_risk AS INT) AS serotonergic_risk_sum,
        CASE WHEN d1.serotonergic_risk >= d2.serotonergic_risk THEN CAST(d1.serotonergic_risk AS INT) ELSE CAST(d2.serotonergic_risk AS INT) END AS serotonergic_risk_max,
        CASE WHEN d1.serotonergic_risk <= d2.serotonergic_risk THEN CAST(d1.serotonergic_risk AS INT) ELSE CAST(d2.serotonergic_risk AS INT) END AS serotonergic_risk_min,
        ABS(CAST(d1.serotonergic_risk AS INT) - CAST(d2.serotonergic_risk AS INT)) AS serotonergic_risk_abs_diff,

        -- cns_depression_risk
        CAST(d1.cns_depression_risk AS INT) + CAST(d2.cns_depression_risk AS INT) AS cns_depression_risk_sum,
        CASE WHEN d1.cns_depression_risk >= d2.cns_depression_risk THEN CAST(d1.cns_depression_risk AS INT) ELSE CAST(d2.cns_depression_risk AS INT) END AS cns_depression_risk_max,
        CASE WHEN d1.cns_depression_risk <= d2.cns_depression_risk THEN CAST(d1.cns_depression_risk AS INT) ELSE CAST(d2.cns_depression_risk AS INT) END AS cns_depression_risk_min,
        ABS(CAST(d1.cns_depression_risk AS INT) - CAST(d2.cns_depression_risk AS INT)) AS cns_depression_risk_abs_diff,

        -- Class & excretion symmetries
        CASE WHEN d1.pharmacological_class = d2.pharmacological_class THEN 1 ELSE 0 END AS same_class,
        CASE WHEN d1.primary_excretion_route = d2.primary_excretion_route THEN 1 ELSE 0 END AS same_excretion_route,
        CASE WHEN d1.primary_excretion_route = 'Renal' AND d2.primary_excretion_route = 'Renal' THEN 1 ELSE 0 END AS both_renal_excretion,

        -- Multi-hot pharmacological family counts (0, 1, 2)
        (CASE WHEN d1.pharmacological_class IN ('Anticoagulant_VKA','Anticoagulant_DOAC','Antiplatelet_NSAID','Antiplatelet_P2Y12') THEN 1 ELSE 0 END
         + CASE WHEN d2.pharmacological_class IN ('Anticoagulant_VKA','Anticoagulant_DOAC','Antiplatelet_NSAID','Antiplatelet_P2Y12') THEN 1 ELSE 0 END) AS cnt_anticoag_antiplatelet,
        (CASE WHEN d1.pharmacological_class IN ('NSAID','NSAID_COX2','Antiplatelet_NSAID') THEN 1 ELSE 0 END
         + CASE WHEN d2.pharmacological_class IN ('NSAID','NSAID_COX2','Antiplatelet_NSAID') THEN 1 ELSE 0 END) AS cnt_nsaid_family,
        (CASE WHEN d1.pharmacological_class IN ('ACE_Inhibitor','ARB') THEN 1 ELSE 0 END
         + CASE WHEN d2.pharmacological_class IN ('ACE_Inhibitor','ARB') THEN 1 ELSE 0 END) AS cnt_raas_blocker,
        (CASE WHEN d1.pharmacological_class IN ('K_Sparing_Diuretic','Loop_Diuretic') THEN 1 ELSE 0 END
         + CASE WHEN d2.pharmacological_class IN ('K_Sparing_Diuretic','Loop_Diuretic') THEN 1 ELSE 0 END) AS cnt_diuretic_family,
        (CASE WHEN d1.pharmacological_class = 'Statin' THEN 1 ELSE 0 END
         + CASE WHEN d2.pharmacological_class = 'Statin' THEN 1 ELSE 0 END) AS cnt_statin_family,
        (CASE WHEN d1.pharmacological_class IN ('Macrolide','Azole_Antifungal') THEN 1 ELSE 0 END
         + CASE WHEN d2.pharmacological_class IN ('Macrolide','Azole_Antifungal') THEN 1 ELSE 0 END) AS cnt_macrolide_azole,
        (CASE WHEN d1.pharmacological_class = 'PPI' THEN 1 ELSE 0 END
         + CASE WHEN d2.pharmacological_class = 'PPI' THEN 1 ELSE 0 END) AS cnt_ppi_family,
        (CASE WHEN d1.pharmacological_class = 'SSRI' THEN 1 ELSE 0 END
         + CASE WHEN d2.pharmacological_class = 'SSRI' THEN 1 ELSE 0 END) AS cnt_ssri_family,
        (CASE WHEN d1.pharmacological_class IN ('CCB_DHP','CCB_NonDHP','Beta_Blocker','Antiarrhythmic_III') THEN 1 ELSE 0 END
         + CASE WHEN d2.pharmacological_class IN ('CCB_DHP','CCB_NonDHP','Beta_Blocker','Antiarrhythmic_III') THEN 1 ELSE 0 END) AS cnt_cardiac_other,

        -- ==================== SET B: Symmetric Cross-Entity PK/PD Operators ====================
        x.pk_cyp3a4_inh_sub,
        x.pk_cyp2c9_inh_sub,
        x.pk_cyp2d6_inh_sub,
        x.pk_cyp2c19_inh_sub,
        x.pk_cyp3a4_ind_sub,
        x.pk_cyp2c9_ind_sub,
        x.pk_pgp_inh_sub,
        x.pk_cyp3a4_inh_sub + x.pk_cyp2c9_inh_sub + x.pk_cyp2d6_inh_sub + x.pk_cyp2c19_inh_sub + x.pk_pgp_inh_sub AS pk_total_inh_sub,
        x.pk_cyp3a4_ind_sub + x.pk_cyp2c9_ind_sub AS pk_total_ind_sub,

        CASE WHEN d1.potassium_effect = 1 AND d2.potassium_effect = 1 THEN 1 ELSE 0 END AS pd_both_raise_k,
        CASE WHEN d1.potassium_effect = -1 AND d2.potassium_effect = -1 THEN 1 ELSE 0 END AS pd_both_lower_k,
        CAST(d1.bleeding_risk_score AS INT) * CAST(d2.bleeding_risk_score AS INT) AS pd_bleeding_prod,
        CAST(d1.nephrotoxicity_risk AS INT) * CAST(d2.nephrotoxicity_risk AS INT) AS pd_nephro_prod,
        CAST(d1.qt_prolongation_risk AS INT) * CAST(d2.qt_prolongation_risk AS INT) AS pd_qt_prod,
        CAST(d1.protein_binding_high AS INT) * CAST(d2.protein_binding_high AS INT) AS pd_both_protein_bound,
        CAST(d1.hypotension_risk AS INT) * CAST(d2.hypotension_risk AS INT) AS pd_both_hypotension,
        CAST(d1.serotonergic_risk AS INT) * CAST(d2.serotonergic_risk AS INT) AS pd_both_serotonergic,
        CAST(d1.cns_depression_risk AS INT) * CAST(d2.cns_depression_risk AS INT) AS pd_both_cns,
        x.pk_nti_with_mod
    FROM canon AS c
    INNER JOIN dbo.Drugs AS d1 ON d1.drug_id = c.id1
    INNER JOIN dbo.Drugs AS d2 ON d2.drug_id = c.id2
    LEFT JOIN dbo.DDI_LabeledPairs AS p
        ON p.drug_id_1 = c.id1 AND p.drug_id_2 = c.id2
    CROSS APPLY (
        SELECT
            CASE WHEN CAST(d1.cyp3a4_inhibitor AS INT)*CAST(d2.cyp3a4_substrate AS INT) >= CAST(d2.cyp3a4_inhibitor AS INT)*CAST(d1.cyp3a4_substrate AS INT)
                 THEN CAST(d1.cyp3a4_inhibitor AS INT)*CAST(d2.cyp3a4_substrate AS INT)
                 ELSE CAST(d2.cyp3a4_inhibitor AS INT)*CAST(d1.cyp3a4_substrate AS INT) END AS pk_cyp3a4_inh_sub,
            CASE WHEN CAST(d1.cyp2c9_inhibitor AS INT)*CAST(d2.cyp2c9_substrate AS INT) >= CAST(d2.cyp2c9_inhibitor AS INT)*CAST(d1.cyp2c9_substrate AS INT)
                 THEN CAST(d1.cyp2c9_inhibitor AS INT)*CAST(d2.cyp2c9_substrate AS INT)
                 ELSE CAST(d2.cyp2c9_inhibitor AS INT)*CAST(d1.cyp2c9_substrate AS INT) END AS pk_cyp2c9_inh_sub,
            CASE WHEN CAST(d1.cyp2d6_inhibitor AS INT)*CAST(d2.cyp2d6_substrate AS INT) >= CAST(d2.cyp2d6_inhibitor AS INT)*CAST(d1.cyp2d6_substrate AS INT)
                 THEN CAST(d1.cyp2d6_inhibitor AS INT)*CAST(d2.cyp2d6_substrate AS INT)
                 ELSE CAST(d2.cyp2d6_inhibitor AS INT)*CAST(d1.cyp2d6_substrate AS INT) END AS pk_cyp2d6_inh_sub,
            CASE WHEN CAST(d1.cyp2c19_inhibitor AS INT)*CAST(d2.cyp2c19_substrate AS INT) >= CAST(d2.cyp2c19_inhibitor AS INT)*CAST(d1.cyp2c19_substrate AS INT)
                 THEN CAST(d1.cyp2c19_inhibitor AS INT)*CAST(d2.cyp2c19_substrate AS INT)
                 ELSE CAST(d2.cyp2c19_inhibitor AS INT)*CAST(d1.cyp2c19_substrate AS INT) END AS pk_cyp2c19_inh_sub,
            CASE WHEN CAST(d1.cyp3a4_inducer AS INT)*CAST(d2.cyp3a4_substrate AS INT) >= CAST(d2.cyp3a4_inducer AS INT)*CAST(d1.cyp3a4_substrate AS INT)
                 THEN CAST(d1.cyp3a4_inducer AS INT)*CAST(d2.cyp3a4_substrate AS INT)
                 ELSE CAST(d2.cyp3a4_inducer AS INT)*CAST(d1.cyp3a4_substrate AS INT) END AS pk_cyp3a4_ind_sub,
            CASE WHEN CAST(d1.cyp2c9_inducer AS INT)*CAST(d2.cyp2c9_substrate AS INT) >= CAST(d2.cyp2c9_inducer AS INT)*CAST(d1.cyp2c9_substrate AS INT)
                 THEN CAST(d1.cyp2c9_inducer AS INT)*CAST(d2.cyp2c9_substrate AS INT)
                 ELSE CAST(d2.cyp2c9_inducer AS INT)*CAST(d1.cyp2c9_substrate AS INT) END AS pk_cyp2c9_ind_sub,
            CASE WHEN CAST(d1.pgp_inhibitor AS INT)*CAST(d2.pgp_substrate AS INT) >= CAST(d2.pgp_inhibitor AS INT)*CAST(d1.pgp_substrate AS INT)
                 THEN CAST(d1.pgp_inhibitor AS INT)*CAST(d2.pgp_substrate AS INT)
                 ELSE CAST(d2.pgp_inhibitor AS INT)*CAST(d1.pgp_substrate AS INT) END AS pk_pgp_inh_sub,
            CASE WHEN CAST(d1.narrow_therapeutic_index AS INT) * m.mod_2 >= CAST(d2.narrow_therapeutic_index AS INT) * m.mod_1
                 THEN CAST(d1.narrow_therapeutic_index AS INT) * m.mod_2
                 ELSE CAST(d2.narrow_therapeutic_index AS INT) * m.mod_1 END AS pk_nti_with_mod
        FROM (
            SELECT
                (SELECT MAX(v) FROM (VALUES (CAST(d1.cyp3a4_inhibitor AS INT)),(CAST(d1.cyp3a4_inducer AS INT)),(CAST(d1.cyp2c9_inhibitor AS INT)),(CAST(d1.cyp2c9_inducer AS INT)),(CAST(d1.cyp2d6_inhibitor AS INT)),(CAST(d1.cyp2c19_inhibitor AS INT)),(CAST(d1.pgp_inhibitor AS INT))) AS t1(v)) AS mod_1,
                (SELECT MAX(v) FROM (VALUES (CAST(d2.cyp3a4_inhibitor AS INT)),(CAST(d2.cyp3a4_inducer AS INT)),(CAST(d2.cyp2c9_inhibitor AS INT)),(CAST(d2.cyp2c9_inducer AS INT)),(CAST(d2.cyp2d6_inhibitor AS INT)),(CAST(d2.cyp2c19_inhibitor AS INT)),(CAST(d2.pgp_inhibitor AS INT))) AS t2(v)) AS mod_2
        ) AS m
    ) AS x
);
GO

-- -----------------------------------------------------------------------------
-- 3. dbo.usp_CheckDDI_Level1: Deterministic Level 1 check + Audit Log
--    Uniform 6-column result set across all 4 branches & NULL-safe logging.
-- -----------------------------------------------------------------------------
CREATE OR ALTER PROCEDURE dbo.usp_CheckDDI_Level1
    @nameA NVARCHAR(100),
    @nameB NVARCHAR(100),
    @session_id UNIQUEIDENTIFIER = NULL
AS
BEGIN
    SET NOCOUNT ON;
    IF @session_id IS NULL SET @session_id = NEWID();

    DECLARE @rawA NVARCHAR(100) = COALESCE(@nameA, N'<NULL>');
    DECLARE @rawB NVARCHAR(100) = COALESCE(@nameB, N'<NULL>');
    DECLARE @normA NVARCHAR(100) = LOWER(LTRIM(RTRIM(@nameA)));
    DECLARE @normB NVARCHAR(100) = LOWER(LTRIM(RTRIM(@nameB)));

    DECLARE @idA INT = COALESCE(
        (SELECT drug_id FROM dbo.Drugs WHERE generic_name = @normA),
        (SELECT drug_id FROM dbo.DrugAliases WHERE alias_name = @normA)
    );
    DECLARE @idB INT = COALESCE(
        (SELECT drug_id FROM dbo.Drugs WHERE generic_name = @normB),
        (SELECT drug_id FROM dbo.DrugAliases WHERE alias_name = @normB)
    );

    IF @idA IS NULL OR @idB IS NULL
    BEGIN
        INSERT INTO dbo.InteractionLogs (session_id, input_drug_a, input_drug_b, resolved_layer, final_alert_level, explanation_json)
        VALUES (@session_id, @rawA, @rawB, 'Unknown_Drug', 'UNKNOWN_DRUG', N'{"reason":"Thuoc khong co trong CSDL - khong ket luan an toan"}');

        SELECT
            'Unknown_Drug' AS resolved_layer,
            CAST(NULL AS INT) AS rule_id,
            'UNKNOWN_DRUG' AS final_alert_level,
            N'Thuốc chưa có trong CSDL — không thể kết luận an toàn; cần kiểm tra dược thư/dược sĩ.' AS clinical_effect,
            N'Tra cứu Dược thư/Drugs.com hoặc hỏi ý kiến dược sĩ.' AS management_advice,
            CAST(NULL AS NVARCHAR(200)) AS evidence_source;
        RETURN;
    END

    IF @idA = @idB
    BEGIN
        SELECT
            'Level1_Rule' AS resolved_layer,
            CAST(NULL AS INT) AS rule_id,
            'DUPLICATE_INPUT' AS final_alert_level,
            N'Hai tên nhập trùng cùng một hoạt chất.' AS clinical_effect,
            N'Kiểm tra lại đơn thuốc để tránh trùng lặp hoạt chất hoặc biệt dược.' AS management_advice,
            CAST(NULL AS NVARCHAR(200)) AS evidence_source;
        RETURN;
    END

    DECLARE @id1 INT = CASE WHEN @idA < @idB THEN @idA ELSE @idB END;
    DECLARE @id2 INT = CASE WHEN @idA < @idB THEN @idB ELSE @idA END;

    DECLARE @rule_id INT, @severity VARCHAR(20), @effect NVARCHAR(300), @advice NVARCHAR(500), @src NVARCHAR(200);
    SELECT
        @rule_id = rule_id,
        @severity = severity,
        @effect = clinical_effect,
        @advice = management_advice,
        @src = evidence_source
    FROM dbo.DrugRules_DDI
    WHERE drug_id_1 = @id1 AND drug_id_2 = @id2 AND is_active = 1;

    IF @rule_id IS NOT NULL
    BEGIN
        DECLARE @tier1_alert VARCHAR(30) = 'TIER1_' + UPPER(@severity);

        INSERT INTO dbo.InteractionLogs (session_id, input_drug_a, input_drug_b, drug_id_1, drug_id_2, resolved_layer, rule_id, final_alert_level, explanation_json)
        VALUES (@session_id, @rawA, @rawB, @id1, @id2, 'Level1_Rule', @rule_id, @tier1_alert,
                CONCAT(N'{"effect":"', STRING_ESCAPE(@effect, 'json'), N'","source":"', STRING_ESCAPE(@src, 'json'), N'"}'));

        SELECT
            'Level1_Rule' AS resolved_layer,
            @rule_id AS rule_id,
            @tier1_alert AS final_alert_level,
            @effect AS clinical_effect,
            @advice AS management_advice,
            @src AS evidence_source;
    END
    ELSE
    BEGIN
        INSERT INTO dbo.InteractionLogs (session_id, input_drug_a, input_drug_b, drug_id_1, drug_id_2, resolved_layer, final_alert_level, explanation_json)
        VALUES (@session_id, @rawA, @rawB, @id1, @id2, 'Level1_Rule', 'NOT_IN_RULES', N'{"note":"Can chuyen sang Tang 2 ML de du bao nguy co"}');

        SELECT
            'Level1_Rule' AS resolved_layer,
            CAST(NULL AS INT) AS rule_id,
            'NOT_IN_RULES' AS final_alert_level,
            N'Cặp thuốc chưa có trong kho luật Mức 1 — chuyển sang Tầng 2 ML để đánh giá bổ sung.' AS clinical_effect,
            N'Chuyển sang Tầng 2 ML hoặc tra cứu chuyên gia/dược thư.' AS management_advice,
            CAST(NULL AS NVARCHAR(200)) AS evidence_source;
    END
END;
GO
