-- =============================================================================
-- 01_schema.sql — SQL Server Schema for DDI Hybrid CDSS
-- Compatible with: SQL Server 2019+/2022 (Local MSSQLSERVER / SSMS)
-- Strict scope: Pairwise Drug-Drug Interactions (DDI) ONLY.
--               Excludes patient renal contraindication (metformin / eGFR < 30).
-- =============================================================================

IF DB_ID(N'DDI_CDSS') IS NULL
    CREATE DATABASE DDI_CDSS;
GO
USE DDI_CDSS;
GO

-- Drop dependent objects cleanly if re-running setup
IF OBJECT_ID(N'dbo.usp_CheckDDI_Level1', N'P') IS NOT NULL DROP PROCEDURE dbo.usp_CheckDDI_Level1;
IF OBJECT_ID(N'dbo.fn_GetPairFeatures', N'IF') IS NOT NULL DROP FUNCTION dbo.fn_GetPairFeatures;
IF OBJECT_ID(N'dbo.vw_DDI_Pair_Features', N'V') IS NOT NULL DROP VIEW dbo.vw_DDI_Pair_Features;
IF OBJECT_ID(N'dbo.InteractionLogs', N'U') IS NOT NULL DROP TABLE dbo.InteractionLogs;
IF OBJECT_ID(N'dbo.DrugRules_DDI', N'U') IS NOT NULL DROP TABLE dbo.DrugRules_DDI;
IF OBJECT_ID(N'dbo.DDI_LabeledPairs', N'U') IS NOT NULL DROP TABLE dbo.DDI_LabeledPairs;
IF OBJECT_ID(N'dbo.DrugAliases', N'U') IS NOT NULL DROP TABLE dbo.DrugAliases;
IF OBJECT_ID(N'dbo.Drugs', N'U') IS NOT NULL DROP TABLE dbo.Drugs;
GO

-- 1. Master Drug Formulary & Structured Pharmacological Profile (PK + PD)
CREATE TABLE dbo.Drugs (
    drug_id                  INT IDENTITY(1,1) PRIMARY KEY,
    generic_name             NVARCHAR(100) NOT NULL UNIQUE,   -- lowercase INN, e.g. 'warfarin'
    ddinter_name             NVARCHAR(100) NOT NULL,          -- exact name in DDInter CSV
    atc_code                 VARCHAR(10)   NULL,              -- WHO ATC code (Lesson 1, p. 27)
    pharmacological_class    VARCHAR(50)   NOT NULL,
    primary_excretion_route  VARCHAR(20)   NOT NULL
        CHECK (primary_excretion_route IN ('Renal','Hepatic','Biliary','Mixed')),

    -- Pharmacokinetic (PK) attributes: 0=None, 1=Minor/Moderate, 2=Sensitive sub / Strong inh / Strong ind
    cyp3a4_substrate         TINYINT NOT NULL DEFAULT 0 CHECK (cyp3a4_substrate BETWEEN 0 AND 2),
    cyp3a4_inhibitor         TINYINT NOT NULL DEFAULT 0 CHECK (cyp3a4_inhibitor BETWEEN 0 AND 2),
    cyp3a4_inducer           TINYINT NOT NULL DEFAULT 0 CHECK (cyp3a4_inducer   BETWEEN 0 AND 2),
    cyp2c9_substrate         TINYINT NOT NULL DEFAULT 0 CHECK (cyp2c9_substrate BETWEEN 0 AND 2),
    cyp2c9_inhibitor         TINYINT NOT NULL DEFAULT 0 CHECK (cyp2c9_inhibitor BETWEEN 0 AND 2),
    cyp2c9_inducer           TINYINT NOT NULL DEFAULT 0 CHECK (cyp2c9_inducer   BETWEEN 0 AND 2),
    cyp2d6_substrate         TINYINT NOT NULL DEFAULT 0 CHECK (cyp2d6_substrate BETWEEN 0 AND 2),
    cyp2d6_inhibitor         TINYINT NOT NULL DEFAULT 0 CHECK (cyp2d6_inhibitor BETWEEN 0 AND 2),
    cyp2c19_substrate        TINYINT NOT NULL DEFAULT 0 CHECK (cyp2c19_substrate BETWEEN 0 AND 2),
    cyp2c19_inhibitor        TINYINT NOT NULL DEFAULT 0 CHECK (cyp2c19_inhibitor BETWEEN 0 AND 2),
    pgp_substrate            BIT     NOT NULL DEFAULT 0,
    pgp_inhibitor            BIT     NOT NULL DEFAULT 0,
    protein_binding_high     BIT     NOT NULL DEFAULT 0,      -- >= 90% plasma protein bound
    narrow_therapeutic_index BIT     NOT NULL DEFAULT 0,

    -- Pharmacodynamic (PD) attributes
    potassium_effect         SMALLINT NOT NULL DEFAULT 0 CHECK (potassium_effect IN (-1, 0, 1)),
    bleeding_risk_score      TINYINT  NOT NULL DEFAULT 0 CHECK (bleeding_risk_score BETWEEN 0 AND 3),
    gi_ulcer_risk            BIT      NOT NULL DEFAULT 0,
    myopathy_risk            BIT      NOT NULL DEFAULT 0,
    qt_prolongation_risk     TINYINT  NOT NULL DEFAULT 0 CHECK (qt_prolongation_risk BETWEEN 0 AND 2),
    nephrotoxicity_risk      TINYINT  NOT NULL DEFAULT 0 CHECK (nephrotoxicity_risk BETWEEN 0 AND 2),
    hypotension_risk         BIT      NOT NULL DEFAULT 0,
    serotonergic_risk        BIT      NOT NULL DEFAULT 0,
    cns_depression_risk      BIT      NOT NULL DEFAULT 0,

    reference_source         NVARCHAR(200) NOT NULL,
    updated_at               DATETIME2 NOT NULL DEFAULT SYSUTCDATETIME()
);
GO

-- 2. Brand / VN-EN / spelling alias mapping (addresses Lesson 2 p.19 & Lesson 3 p.8)
CREATE TABLE dbo.DrugAliases (
    alias_name NVARCHAR(100) PRIMARY KEY,
    drug_id    INT NOT NULL REFERENCES dbo.Drugs(drug_id)
);
GO

-- 3. Level 1 Deterministic Rule Base (canonical pair ordering mirrors Python frozenset)
-- Kept SEPARATE from DDI_LabeledPairs so Level 1 blind spots can be audited fairly
CREATE TABLE dbo.DrugRules_DDI (
    rule_id           INT IDENTITY(1,1) PRIMARY KEY,
    drug_id_1         INT NOT NULL REFERENCES dbo.Drugs(drug_id),
    drug_id_2         INT NOT NULL REFERENCES dbo.Drugs(drug_id),
    severity          VARCHAR(20) NOT NULL CHECK (severity IN ('Contraindicated','Major','Moderate','Minor')),
    mechanism_type    VARCHAR(20) NOT NULL CHECK (mechanism_type IN ('Pharmacokinetic','Pharmacodynamic','Mixed')),
    clinical_effect   NVARCHAR(300) NOT NULL,
    management_advice NVARCHAR(500) NOT NULL,
    evidence_source   NVARCHAR(200) NOT NULL,
    is_seed_rule      BIT NOT NULL DEFAULT 0,
    rule_version      VARCHAR(20) NOT NULL DEFAULT 'v1.0',
    is_active         BIT NOT NULL DEFAULT 1,
    CONSTRAINT CK_DrugRules_Order CHECK (drug_id_1 < drug_id_2),
    CONSTRAINT UQ_DrugRules_Pair  UNIQUE (drug_id_1, drug_id_2)
);
GO

-- 4. Curated Pairwise Ground-Truth Table for ML Training & Evaluation (from DDInter)
CREATE TABLE dbo.DDI_LabeledPairs (
    pair_id           INT IDENTITY(1,1) PRIMARY KEY,
    drug_id_1         INT NOT NULL REFERENCES dbo.Drugs(drug_id),
    drug_id_2         INT NOT NULL REFERENCES dbo.Drugs(drug_id),
    has_ddi           BIT NOT NULL, -- 1 = Major/Moderate/Contraindicated; 0 = Minor/Unknown/None
    severity_label    VARCHAR(20) NOT NULL
        CHECK (severity_label IN ('None','Unknown','Minor','Moderate','Major','Contraindicated')),
    ddinter_id_1      VARCHAR(20) NULL,
    ddinter_id_2      VARCHAR(20) NULL,
    mechanism_summary NVARCHAR(300) NULL,
    reference_source  NVARCHAR(200) NOT NULL,
    verified_at       DATETIME2 NOT NULL DEFAULT SYSUTCDATETIME(),
    CONSTRAINT CK_LabeledPairs_Order CHECK (drug_id_1 < drug_id_2),
    CONSTRAINT UQ_LabeledPairs_Pair  UNIQUE (drug_id_1, drug_id_2)
);
GO

-- 5. Clinical Audit Log (mirrors Lesson 4 CW II.8 NHAT_KY pattern)
CREATE TABLE dbo.InteractionLogs (
    log_id            BIGINT IDENTITY(1,1) PRIMARY KEY,
    session_id        UNIQUEIDENTIFIER NOT NULL DEFAULT NEWID(),
    input_drug_a      NVARCHAR(100) NOT NULL,
    input_drug_b      NVARCHAR(100) NOT NULL,
    drug_id_1         INT NULL REFERENCES dbo.Drugs(drug_id),
    drug_id_2         INT NULL REFERENCES dbo.Drugs(drug_id),
    resolved_layer    VARCHAR(30) NOT NULL CHECK (resolved_layer IN ('Level1_Rule','Level2_ML','Unknown_Drug','ML_Disabled_Fallback')),
    rule_id           INT NULL REFERENCES dbo.DrugRules_DDI(rule_id),
    ml_model_version  VARCHAR(50) NULL,
    ml_probability    DECIMAL(5,4) NULL
        CHECK (ml_probability IS NULL OR (ml_probability >= 0 AND ml_probability <= 1)),
    final_alert_level VARCHAR(30) NOT NULL,
    explanation_json  NVARCHAR(MAX) NULL,
    queried_at        DATETIME2 NOT NULL DEFAULT SYSUTCDATETIME()
);
GO

CREATE INDEX IX_Drugs_Class ON dbo.Drugs(pharmacological_class);
CREATE INDEX IX_LabeledPairs_HasDDI ON dbo.DDI_LabeledPairs(has_ddi, severity_label);
CREATE INDEX IX_InteractionLogs_QueriedAt ON dbo.InteractionLogs(queried_at DESC);
GO
