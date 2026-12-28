-- =============================================================================
-- 04_verify_queries.sql — Quick verification queries for SSMS
-- Run after 01_schema.sql -> 02_seed_data.sql -> 03_views_procs.sql
-- =============================================================================

USE DDI_CDSS;
GO

-- 1. Row counts (Expected: Drugs=34, DrugRules_DDI=3, DDI_LabeledPairs=561)
SELECT 'Drugs' AS table_name, COUNT(*) AS row_count FROM dbo.Drugs
UNION ALL
SELECT 'DrugAliases', COUNT(*) FROM dbo.DrugAliases
UNION ALL
SELECT 'DrugRules_DDI', COUNT(*) FROM dbo.DrugRules_DDI
UNION ALL
SELECT 'DDI_LabeledPairs', COUNT(*) FROM dbo.DDI_LabeledPairs
UNION ALL
SELECT 'vw_DDI_Pair_Features', COUNT(*) FROM dbo.vw_DDI_Pair_Features;

-- 2. Confirm metformin is NOT in the database (strict scope boundary)
SELECT * FROM dbo.Drugs WHERE generic_name LIKE '%metformin%';

-- 3. Class/severity distribution from DDInter labels
SELECT severity_label, has_ddi, COUNT(*) AS pair_count
FROM dbo.DDI_LabeledPairs
GROUP BY severity_label, has_ddi
ORDER BY has_ddi DESC, pair_count DESC;

-- 4. Prove order-invariance (frozenset symmetry) in SQL Server
SELECT 'warfarin+ibuprofen' AS query_order, pair_id, drug_name_1, drug_name_2, bleeding_risk_score_sum, pk_cyp2c9_inh_sub, has_ddi
FROM dbo.fn_GetPairFeatures(N'warfarin', N'ibuprofen')
UNION ALL
SELECT 'ibuprofen+warfarin', pair_id, drug_name_1, drug_name_2, bleeding_risk_score_sum, pk_cyp2c9_inh_sub, has_ddi
FROM dbo.fn_GetPairFeatures(N'ibuprofen', N'warfarin');

-- 5. Alias normalization test (Coumadin == warfarin, Advil == ibuprofen)
SELECT pair_id, drug_name_1, drug_name_2, severity_label, has_ddi
FROM dbo.fn_GetPairFeatures(N'Coumadin', N'Advil');

-- 6. Level 1 deterministic stored procedure tests + Audit Log check
EXEC dbo.usp_CheckDDI_Level1 @nameA = N'ibuprofen', @nameB = N'warfarin';       -- Seed rule (TIER1_MAJOR)
EXEC dbo.usp_CheckDDI_Level1 @nameA = N'enalapril', @nameB = N'ibuprofen';      -- Blind spot (NOT_IN_RULES)
EXEC dbo.usp_CheckDDI_Level1 @nameA = N'warfarin',  @nameB = N'thuoc_la_xyz';   -- Safe unknown handling (UNKNOWN_DRUG)
EXEC dbo.usp_CheckDDI_Level1 @nameA = NULL,         @nameB = N'warfarin';       -- NULL-safe handling (UNKNOWN_DRUG, no Msg 515)

SELECT TOP 10 log_id, input_drug_a, input_drug_b, resolved_layer, final_alert_level, queried_at
FROM dbo.InteractionLogs
ORDER BY log_id DESC;
