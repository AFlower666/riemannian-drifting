# Experiment results

[English project overview](../README.md) · [中文项目说明](../README.zh-CN.md)

The files here support the results shown in the project overview. Paths inside some JSON records identify files from the original runs. The experiment inputs and full training archives are separate from these summaries.

## SPD

- [Default-run checkpoint](spd/seed25201/final.pt), [configuration](spd/seed25201/config.json), and [verification](spd/seed25201/verification.json). The checkpoint uses the 4,000-step schedule with a final learning rate of 1e-4.
- [Official 8×8 data provenance](spd/official8_data_audit.json), [independent-reference comparison](spd/independent_reference.json), and [wall-clock comparisons](spd/fair_comparison.json).
- [Budget decision](spd/budget_decision.json) and [60-second follow-up](spd/budget_follow_up.json).
- [Ablation table](spd/ablation_results.csv) and [paired differences](spd/ablation_paired_differences.csv). This experiment used a final learning rate of 1e-5 and reports biased MMD². The independent-reference comparison reports unbiased Energy and MMD².

## Taxi

- [Common baseline comparison](taxi/baseline_comparison.json).
- [LE transfer results](taxi/transfer_summary.json) and [transfer inference timing](taxi/transfer_timing.json).
- [Learning-rate schedule comparison](taxi/schedule_summary.json) and [schedule inference timing](taxi/schedule_timing.json).

## Sphere

- [Frozen v2 configuration](sphere/development_config.json).
- [Earthquake validation results](sphere/earthquake_development.json) and [Fire validation results](sphere/fire_development.json).
- [Verification of 85 historical runs](sphere/verification.json), including the 15 pilot runs and 70 v2 runs. The archived verification covers the development experiments.
