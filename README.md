# Crescent Moon — ECCA

Evidence-guided lunar crescent segmentation with a MobileNetV2-inspired encoder-decoder. ECCA is the proposed method, integrating **CAFR** (contrast-adaptive feature refinement) and **ESBS** (evidence-stratified budgeted suppression). HNBS is an adapted prior-art control, not a proposed contribution.

**Research status:** controlled development study; R009 complete (17 December 2026). No independent test, confirmatory statistical inference, or universal superiority claim.

## Research foundation

- Yuhandri et al., *An Enhanced MobileNetV2-191H Architecture for Accurate Crescent Moon Detection Using Semantic Segmentation*, [DOI](https://doi.org/10.26555/ijain.v12i3.2488). The implemented encoder-decoder is a paper-inspired reconstruction, not the exact published 191-layer architecture.
- Mao et al., *Context-Guided Hard-Negative Background Suppression for Crack Segmentation on Complex-Texture Farmland Roads*, [DOI](https://doi.org/10.3390/s26165185). The HNBS control adapts the hard-negative mechanism on the matched MobileNetV2 reconstruction, not the complete original network.

## Proposed architecture

[Proposed architecture (M11, vector PDF)](figures/proposed_architecture_M11.pdf).

CAFR computes input-only directional crescent evidence, then injects a gated residual into the 8×8×256 bottleneck. ESBS selects a fixed budget of valid-background hard negatives using evidence strata during training. The objective is BCE + Dice + 0.01 ESBS. Inference uses a probability threshold of 0.5.

## Data and experimental protocol

BMKG archive: 29 observation videos, 101 selected images, 63 eligible provisional positive records (44 FIT, 7 VAL, 12 reserve metadata only). The other 38 records are excluded/ambiguous. FIT and VAL are grouped by observation period/video; there is one validation period. No reserve access. Input 512×512, batch size 1, seeds 42 and 123, AdamW learning rate 0.0003 and weight decay 0.0001, maximum 30 epochs, patience 8, selected by validation IoU. Labels are provisional PI-assisted annotations, not independently verified ground truth. Data, images, masks and checkpoints are not distributed here.

[Research framework (historical R006 snapshot)](figures/research_framework_R006_snapshot.pdf). R008 added four matched controls and R009 added HNBS alone; the historical framework is not the final run inventory.

## Primary comparisons

IoU and Dice in percent; FP and FN are summed pixel counts across both seeds on the same validation images.

| Method | IoU seed 42 | IoU seed 123 | Mean IoU | Mean Dice | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| U-Net | 80.36 | 96.51 | 88.44 | 93.54 | 0 | 633 |
| MobileNetV2 baseline | 95.41 | 91.73 | 93.57 | 96.57 | 67 | 270 |
| MobileNetV2 + HNBS | 95.34 | 88.90 | 92.12 | 95.74 | 0 | 425 |
| MobileNetV2 + ECCA | 95.04 | 92.35 | 93.69 | 96.67 | 0 | 337 |

ECCA improves mean IoU by 0.13 percentage points over the matched reconstruction and 1.57 points over the adapted HNBS-only control. ECCA removes 67 false-positive pixels compared with the standard reconstruction, but increases false negatives (270 to 337). Compared with HNBS it retains zero FP and reduces FN from 425 to 337 (20.71%). Seed-level performance is mixed.

## Internal ablation and additional control

| Method | Mean IoU (%) | FP | FN |
|---|---:|---:|---:|
| MobileNetV2 baseline | 93.57 | 67 | 270 |
| MobileNetV2 + CAFR | 92.91 | 122 | 283 |
| MobileNetV2 + ESBS | 93.87 | 0 | 336 |
| MobileNetV2 + ECCA | 93.69 | 0 | 337 |
| MobileNetV2 + CAFR + HNBS | 95.76 | 2 | 222 |

CAFR and ESBS are internal ECCA components. The additional CAFR+HNBS hybrid is retained transparently: it has the highest mean IoU of all tested configurations (95.76%), so ECCA is not the overall winner. ESBS alone also slightly exceeds ECCA in mean IoU. Synergistic improvement has not been demonstrated.

![All 12 configurations](figures/all_configurations_R009.svg)

## Repository structure and reproducibility

- 02_CODE/: unchanged experimental modules and hash-gated runners.
- results/: all 24 development fits, including unfavorable controls; the all-fits file also contains the earlier R003 competency diagnostic (25 records total).
- figures/: vector architecture, historical framework and complete comparison plot.
- SOURCE_SHA256.csv: checksums of the exported files.

The original training runners require separately authorized BMKG data and original local protocol manifests/approval files. They are preserved for code inspection, not advertised as runnable end-to-end with public data. The synthetic smoke test checks the public model implementation; it does not train, reproduce scores, or access restricted data.

The public release excludes raw observations, masks, checkpoints, private notebooks, and internal authorization/log files. No dataset license or redistribution authorization is implied. The local archive retains all 130 verified output artifacts and 25 checkpoints, including the preliminary diagnostic. R007 was a packaging failure before training; R008 recovered it. R001 has no verified output.

## Limitations

Small, provisional, single-period validation; development selection and evaluation on the same validation cohort; two seeds; no independent generalization or significance established. Results are descriptive comparisons of implementations under this study's protocol, not direct comparisons to the prior papers' reported scores.
