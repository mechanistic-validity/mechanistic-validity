---
title: "Tier 2: Causally Suggestive"
description: "There is causal evidence that the claimed mechanism is involved in the behavior — necessity but not yet sufficiency, specificity, or convergence."
---

# Verdict Tier 2: Causally Suggestive

| | |
|---|---|
| Tier | 2 of 5 (progressive) |
| What it means | Necessity established — removing the mechanism changes behavior — but sufficiency and specificity remain open |
| Requires | Internal: I1 (necessity). Measurement: M2 (baseline separation) |
| Upgrade to Mechanistically supported | I2 (sufficiency) + I4 (specificity) + E1 (intervention reach) |
| Downgrade to Proposed | If the causal effect is an artifact of the ablation method, or if M2 fails and the score is indistinguishable from random or untrained baselines |

## What this tier establishes

A Causally Suggestive claim has crossed the most important threshold in mechanistic interpretability: from correlation to causation. At least one intervention (ablation, patching, or editing) has demonstrated that the claimed mechanism is *necessary* for the target behavior. Removing it changes the output in a way that exceeds random-component baselines.

What this tier does *not* establish is whether the mechanism is the whole story. Most circuits at this tier demonstrate necessity without sufficiency — ablating them hurts, but the circuit alone does not reproduce the behavior. Specificity is also typically untested: the ablation hurts the target behavior, but does it also degrade unrelated behaviors? If so, the component may be a general bottleneck rather than a specific mechanism.

This is where the majority of published mechanistic interpretability findings currently reside.

## Example verdict statement

> **Verdict:** Causally suggestive — `[implementational-topographic]`
> **Claim:** The IOI circuit (26 heads across layers 0-11) is necessary for indirect object identification in GPT-2 Small.
> **Met:** I1 Necessity (mean ablation of circuit heads reduces logit diff by 0.73), M2 Baseline separation (0.73 against 0.12 for a size-matched random set), V1 (claim stated at head level)
> **Open:** I2 (sufficiency under resample ablation), I4 (specificity vs. general language tasks), C3 (convergent validity across methods), E5 (graded response under partial ablation)
> **Scope:** GPT-2 Small, IOI task, ABBA template distribution

## Minimum reporting for this tier

- Ablation method named explicitly (zero, mean, resample, activation patching)
- Effect size on target behavior with confidence interval
- Random-component control (same number of components, randomly selected) with its effect size
- Baseline metric value (full model performance on the target behavior)
- Statement of whether sufficiency or specificity has been tested

## Upgrade and downgrade

| Direction | What's required |
|---|---|
| → Mechanistically supported | Sufficiency (I2): circuit alone recovers target behavior. Specificity (I4): intervening on the circuit affects this task more than matched control tasks. Intervention reach (E1): the result reproduced under at least two intervention families, which agree |
| → Proposed (downgrade) | The causal effect disappears under a more appropriate ablation method (e.g., mean → resample), or the random-component control produces equal effect |
| → Underdetermined | Multiple non-overlapping circuits produce equivalent necessity effects and cannot be distinguished |

## Characteristic occupants

- **IOI circuit** ([Wang et al., 2022](https://arxiv.org/abs/2211.00593)) under its original mean-ablation evaluation — necessity demonstrated, but sufficiency challenged by [Miller et al. (2024)](https://arxiv.org/abs/2407.08734)
- **Knowledge neuron editing** ([Meng et al., 2022](https://arxiv.org/abs/2202.05262)) — ROME demonstrates necessity of specific MLPs for factual recall, sufficiency partially established
- **Individual head ablation studies** — most activation-patching-based claims in the literature
- **ACDC-discovered circuits** ([Conmy et al., 2023](https://arxiv.org/abs/2304.14997)) — automated discovery with necessity verification but limited specificity testing

## Key references

- Wang et al. (2022). *Interpretability in the Wild: a Circuit for Indirect Object Identification.* [arXiv:2211.00593](https://arxiv.org/abs/2211.00593)
- Meng et al. (2022). *Locating and Editing Factual Associations in GPT.* [arXiv:2202.05262](https://arxiv.org/abs/2202.05262)
- Conmy et al. (2023). *Towards Automated Circuit Discovery for Mechanistic Interpretability.* [arXiv:2304.14997](https://arxiv.org/abs/2304.14997)
- Miller et al. (2024). *Transformer Circuit Faithfulness Metrics are not Robust.* [arXiv:2407.08734](https://arxiv.org/abs/2407.08734)
