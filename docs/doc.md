# Entity Resolution Approach

## Problem framing

Entity resolution under real-world noise:

- Phones can be reused or impersonated across records.
- DOBs can disagree because of EC vs GC calendars.
- Names drift phonetically or are partially missing.
- Geography is mostly clean but not perfect.
- Labels are expensive, so I needed active learning.
- Fairness matters because errors cluster in high-conflict cases.

This is not classical ER. It is causal, adversarial, and noisy.

## System summary

A hybrid ER pipeline that combines causal reasoning (Bayesian Networks) with discriminative learning (XGBoost), trained with diversity-aware active learning and validated with fairness metrics.

## Pair generation

Splink is used for blocking with restricted anchors:

- Blocked on `phone_9` (high recall) and `full_name_norm` (high precision).
- Did not block on DOB, gender, region, or woreda because those are evidence, not anchors.

This preserves ambiguity in the data so the model can learn from it.

## Feature construction

Raw attributes are converted into discrete, interpretable evidence variables. Raw strings are not fed to the model.

Examples:

- `phone_eq` in {0, 1}
- `name_pattern` in {exact, fuzzy, partial, mismatch, empty}
- `dob_year_diff_bin` in {0, ±1, ±2-3, ±7-8, large}
- `gender_state` in {same, conflict, missing}
- `region_eq`, `woreda_bin`
- `conflict_count_bin` (how many strong conflicts exist)

This representation makes Bayesian modeling possible and keeps the system auditable.

## Active learning

Random sampling is avoided because it over-selects easy cases and hides edge failures. Labeling is driven by **reason for ambiguity**.

I bucketed pairs into:

- `easy_yes`: high agreement, low learning value (small volume)
- `easy_no`: clear non-matches (small volume)
- `tricky`: ambiguous or contested evidence (primary focus)

Tricky pairs are sampled by **query type**, not by score alone:

- `phone_match__dob_conflict`
- `phone_match__geo_conflict`
- `phone_match__gender_conflict`
- `phone_match__multi_conflict`
- `uncertainty_band`

> Scores collapse information. Query types preserve why a pair is tricky, which enables learning of structural noise patterns.

### Gamma signatures (diversity control)

Within each query type, pairs are grouped by evidence signatures (agreement, conflict, missingness) and sampled across those groups. This ensures structural coverage, not just volume.

## Bayesian Network first

Causal structure is needed, not just correlation. The BN answers questions like:

- Is a match likely because phone reuse explains conflicts?
- Are DOB conflicts independent of identity?
- When should name similarity be trusted less?

### BN v1: Match-only reasoning

I started with `Match` as the root and evidence nodes for name, DOB, gender, and geography. This already gave interpretable posteriors and robust behavior under noise.

### BN v2: latent PhoneReuse (failed in tooling)

I tried a latent `PhoneReuse` with EM, but pgmpy EM was brittle for categorical and sparse states. This was a tooling limit, not a modeling mistake, so I moved on.

### BN v3: proxy-based causal modeling

I replaced the latent variable with a **PhoneReuse_proxy** derived from evidence patterns. This gave me a fully observed BN and stable BayesianEstimator training.

Simplified structure:

```
PhoneReuse_proxy -> Match
Match -> {name_pattern, dob_diff, gender, geo}
PhoneReuse_proxy -> conflict_count
```

The BN v3 outputs include:

- `P(Match)`
- `P(PhoneReuse_proxy)`
- causal explanations for conflicts

## XGBoost second

The BN is causal and robust, but conservative. XGBoost is stacked on top to learn residual nonlinear interactions.

XGBoost inputs:

- One-hot evidence features
- BN outputs (`P(Match)`, `P(PhoneReuse_proxy)`)
- Conflict bins

This way XGBoost learns what the BN misses without relearning the causal structure.

## Training setup

- Group-aware splits (no shared entities across train/test).
- Out-of-fold BN scores injected into XGBoost to avoid leakage.

## Evaluation and stress testing

Evaluation goes beyond ROC:

- Performance vs `conflict_count_bin`
- Degradation under high conflict
- Subgroup behavior

Result: errors increase smoothly as ambiguity increases, without sharp cliffs.

## Fairness diagnostics

Metric-based checks are used rather than informal inspection:

- Calibration per group
- KS distance on score distributions
- Error-rate parity vs conflict level

The differences are explainable by conflict structure, not demographic bias.

## Key insight (short form)

Sampling is not only by uncertainty. Sampling is based on **why** a pair is ambiguous with enforced structural diversity. This lets the model learn the nature of noise instead of only a decision boundary.
