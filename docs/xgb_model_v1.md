## XGBoost v1 match model (with BN v3 posteriors)

This notebook, `notebooks/xgb_model_v1.ipynb`, trains an XGBoost classifier for `Match` using two feature sources:

- Discrete evidence variables (one-hot encoded).
- BN v3 posterior features produced via cross-fitting to avoid leakage.

The BN features are generated with a Bayesian network trained per fold (BN v3 structure + BDeu prior) and scored out-of-fold (OOF). Those OOF BN features are concatenated with the one-hot evidence and used to train the XGBoost model.

### Inputs

Data source is a labeled CSV (`LABELED_PATH`) that includes:

- `label` in {0, 1, -1}. Only 0/1 are used for training.
- Evidence columns required by BN and XGBoost:
  - `phone_eq`
  - `name_pattern`
  - `dob_year_diff_bin`
  - `gender_state`
  - `region_eq`
  - `woreda_bin`
  - `conflict_count_bin`

### Workflow

1. **Load and clean labels**
   - Reads the CSV, filters labels to {0,1}, and creates `Match` as the target.
2. **Define BN v3 proxy and structure**
   - `RiskState_proxy` is a weak supervision signal based on simple rules.
   - BN edges encode risk -> evidence and match -> evidence relationships.
3. **Cross-fit BN features**
   - 5-fold stratified split.
   - For each fold: train BN on K-1 folds, score held-out fold.
   - Produces `p_bn3_match`, `p_bn3_risk_reuse`, `p_bn3_risk_impersonation`.
4. **Build training matrix**
   - One-hot encode evidence.
   - Concatenate with BN posteriors.
5. **Train XGBoost**
   - Standard train/test split (25% test).
   - `scale_pos_weight` used for class imbalance.
6. **Evaluate**
   - ROC AUC, PR AUC, classification report, confusion matrix.
7. **Ablation**
   - Evidence-only XGBoost vs Evidence + BN.
8. **Feature importance**
   - Inspect whether BN features contribute.
9. **Optional save**
   - Model JSON, feature column list, and OOF training frame.

### Key config to review

- `LABELED_PATH`: location of labeled CSV.
- Proxy category sets in the BN helper cell:
  - `IMPERSONATION_CONFLICT_BIN`
  - `REUSE_CONFLICT_BIN`
  - `GENDER_CONFLICT_STATES`
  - `DOB_STRONG_DIFF_STATES`
  - `NAME_WEAK_STATES`
- `N_SPLITS` for BN cross-fitting.
- XGBoost hyperparameters (estimators, depth, learning rate, etc).
- Save directory (`SAVE_DIR`) for model artifacts.

### Outputs

If saving is enabled, the notebook writes:

- `entity_resolution/data/models/xgb_model.json`
- `entity_resolution/data/models/xgb_feature_columns.txt`
- `entity_resolution/data/models/training_frame_with_bn_oof.csv`

### Notes and gotchas

- **No leakage**: BN posteriors are OOF, so the XGBoost model is trained on BN features that did not see the row during BN training.
- **Proxy labels**: `RiskState_proxy` is rule-based and may need tuning to match dataset categories.
- **Label types**: label values are coerced to strings and then filtered; ensure the CSV has consistent label encoding.
- **Category coverage**: if category values are not in the configured sets, the proxy defaults to `normal`.

### Quick run order

Run all cells top to bottom after setting `LABELED_PATH` and proxy config values.
