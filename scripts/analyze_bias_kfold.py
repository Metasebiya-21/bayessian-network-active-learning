import sys
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from pgmpy.estimators import BayesianEstimator
from sklearn.metrics import mutual_info_score

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from entity_resolution.src.bn_model import create_bn_structure, risk_state_proxy

def compute_mutual_information(df, target, features):
    """
    Compute Mutual Information between each feature and the target.
    Returns a dict {feature: mi_score}
    """
    mi_scores = {}
    for feat in features:
        # Pgmpy/MI requires discrete values. Ensure string/cat.
        # Removing NaNs for MI calc or treating as a category?
        # Let's treat as category converted to string.
        x = df[feat].astype(str)
        y = df[target].astype(str)
        
        mi = mutual_info_score(x, y)
        mi_scores[feat] = mi
    return mi_scores

def main():
    DATA_PATH = "entity_resolution/data/features/bn_evidence_features.csv"
    
    if not os.path.exists(DATA_PATH):
        print(f"Error: {DATA_PATH} not found.")
        return

    print(f"Loading data from {DATA_PATH}...")
    df = pd.read_csv(DATA_PATH, keep_default_na=False)
    
    # 1. Preprocess (Logic from Cell 1 & 2 of bn_model_v3.ipynb)
    if "label" not in df.columns:
        print("Error: 'label' column missing for training.")
        return

    # Filter labeled data
    df["label"] = pd.to_numeric(df["label"], errors="coerce").astype("Int64")
    df["label"] = df["label"].astype(str).str.strip()
    train = df[df["label"].isin(["0", "1"])].copy()
    train["Match"] = train["label"].astype(int).astype(str)
    
    evidence_cols = [
        "phone_eq",
        "name_pattern",
        "dob_year_diff_bin",
        "gender_state",
        "region_eq",
        "woreda_bin",
        "conflict_count_bin",
    ]
    
    # Filter valid match rows
    train = train[train["Match"].isin(["0", "1"])].copy()
    
    # Generate Proxy Label
    print("Generating RiskState_proxy...")
    train["RiskState_proxy"] = train.apply(risk_state_proxy, axis=1)
    
    # Ensure categorical
    model_cols = ["Match", "RiskState_proxy"] + evidence_cols
    for c in model_cols:
        train[c] = train[c].astype(str)
        
    # 2. K-Fold Validation
    K = 5
    kf = KFold(n_splits=K, shuffle=True, random_state=42)
    
    print(f"\nStarting {K-1}-Fold Analysis (using {len(train)} records)...")
    
    fold_results = []
    
    for i, (train_idx, val_idx) in enumerate(kf.split(train)):
        fold_train = train.iloc[train_idx]
        fold_val = train.iloc[val_idx]
        
        # Train BN
        model = create_bn_structure()
        model.fit(
            fold_train[model_cols],
            estimator=BayesianEstimator,
            prior_type="BDeu",
            equivalent_sample_size=5
        )
        
        # Analyze Learned Associations (Bias) via Mutual Information on TRAINING data
        # (How much does the model 'see' the relationship?)
        # Actually, simpler: Measure MI on the fold data itself to see "Data Bias"
        # AND measure the strength of the learned edge?
        # Pgmpy doesn't give "edge strength" directly easily without inference.
        
        # Let's measure MI in the DATA of this fold for Match and RiskState
        mi_match = compute_mutual_information(fold_train, "Match", evidence_cols)
        mi_risk = compute_mutual_information(fold_train, "RiskState_proxy", evidence_cols)
        
        # Store results
        res = {
            "fold": i,
            "mi_match": mi_match,
            "mi_risk": mi_risk
        }
        fold_results.append(res)
        
        print(f"Fold {i}: Processed.")

    # 3. Aggregate Results
    print("\n=== Bias Analysis (Average Mutual Information across Folds) ===")
    print("Feature Importance regarding 'Match' (Direct + Indirect):")
    
    avg_mi_match = {c: [] for c in evidence_cols}
    avg_mi_risk = {c: [] for c in evidence_cols}
    
    for res in fold_results:
        for c in evidence_cols:
            avg_mi_match[c].append(res["mi_match"][c])
            avg_mi_risk[c].append(res["mi_risk"][c])
            
    # Print sorted importance for Match
    sorted_match = sorted([(k, np.mean(v), np.std(v)) for k, v in avg_mi_match.items()], key=lambda x: x[1], reverse=True)
    
    print(f"{'Feature':<20} | {'MI(Match) Mean':<15} | {'StdDev':<10}")
    print("-" * 50)
    for feat, mean, std in sorted_match:
        print(f"{feat:<20} | {mean:.4f}          | {std:.4f}")
        
    print("\nFeature Importance regarding 'RiskState' (Latent):")
    sorted_risk = sorted([(k, np.mean(v), np.std(v)) for k, v in avg_mi_risk.items()], key=lambda x: x[1], reverse=True)
    print(f"{'Feature':<20} | {'MI(Risk) Mean':<15} | {'StdDev':<10}")
    print("-" * 50)
    for feat, mean, std in sorted_risk:
        print(f"{feat:<20} | {mean:.4f}          | {std:.4f}")

if __name__ == "__main__":
    main()
