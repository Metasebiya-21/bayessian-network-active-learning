import json
import pandas as pd
import numpy as np
from pathlib import Path
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination

# --- Configure proxy thresholds ---
IMPERSONATION_CONFLICT_BIN = {"3plus"}     # strongest conflicts
REUSE_CONFLICT_BIN = {"2"}                # moderate conflicts

# Which evidence states indicate strong identity conflict?
GENDER_CONFLICT_STATES = {"conflict", "mismatch", "0"}
DOB_STRONG_DIFF_STATES = {"7_8", "8plus", "5plus", "3plus"}
NAME_WEAK_STATES = {"weak", "low", "0"}

def risk_state_proxy(row) -> str:
    """
    Determines the risk state proxy (normal, reuse, impersonation)
    based on evidence columns in the row.
    """
    phone_eq = str(row.get("phone_eq", ""))
    conf = str(row.get("conflict_count_bin", ""))
    gender = str(row.get("gender_state", ""))
    dob = str(row.get("dob_year_diff_bin", ""))
    name = str(row.get("name_pattern", ""))

    if phone_eq != "1":
        return "normal"

    # impersonation: phone matches + heavy conflicts + at least one strong identity conflict cue
    if conf in IMPERSONATION_CONFLICT_BIN:
        strong_identity_conflict = (gender in GENDER_CONFLICT_STATES) or \
                                   (dob in DOB_STRONG_DIFF_STATES) or \
                                   (name in NAME_WEAK_STATES)
        if strong_identity_conflict:
            return "impersonation"
        # If 3plus but no strong cue, keep as reuse (safer)
        return "reuse"

    # reuse: phone matches + moderate conflicts
    if conf in REUSE_CONFLICT_BIN:
        return "reuse"

    # phone matches but low conflicts
    return "normal"

def create_bn_structure() -> DiscreteBayesianNetwork:
    """
    Defines the structure of BN v3.
    """
    edges = [
        ("RiskState_proxy", "Match"),
        ("RiskState_proxy", "phone_eq"),
        ("RiskState_proxy", "conflict_count_bin"),

        ("Match", "name_pattern"),
        ("Match", "dob_year_diff_bin"),
        ("Match", "gender_state"),
        ("Match", "region_eq"),
        ("Match", "woreda_bin"),
        ("Match", "conflict_count_bin"),
    ]
    
    return DiscreteBayesianNetwork(edges)

def load_bn_model(cpd_dir: str) -> DiscreteBayesianNetwork:
    """
    Creates the BN structure and loads CPDs from the specified directory.
    """
    path = Path(cpd_dir)
    if not path.exists():
        raise FileNotFoundError(f"CPD directory not found: {cpd_dir}")

    model = create_bn_structure()
    cpds = []

    # 1. Load Root Node: RiskState_proxy (JSON)
    root_file = path / "RiskState_proxy.json"
    if root_file.exists():
        with open(root_file, "r") as f:
            data = json.load(f)
            variable = data["variable"]
            states = data["state_names"][variable]
            values = np.array(data["values"]).reshape(-1, 1) # pgmpy expects 2D for single var sometimes or just list
            
            cpd = TabularCPD(
                variable=variable,
                variable_card=len(states),
                values=values,
                state_names={variable: states}
            )
            cpds.append(cpd)
    
    # 2. Load Child Nodes (CSV)
    # We need to know state orders for parents to align rows.
    # Ideally, we should infer this from the files or have a consistent schema.
    # The JSON file provided state_names for RiskState_proxy.
    # For others, we assume the CSV headers (minus parent cols) are the states.
    
    # Pre-define some state orders if known, or learn from files.
    # Based on inspected files:
    # RiskState_proxy: [impersonation, normal, reuse]
    
    known_state_orders = {}
    if root_file.exists():
         with open(root_file, "r") as f:
            data = json.load(f)
            known_state_orders["RiskState_proxy"] = data["state_names"]["RiskState_proxy"]

    # Iterate over other nodes in the model
    for node in model.nodes():
        if node == "RiskState_proxy":
            continue
            
        csv_file = path / f"{node}.csv"
        if not csv_file.exists():
            print(f"Warning: No CPD file found for {node}")
            continue
            
        df = pd.read_csv(csv_file)
        
        # Identify evidence columns (parents) and state columns
        parents = model.get_parents(node)
        
        # State columns are those that are NOT parents
        state_cols = [c for c in df.columns if c not in parents]
        
        # Ensure state_cols order is consistent if we want to enforce specific state indices
        # For now, we take them as they appear in CSV, but we must record this order for children of THIS node.
        known_state_orders[node] = state_cols
        
        variable_card = len(state_cols)
        
        # Evidence cardinality and alignment
        evidence_card = []
        evidence = parents
        
        if parents:
            # We must sort the DF rows to match pgmpy's expected evidence order:
            # Iterating state of last parent fastest, first parent slowest? 
            # pgmpy doc: "The values are passed as a 1D array... index = s_var * (prod(card(parents))) + s_p1... "
            # Actually simplest is to provide `state_names` and let pgmpy handle, 
            # BUT TabularCPD constructor with explicit values array requires correct order.
            
            # Implementation: Sort df by parents in the order they appear in `parents` list.
            # IMPORTANT: The sort order of states for EACH parent must match `known_state_orders`.
            
            # Create a sorting key
            sort_keys = []
            for p in parents:
                if p not in known_state_orders:
                    # Fallback: lexicon sort or try to deduce?
                    # For Match.csv, 'RiskState_proxy' is parent. We verified we have its order.
                    # If we don't have it, we might be in trouble if the CSV isn't sorted implicitly.
                    # Let's assume CSV has rows for all combinations.
                    print(f"Warning: Parent {p} state order unknown for child {node}. using alphanumeric sort.")
                    unique_vals = sorted(df[p].unique())
                    known_state_orders[p] = unique_vals
                
                evidence_card.append(len(known_state_orders[p]))
                
                # We need to sort the dataframe this way.
                # Create a categorical type for custom sort order
                df[p] = pd.Categorical(df[p], categories=known_state_orders[p], ordered=True)
                sort_keys.append(p)
            
            df = df.sort_values(sort_keys)
        
        # Now values: columns are states of variable, rows are states of evidence
        # Transpose to shape (variable_card, evidence_card_prod)
        values = df[state_cols].values.T
        
        cpd = TabularCPD(
            variable=node,
            variable_card=variable_card,
            values=values,
            evidence=parents if parents else None,
            evidence_card=evidence_card if parents else None,
            state_names={**{node: state_cols}, **{p: known_state_orders[p] for p in parents}}
        )
        cpds.append(cpd)

    model.add_cpds(*cpds)
    return model

def inference(model: DiscreteBayesianNetwork, row: dict, evidence_cols: list = None) -> tuple:
    """
    Performs inference on a single row of evidence.
    Returns (p_match, p_normal, p_reuse, p_impersonation).
    """
    if evidence_cols is None:
        evidence_cols = [
            "phone_eq", "name_pattern", "dob_year_diff_bin", "gender_state",
            "region_eq", "woreda_bin", "conflict_count_bin"
        ]

    infer = VariableElimination(model)
    
    # Filter row for evidence keys that are not None/NaN and cast to string
    ev = {}
    for c in evidence_cols:
         val = row.get(c)
         if pd.notna(val):
             ev[c] = str(val)
    
    try:
        q_m = infer.query(["Match"], evidence=ev, show_progress=False)
        q_r = infer.query(["RiskState_proxy"], evidence=ev, show_progress=False)

        # Parse Match
        m_states = list(q_m.state_names["Match"])
        p_match1 = float(q_m.values[m_states.index("1")]) if "1" in m_states else float(q_m.values[-1])

        # Parse RiskState
        r_states = list(q_r.state_names["RiskState_proxy"])
        p_reuse = float(q_r.values[r_states.index("reuse")]) if "reuse" in r_states else 0.0
        p_imp = float(q_r.values[r_states.index("impersonation")]) if "impersonation" in r_states else 0.0
        p_normal = float(q_r.values[r_states.index("normal")]) if "normal" in r_states else max(0.0, 1.0 - p_reuse - p_imp)
        
        return p_match1, p_normal, p_reuse, p_imp

    except Exception as e:
        print(f"Inference error with evidence {ev}: {e}")
        return 0.0, 0.0, 0.0, 0.0

