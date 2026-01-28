import json
import re

NB_PATH = "notebooks/bn_model_v4.ipynb"

def new_risk_logic_source():
    # Returns the lines of code for the new logic
    code = """
    # v4: Weighted Signal Approach (No Anchors)
    # -------------------------------------------
    # Scores (approximate importance):
    #   phone_eq=1:         +3
    #   name_pattern=high:  +2
    #   dob=match/close:    +1
    #   gender=agree:       +0.5
    #   region=agree:       +0.5
    #   conflict=3plus:     -3 (heavy mismatch/risk)
    #   conflict=2:         -1
    
    score = 0.0
    
    # 1. Phone Signal
    if phone_eq == "1":
        score += 3.0
    
    # 2. Name Signal
    if name == "all_high": 
        score += 2.0
    elif "father_high" in name or "grand_high" in name:
        score += 1.0
        
    # 3. DOB Signal
    if dob == "0" or dob == "1":
        score += 1.0
        
    # 4. Gender/Region
    if gender == "agree":
        score += 0.5
    if str(row["region_eq"]) == "1":
        score += 0.5
        
    # 5. Conflict Penalty
    if conf == "3plus":
        score -= 3.0
    elif conf == "2":
        score -= 1.0

    # Decision Logic
    # Score >= 2.5 -> Normal (Strong match on either Phone or ID)
    # Score >= 1.0 -> Reuse (Ambiguous)
    # Score < 1.0:
    #   - If Phone matches -> Impersonation (High Risk)
    #   - If Phone mismatch -> Normal (Just different people)
    
    if score >= 2.5:
        return "normal"
    elif score >= 1.0:
        return "reuse"
    else:
        if phone_eq == "1":
            return "impersonation"
        return "normal"
    """
    # Split into lines and add indentation to match function body (4 spaces)
    return [line + "\\n" for line in code.split("\\n")]

def main():
    with open(NB_PATH, "r") as f:
        nb = json.load(f)

    # Find the cell with risk_state_proxy
    target_idx = -1
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] == "code":
            source_text = "".join(cell["source"])
            if "def risk_state_proxy(row)" in source_text:
                target_idx = i
                break
    
    if target_idx == -1:
        print("Could not find risk_state_proxy cell")
        return

    # Update the source
    cell = nb["cells"][target_idx]
    old_source = cell["source"]
    
    # We want to keep the header (def risk_state_proxy...) and variable setup
    # then replace the body.
    
    # Locate split point
    split_index = -1
    for i, line in enumerate(old_source):
        if 'name = str(row["name_pattern"])' in line:
            split_index = i + 1
            break
            
    if split_index == -1:
        print("Could not find split point in source")
        return

    # Keep header, append new logic, append footer (the train loop)
    # Locate where the train loop starts
    footer_index = -1
    for i, line in enumerate(old_source):
        if 'train = em_df.copy()' in line:
            footer_index = i
            break
    
    new_source = old_source[:split_index] + ["\\n"] + new_risk_logic_source() + ["\\n"] + old_source[footer_index:]
    
    cell["source"] = new_source
    
    with open(NB_PATH, "w") as f:
        json.dump(nb, f, indent=1)
        
    print(f"Updated {NB_PATH}")

if __name__ == "__main__":
    main()
