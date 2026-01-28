import sys
import os
import unittest
import pandas as pd
import numpy as np
from datetime import datetime

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from entity_resolution.src.bn_model import load_bn_model, inference
from entity_resolution.src.bn_evidence_features import add_bn_evidence_features, EvidenceConfig

class TestEndToEndRaw(unittest.TestCase):
    
    def test_swapped_firstname(self):
        # 1. Define Raw Data
        # Reference (from user)
        # Timestamp 649317600 -> Approx July 1990
        ref_json = {
          "fullName": "Abebe yazachew kebede",
          "birthDate": 649317600,
          "gender": "MALE",
          "nationalId": "123456789",
          "phone": "+251911258075",
          "region": "ADDIS_ABABA",
          "woreda": "08",
          "maritalStatus": "MARRIED", # Not used in features currently
          "nationality": "Ethiopian", # Not used
          "platform": "Malefiya",
          "preferredLanguage": "Amharic"
        }

        # Candidate: Swapped firstname "OTHER"
        cand_json = ref_json.copy()
        cand_json["fullName"] = "OTHER yazachew kebede"
        
        # 2. Preprocess to DataFrame expected by add_bn_evidence_features
        # Need to map keys to: full_name_norm_l, dob_l, etc.
        
        row = {}
        
        # Helper to process one side
        def process_side(prefix, data):
            # Name
            row[f"full_name_norm_{prefix}"] = data["fullName"]
            
            # DOB: Convert timestamp to YYYY-MM-DD string or similar
            if data["birthDate"]:
                dt = datetime.fromtimestamp(data["birthDate"])
                row[f"dob_{prefix}"] = dt.strftime("%Y-%m-%d")
            else:
                row[f"dob_{prefix}"] = None
                
            # Gender
            row[f"gender_{prefix}"] = data["gender"]
            
            # Region/Woreda
            row[f"region_{prefix}"] = data["region"]
            row[f"woreda_{prefix}"] = data["woreda"]
            
            # Phone
            # Feature builder expects 'phone_9_l' or 'gamma_phone_9'
            # Let's map to phone_9_X
            row[f"phone_9_{prefix}"] = data["phone"]

        process_side("l", ref_json)
        process_side("r", cand_json)
        
        df = pd.DataFrame([row])
        
        # 3. Generate Evidence Features
        # Using default config which expects _l and _r suffixes
        df_features = add_bn_evidence_features(df)
        
        # Inspect generated features for debugging info
        print("\nGenerated Features:")
        evidence_cols = [
            "phone_eq", "name_pattern", "dob_year_diff_bin", "gender_state",
            "region_eq", "woreda_bin", "conflict_count_bin"
        ]
        print(df_features[evidence_cols].iloc[0])
        
        # Assertions on features
        # Phone should match
        self.assertEqual(df_features["phone_eq"].iloc[0], 1, "Phone should match")
        # Father and Grand match, First differs -> likely mixed or first_low_father_high
        # Since 'Abebe' != 'OTHER', first_bin should be low.
        # 'yazachew' == 'yazachew', father_bin should be high.
        # 'kebede' == 'kebede', grand_bin should be high.
        # Logic: first=low, father=high, grand=high -> "first_low_father_high" (wait, need to check ordering in name_pattern func?)
        # checked func: if first=low, father=high -> returns "first_low_father_high" (it returns early)
        self.assertEqual(df_features["name_pattern"].iloc[0], "first_low_father_high", "Name pattern mismatch")
        
        
        # 4. Load Model
        cpd_dir = os.path.abspath(os.path.join(
            os.path.dirname(__file__), 
            "../entity_resolution/data/results/bn_v3_cpds"
        ))
        
        if not os.path.exists(cpd_dir):
            print(f"Skipping model load, CPD dir not found: {cpd_dir}")
            return

        model = load_bn_model(cpd_dir)
        
        # 5. Run Inference
        result_row = df_features.iloc[0].to_dict()
        p_match, p_normal, p_reuse, p_imp = inference(model, result_row)
        
        print(f"\nInference Results:\n Match: {p_match:.4f}\n Normal: {p_normal:.4f}\n Reuse: {p_reuse:.4f}\n Impersonation: {p_imp:.4f}")

        # 6. Assertions on Probability
        # Expectation: High Match Probability.
        # Even though first name differs, phone matches and other fields match strongly.
        # In a robust model, this should still be a match.
        self.assertGreater(p_match, 0.8, "Match probability should be high despite first name mismatch")
        
        # Risk state should likely be Normal or maybe 'Reuse' if conflict count is high enough?
        # Conflict count:
        # name_full_bin? "Abebe yazachew kebede" vs "OTHER..." 
        # Token set ratio of "Abebe..." vs "OTHER..." -> 2/3 tokens match. ~66%.
        # Default sim_med=0.85, sim_hi=0.95.
        # So name_full_bin is likely 'low'. -> conflict=1.
        # other conflicts: 0.
        # conflict_count = 1. -> bin="1".
        # risk_state_proxy logic: '1' -> 'normal'.
        self.assertGreater(p_normal, 0.5, "Should classify as Normal risk state")

if __name__ == '__main__':
    unittest.main()
