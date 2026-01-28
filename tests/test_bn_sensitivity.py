import sys
import os
import unittest
import pandas as pd
import numpy as np

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from entity_resolution.src.bn_model import load_bn_model, inference

class TestBNSensitivity(unittest.TestCase):
    
    @classmethod
    def setUpClass(cls):
        cpd_dir = os.path.abspath(os.path.join(
            os.path.dirname(__file__), 
            "../entity_resolution/data/results/bn_v3_cpds"
        ))
        if os.path.exists(cpd_dir):
            cls.model = load_bn_model(cpd_dir)
        else:
            cls.model = None

    def setUp(self):
        if self.model is None:
            self.skipTest("CPD directory not found")
        
        # Baseline: Perfect Match Evidence
        self.baseline_evidence = {
            "phone_eq": "1",
            "name_pattern": "all_high",       # Perfect name match
            "dob_year_diff_bin": "0",         # Perfect DOB match
            "gender_state": "agree",          # Perfect gender match
            "region_eq": "1",                 # Perfect region match
            "woreda_bin": "high",             # Perfect woreda match
            "conflict_count_bin": "0"         # No conflicts
        }
        self.baseline_score, _, _, _ = inference(self.model, self.baseline_evidence)
        print(f"\n--- Sensitivity Analysis ---\nBaseline Score (Perfect Match): {self.baseline_score:.4f}")

    def test_sensitivity_phone(self):
        evidence = self.baseline_evidence.copy()
        evidence["phone_eq"] = "0"
        # If phone mismatch, risk_proxy usually goes 'normal' (low risk). 
        # But for Match node, does phone_eq matter? 
        # Wait, structure is RiskState->phone_eq. Match->[others]. 
        # Phone is NOT a child of Match in v3! It's a child of RiskState.
        # But RiskState is parent of Match. So phone_eq affects RiskState, which affects Match.
        score, _, _, _ = inference(self.model, evidence)
        delta = self.baseline_score - score
        print(f"Phone mismatch score: {score:.4f} (Delta: -{delta:.4f})")
        
        # Expectation: Phone mismatch should significantly drop match prob 
        # because RiskState=normal (likely) -> Match=low?
        self.assertLess(score, self.baseline_score)

    def test_sensitivity_name(self):
        evidence = self.baseline_evidence.copy()
        evidence["name_pattern"] = "all_low" # Complete name mismatch
        
        # Conflict count might increase too if we were generating from raw features, 
        # but here we test the direct impact of the node 'name_pattern'.
        # Note: In real pipeline, 'name_pattern=all_low' would also increase 'conflict_count_bin'.
        # To test purely the node's CP table influence:
        score, _, _, _ = inference(self.model, evidence)
        delta = self.baseline_score - score
        print(f"Name (all_low) score:   {score:.4f} (Delta: -{delta:.4f})")
        
        self.assertLess(score, self.baseline_score)

    def test_sensitivity_gender(self):
        evidence = self.baseline_evidence.copy()
        evidence["gender_state"] = "conflict"
        
        score, _, _, _ = inference(self.model, evidence)
        delta = self.baseline_score - score
        print(f"Gender conflict score:  {score:.4f} (Delta: -{delta:.4f})")
        
        self.assertLess(score, self.baseline_score)

    def test_sensitivity_region(self):
        evidence = self.baseline_evidence.copy()
        evidence["region_eq"] = "0"
        
        score, _, _, _ = inference(self.model, evidence)
        delta = self.baseline_score - score
        print(f"Region mismatch score:  {score:.4f} (Delta: -{delta:.4f})")
        
        self.assertLess(score, self.baseline_score)

    def test_sensitivity_woreda(self):
        evidence = self.baseline_evidence.copy()
        evidence["woreda_bin"] = "low"
        
        score, _, _, _ = inference(self.model, evidence)
        delta = self.baseline_score - score
        print(f"Woreda low score:       {score:.4f} (Delta: -{delta:.4f})")
        
        self.assertLess(score, self.baseline_score)

if __name__ == '__main__':
    unittest.main()
