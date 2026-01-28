import sys
import os
import unittest
import pandas as pd
import numpy as np
from pgmpy.models import DiscreteBayesianNetwork

# Add project root to path so we can import the src module
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from entity_resolution.src.bn_model import risk_state_proxy, create_bn_structure, load_bn_model

class TestBNModel(unittest.TestCase):

    def test_risk_state_proxy_normal(self):
        # Case 1: Phone not equal -> normal
        row = {"phone_eq": "0", "conflict_count_bin": "3plus"}
        self.assertEqual(risk_state_proxy(row), "normal")

        # Case 2: Phone equal, low conflict -> normal
        row = {"phone_eq": "1", "conflict_count_bin": "0"}
        self.assertEqual(risk_state_proxy(row), "normal")
        
        row = {"phone_eq": "1", "conflict_count_bin": "1"}
        self.assertEqual(risk_state_proxy(row), "normal")

    def test_risk_state_proxy_reuse(self):
        # Case: Phone equal, medium conflict (2) -> reuse
        row = {"phone_eq": "1", "conflict_count_bin": "2"}
        self.assertEqual(risk_state_proxy(row), "reuse")

        # Case: Phone equal, high conflict (3plus) but NO strong identity cue -> reuse
        row = {
            "phone_eq": "1", 
            "conflict_count_bin": "3plus",
            "gender_state": "agree",        # weak
            "dob_year_diff_bin": "0",       # weak
            "name_pattern": "high_match"    # weak
        }
        self.assertEqual(risk_state_proxy(row), "reuse")

    def test_risk_state_proxy_impersonation(self):
        # Case: Phone equal, high conflict (3plus) + One strong identity cue
        
        # Subcase: Gender conflict
        row = {
            "phone_eq": "1", 
            "conflict_count_bin": "3plus",
            "gender_state": "conflict", 
            "dob_year_diff_bin": "0",
            "name_pattern": "high_match"
        }
        self.assertEqual(risk_state_proxy(row), "impersonation")

        # Subcase: DOB strong diff
        row = {
            "phone_eq": "1", 
            "conflict_count_bin": "3plus", 
            "gender_state": "agree",
            "dob_year_diff_bin": "8plus",
            "name_pattern": "high_match"
        }
        self.assertEqual(risk_state_proxy(row), "impersonation")
        
        # Subcase: Name weak
        row = {
            "phone_eq": "1", 
            "conflict_count_bin": "3plus", 
            "gender_state": "agree",
            "dob_year_diff_bin": "0",
            "name_pattern": "weak"
        }
        self.assertEqual(risk_state_proxy(row), "impersonation")

    def test_bn_structure(self):
        model = create_bn_structure()
        
        self.assertIsInstance(model, DiscreteBayesianNetwork)
        
        nodes = set(model.nodes())
        expected_nodes = {
            'RiskState_proxy', 'Match', 'phone_eq', 'conflict_count_bin', 
            'name_pattern', 'dob_year_diff_bin', 'gender_state', 'region_eq', 'woreda_bin'
        }
        self.assertEqual(nodes, expected_nodes)
        
        edges = set(model.edges())
        self.assertIn(('RiskState_proxy', 'Match'), edges)
        self.assertIn(('Match', 'conflict_count_bin'), edges)
        self.assertIn(('RiskState_proxy', 'conflict_count_bin'), edges)

    def test_load_bn_model(self):
        # Points to the real data directory provided by the user
        cpd_dir = os.path.abspath(os.path.join(
            os.path.dirname(__file__), 
            "../entity_resolution/data/results/bn_v3_cpds"
        ))
        
        # Skip if directory DOES NOT exist (e.g. CI/CD env), but warn
        if not os.path.exists(cpd_dir):
            print(f"Skipping test_load_bn_model: {cpd_dir} not found.")
            return

        model = load_bn_model(cpd_dir)
        
        # Verify model valid
        self.assertTrue(model.check_model())
        
        # Verify some CPDs loaded
        cpds = model.get_cpds()
        self.assertGreater(len(cpds), 0)
        
        # Specific check for RiskState_proxy
        risk_cpd = model.get_cpds("RiskState_proxy")
        self.assertIsNotNone(risk_cpd)
        self.assertEqual(risk_cpd.variable_card, 3)

        # Specific check for Match (conditional)
        match_cpd = model.get_cpds("Match")
        self.assertIsNotNone(match_cpd)
        self.assertEqual(match_cpd.variable_card, 2)
        # Match has 1 parent: RiskState_proxy (card 3)
        # Actually in the code: Edges include ("RiskState_proxy", "Match").
        # Parents of Match: RiskState_proxy.
        # Evidence card should be [3]
        # variables[0] is the node, variables[1:] are evidence
        self.assertEqual(match_cpd.variables[1:], ["RiskState_proxy"])
        self.assertEqual(match_cpd.cardinality[1:], [3])

if __name__ == '__main__':
    unittest.main()
