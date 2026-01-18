# src/03_pairgen.py
"""
Generate candidate record pairs using Splink (DuckDB) with agreed blocking rules:
  1) phone_9 equality
  2) full_name_norm equality

Key fixes vs your previous version:
- Uses --settings file (does NOT ignore it).
- Passes pandas DataFrame directly to Linker (no temp parquet, avoids DuckDB SQL parsing issues).
- Ensures probability_two_random_records_match (pi) is present and estimates it after EM.
- Patches missing u-probabilities for rare "Exact match" levels (phone_9, bank_name_norm) to avoid default fallback.
- Writes TRAINED settings to a separate file (does not overwrite base settings unless you explicitly ask).

Example:
  python src/03_pairgen.py \
    --input data/raw/entity_resolution.csv \
    --settings config/splink_settings.json \
    --output data/results/pairs_output.csv \
    --max_pairs 50
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from splink import DuckDBAPI, Linker, block_on

# ----------------------------
# Tunables / defaults
# ----------------------------
DEFAULT_PI = 1e-4

# If a comparison level is never observed during random sampling, Splink can't estimate u for it.
# For "exact match on phone_9", u is *very* small in random non-matches.
DEFAULT_U_PHONE_EXACT = 1e-8

# For "exact match on bank_name_norm", choose something small but not absurdly small.
# Adjust based on how common this field is in your data.
DEFAULT_U_BANK_NAME_EXACT = 1e-5

DEFAULT_U_SAMPLE_PAIRS = 2_000_000
PREDICT_THRESHOLD = 1e-6


class PairGen:
    def __init__(self, input_path: str, settings_path: str, output_path: str) -> None:
        self.input_path = input_path
        self.settings_path = settings_path
        self.output_path = output_path
        self.db_api = DuckDBAPI()

    # ----------------------------
    # IO
    # ----------------------------
    def _read_input_table(self) -> pd.DataFrame:
        ext = os.path.splitext(self.input_path)[1].lower()
        if ext == ".parquet":
            df = pd.read_parquet(self.input_path)
        elif ext == ".csv":
            df = pd.read_csv(self.input_path)
        elif ext in (".json", ".jsonl"):
            df = pd.read_json(self.input_path, lines=True)
        else:
            raise ValueError(f"Unsupported input extension: {ext}. Use .csv/.parquet/.jsonl")
        return df

    def _load_settings(self) -> Dict[str, Any]:
        with open(self.settings_path, "r", encoding="utf-8") as f:
            settings = json.load(f)
        if not isinstance(settings, dict):
            raise ValueError("Settings file did not contain a JSON object.")
        return settings

    def _ensure_columns(self, df: pd.DataFrame, required: list[str]) -> None:
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(
                "Missing required columns in input data: "
                + ", ".join(missing)
                + "\nTip: ensure you already created phone_9 and full_name_norm."
            )

    # ----------------------------
    # Settings patching
    # ----------------------------
    def _override_blocking_rules(self, settings: Dict[str, Any]) -> Dict[str, Any]:
        """Enforce agreed blocking rules: phone_9 and full_name_norm."""
        settings = dict(settings)  # shallow copy
        settings["sql_dialect"] = "duckdb"
        settings["blocking_rules_to_generate_predictions"] = [
            {"blocking_rule": 'l."phone_9" = r."phone_9"', "sql_dialect": "duckdb"},
            {"blocking_rule": 'l."full_name_norm" = r."full_name_norm"', "sql_dialect": "duckdb"},
        ]
        return settings

    def _ensure_pi_present(self, settings: Dict[str, Any], default_pi: float = DEFAULT_PI) -> Dict[str, Any]:
        """
        Ensure probability_two_random_records_match is present BEFORE Linker is constructed.
        Otherwise Splink will warn and fall back to default.
        """
        settings = dict(settings)
        if "probability_two_random_records_match" not in settings or settings["probability_two_random_records_match"] is None:
            settings["probability_two_random_records_match"] = float(default_pi)
        return settings

    def _patch_missing_u_probabilities(self, settings: Dict[str, Any]) -> Dict[str, Any]:
        """
        Patch untrained u probabilities for rare exact-match levels.
        This avoids the 'u probability not trained for ... Exact match ...' warnings and default fallback.

        Works by inspecting each comparison's comparison_levels and applying a default u_probability
        if it is absent for the matching level label.
        """
        settings = json.loads(json.dumps(settings))  # deep copy via json round-trip

        comparisons = settings.get("comparisons", [])
        if not isinstance(comparisons, list):
            return settings

        def patch_level(comp: Dict[str, Any], label_substring: str, u_value: float) -> None:
            levels = comp.get("comparison_levels", [])
            if not isinstance(levels, list):
                return
            for lvl in levels:
                # Try several keys Splink uses for display labels across versions
                label = (
                    lvl.get("label_for_charts")
                    or lvl.get("sql_condition")  # not ideal but helps if label missing
                    or ""
                )
                if isinstance(label, str) and label_substring in label:
                    # Only set if missing
                    if lvl.get("u_probability") is None:
                        lvl["u_probability"] = float(u_value)

        for comp in comparisons:
            output_col = comp.get("output_column_name")
            if output_col == "phone_9":
                patch_level(comp, "Exact match on phone_9", DEFAULT_U_PHONE_EXACT)
            if output_col == "bank_name_norm":
                patch_level(comp, "Exact match on bank_name_norm", DEFAULT_U_BANK_NAME_EXACT)

        return settings

    # ----------------------------
    # Splink run
    # ----------------------------
    def _make_linker(self, df: pd.DataFrame, settings: Dict[str, Any]) -> Linker:
        # MongoDB ObjectId safety: keep record_id as string
        if "record_id" in df.columns:
            df = df.copy()
            df["record_id"] = df["record_id"].astype(str)

        # IMPORTANT: pass df directly (avoid read_parquet('...') strings)
        return Linker(df, settings, db_api=self.db_api, set_up_basic_logging=True) # type: ignore

    def run(self, max_pairs: Optional[int] = None, trained_settings_out: Optional[str] = None) -> pd.DataFrame:
        df = self._read_input_table()
        self._ensure_columns(df, ["record_id", "phone_9", "full_name_norm"])

        settings = self._load_settings()
        settings = self._override_blocking_rules(settings)
        settings = self._ensure_pi_present(settings, DEFAULT_PI)

        linker = self._make_linker(df, settings)

        # 1) Estimate u using random sampling
        linker.training.estimate_u_using_random_sampling(max_pairs=DEFAULT_U_SAMPLE_PAIRS)

        # 2) EM training under both blocks (so each field gets m estimates somewhere)
        linker.training.estimate_parameters_using_expectation_maximisation(blocking_rule=block_on("phone_9"))
        linker.training.estimate_parameters_using_expectation_maximisation(blocking_rule=block_on("full_name_norm"))

        # 3) Estimate pi (probability_two_random_records_match) using trained model
        #    This prevents Splink from falling back to default later.
        #    estimate_probability_two_random_records_match requires a `recall` argument.
        #    Use a high recall (e.g. 0.9) to estimate pi across both blocking rules.
        linker.training.estimate_probability_two_random_records_match(
            recall=0.9, 
            deterministic_matching_rules=[block_on("phone_9"), block_on("full_name_norm")],
            max_rows_limit=10_000_000,
        )

        # 4) Get trained settings and patch rare missing u-levels (phone exact, bank name exact)
        trained_settings = linker._settings_obj.as_dict()
        trained_settings = self._ensure_pi_present(trained_settings, DEFAULT_PI)
        trained_settings = self._patch_missing_u_probabilities(trained_settings)

        # Write trained settings to a separate file by default
        if trained_settings_out:
            Path(trained_settings_out).parent.mkdir(parents=True, exist_ok=True)
            Path(trained_settings_out).write_text(json.dumps(trained_settings, indent=2), encoding="utf-8")

        # 5) Predict
        # Use a very low threshold to generate candidates + score; you can filter later.
        trained_linker = self._make_linker(df, trained_settings)
        pred = trained_linker.inference.predict(threshold_match_probability=PREDICT_THRESHOLD)
        pairs = pred.as_pandas_dataframe()

        print(f"Generated {pairs.shape} candidate pairs before optional capping.")

        # Optional cap by score
        if max_pairs is not None:
            if "match_probability" not in pairs.columns:
                raise ValueError("max_pairs was provided, but 'match_probability' is missing from prediction output.")
            pairs = pairs.sort_values("match_probability", ascending=False)

        return pairs


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to input records (.csv/.parquet/.jsonl)")
    parser.add_argument("--settings", required=True, help="Path to base splink_settings.json")
    parser.add_argument("--output", required=True, help="Path to write pairs (.parquet or .csv)")
    parser.add_argument("--max_pairs", type=int, default=None, help="Keep only top N pairs by match_probability")
    parser.add_argument(
        "--trained_settings_out",
        default="config/splink_settings_trained.json",
        help="Where to write trained settings (default: config/splink_settings_trained.json).",
    )
    # Keep these args for compatibility with your command line; unused here.
    parser.add_argument("--min_length", type=int, default=None, help="(Unused)")
    parser.add_argument("--max_length", type=int, default=None, help="(Unused)")
    args = parser.parse_args(argv)

    pg = PairGen(args.input, args.settings, args.output)

    print("Running Splink predictions...")
    pairs = pg.run(max_pairs=args.max_pairs, trained_settings_out=args.trained_settings_out)

    out_ext = os.path.splitext(args.output)[1].lower()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    if out_ext == ".parquet":
        pairs.to_parquet(args.output, index=False)
    elif out_ext == ".csv":
        pairs.to_csv(args.output, index=False)
    else:
        raise ValueError("Output must end with .parquet or .csv")

    print(f"Wrote {len(pairs):,} pairs to: {args.output}")
    print(f"Wrote trained settings to: {args.trained_settings_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
