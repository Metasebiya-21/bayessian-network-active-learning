# online_inference.py
"""
Online inference for Entity Resolution: BN v3 -> XGBoost

Given a NEW incoming customer payload (JSON), this script:
  1) Normalizes payload to internal schema
  2) Generates candidate pairs from a reference dataset (CSV/Parquet)
     using simple blocking (phone_9 OR full_name_norm)
  3) Builds BN v3 discrete evidence for each candidate pair
  4) Runs BN inference to get score_bn = P(Match=1 | evidence) and risk posterior
  5) Builds an XGBoost feature row (fills missing cols with 0) and scores score_xgb
  6) Outputs ranked candidates (CSV/JSON)

IMPORTANT (XGB):
- This script assumes XGB was trained on numeric features.
- If your XGB expects encoded categorical columns, provide --feature_maps_dir
  containing mappings (json/csv) to convert categories -> numeric codes.

Example:
python online_inference.py \
  --payload_json payload.json \
  --reference_csv data/raw/entity_resolution.csv \
  --bn_pickle data/results/bn_v3_model.pkl \
  --xgb_model_json data/results/xgb_model.json \
  --xgb_feature_cols data/results/xgb_feature_columns.txt \
  --out_csv out_ranked.csv \
  --top_k 20

"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import pandas as pd
import xgboost as xgb
from pgmpy.inference import VariableElimination


# -----------------------------
# Normalization
# -----------------------------
def epoch_to_ymd(epoch_seconds: Union[int, str]) -> str:
    if epoch_seconds is None or (isinstance(epoch_seconds, float) and np.isnan(epoch_seconds)):
        return ""
    try:
        dt = datetime.fromtimestamp(int(epoch_seconds), tz=timezone.utc)
        return dt.strftime("%Y-%m-%d")
    except Exception:
        return ""


def normalize_phone_9(phone: Any) -> str:
    if phone is None:
        return ""
    digits = re.sub(r"\D+", "", str(phone))
    return digits[-9:] if len(digits) >= 9 else digits


def normalize_name(name: Any) -> str:
    if name is None:
        return ""
    s = str(name).lower().strip()
    s = re.sub(r"\s+", " ", s)
    # keep letters + spaces only
    s = re.sub(r"[^a-z\s]", "", s)
    return s


def normalize_gender(g: Any) -> str:
    if g is None:
        return ""
    g = str(g).strip().upper()
    if g in {"M", "MALE"}:
        return "MALE"
    if g in {"F", "FEMALE"}:
        return "FEMALE"
    return g


def normalize_region(r: Any) -> str:
    if r is None:
        return ""
    return str(r).strip().upper()


def normalize_woreda(w: Any) -> str:
    if w is None:
        return ""
    return str(w).strip().lower()


def normalize_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    dob = epoch_to_ymd(payload.get("birthDate"))
    return {
        "full_name": payload.get("fullName", ""),
        "full_name_norm": normalize_name(payload.get("fullName", "")),
        "dob": dob,
        "gender": normalize_gender(payload.get("gender")),
        "national_id": str(payload.get("nationalId", "")).strip(),
        "phone": payload.get("phone", ""),
        "phone_9": normalize_phone_9(payload.get("phone")),
        "region": normalize_region(payload.get("region")),
        "woreda": normalize_woreda(payload.get("woreda")),
        "marital_status": str(payload.get("maritalStatus", "")).strip().upper(),
        "preferred_language": str(payload.get("preferredLanguage", "")).strip().upper(),
        "platform": str(payload.get("platform", "")).strip(),
        "nationality": str(payload.get("nationality", "")).strip(),
    }


# -----------------------------
# Candidate generation
# -----------------------------
def block_candidates(new_rec: Dict[str, Any], ref_df: pd.DataFrame, cap: int = 2000) -> pd.DataFrame:
    p9 = new_rec.get("phone_9", "")
    nm = new_rec.get("full_name_norm", "")

    if "phone_9" not in ref_df.columns or "full_name_norm" not in ref_df.columns:
        raise ValueError("reference_df must contain columns: phone_9, full_name_norm")

    cand = ref_df[(ref_df["phone_9"] == p9) | (ref_df["full_name_norm"] == nm)].copy()

    if len(cand) > cap:
        cand = cand.sample(cap, random_state=42)

    return cand


# -----------------------------
# BN v3 evidence building (baseline)
# -----------------------------
def year_from_dob(dob_str: Any) -> Optional[int]:
    if dob_str is None:
        return None
    s = str(dob_str).strip()
    if not s:
        return None
    try:
        return int(s[:4])
    except Exception:
        return None


def bin_dob_year_diff(y1: Optional[int], y2: Optional[int]) -> str:
    if y1 is None or y2 is None:
        return "missing"
    d = abs(y1 - y2)
    if d == 0:
        return "0"
    if d == 1:
        return "1"
    if 2 <= d <= 4:
        return "2_4"
    if 5 <= d <= 6:
        return "5_6"
    if 7 <= d <= 8:
        return "7_8"
    return "9_plus"


def gender_state(g1: Any, g2: Any) -> str:
    g1 = "" if g1 is None else str(g1).strip().upper()
    g2 = "" if g2 is None else str(g2).strip().upper()
    if not g1 or not g2:
        return "missing_any"
    return "agree" if g1 == g2 else "conflict"


def woreda_bin(w1: Any, w2: Any) -> str:
    w1 = "" if w1 is None else str(w1).strip().lower()
    w2 = "" if w2 is None else str(w2).strip().lower()
    if not w1 or not w2:
        return "missing"
    return "high" if w1 == w2 else "low"


def name_pattern(n1: Any, n2: Any) -> str:
    n1 = normalize_name(n1)
    n2 = normalize_name(n2)
    if not n1 or not n2:
        return "all_low"
    return "all_high" if n1 == n2 else "mixed"


def build_bn_v3_evidence(left: Dict[str, Any], right: Dict[str, Any]) -> Dict[str, Any]:
    # phone_eq: "0"/"1" (string state, consistent with your CPD categories)
    phone_eq = "1" if left.get("phone_9", "") and str(left.get("phone_9")) == str(right.get("phone_9", "")) else "0"

    y1 = year_from_dob(left.get("dob"))
    y2 = year_from_dob(right.get("dob"))
    dob_bin = bin_dob_year_diff(y1, y2)

    g_state = gender_state(left.get("gender"), right.get("gender"))

    r1 = str(left.get("region", "")).strip().upper()
    r2 = str(right.get("region", "")).strip().upper()
    region_eq = "1" if r1 and r2 and r1 == r2 else "0"

    w_bin = woreda_bin(left.get("woreda"), right.get("woreda"))

    n_pat = name_pattern(left.get("full_name_norm"), right.get("full_name_norm"))

    # conflict count -> bins
    # NOTE: adjust these rules to match EXACTLY what you used in bn_model_v3.ipynb
    conflicts = 0
    conflicts += int(phone_eq == "0")
    conflicts += int(dob_bin not in {"0", "7_8"})  # tolerate calendar shift
    conflicts += int(g_state == "conflict")
    conflicts += int(region_eq == "0")
    conflicts += int(w_bin == "low")

    if conflicts == 0:
        cbin = "0"
    elif conflicts == 1:
        cbin = "1"
    elif conflicts == 2:
        cbin = "2"
    else:
        cbin = "3plus"

    return {
        "phone_eq": phone_eq,
        "name_pattern": n_pat,
        "dob_year_diff_bin": dob_bin,
        "gender_state": g_state,
        "region_eq": region_eq,
        "woreda_bin": w_bin,
        "conflict_count_bin": cbin,
    }


# -----------------------------
# Feature encoding for XGB (optional)
# -----------------------------
def load_feature_cols(path: str) -> list[str]:
    cols = [c.strip() for c in Path(path).read_text(encoding="utf-8").splitlines() if c.strip()]
    return cols


def load_feature_maps(feature_maps_dir: Optional[str]) -> Dict[str, Dict[str, float]]:
    """
    Expected format per feature:
      - <feature>.json : {"category": code, ...}
    or:
      - <feature>.csv with columns: category, code
    """
    maps: Dict[str, Dict[str, float]] = {}
    if not feature_maps_dir:
        return maps

    d = Path(feature_maps_dir)
    if not d.exists():
        raise FileNotFoundError(f"feature_maps_dir not found: {d}")

    for p in d.glob("*.*"):
        feat = p.stem
        if p.suffix.lower() == ".json":
            obj = json.loads(p.read_text(encoding="utf-8"))
            maps[feat] = {str(k): float(v) for k, v in obj.items()}
        elif p.suffix.lower() == ".csv":
            df = pd.read_csv(p)
            if "category" in df.columns and "code" in df.columns:
                maps[feat] = {str(r["category"]): float(r["code"]) for _, r in df.iterrows()}
    return maps


def encode_features_for_xgb(row: Dict[str, Any], feature_cols: list[str], maps: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for c in feature_cols:
        v = row.get(c, 0)
        # If mapping exists, encode categoricals
        if c in maps:
            v = maps[c].get(str(v), maps[c].get("UNKNOWN", 0.0))
        # try numeric cast
        try:
            out[c] = float(v)
        except Exception:
            out[c] = 0.0
    return out


# -----------------------------
# BN + XGB inference
# -----------------------------
def bn_infer_pair(bn_model, bn_infer: VariableElimination, evidence: Dict[str, Any]) -> Tuple[float, Dict[str, float]]:
    q_match = bn_infer.query(["Match"], evidence=evidence, show_progress=False)
    # assumes Match states [0,1]
    p_match = float(q_match.values[1])

    q_risk = bn_infer.query(["RiskState_proxy"], evidence=evidence, show_progress=False)
    risk_states = bn_model.get_cpds("RiskState_proxy").state_names["RiskState_proxy"]
    risk_post = {str(risk_states[i]): float(q_risk.values[i]) for i in range(len(risk_states))}
    return p_match, risk_post


def xgb_score(booster: xgb.Booster, feature_row: Dict[str, float], feature_cols: list[str]) -> float:
    X = pd.DataFrame([{c: feature_row.get(c, 0.0) for c in feature_cols}])
    dmat = xgb.DMatrix(X, feature_names=feature_cols)
    return float(booster.predict(dmat)[0])


def resolve_payload(
    payload: Dict[str, Any],
    ref_df: pd.DataFrame,
    bn_model,
    booster: xgb.Booster,
    feature_cols: list[str],
    feature_maps: Dict[str, Dict[str, float]],
    candidates_cap: int = 2000,
    top_k: int = 20,
) -> pd.DataFrame:
    new_rec = normalize_payload(payload)

    cands = block_candidates(new_rec, ref_df, cap=candidates_cap)
    if len(cands) == 0:
        return pd.DataFrame(columns=["candidate_record_id", "score_bn", "score_xgb"])

    bn_infer = VariableElimination(bn_model)

    rows = []
    for _, r in cands.iterrows():
        right = r.to_dict()
        ev = build_bn_v3_evidence(new_rec, right)

        score_bn, risk_post = bn_infer_pair(bn_model, bn_infer, ev)

        # XGB feature row: evidence + BN score
        feat_raw = dict(ev)
        feat_raw["score_bn"] = score_bn

        feat = encode_features_for_xgb(feat_raw, feature_cols, feature_maps)
        score_xgb = xgb_score(booster, feat, feature_cols)

        rows.append(
            {
                "candidate_record_id": right.get("record_id", ""),
                "score_bn": score_bn,
                "score_xgb": score_xgb,
                "risk_posterior": json.dumps(risk_post, ensure_ascii=False),
                "evidence": json.dumps(ev, ensure_ascii=False),
                "candidate_name": right.get("full_name_norm", ""),
                "candidate_phone_9": right.get("phone_9", ""),
                "candidate_dob": right.get("dob", ""),
                "candidate_region": right.get("region", ""),
                "candidate_woreda": right.get("woreda", ""),
            }
        )

    out = pd.DataFrame(rows).sort_values("score_xgb", ascending=False).head(top_k).reset_index(drop=True)
    return out



def load_reference(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(path)
    if p.suffix.lower() == ".csv":
        df = pd.read_csv(p)
    elif p.suffix.lower() in {".parquet", ".pq"}:
        df = pd.read_parquet(p)
    else:
        raise ValueError("reference file must be .csv or .parquet")

    # ensure normalized columns exist (best effort)
    if "full_name_norm" not in df.columns and "full_name" in df.columns:
        df["full_name_norm"] = df["full_name"].apply(normalize_name)
    if "phone_9" not in df.columns and "phone" in df.columns:
        df["phone_9"] = df["phone"].apply(normalize_phone_9)

    return df


def load_payload(path: str) -> Dict[str, Any]:
    p = Path(path)
    obj = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise ValueError("payload_json must contain a single JSON object")
    return obj


def load_bn_pickle(path: str):
    import pickle
    with open(path, "rb") as f:
        return pickle.load(f)


def load_xgb_model(path: str) -> xgb.Booster:
    booster = xgb.Booster()
    booster.load_model(path)
    return booster


# -----------------------------
# Main
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--payload_json", required=True, help="Path to payload JSON file (single object)")
    ap.add_argument("--reference_csv", required=True, help="Reference dataset (.csv or .parquet)")
    ap.add_argument("--bn_pickle", required=True, help="Pickled BN v3 model (pgmpy DiscreteBayesianNetwork)")
    ap.add_argument("--xgb_model_json", required=True, help="XGBoost model json path")
    ap.add_argument("--xgb_feature_cols", required=True, help="Text file: one feature column per line")
    ap.add_argument("--feature_maps_dir", default=None, help="Optional: dir of per-feature category->code maps")
    ap.add_argument("--candidates_cap", type=int, default=2000, help="Max candidates after blocking")
    ap.add_argument("--top_k", type=int, default=20, help="How many results to return")
    ap.add_argument("--out_csv", default="ranked_matches.csv", help="Output CSV path")
    ap.add_argument("--out_json", default=None, help="Optional output JSON path")
    args = ap.parse_args()

    payload = load_payload(args.payload_json)
    ref_df = load_reference(args.reference_csv)

    bn_model = load_bn_pickle(args.bn_pickle)
    booster = load_xgb_model(args.xgb_model_json)
    feature_cols = load_feature_cols(args.xgb_feature_cols)
    feature_maps = load_feature_maps(args.feature_maps_dir)

    out = resolve_payload(
        payload=payload,
        ref_df=ref_df,
        bn_model=bn_model,
        booster=booster,
        feature_cols=feature_cols,
        feature_maps=feature_maps,
        candidates_cap=args.candidates_cap,
        top_k=args.top_k,
    )

    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out_csv, index=False)
    print(f"Wrote: {args.out_csv}  rows={len(out)}")

    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        out_records = out.to_dict(orient="records")
        Path(args.out_json).write_text(json.dumps(out_records, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Wrote: {args.out_json}")


if __name__ == "__main__":
    main()
