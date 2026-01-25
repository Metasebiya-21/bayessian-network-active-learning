# bn_evidence_features.py
from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd


# -----------------------------
# Similarity backends
# -----------------------------
def _get_similarity_fn(backend: str):
    """
    Returns a function sim(a,b) -> float in [0,1]
    backend: "rapidfuzz" | "fuzzywuzzy" | "jellyfish"
    """
    backend = backend.lower().strip()

    if backend == "rapidfuzz":
        # pip install rapidfuzz
        from rapidfuzz.fuzz import token_set_ratio

        def sim(a: str, b: str) -> float:
            # token_set_ratio is robust to extra tokens + reorder
            return float(token_set_ratio(a, b)) / 100.0

        return sim

    if backend == "fuzzywuzzy":
        # pip install fuzzywuzzy python-Levenshtein (optional for speed)
        from fuzzywuzzy import fuzz

        def sim(a: str, b: str) -> float:
            return float(fuzz.token_set_ratio(a, b)) / 100.0

        return sim

    if backend == "jellyfish":
        from jellyfish import jaro_winkler_similarity as jw

        def sim(a: str, b: str) -> float:
            return float(jw(a, b))

        return sim

    raise ValueError(f"Unknown similarity backend: {backend}. Use rapidfuzz|fuzzywuzzy|jellyfish.")


# -----------------------------
# Config
# -----------------------------
@dataclass(frozen=True)
class EvidenceConfig:
    # column names
    name_col_l: str = "full_name_norm_l"
    name_col_r: str = "full_name_norm_r"
    dob_col_l: str = "dob_l"
    dob_col_r: str = "dob_r"
    gender_col_l: str = "gender_l"
    gender_col_r: str = "gender_r"
    region_col_l: str = "region_l"
    region_col_r: str = "region_r"
    woreda_col_l: str = "woreda_l"
    woreda_col_r: str = "woreda_r"
    gamma_phone_col: str = "gamma_phone_9"
    phone_col_l: str = "phone_9_l"
    phone_col_r: str = "phone_9_r"

    # similarity thresholds (tune later)
    sim_hi: float = 0.95
    sim_med: float = 0.85

    woreda_hi: float = 0.90
    woreda_med: float = 0.70

    # similarity backend
    sim_backend: str = "rapidfuzz"  # recommended


# -----------------------------
# Helpers
# -----------------------------
_WS_RE = re.compile(r"\s+")


def norm_text(value: object) -> str:
    if pd.isna(value):
        return ""
    s = str(value).strip().lower()
    s = _WS_RE.sub(" ", s)
    return s


def norm_id_like(value: object) -> str:
    """Normalize IDs like '77,527' -> '77527'."""
    if pd.isna(value):
        return ""
    return str(value).replace(",", "").strip()


def split_name_3(full: object) -> Tuple[str, str, str]:
    s = norm_text(full)
    toks = s.split(" ") if s else []
    first = toks[0] if len(toks) >= 1 else ""
    father = toks[1] if len(toks) >= 2 else ""
    grand = toks[2] if len(toks) >= 3 else ""
    return first, father, grand


def bin_threshold(x: float, *, hi: float, med: float, missing_label: str = "low") -> str:
    if pd.isna(x):
        return missing_label
    if x >= hi:
        return "high"
    if x >= med:
        return "med"
    return "low"


def parse_year(value: object) -> Optional[int]:
    if pd.isna(value):
        return None
    s = str(value).strip()
    if len(s) >= 4 and s[:4].isdigit():
        return int(s[:4])
    return None


def norm_gender(value: object) -> str:
    s = norm_text(value)
    if s in {"m", "male"}:
        return "male"
    if s in {"f", "female"}:
        return "female"
    return ""


def dob_bin(year_diff: float) -> str:
    if pd.isna(year_diff):
        return "missing"
    x = int(year_diff)
    if x == 0:
        return "0"
    if x == 1:
        return "1"
    if 2 <= x <= 4:
        return "2_4"
    if 5 <= x <= 6:
        return "5_6"
    if 7 <= x <= 8:
        return "7_8"
    return "9_plus"


def gender_state(gl: str, gr: str) -> str:
    if gl == "" or gr == "":
        return "missing_any"
    if gl == gr:
        return "agree"
    return "conflict"


def conflict_count_bin(k: int) -> str:
    if k <= 0:
        return "0"
    if k == 1:
        return "1"
    if k == 2:
        return "2"
    return "3plus"


def name_pattern(first_bin: str, father_bin: str, grand_bin: str) -> str:
    if first_bin == "high" and father_bin == "high" and grand_bin == "high":
        return "all_high"
    if first_bin == "low" and father_bin == "high":
        return "first_low_father_high"
    if first_bin == "low" and grand_bin == "high":
        return "first_low_grand_high"
    if first_bin == "low" and father_bin == "low" and grand_bin == "low":
        return "all_low"
    return "mixed"


# -----------------------------
# Main feature builder
# -----------------------------
def add_bn_evidence_features(df: pd.DataFrame, cfg: EvidenceConfig = EvidenceConfig()) -> pd.DataFrame:
    """
    Adds BN-ready evidence variables to your pairs dataframe.

    Fixes:
      - phone_eq computed from gamma_phone_9 if present; otherwise from phone_9_l/phone_9_r.

    Uses similarity backend:
      - rapidfuzz (recommended) or fuzzywuzzy or jellyfish
    """
    out = df.copy()
    sim = _get_similarity_fn(cfg.sim_backend)

    # -----------------
    # phone_eq (robust)
    # -----------------
    if cfg.gamma_phone_col in out.columns:
        out["phone_eq"] = (out[cfg.gamma_phone_col].fillna(0).astype(int) == 1).astype(int)
    elif cfg.phone_col_l in out.columns and cfg.phone_col_r in out.columns:
        pl = out[cfg.phone_col_l].apply(norm_id_like)
        pr = out[cfg.phone_col_r].apply(norm_id_like)
        out["phone_eq"] = (pl == pr).astype(int)
    else:
        out["phone_eq"] = 0  # last resort

    # -----------------
    # name similarities
    # -----------------
    if cfg.name_col_l in out.columns and cfg.name_col_r in out.columns:
        l_full = out[cfg.name_col_l].apply(norm_text)
        r_full = out[cfg.name_col_r].apply(norm_text)

        out["jw_fullname"] = [sim(a, b) if a and b else 0.0 for a, b in zip(l_full, r_full)]

        l_parts = l_full.apply(split_name_3)
        r_parts = r_full.apply(split_name_3)

        out["jw_first"] = [sim(a[0], b[0]) if a[0] and b[0] else 0.0 for a, b in zip(l_parts, r_parts)]
        out["jw_father"] = [sim(a[1], b[1]) if a[1] and b[1] else 0.0 for a, b in zip(l_parts, r_parts)]
        out["jw_grand"] = [sim(a[2], b[2]) if a[2] and b[2] else 0.0 for a, b in zip(l_parts, r_parts)]
    else:
        out["jw_fullname"] = 0.0
        out["jw_first"] = 0.0
        out["jw_father"] = 0.0
        out["jw_grand"] = 0.0

    out["name_full_bin"] = out["jw_fullname"].apply(bin_threshold, hi=cfg.sim_hi, med=cfg.sim_med)
    out["name_first_bin"] = out["jw_first"].apply(bin_threshold, hi=cfg.sim_hi, med=cfg.sim_med)
    out["name_father_bin"] = out["jw_father"].apply(bin_threshold, hi=cfg.sim_hi, med=cfg.sim_med)
    out["name_grand_bin"] = out["jw_grand"].apply(bin_threshold, hi=cfg.sim_hi, med=cfg.sim_med)

    out["name_pattern"] = [
        name_pattern(f, fa, gr)
        for f, fa, gr in zip(out["name_first_bin"], out["name_father_bin"], out["name_grand_bin"])
    ]

    # -----------------
    # DOB evidence
    # -----------------
    if cfg.dob_col_l in out.columns and cfg.dob_col_r in out.columns:
        dl = out[cfg.dob_col_l].astype(str).fillna("").str.strip()
        dr = out[cfg.dob_col_r].astype(str).fillna("").str.strip()
        out["dob_exact"] = (dl == dr).astype(int)

        y_l = out[cfg.dob_col_l].apply(parse_year)
        y_r = out[cfg.dob_col_r].apply(parse_year)
        out["dob_year_diff"] = [
            abs(a - b) if (a is not None and b is not None) else np.nan for a, b in zip(y_l, y_r)
        ]
    else:
        out["dob_exact"] = 0
        out["dob_year_diff"] = np.nan

    out["dob_year_diff_bin"] = out["dob_year_diff"].apply(dob_bin)
    out["dob_ec_gc_candidate"] = (out["dob_year_diff_bin"] == "7_8").astype(int)

    # -----------------
    # gender_state
    # -----------------
    if cfg.gender_col_l in out.columns and cfg.gender_col_r in out.columns:
        gl = out[cfg.gender_col_l].apply(norm_gender)
        gr = out[cfg.gender_col_r].apply(norm_gender)
        out["gender_state"] = [gender_state(a, b) for a, b in zip(gl, gr)]
    else:
        out["gender_state"] = "missing_any"

    # -----------------
    # region_eq
    # -----------------
    if cfg.region_col_l in out.columns and cfg.region_col_r in out.columns:
        rl = out[cfg.region_col_l].astype(str).fillna("").str.strip()
        rr = out[cfg.region_col_r].astype(str).fillna("").str.strip()
        out["region_eq"] = (rl == rr).astype(int)
    else:
        out["region_eq"] = 0

    # -----------------
    # woreda similarity + bins
    # -----------------
    if cfg.woreda_col_l in out.columns and cfg.woreda_col_r in out.columns:
        wl = out[cfg.woreda_col_l].apply(norm_text)
        wr = out[cfg.woreda_col_r].apply(norm_text)
        out["jw_woreda"] = [sim(a, b) if a and b else 0.0 for a, b in zip(wl, wr)]
    else:
        out["jw_woreda"] = 0.0

    out["woreda_bin"] = out["jw_woreda"].apply(bin_threshold, hi=cfg.woreda_hi, med=cfg.woreda_med)

    # -----------------
    # conflict summary
    # -----------------
    name_conflict = (out["name_full_bin"] == "low").astype(int)
    dob_conflict = (
        (out["dob_exact"] == 0)
        & (out["dob_ec_gc_candidate"] == 0)
        & (out["dob_year_diff_bin"] != "missing")
    ).astype(int)
    gender_conflict = (out["gender_state"] == "conflict").astype(int)
    region_conflict = (out["region_eq"] == 0).astype(int)
    woreda_conflict = (out["woreda_bin"] == "low").astype(int)

    out["conflict_count"] = (name_conflict + dob_conflict + gender_conflict + region_conflict + woreda_conflict).astype(
        int
    )
    out["conflict_count_bin"] = out["conflict_count"].apply(conflict_count_bin)

    return out


# -----------------------------
# CLI
# -----------------------------
def _read_any(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(path)
    if p.suffix.lower() == ".parquet":
        return pd.read_parquet(p)
    return pd.read_csv(p)


def _write_any(df: pd.DataFrame, path: str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.suffix.lower() == ".parquet":
        df.to_parquet(p, index=False)
    else:
        df.to_csv(p, index=False)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Input pairs file (.csv or .parquet)")
    ap.add_argument("--output", required=True, help="Output file (.csv or .parquet)")
    ap.add_argument("--sim_backend", default="rapidfuzz", choices=["rapidfuzz", "fuzzywuzzy", "jellyfish"])
    ap.add_argument("--sim_hi", type=float, default=0.95)
    ap.add_argument("--sim_med", type=float, default=0.85)
    ap.add_argument("--woreda_hi", type=float, default=0.90)
    ap.add_argument("--woreda_med", type=float, default=0.70)
    args = ap.parse_args(argv)

    df = _read_any(args.input)

    cfg = EvidenceConfig(
        sim_backend=args.sim_backend,
        sim_hi=args.sim_hi,
        sim_med=args.sim_med,
        woreda_hi=args.woreda_hi,
        woreda_med=args.woreda_med,
    )

    out = add_bn_evidence_features(df, cfg=cfg)

    # quick sanity prints (helps catch phone_eq bug early)
    print("Rows:", len(out))
    print("phone_eq counts:", out["phone_eq"].value_counts(dropna=False).to_dict())
    print("dob_year_diff_bin counts:", out["dob_year_diff_bin"].value_counts(dropna=False).to_dict())
    print("gender_state counts:", out["gender_state"].value_counts(dropna=False).to_dict())
    print("region_eq counts:", out["region_eq"].value_counts(dropna=False).to_dict())
    print("woreda_bin counts:", out["woreda_bin"].value_counts(dropna=False).to_dict())
    print("conflict_count_bin counts:", out["conflict_count_bin"].value_counts(dropna=False).to_dict())

    _write_any(out, args.output)
    print("Wrote:", args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
