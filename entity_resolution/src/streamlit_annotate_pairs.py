import hashlib
from pathlib import Path

import pandas as pd
import streamlit as st


# -----------------------------
# Helpers
# -----------------------------
def normalize_id(x) -> str:
    s = "" if pd.isna(x) else str(x)
    return s.replace(",", "").strip()


def normalize_label_series(labels: pd.Series) -> pd.Series:
    labels = labels.fillna("").astype(str).str.strip()
    labels = labels.mask(labels.str.lower() == "nan", "")
    return labels

def make_pair_uid(a, b) -> str:
    lo, hi = sorted([normalize_id(a), normalize_id(b)])
    return hashlib.md5(f"{lo}__{hi}".encode("utf-8")).hexdigest()

def ensure_pair_uid(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "pair_uid" in df.columns:
        return df
    if "record_id_l" not in df.columns or "record_id_r" not in df.columns:
        raise ValueError("Missing required columns to build pair_uid: record_id_l, record_id_r")
    df["pair_uid"] = [make_pair_uid(a, b) for a, b in zip(df["record_id_l"], df["record_id_r"])]
    return df

def ensure_label_cols(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "label" not in df.columns:
        df["label"] = ""
    if "notes" not in df.columns:
        df["notes"] = ""
    df["label"] = normalize_label_series(df["label"])
    df["notes"] = df["notes"].fillna("").astype(str)
    return df

def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    for c in ["record_id_l", "record_id_r"]:
        if c not in df.columns:
            raise ValueError(f"Missing required column: {c}")
    df = ensure_pair_uid(df)
    df = ensure_label_cols(df)
    return df


def load_progress(path: Path) -> pd.DataFrame:
    progress_df = pd.read_csv(path)
    progress_df = ensure_pair_uid(progress_df)
    progress_df = ensure_label_cols(progress_df)
    return progress_df

def merge_progress(base: pd.DataFrame, progress: pd.DataFrame) -> pd.DataFrame:
    # Merge by pair_uid to avoid any formatting issues on IDs
    keep = progress[["pair_uid", "label", "notes"]].copy()
    out = base.drop(columns=[c for c in ["label", "notes"] if c in base.columns]).merge(
        keep, on="pair_uid", how="left"
    )
    out = ensure_label_cols(out)
    return out

def save_progress(df: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)


def apply_filters(df: pd.DataFrame, only_bucket: str, only_qtype: str) -> pd.DataFrame:
    view = df.copy()
    if only_bucket != "ALL" and "bucket" in view.columns:
        view = view[view["bucket"] == only_bucket]
    if only_qtype.strip() and "query_type" in view.columns:
        view = view[view["query_type"].astype(str).str.contains(only_qtype.strip(), case=False, na=False)]
    return view


def sort_unlabeled(unlabeled: pd.DataFrame, sort_mode: str, seed: int) -> pd.DataFrame:
    if unlabeled.empty:
        return unlabeled
    if sort_mode == "hv_score desc":
        if "hv_score" in unlabeled.columns and "match_probability" in unlabeled.columns:
            return unlabeled.sort_values(["hv_score", "match_probability"], ascending=[False, False])
        st.sidebar.warning("Sort fallback: missing hv_score/match_probability; using random order.")
    elif sort_mode == "match_probability asc":
        if "match_probability" in unlabeled.columns:
            return unlabeled.sort_values(["match_probability"], ascending=[True])
        st.sidebar.warning("Sort fallback: missing match_probability; using random order.")
    elif sort_mode == "match_probability desc":
        if "match_probability" in unlabeled.columns:
            return unlabeled.sort_values(["match_probability"], ascending=[False])
        st.sidebar.warning("Sort fallback: missing match_probability; using random order.")
    return unlabeled.sample(frac=1, random_state=seed)


# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="ER Pair Annotator", layout="wide")
st.title("Entity Resolution Pair Annotator")

# Sidebar config
st.sidebar.header("Settings")

default_in = "/Users/metasebiya21/work-projects/dynamic-bayessian-network/notebooks/label_batch_diverse_strict_dob_gender_region_woreda.csv"
input_path = st.sidebar.text_input("Input CSV", default_in)
annotator_id = st.sidebar.text_input("Annotator id", "me")
out_dir = Path(st.sidebar.text_input("Output folder", "annotations"))

only_bucket = st.sidebar.selectbox("Filter bucket", ["ALL", "tricky", "easy_yes", "easy_no"])
only_qtype = st.sidebar.text_input("Filter query_type contains (optional)", "")

sort_mode = st.sidebar.selectbox("Order", ["hv_score desc", "match_probability asc", "match_probability desc", "random"])
require_notes_for_unsure = st.sidebar.checkbox("Require notes for Unsure (-1)", True)

# Session state for navigation
if "cursor" not in st.session_state:
    st.session_state["cursor"] = 0
if "shuffle_seed" not in st.session_state:
    st.session_state["shuffle_seed"] = 42

# Load data
try:
    base_df = load_csv(input_path)
except Exception as e:
    st.error(f"Failed to load input CSV: {e}")
    st.stop()

# Load progress file if exists
out_path = out_dir / f"{Path(input_path).stem}__{annotator_id}.csv"
if out_path.exists():
    progress_df = load_progress(out_path)
    df = merge_progress(base_df, progress_df)
    st.sidebar.success(f"Resumed from: {out_path}")
else:
    df = base_df
    st.sidebar.info(f"Will save to: {out_path}")

# Apply filters
view = apply_filters(df, only_bucket, only_qtype)

# Determine unlabeled rows
unlabeled = view[view["label"] == ""].copy()

# Sort
unlabeled = sort_unlabeled(unlabeled, sort_mode, st.session_state["shuffle_seed"])

# Sidebar stats
st.sidebar.markdown("---")
st.sidebar.write(f"Total rows: **{len(df)}**")
st.sidebar.write(f"Filtered rows: **{len(view)}**")
st.sidebar.write(f"Remaining (unlabeled in filter): **{len(unlabeled)}**")

counts = df["label"].replace({"": "UNLABELED"}).astype(str).value_counts()
st.sidebar.write("Label counts (overall):")
st.sidebar.dataframe(counts.reset_index().rename(columns={"index": "label", "count": "count"}))

# If done
if len(unlabeled) == 0:
    st.success("All rows in this filter are labeled!")
    save_progress(df, out_path)
    st.stop()

# Current item
unlabeled_indices = list(unlabeled.index)
if st.session_state["cursor"] >= len(unlabeled_indices):
    st.session_state["cursor"] = 0
row_idx = unlabeled_indices[st.session_state["cursor"]]
row = df.loc[row_idx]

# Header info
meta_cols = ["bucket", "query_type", "match_probability", "match_weight", "logit_p", "hv_score", "gamma_sig"]
meta = {c: row.get(c, None) for c in meta_cols if c in df.columns}
st.subheader(f"Pair: {row.get('record_id_l')}  ↔  {row.get('record_id_r')}")
st.write(meta)

# Display side-by-side
left, right = st.columns(2)

def show_side(container, suffix):
    fields = ["phone_9", "full_name_norm", "dob", "gender", "region", "city", "subcityzone", "woreda"]
    data = {}
    for f in fields:
        k = f"{f}_{suffix}"
        if k in df.columns:
            data[f] = row.get(k, "")
    display_df = pd.DataFrame.from_dict(data, orient="index", columns=["value"])
    display_df["value"] = display_df["value"].fillna("").astype(str)
    container.table(display_df)

show_side(left, "l")
show_side(right, "r")

# Notes
notes_val = "" if pd.isna(row.get("notes", "")) else str(row.get("notes", ""))
notes = st.text_area("Notes (required for Unsure if enabled)", value=notes_val, height=90)

# Buttons
b1, b2, b3, b4 = st.columns([1, 1, 1, 1])

def set_label_and_save(lbl: str):
    if lbl == "-1" and require_notes_for_unsure and notes.strip() == "":
        st.warning("Please add notes for Unsure (-1).")
        return
    df.at[row_idx, "label"] = lbl
    df.at[row_idx, "notes"] = notes
    save_progress(df, out_path)
    st.rerun()

with b1:
    if st.button("Match (1)", use_container_width=True):
        set_label_and_save("1")
with b2:
    if st.button("Non-match (0)", use_container_width=True):
        set_label_and_save("0")
with b3:
    if st.button("Unsure (-1)", use_container_width=True):
        set_label_and_save("-1")
with b4:
    if st.button("⏭Skip", use_container_width=True):
        # Skip advances the cursor without labeling
        st.session_state["cursor"] = (st.session_state["cursor"] + 1) % len(unlabeled_indices)
        if sort_mode == "random":
            st.session_state["shuffle_seed"] += 1
        st.rerun()

st.caption(f"Autosaving to: {out_path}")
