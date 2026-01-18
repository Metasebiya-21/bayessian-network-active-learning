import pandas as pd

def _norm_str(s: pd.Series) -> pd.Series:
    return s.astype("string").str.strip().str.lower()

def _digits9(s: pd.Series) -> pd.Series:
    s = s.astype("string").str.replace(r"\.0$", "", regex=True)
    s = s.str.replace(r"\D+", "", regex=True)
    s = s.replace({"": pd.NA, "nan": pd.NA})
    return s.str[-9:]

def prepare_customer_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Force strings for key identity columns if present
    for c in [
        "unique_id", "record_id", "source_database", "id_number",
        "id_types", "region", "city", "subcityzone", "housenumber",
        "phone", "phone_9", "bank_mobile_9", "national_id",
        "full_name", "full_name_norm", "bank_name_norm", "first_name",
        "dob", "gender", "tin_number", "address_city",
        "current_stage", "preferred_language",
        "business_sector", "line_of_business", "form_of_business",
        "educational_levels", "marital_status",
    ]:
        if c in df.columns:
            df[c] = df[c].astype("string")

    # Canonicalize 9-digit phones
    if "phone_9" in df.columns:
        df["phone_9"] = _digits9(df["phone_9"])
    if "bank_mobile_9" in df.columns:
        df["bank_mobile_9"] = _digits9(df["bank_mobile_9"])

    # Normalize name-like fields
    for c in ["full_name_norm", "bank_name_norm", "first_name", "gender", "address_city"]:
        if c in df.columns:
            df[c] = _norm_str(df[c])

    # Standardize dob
    if "dob" in df.columns:
        df["dob"] = pd.to_datetime(df["dob"], errors="coerce").dt.date.astype("string")

    # Clean placeholders for tin_number
    if "tin_number" in df.columns:
        df["tin_number"] = _norm_str(df["tin_number"])
        df.loc[df["tin_number"].isin(
            ["n/a", "na", "none", "null", "0", ""]
        ),
            "tin_number"
        ] = pd.NA

    # Ensure booleans are bool dtype if present
    for c in [
        "phone_verified", 
        "bank_owner_verified", 
        "phone_matches_bank_mobile", 
        "strong_identity_verified"
    ]:
        if c in df.columns:
            df[c] = df[c].astype("boolean")

    return df
