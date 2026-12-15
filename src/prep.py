import json
import re

import numpy as np
import pandas as pd

DOWNTOWN = (39.7392, -104.9903)  # approximate downtown Denver center

# Hand-picked amenity flags (regex patterns matched against each amenity name)
AMEN = {
    "hot_tub": r"hot tub", "pool": r"\bpool\b(?! table)", "gym": r"\bgym\b",
    "fireplace": r"fireplace", "elevator": r"elevator", "view": r"\bview\b",
    "ev_charger": r"ev charger", "air_conditioning": r"air conditioning",
    "washer": r"^(free |paid )?washer\b", "dishwasher": r"^dishwasher$",
    "free_parking": r"free parking on premises", "street_parking": r"free street parking",
    "workspace": r"dedicated workspace", "self_checkin": r"self check-in",
    "bbq": r"bbq|grill", "patio": r"patio or balcony",
}


def parse_price(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.replace(r"[$,]", "", regex=True), errors="coerce")


def parse_baths(s):
    if pd.isna(s):
        return np.nan
    s = str(s).lower()
    m = re.search(r"\d+(\.\d+)?", s)
    if m:
        return float(m.group())
    return 0.5 if "half" in s else np.nan


def parse_amenities(s):
    try:
        return json.loads(s)
    except Exception:
        return []


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def load_clean(path="data/raw/listings.csv.gz", max_price_per_guest=500):
    """Load raw listings, keep rows with a valid price, drop impossible prices."""
    df = pd.read_csv(path, low_memory=False)
    df["price_num"] = parse_price(df["price"])
    df = df[df["price_num"].notna()].copy()
    per_guest = df["price_num"] / df["accommodates"].clip(lower=1)
    return df[per_guest <= max_price_per_guest].reset_index(drop=True)


def add_features(df):
    out = df.copy()
    out["baths_num"] = out["bathrooms_text"].map(parse_baths)
    out["bath_shared"] = out["bathrooms_text"].str.contains("shared", case=False, na=False).astype(int)
    lists = out["amenities"].map(parse_amenities)
    out["amenity_count"] = lists.map(len)
    for name, pat in AMEN.items():
        rx = re.compile(pat, re.I)
        out["am_" + name] = lists.map(lambda l: int(any(rx.search(a) for a in l)))
    out["minimum_nights"] = out["minimum_nights"].clip(upper=365)
    out["long_stay"] = (out["minimum_nights"] >= 28).astype(float).where(out["minimum_nights"].notna())
    out["km_to_downtown"] = haversine_km(out["latitude"], out["longitude"], *DOWNTOWN)
    return out