import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .prep import AMEN

FLAGS = ["am_" + k for k in AMEN]
NUM_BASE = ["accommodates", "bedrooms", "beds", "baths_num", "bath_shared", "minimum_nights",
            "km_to_downtown", "amenity_count", "latitude", "longitude"] + FLAGS
NUM_COLS = NUM_BASE + ["long_stay"]
CAT_COLS = ["room_type", "property_type", "neighbourhood_cleansed"]


def host_split(df, test_size=0.2, seed=42):
    """80/20 split where all listings from one host land on the same side."""
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    tr, te = next(gss.split(df, groups=df["host_id"]))
    return df.iloc[tr].copy(), df.iloc[te].copy()


def make_preprocessor(num_cols=NUM_COLS, cat_cols=CAT_COLS):
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                               min_frequency=10, sparse_output=False))]), cat_cols),
    ])


def make_model(model, num_cols=NUM_COLS):
    """Preprocessing + model, predicting log price and returning dollars."""
    return TransformedTargetRegressor(
        regressor=Pipeline([("pre", make_preprocessor(num_cols)), ("model", model)]),
        func=np.log, inverse_func=np.exp)