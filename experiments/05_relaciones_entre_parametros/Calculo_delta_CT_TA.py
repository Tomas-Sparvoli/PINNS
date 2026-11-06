from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


# ============================================================
# CONFIGURACION
# ============================================================

DATA_DIR = (
    Path.home()
    / "OneDrive"
    / "Escritorio"
    / "PhonationModel"
)

BASE_DIR = Path(__file__).resolve().parent

FEATURES_CSV = (
    DATA_DIR
    / "dataset_features_1000_final.csv"
)

COMPLETE_CSV = (
    DATA_DIR
    / "dataset_sintetico_1000_completo.csv"
)

SPLIT_PATH = (
    BASE_DIR
    / "resultados_analisis_fisiologico"
    / "split_607"
    / "split_indices_607.npz"
)


CT_FEATURES = [
    "F0_Hz",
    "MFDR_L_s2",
    "OQ",
    "SQ",
    "ACFL_mL_s",
    "H1H2_dB",
    "SPL_dB",
]

TA_FEATURES = [
    "GlotticAngle",
    "Ag_CV_percent",
    "StrainVF",
    "Psub_mean_Pa",
]


CT_THRESHOLD = 0.60
TA_ALPHA = 0.1

N_SPLITS = 5
RANDOM_STATE = 42


# ============================================================
# ALINEAR DATASET COMPLETO
# ============================================================

def align_complete_to_features(
    df_features,
    df_complete,
):

    if (
        "OriginalIndex" in df_features.columns
        and
        "OriginalIndex" in df_complete.columns
    ):

        return (
            df_features[["OriginalIndex"]]
            .merge(
                df_complete,
                on="OriginalIndex",
                how="left",
                validate="one_to_one",
            )
        )

    if "OriginalIndex" in df_features.columns:

        original_idx = (
            df_features["OriginalIndex"]
            .astype(int)
            .to_numpy()
        )

        zero_based = original_idx - 1

        aligned = (
            df_complete
            .iloc[zero_based]
            .reset_index(drop=True)
            .copy()
        )

        aligned.insert(
            0,
            "OriginalIndex",
            original_idx,
        )

        return aligned

    raise ValueError(
        "No se pudo alinear el dataset."
    )


# ============================================================
# STLSQ
# ============================================================

def stlsq(
    X,
    y,
    threshold,
    max_iter=100,
):

    active = np.ones(
        X.shape[1],
        dtype=bool,
    )

    coef = np.zeros(
        X.shape[1],
        dtype=float,
    )

    intercept = 0.0


    for _ in range(max_iter):

        old_active = active.copy()

        if not np.any(active):

            intercept = float(
                np.mean(y)
            )

            break


        model = LinearRegression()

        model.fit(
            X[:, active],
            y,
        )


        current_coef = model.coef_

        active_indices = np.where(
            active
        )[0]


        keep = (
            np.abs(current_coef)
            >= threshold
        )


        active[:] = False

        active[
            active_indices[keep]
        ] = True


        if np.array_equal(
            active,
            old_active,
        ):

            break


    coef[:] = 0.0


    if np.any(active):

        model = LinearRegression()

        model.fit(
            X[:, active],
            y,
        )

        coef[active] = model.coef_

        intercept = float(
            model.intercept_
        )

    else:

        intercept = float(
            np.mean(y)
        )


    return intercept, coef


# ============================================================
# CT
# ============================================================

def fit_ct(
    X_train,
    y_train,
):

    input_scaler = StandardScaler()

    Z = input_scaler.fit_transform(
        X_train
    )


    poly = PolynomialFeatures(
        degree=2,
        include_bias=False,
    )

    Phi = poly.fit_transform(Z)


    poly_scaler = StandardScaler()

    Phi_std = poly_scaler.fit_transform(
        Phi
    )


    y_mean = np.mean(
        y_train
    )

    y_std = np.std(
        y_train
    )


    y_scaled = (
        y_train - y_mean
    ) / y_std


    intercept, coef = stlsq(
        Phi_std,
        y_scaled,
        threshold=CT_THRESHOLD,
    )


    return {
        "input_scaler": input_scaler,
        "poly": poly,
        "poly_scaler": poly_scaler,
        "y_mean": y_mean,
        "y_std": y_std,
        "intercept": intercept,
        "coef": coef,
    }


def predict_ct(
    model,
    X,
):

    Z = (
        model["input_scaler"]
        .transform(X)
    )

    Phi = (
        model["poly"]
        .transform(Z)
    )

    Phi_std = (
        model["poly_scaler"]
        .transform(Phi)
    )


    y_scaled = (
        model["intercept"]
        +
        Phi_std @ model["coef"]
    )


    return (
        model["y_mean"]
        +
        model["y_std"]
        * y_scaled
    )


# ============================================================
# TA
# ============================================================

def fit_ta(
    X_train,
    y_train,
):

    input_scaler = StandardScaler()

    Z = input_scaler.fit_transform(
        X_train
    )


    poly = PolynomialFeatures(
        degree=2,
        include_bias=False,
    )

    Phi = poly.fit_transform(Z)


    poly_scaler = StandardScaler()

    Phi_std = poly_scaler.fit_transform(
        Phi
    )


    ridge = Ridge(
        alpha=TA_ALPHA
    )

    ridge.fit(
        Phi_std,
        y_train,
    )


    return {
        "input_scaler": input_scaler,
        "poly": poly,
        "poly_scaler": poly_scaler,
        "ridge": ridge,
    }


def predict_ta(
    model,
    X,
):

    Z = (
        model["input_scaler"]
        .transform(X)
    )

    Phi = (
        model["poly"]
        .transform(Z)
    )

    Phi_std = (
        model["poly_scaler"]
        .transform(Phi)
    )


    return (
        model["ridge"]
        .predict(Phi_std)
    )


# ============================================================
# OOF
# ============================================================

def oof_predictions(
    X,
    y,
    fit_function,
    predict_function,
):

    cv = KFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )


    pred = np.full(
        len(y),
        np.nan,
    )


    for train_fold, val_fold in cv.split(X):

        model = fit_function(
            X[train_fold],
            y[train_fold],
        )

        pred[val_fold] = (
            predict_function(
                model,
                X[val_fold],
            )
        )


    return pred


# ============================================================
# CARGAR DATOS
# ============================================================

df_features = pd.read_csv(
    FEATURES_CSV
)

df_complete = pd.read_csv(
    COMPLETE_CSV
)

df_bio = align_complete_to_features(
    df_features,
    df_complete,
)


# ============================================================
# SPLIT
# ============================================================

with np.load(
    SPLIT_PATH
) as split:

    train_idx = split[
        "train_idx"
    ]

    val_idx = split[
        "val_idx"
    ]

    test_idx = split[
        "test_idx"
    ]


print("=" * 90)
print("CALCULO DE DELTA SOLO CON TRAIN")
print("=" * 90)

print(
    f"Train: {len(train_idx)}"
)

print(
    f"Validation NO usada: {len(val_idx)}"
)

print(
    f"Test NO usado: {len(test_idx)}"
)


# ============================================================
# CT
# ============================================================

X_ct = (
    df_features
    .iloc[train_idx][CT_FEATURES]
    .to_numpy(dtype=float)
)

y_ct = (
    df_features
    .iloc[train_idx]["CT"]
    .to_numpy(dtype=float)
)


ct_oof = oof_predictions(
    X_ct,
    y_ct,
    fit_ct,
    predict_ct,
)


ct_oof_clip = np.clip(
    ct_oof,
    0.0,
    1.0,
)


ct_error = np.abs(
    y_ct - ct_oof_clip
)


# ============================================================
# TA
# ============================================================

X_ta = (
    df_bio
    .iloc[train_idx][TA_FEATURES]
    .to_numpy(dtype=float)
)

y_ta = (
    df_features
    .iloc[train_idx]["TA"]
    .to_numpy(dtype=float)
)


ta_oof = oof_predictions(
    X_ta,
    y_ta,
    fit_ta,
    predict_ta,
)


ta_oof_clip = np.clip(
    ta_oof,
    0.0,
    1.0,
)


ta_error = np.abs(
    y_ta - ta_oof_clip
)


# ============================================================
# PERCENTILES
# ============================================================

percentiles = [
    50,
    75,
    80,
    90,
    95,
]


print()
print("=" * 90)
print("PERCENTILES ERROR OOF - TRAIN ONLY")
print("=" * 90)


print(
    f"{'Percentil':>10} "
    f"{'delta_CT':>12} "
    f"{'delta_TA':>12}"
)


for p in percentiles:

    delta_ct = np.percentile(
        ct_error,
        p,
    )

    delta_ta = np.percentile(
        ta_error,
        p,
    )


    print(
        f"{p:10d} "
        f"{delta_ct:12.6f} "
        f"{delta_ta:12.6f}"
    )


# ============================================================
# P80 FINAL
# ============================================================

delta_CT = float(
    np.percentile(
        ct_error,
        80,
    )
)


delta_TA = float(
    np.percentile(
        ta_error,
        80,
    )
)


print()
print("=" * 90)
print("P80 TRAIN ONLY")
print("=" * 90)

print(
    f"delta_CT = {delta_CT:.6f}"
)

print(
    f"delta_TA = {delta_TA:.6f}"
)