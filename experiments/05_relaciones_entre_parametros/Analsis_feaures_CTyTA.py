"""
CIERRE DE ECUACIONES PARA CT Y TA

CT
--
Modelo:
    STLSQ cuadratico
    threshold = 0.60

Features:
    F0_Hz
    MFDR_L_s2
    OQ
    SQ
    ACFL_mL_s
    H1H2_dB
    SPL_dB


TA
--
Modelo:
    Ridge cuadratico
    alpha = 0.1

Features biomecanicas:
    GlotticAngle
    Ag_CV_percent
    StrainVF
    Psub_mean_Pa


Objetivos:
1. Evaluar estabilidad mediante 5-fold CV sobre development.
2. Analizar estabilidad de coeficientes.
3. Ajustar ecuacion final sobre las 516 muestras.
4. Evaluar una sola vez en test.
5. Guardar ecuaciones y diagnosticos para decidir si
   pueden incorporarse a la loss fisico-fisiologica.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import KFold
from sklearn.preprocessing import (
    PolynomialFeatures,
    StandardScaler,
)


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

OUTPUT_DIR = (
    BASE_DIR
    / "resultados_analisis_fisiologico"
    / "ecuaciones_CT_TA_finales"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# CONFIGURACION CT
# ============================================================

CT_FEATURES = [
    "F0_Hz",
    "MFDR_L_s2",
    "OQ",
    "SQ",
    "ACFL_mL_s",
    "H1H2_dB",
    "SPL_dB",
]

CT_THRESHOLD = 0.60


# ============================================================
# CONFIGURACION TA
# ============================================================

TA_FEATURES = [
    "GlotticAngle",
    "Ag_CV_percent",
    "StrainVF",
    "Psub_mean_Pa",
]

TA_ALPHA = 0.1


# ============================================================
# CROSS-VALIDATION
# ============================================================

N_SPLITS = 5
RANDOM_STATE = 42


# ============================================================
# FUNCIONES AUXILIARES
# ============================================================

def metrics(y_true, y_pred):

    return {
        "R2": r2_score(
            y_true,
            y_pred,
        ),

        "MAE": mean_absolute_error(
            y_true,
            y_pred,
        ),

        "RMSE": np.sqrt(
            mean_squared_error(
                y_true,
                y_pred,
            )
        ),
    }


# ============================================================
# ALINEAR DATASET COMPLETO CON FEATURES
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
            df_features[
                ["OriginalIndex"]
            ]
            .merge(
                df_complete,
                on="OriginalIndex",
                how="left",
                validate="one_to_one",
            )
        )


    if "OriginalIndex" in df_features.columns:

        original_idx = (
            df_features[
                "OriginalIndex"
            ]
            .astype(int)
            .to_numpy()
        )

        zero_based = (
            original_idx - 1
        )


        if (
            np.min(zero_based) < 0
            or
            np.max(zero_based) >= len(df_complete)
        ):

            raise ValueError(
                "OriginalIndex incompatible "
                "con dataset completo."
            )


        aligned = (
            df_complete
            .iloc[
                zero_based
            ]
            .reset_index(
                drop=True
            )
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

    """
    STLSQ con intercept.

    X e y deben llegar ya estandarizados.
    """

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

        old_active = (
            active.copy()
        )


        if not np.any(active):

            intercept = float(
                np.mean(y)
            )

            coef[:] = 0.0

            break


        model = LinearRegression()

        model.fit(
            X[:, active],
            y,
        )


        current_coef = (
            model.coef_
        )

        intercept = float(
            model.intercept_
        )


        new_active_local = (
            np.abs(
                current_coef
            )
            >= threshold
        )


        active_indices = (
            np.where(
                active
            )[0]
        )


        active[:] = False

        active[
            active_indices[
                new_active_local
            ]
        ] = True


        if np.array_equal(
            active,
            old_active,
        ):

            break


    # --------------------------------------------------------
    # Ajuste final
    # --------------------------------------------------------

    coef[:] = 0.0


    if np.any(active):

        model = LinearRegression()

        model.fit(
            X[:, active],
            y,
        )

        coef[
            active
        ] = (
            model.coef_
        )

        intercept = float(
            model.intercept_
        )

    else:

        intercept = float(
            np.mean(y)
        )


    return (
        intercept,
        coef,
        active,
    )


# ============================================================
# CONVERTIR MODELO ESTANDARIZADO A ECUACION EN z
# ============================================================

def convert_standardized_equation(
    coef_std,
    intercept_std,
    poly_scaler,
    y_mean,
    y_std,
):

    """
    Modelo interno:

        y_std_target =
            intercept_std
            + sum coef_std_j * phi_std_j

    donde:

        phi_std_j =
            (phi_j - mean_j) / std_j


    Lo convierte a:

        y =
            intercept_real
            + sum beta_j * phi_j

    donde phi_j son los terminos polinomicos construidos
    a partir de las variables de entrada z-score.
    """

    poly_mean = (
        poly_scaler.mean_
    )

    poly_scale = (
        poly_scaler.scale_
    )


    beta = (
        y_std
        * coef_std
        / poly_scale
    )


    intercept = (
        y_mean
        + y_std * intercept_std
        - np.sum(
            beta
            * poly_mean
        )
    )


    return (
        float(intercept),
        beta,
    )


# ============================================================
# FORMATEAR ECUACION
# ============================================================

def equation_to_string(
    target,
    intercept,
    terms,
    coefficients,
    tol=1e-12,
):

    pieces = [
        f"{target} = {intercept:.12g}"
    ]


    for term, coef in zip(
        terms,
        coefficients,
    ):

        if abs(coef) <= tol:

            continue


        sign = (
            "+"
            if coef >= 0
            else "-"
        )


        pieces.append(
            f" {sign}{abs(coef):.12g}*{term}"
        )


    return "".join(
        pieces
    )


# ============================================================
# CREAR NOMBRES DE TERMINOS
# ============================================================

def get_polynomial_term_names(
    poly,
    features,
):

    raw_names = (
        poly
        .get_feature_names_out(
            features
        )
    )


    names = []


    for name in raw_names:

        name = (
            name
            .replace(
                " ",
                "*",
            )
        )


        for feature in features:

            name = (
                name
                .replace(
                    feature,
                    f"z_{feature}",
                )
            )


        names.append(
            name
        )


    return np.array(
        names,
        dtype=object,
    )


# ============================================================
# AJUSTE CT
# ============================================================

def fit_ct(
    X_train,
    y_train,
):

    # --------------------------------------------------------
    # 1. StandardScaler sobre inputs
    # --------------------------------------------------------

    input_scaler = (
        StandardScaler()
    )


    Z = (
        input_scaler
        .fit_transform(
            X_train
        )
    )


    # --------------------------------------------------------
    # 2. Biblioteca cuadratica
    # --------------------------------------------------------

    poly = (
        PolynomialFeatures(
            degree=2,
            include_bias=False,
        )
    )


    Phi = (
        poly
        .fit_transform(
            Z
        )
    )


    # --------------------------------------------------------
    # 3. Estandarizar biblioteca
    # --------------------------------------------------------

    poly_scaler = (
        StandardScaler()
    )


    Phi_std = (
        poly_scaler
        .fit_transform(
            Phi
        )
    )


    # --------------------------------------------------------
    # 4. Estandarizar target
    # --------------------------------------------------------

    y_mean = float(
        np.mean(
            y_train
        )
    )

    y_std = float(
        np.std(
            y_train
        )
    )


    y_scaled = (
        y_train
        - y_mean
    ) / y_std


    # --------------------------------------------------------
    # 5. STLSQ
    # --------------------------------------------------------

    (
        intercept_std,
        coef_std,
        active,

    ) = stlsq(

        Phi_std,
        y_scaled,
        threshold=CT_THRESHOLD,

    )


    # --------------------------------------------------------
    # 6. Ecuacion en terminos de z
    # --------------------------------------------------------

    (
        intercept_real,
        coef_real,

    ) = convert_standardized_equation(

        coef_std=coef_std,

        intercept_std=intercept_std,

        poly_scaler=poly_scaler,

        y_mean=y_mean,

        y_std=y_std,

    )


    return {
        "input_scaler":
            input_scaler,

        "poly":
            poly,

        "poly_scaler":
            poly_scaler,

        "y_mean":
            y_mean,

        "y_std":
            y_std,

        "intercept_std":
            intercept_std,

        "coef_std":
            coef_std,

        "active":
            active,

        "intercept_real":
            intercept_real,

        "coef_real":
            coef_real,
    }


# ============================================================
# PREDICCION CT
# ============================================================

def predict_ct(
    model,
    X,
):

    Z = (
        model[
            "input_scaler"
        ]
        .transform(
            X
        )
    )


    Phi = (
        model[
            "poly"
        ]
        .transform(
            Z
        )
    )


    Phi_std = (
        model[
            "poly_scaler"
        ]
        .transform(
            Phi
        )
    )


    y_scaled = (
        model[
            "intercept_std"
        ]
        +
        Phi_std
        @ model[
            "coef_std"
        ]
    )


    y_pred = (
        model[
            "y_mean"
        ]
        +
        model[
            "y_std"
        ]
        * y_scaled
    )


    return y_pred


# ============================================================
# AJUSTE TA
# ============================================================

def fit_ta(
    X_train,
    y_train,
):

    # --------------------------------------------------------
    # Input scaler
    # --------------------------------------------------------

    input_scaler = (
        StandardScaler()
    )


    Z = (
        input_scaler
        .fit_transform(
            X_train
        )
    )


    # --------------------------------------------------------
    # Polinomio
    # --------------------------------------------------------

    poly = (
        PolynomialFeatures(
            degree=2,
            include_bias=False,
        )
    )


    Phi = (
        poly
        .fit_transform(
            Z
        )
    )


    # --------------------------------------------------------
    # Standardizar terminos
    # --------------------------------------------------------

    poly_scaler = (
        StandardScaler()
    )


    Phi_std = (
        poly_scaler
        .fit_transform(
            Phi
        )
    )


    # --------------------------------------------------------
    # Ridge
    # --------------------------------------------------------

    ridge = (
        Ridge(
            alpha=TA_ALPHA,
        )
    )


    ridge.fit(
        Phi_std,
        y_train,
    )


    coef_std = (
        ridge.coef_
        .copy()
    )

    intercept_std = float(
        ridge.intercept_
    )


    # --------------------------------------------------------
    # Convertir a ecuacion en phi(z)
    #
    # En TA el target NO esta estandarizado.
    # --------------------------------------------------------

    coef_real = (
        coef_std
        /
        poly_scaler.scale_
    )


    intercept_real = (
        intercept_std
        -
        np.sum(
            coef_real
            *
            poly_scaler.mean_
        )
    )


    return {
        "input_scaler":
            input_scaler,

        "poly":
            poly,

        "poly_scaler":
            poly_scaler,

        "ridge":
            ridge,

        "coef_std":
            coef_std,

        "intercept_std":
            intercept_std,

        "coef_real":
            coef_real,

        "intercept_real":
            float(
                intercept_real
            ),
    }


# ============================================================
# PREDICCION TA
# ============================================================

def predict_ta(
    model,
    X,
):

    Z = (
        model[
            "input_scaler"
        ]
        .transform(
            X
        )
    )


    Phi = (
        model[
            "poly"
        ]
        .transform(
            Z
        )
    )


    Phi_std = (
        model[
            "poly_scaler"
        ]
        .transform(
            Phi
        )
    )


    return (
        model[
            "ridge"
        ]
        .predict(
            Phi_std
        )
    )


# ============================================================
# CREAR TABLA DE ERRORES
# ============================================================

def error_table(
    original_index,
    y_true,
    y_pred,
):

    error = (
        y_pred
        - y_true
    )


    error_abs = (
        np.abs(
            error
        )
    )


    error_sq = (
        error ** 2
    )


    total_sse = (
        np.sum(
            error_sq
        )
    )


    if total_sse > 0:

        sse_percent = (
            100
            * error_sq
            / total_sse
        )

    else:

        sse_percent = (
            np.zeros_like(
                error_sq
            )
        )


    df_error = pd.DataFrame(
        {
            "OriginalIndex":
                original_index,

            "real":
                y_true,

            "pred":
                y_pred,

            "error":
                error,

            "error_abs":
                error_abs,

            "error_sq":
                error_sq,

            "SSE_percent":
                sse_percent,

            "fuera_0_1":
                (
                    (y_pred < 0)
                    |
                    (y_pred > 1)
                ),
        }
    )


    return (
        df_error
        .sort_values(
            "error_abs",
            ascending=False,
        )
        .reset_index(
            drop=True
        )
    )


# ============================================================
# CARGAR DATOS
# ============================================================

print("=" * 120)
print("CIERRE DE ECUACIONES CT + TA")
print("=" * 120)


df_features = pd.read_csv(
    FEATURES_CSV
)

df_complete = pd.read_csv(
    COMPLETE_CSV
)


df_bio = (
    align_complete_to_features(
        df_features,
        df_complete,
    )
)


print(
    f"Muestras features: {len(df_features)}"
)

print(
    f"Muestras completo: {len(df_complete)}"
)


# ============================================================
# DATAFRAME UNIFICADO
# ============================================================

df = pd.DataFrame()


df["OriginalIndex"] = (
    df_features[
        "OriginalIndex"
    ]
    .to_numpy()
)


df["CT"] = (
    df_features[
        "CT"
    ]
    .to_numpy(
        dtype=float
    )
)


df["TA"] = (
    df_features[
        "TA"
    ]
    .to_numpy(
        dtype=float
    )
)


for feature in CT_FEATURES:

    df[feature] = (
        df_features[
            feature
        ]
        .to_numpy(
            dtype=float
        )
    )


for feature in TA_FEATURES:

    df[feature] = (
        df_bio[
            feature
        ]
        .to_numpy(
            dtype=float
        )
    )


# ============================================================
# SPLIT
# ============================================================

with np.load(
    SPLIT_PATH
) as split:

    train_idx = (
        split[
            "train_idx"
        ]
    )

    val_idx = (
        split[
            "val_idx"
        ]
    )

    test_idx = (
        split[
            "test_idx"
        ]
    )


dev_idx = np.concatenate(
    [
        train_idx,
        val_idx,
    ]
)


print()
print(
    f"Development: {len(dev_idx)}"
)

print(
    f"Test:        {len(test_idx)}"
)


if len(dev_idx) != 516:

    raise ValueError(
        "Development deberia contener 516 muestras."
    )


if len(test_idx) != 91:

    raise ValueError(
        "Test deberia contener 91 muestras."
    )


# ============================================================
# CROSS-VALIDATION
# ============================================================

cv = KFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE,
)


all_cv_metrics = []

all_coefficients = []


# ============================================================
# FUNCION GENERAL DE CV
# ============================================================

def run_cv_target(
    target,
    features,
    fit_function,
    predict_function,
):

    print()
    print("=" * 120)
    print(
        f"5-FOLD CV - {target}"
    )
    print("=" * 120)


    X_dev = (
        df.iloc[
            dev_idx
        ][
            features
        ]
        .to_numpy(
            dtype=float
        )
    )


    y_dev = (
        df.iloc[
            dev_idx
        ][
            target
        ]
        .to_numpy(
            dtype=float
        )
    )


    fold_results = []


    for fold, (
        fold_train,
        fold_val,

    ) in enumerate(
        cv.split(
            X_dev
        ),
        start=1,
    ):


        X_train = (
            X_dev[
                fold_train
            ]
        )

        y_train = (
            y_dev[
                fold_train
            ]
        )


        X_val = (
            X_dev[
                fold_val
            ]
        )

        y_val = (
            y_dev[
                fold_val
            ]
        )


        model = (
            fit_function(
                X_train,
                y_train,
            )
        )


        y_pred = (
            predict_function(
                model,
                X_val,
            )
        )


        current_metrics = (
            metrics(
                y_val,
                y_pred,
            )
        )


        fold_results.append(
            current_metrics
        )


        print(
            f"Fold {fold}: "
            f"R2={current_metrics['R2']:.6f} | "
            f"MAE={current_metrics['MAE']:.6f} | "
            f"RMSE={current_metrics['RMSE']:.6f}"
        )


        # ----------------------------------------------------
        # Coeficientes ESTANDARIZADOS
        # Son los que queremos comparar entre folds.
        # ----------------------------------------------------

        term_names = (
            get_polynomial_term_names(
                model[
                    "poly"
                ],
                features,
            )
        )


        for term, coef in zip(
            term_names,
            model[
                "coef_std"
            ],
        ):

            all_coefficients.append(
                {
                    "target":
                        target,

                    "fold":
                        fold,

                    "term":
                        term,

                    "coef_standardized":
                        coef,

                    "active":
                        (
                            abs(coef)
                            > 1e-12
                        ),
                }
            )


        all_cv_metrics.append(
            {
                "target":
                    target,

                "fold":
                    fold,

                **current_metrics,
            }
        )


    # ========================================================
    # RESUMEN
    # ========================================================

    r2 = np.array(
        [
            item[
                "R2"
            ]
            for item
            in fold_results
        ]
    )

    mae = np.array(
        [
            item[
                "MAE"
            ]
            for item
            in fold_results
        ]
    )

    rmse = np.array(
        [
            item[
                "RMSE"
            ]
            for item
            in fold_results
        ]
    )


    print()
    print(
        f"{target} CV:"
    )

    print(
        f"R2   = "
        f"{np.mean(r2):.6f} "
        f"+/- {np.std(r2, ddof=1):.6f}"
    )

    print(
        f"R2 min = "
        f"{np.min(r2):.6f}"
    )

    print(
        f"MAE  = "
        f"{np.mean(mae):.6f}"
    )

    print(
        f"RMSE = "
        f"{np.mean(rmse):.6f}"
    )


# ============================================================
# CT CV
# ============================================================

run_cv_target(
    target="CT",
    features=CT_FEATURES,
    fit_function=fit_ct,
    predict_function=predict_ct,
)


# ============================================================
# TA CV
# ============================================================

run_cv_target(
    target="TA",
    features=TA_FEATURES,
    fit_function=fit_ta,
    predict_function=predict_ta,
)


# ============================================================
# TABLA ESTABILIDAD DE COEFICIENTES
# ============================================================

coef_df = pd.DataFrame(
    all_coefficients
)


stability_rows = []


for (
    target,
    term
), group in coef_df.groupby(
    [
        "target",
        "term",
    ]
):

    coefficients = (
        group[
            "coef_standardized"
        ]
        .to_numpy(
            dtype=float
        )
    )


    active = (
        np.abs(
            coefficients
        )
        > 1e-12
    )


    active_coef = (
        coefficients[
            active
        ]
    )


    active_frequency = (
        np.mean(
            active
        )
    )


    if len(active_coef) > 0:

        mean_coef = (
            np.mean(
                active_coef
            )
        )

        std_coef = (
            np.std(
                active_coef,
                ddof=1,
            )
            if len(active_coef) > 1
            else 0.0
        )


        positive = np.sum(
            active_coef > 0
        )

        negative = np.sum(
            active_coef < 0
        )


        sign_consistency = (
            max(
                positive,
                negative,
            )
            /
            len(
                active_coef
            )
        )

    else:

        mean_coef = 0.0
        std_coef = 0.0
        sign_consistency = np.nan


    stability_rows.append(
        {
            "target":
                target,

            "term":
                term,

            "active_frequency":
                active_frequency,

            "mean_coef_standardized":
                mean_coef,

            "std_coef_standardized":
                std_coef,

            "sign_consistency":
                sign_consistency,

            "mean_abs_coef":
                np.mean(
                    np.abs(
                        coefficients
                    )
                ),
        }
    )


stability = pd.DataFrame(
    stability_rows
)


stability = (
    stability
    .sort_values(
        [
            "target",
            "mean_abs_coef",
        ],
        ascending=[
            True,
            False,
        ],
    )
    .reset_index(
        drop=True
    )
)


# ============================================================
# MOSTRAR ESTABILIDAD
# ============================================================

for target in [
    "CT",
    "TA",
]:

    print()
    print("=" * 120)
    print(
        f"ESTABILIDAD DE COEFICIENTES - {target}"
    )
    print("=" * 120)


    current = (
        stability[
            stability[
                "target"
            ]
            == target
        ]
    )


    print(
        current[
            [
                "term",
                "active_frequency",
                "mean_coef_standardized",
                "std_coef_standardized",
                "sign_consistency",
                "mean_abs_coef",
            ]
        ]
        .to_string(
            index=False
        )
    )


# ============================================================
# AJUSTES FINALES SOBRE DEVELOPMENT
# ============================================================

print()
print("=" * 120)
print("AJUSTE FINAL SOBRE 516 DEVELOPMENT")
print("=" * 120)


# ============================================================
# CT FINAL
# ============================================================

X_ct_dev = (
    df.iloc[
        dev_idx
    ][
        CT_FEATURES
    ]
    .to_numpy(
        dtype=float
    )
)

y_ct_dev = (
    df.iloc[
        dev_idx
    ][
        "CT"
    ]
    .to_numpy(
        dtype=float
    )
)


ct_model = fit_ct(
    X_ct_dev,
    y_ct_dev,
)


ct_terms = (
    get_polynomial_term_names(
        ct_model[
            "poly"
        ],
        CT_FEATURES,
    )
)


ct_equation = (
    equation_to_string(
        target="CT",
        intercept=ct_model[
            "intercept_real"
        ],
        terms=ct_terms,
        coefficients=ct_model[
            "coef_real"
        ],
    )
)


print()
print("ECUACION FINAL CT")
print()

print(
    ct_equation
)

print()

print(
    "Terminos activos CT:",
    np.sum(
        np.abs(
            ct_model[
                "coef_std"
            ]
        )
        > 1e-12
    ),
)


# ============================================================
# TA FINAL
# ============================================================

X_ta_dev = (
    df.iloc[
        dev_idx
    ][
        TA_FEATURES
    ]
    .to_numpy(
        dtype=float
    )
)

y_ta_dev = (
    df.iloc[
        dev_idx
    ][
        "TA"
    ]
    .to_numpy(
        dtype=float
    )
)


ta_model = fit_ta(
    X_ta_dev,
    y_ta_dev,
)


ta_terms = (
    get_polynomial_term_names(
        ta_model[
            "poly"
        ],
        TA_FEATURES,
    )
)


ta_equation = (
    equation_to_string(
        target="TA",
        intercept=ta_model[
            "intercept_real"
        ],
        terms=ta_terms,
        coefficients=ta_model[
            "coef_real"
        ],
    )
)


print()
print("ECUACION FINAL TA")
print()

print(
    ta_equation
)


# ============================================================
# TEST FINAL
# ============================================================

print()
print("=" * 120)
print("EVALUACION FINAL EN TEST")
print("=" * 120)


test_original_index = (
    df.iloc[
        test_idx
    ][
        "OriginalIndex"
    ]
    .to_numpy()
)


# ============================================================
# CT TEST
# ============================================================

X_ct_test = (
    df.iloc[
        test_idx
    ][
        CT_FEATURES
    ]
    .to_numpy(
        dtype=float
    )
)


y_ct_test = (
    df.iloc[
        test_idx
    ][
        "CT"
    ]
    .to_numpy(
        dtype=float
    )
)


ct_pred = (
    predict_ct(
        ct_model,
        X_ct_test,
    )
)


ct_metrics = (
    metrics(
        y_ct_test,
        ct_pred,
    )
)


ct_errors = (
    error_table(
        test_original_index,
        y_ct_test,
        ct_pred,
    )
)


print()
print("CT")
print("-" * 80)

print(
    f"R2:   {ct_metrics['R2']:.6f}"
)

print(
    f"MAE:  {ct_metrics['MAE']:.6f}"
)

print(
    f"RMSE: {ct_metrics['RMSE']:.6f}"
)

print(
    f"Pred min: {np.min(ct_pred):.6f}"
)

print(
    f"Pred max: {np.max(ct_pred):.6f}"
)

print(
    f"Fuera [0,1]: "
    f"{np.sum((ct_pred < 0) | (ct_pred > 1))}"
    f"/{len(ct_pred)}"
)


# ============================================================
# TA TEST
# ============================================================

X_ta_test = (
    df.iloc[
        test_idx
    ][
        TA_FEATURES
    ]
    .to_numpy(
        dtype=float
    )
)


y_ta_test = (
    df.iloc[
        test_idx
    ][
        "TA"
    ]
    .to_numpy(
        dtype=float
    )
)


ta_pred = (
    predict_ta(
        ta_model,
        X_ta_test,
    )
)


ta_metrics = (
    metrics(
        y_ta_test,
        ta_pred,
    )
)


ta_errors = (
    error_table(
        test_original_index,
        y_ta_test,
        ta_pred,
    )
)


print()
print("TA")
print("-" * 80)

print(
    f"R2:   {ta_metrics['R2']:.6f}"
)

print(
    f"MAE:  {ta_metrics['MAE']:.6f}"
)

print(
    f"RMSE: {ta_metrics['RMSE']:.6f}"
)

print(
    f"Pred min: {np.min(ta_pred):.6f}"
)

print(
    f"Pred max: {np.max(ta_pred):.6f}"
)

print(
    f"Fuera [0,1]: "
    f"{np.sum((ta_pred < 0) | (ta_pred > 1))}"
    f"/{len(ta_pred)}"
)


# ============================================================
# TOP ERRORES
# ============================================================

print()
print("=" * 120)
print("TOP 10 ERRORES CT")
print("=" * 120)

print(
    ct_errors
    .head(10)
    .to_string(
        index=False
    )
)


print()
print("=" * 120)
print("TOP 10 ERRORES TA")
print("=" * 120)

print(
    ta_errors
    .head(10)
    .to_string(
        index=False
    )
)


# ============================================================
# GUARDAR RESULTADOS
# ============================================================

cv_metrics_df = pd.DataFrame(
    all_cv_metrics
)


cv_metrics_df.to_csv(
    OUTPUT_DIR
    / "metricas_CV_CT_TA.csv",
    index=False,
)


coef_df.to_csv(
    OUTPUT_DIR
    / "coeficientes_por_fold_CT_TA.csv",
    index=False,
)


stability.to_csv(
    OUTPUT_DIR
    / "estabilidad_coeficientes_CT_TA.csv",
    index=False,
)


ct_errors.to_csv(
    OUTPUT_DIR
    / "predicciones_test_CT.csv",
    index=False,
)


ta_errors.to_csv(
    OUTPUT_DIR
    / "predicciones_test_TA.csv",
    index=False,
)


ct_errors.head(
    10
).to_csv(
    OUTPUT_DIR
    / "top10_errores_CT.csv",
    index=False,
)


ta_errors.head(
    10
).to_csv(
    OUTPUT_DIR
    / "top10_errores_TA.csv",
    index=False,
)


# ============================================================
# TERMINOS ECUACIONES FINALES
# ============================================================

ct_terms_df = pd.DataFrame(
    {
        "term":
            ct_terms,

        "coef":
            ct_model[
                "coef_real"
            ],

        "coef_standardized":
            ct_model[
                "coef_std"
            ],

        "active":
            np.abs(
                ct_model[
                    "coef_std"
                ]
            )
            > 1e-12,
    }
)


ta_terms_df = pd.DataFrame(
    {
        "term":
            ta_terms,

        "coef":
            ta_model[
                "coef_real"
            ],

        "coef_standardized":
            ta_model[
                "coef_std"
            ],
    }
)


ct_terms_df.to_csv(
    OUTPUT_DIR
    / "terminos_ecuacion_CT.csv",
    index=False,
)


ta_terms_df.to_csv(
    OUTPUT_DIR
    / "terminos_ecuacion_TA.csv",
    index=False,
)


# ============================================================
# ECUACIONES TXT
# ============================================================

with open(
    OUTPUT_DIR
    / "ecuacion_CT.txt",
    "w",
    encoding="utf-8",
) as file:

    file.write(
        ct_equation
    )


with open(
    OUTPUT_DIR
    / "ecuacion_TA.txt",
    "w",
    encoding="utf-8",
) as file:

    file.write(
        ta_equation
    )


# ============================================================
# METRICAS FINALES
# ============================================================

final_metrics = pd.DataFrame(
    [
        {
            "target":
                "CT",

            **ct_metrics,

            "pred_min":
                np.min(
                    ct_pred
                ),

            "pred_max":
                np.max(
                    ct_pred
                ),

            "outside_0_1":
                np.sum(
                    (ct_pred < 0)
                    |
                    (ct_pred > 1)
                ),
        },

        {
            "target":
                "TA",

            **ta_metrics,

            "pred_min":
                np.min(
                    ta_pred
                ),

            "pred_max":
                np.max(
                    ta_pred
                ),

            "outside_0_1":
                np.sum(
                    (ta_pred < 0)
                    |
                    (ta_pred > 1)
                ),
        },
    ]
)


final_metrics.to_csv(
    OUTPUT_DIR
    / "metricas_test_final_CT_TA.csv",
    index=False,
)


# ============================================================
# FIN
# ============================================================

print()
print("=" * 120)
print("ARCHIVOS GUARDADOS")
print("=" * 120)

print(
    OUTPUT_DIR
)

print(
    """
- metricas_CV_CT_TA.csv
- coeficientes_por_fold_CT_TA.csv
- estabilidad_coeficientes_CT_TA.csv
- metricas_test_final_CT_TA.csv
- predicciones_test_CT.csv
- predicciones_test_TA.csv
- top10_errores_CT.csv
- top10_errores_TA.csv
- terminos_ecuacion_CT.csv
- terminos_ecuacion_TA.csv
- ecuacion_CT.txt
- ecuacion_TA.txt
"""
)