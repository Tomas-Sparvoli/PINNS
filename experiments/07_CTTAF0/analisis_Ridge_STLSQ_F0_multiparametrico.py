# ============================================================
# RIDGE-STLSQ MULTIPARAMETRICO
#
# F0 = f(
#     CT,
#     TA,
#     MFDR,
#     OQ,
#     SQ,
#     ACFL,
#     H1H2,
#     SPL
# )
#
# OBJETIVO:
#
# Estabilizar el STLSQ multiparametrico utilizando:
#
#   1) estandarizacion de variables originales
#   2) construccion de libreria polinomica grado 2
#   3) normalizacion de columnas de Theta
#   4) Ridge + thresholding secuencial
#
#
# SELECCION:
#
# - Alpha y threshold se seleccionan SOLO con CV dentro de TRAIN.
# - Validation y Test quedan completamente fuera de la seleccion.
#
# ============================================================


# ============================================================
# 1. IMPORTS
# ============================================================

from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd

from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


# ============================================================
# 2. CONFIGURACION
# ============================================================

SEED = 42

N_SPLITS = 5

MAX_ITER_STLSQ = 100


ALPHAS = [
    1e-4,
    1e-3,
    1e-2,
    1e-1,
    1.0,
]


THRESHOLDS = np.arange(
    0.05,
    0.51,
    0.05,
)


# ============================================================
# 3. PATHS
# ============================================================

DATA_DIR = (
    Path.home()
    / "OneDrive"
    / "Escritorio"
    / "PhonationModel"
)


FEATURES_CSV = (
    DATA_DIR
    / "dataset_features_1000_final.csv"
)


BASE_DIR = Path(__file__).resolve().parent


SPLIT_PATH = (
    BASE_DIR.parent
    / "05_relaciones_entre_parametros"
    / "resultados_analisis_fisiologico"
    / "split_607"
    / "split_indices_607.npz"
)


OUTPUT_DIR = (
    BASE_DIR
    / "resultados_Ridge_STLSQ_F0_multiparametrico"
)


OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# 4. VARIABLES
# ============================================================

INPUT_COLUMNS = [
    "CT",
    "TA",
    "MFDR_L_s2",
    "OQ",
    "SQ",
    "ACFL_mL_s",
    "H1H2_dB",
    "SPL_dB",
]


SHORT_NAMES = [
    "CT",
    "TA",
    "MFDR",
    "OQ",
    "SQ",
    "ACFL",
    "H1H2",
    "SPL",
]


TARGET_COLUMN = "F0_Hz"


# ============================================================
# 5. NOMBRES DE TERMINOS
# ============================================================

def generate_term_names():

    names = ["1"]

    # Lineales
    for name in SHORT_NAMES:
        names.append(
            f"z_{name}"
        )

    # Cuadrados
    for name in SHORT_NAMES:
        names.append(
            f"z_{name}^2"
        )

    # Interacciones
    for i, j in combinations(
        range(len(SHORT_NAMES)),
        2,
    ):

        names.append(
            f"z_{SHORT_NAMES[i]}"
            f"*"
            f"z_{SHORT_NAMES[j]}"
        )

    return names


TERM_NAMES = generate_term_names()


# ============================================================
# 6. CARGAR DATOS
# ============================================================

if not FEATURES_CSV.exists():

    raise FileNotFoundError(
        f"No se encontro:\n{FEATURES_CSV}"
    )


if not SPLIT_PATH.exists():

    raise FileNotFoundError(
        f"No se encontro:\n{SPLIT_PATH}"
    )


df = pd.read_csv(
    FEATURES_CSV
)


required_columns = (
    INPUT_COLUMNS
    +
    [TARGET_COLUMN]
)


missing_columns = [
    col
    for col in required_columns
    if col not in df.columns
]


if missing_columns:

    raise ValueError(
        "Faltan columnas:\n"
        +
        "\n".join(
            missing_columns
        )
    )


split_data = np.load(
    SPLIT_PATH
)


train_idx = split_data[
    "train_idx"
]


val_idx = split_data[
    "val_idx"
]


test_idx = split_data[
    "test_idx"
]


print()

print("=" * 120)

print(
    "RIDGE-STLSQ MULTIPARAMETRICO"
)

print("=" * 120)


print(
    f"Dataset total: {len(df)}"
)

print(
    f"Train:        {len(train_idx)}"
)

print(
    f"Validation:   {len(val_idx)}"
)

print(
    f"Test:         {len(test_idx)}"
)


print()

print(
    f"Numero total de terminos candidatos: "
    f"{len(TERM_NAMES)}"
)


print()

print(
    "Alphas:"
)

print(
    ALPHAS
)


print()

print(
    "Thresholds:"
)

print(
    THRESHOLDS
)


# ============================================================
# 7. MATRICES
# ============================================================

X_all = (

    df[
        INPUT_COLUMNS
    ]

    .to_numpy(
        dtype=float
    )
)


y_all = (

    df[
        TARGET_COLUMN
    ]

    .to_numpy(
        dtype=float
    )
)


X_train_raw = X_all[
    train_idx
]


y_train_raw = y_all[
    train_idx
]


X_val_raw = X_all[
    val_idx
]


y_val_raw = y_all[
    val_idx
]


X_test_raw = X_all[
    test_idx
]


y_test_raw = y_all[
    test_idx
]


# ============================================================
# 8. LIBRERIA POLINOMIAL
# ============================================================

def build_library(
    X_scaled,
):

    n_samples = X_scaled.shape[0]

    n_features = X_scaled.shape[1]

    columns = []


    # Intercepto
    columns.append(
        np.ones(
            n_samples
        )
    )


    # Lineales
    for i in range(
        n_features
    ):

        columns.append(
            X_scaled[
                :,
                i
            ]
        )


    # Cuadrados
    for i in range(
        n_features
    ):

        columns.append(
            X_scaled[
                :,
                i
            ] ** 2
        )


    # Interacciones
    for i, j in combinations(

        range(
            n_features
        ),

        2,

    ):

        columns.append(
            X_scaled[
                :,
                i
            ]
            *
            X_scaled[
                :,
                j
            ]
        )


    return np.column_stack(
        columns
    )


# ============================================================
# 9. NORMALIZACION DE COLUMNAS DE THETA
# ============================================================

def fit_theta_scaler(
    Theta,
):

    """

    No se normaliza el intercepto.

    Para las columnas restantes usamos norma L2.

    """

    scales = np.ones(
        Theta.shape[1],
        dtype=float,
    )


    for j in range(
        1,
        Theta.shape[1]
    ):

        norm = np.linalg.norm(
            Theta[
                :,
                j
            ]
        )


        if norm > 0:

            scales[j] = norm


    return scales


def transform_theta(
    Theta,
    scales,
):

    return (
        Theta
        /
        scales
    )


# ============================================================
# 10. RIDGE-STLSQ
# ============================================================

def ridge_stlsq(
    Theta,
    y,
    alpha,
    threshold,
    max_iter=100,
):

    """

    Ridge + Sequential Thresholding.

    IMPORTANTE:

    Theta ya debe estar normalizada por columnas.

    El intercepto:
    - queda siempre activo
    - no se penaliza directamente porque usamos fit_intercept=False
      y el intercepto ya esta incluido como columna.

    """

    n_terms = Theta.shape[1]


    active = np.ones(
        n_terms,
        dtype=bool,
    )


    active[0] = True


    beta = np.zeros(
        n_terms,
        dtype=float,
    )


    previous_active = None


    # ========================================================
    # ITERACIONES
    # ========================================================

    for _ in range(
        max_iter
    ):


        # ----------------------------------------------------
        # AJUSTAR RIDGE SOLO CON TERMINOS ACTIVOS
        # ----------------------------------------------------

        active_indices = np.where(
            active
        )[0]


        model = Ridge(
            alpha=alpha,
            fit_intercept=False,
        )


        model.fit(

            Theta[
                :,
                active_indices
            ],

            y,
        )


        beta[:] = 0.0


        beta[
            active_indices
        ] = model.coef_


        # ----------------------------------------------------
        # THRESHOLD
        # ----------------------------------------------------

        new_active = (

            np.abs(
                beta
            )

            >=

            threshold
        )


        # Intercepto siempre activo

        new_active[0] = True


        # ----------------------------------------------------
        # SI SOLO QUEDA INTERCEPTO
        # ----------------------------------------------------

        if np.sum(
            new_active
        ) == 1:

            beta[:] = 0.0

            beta[0] = np.mean(
                y
            )

            active = new_active

            break


        # ----------------------------------------------------
        # CONVERGENCIA
        # ----------------------------------------------------

        if (
            previous_active
            is not None

            and

            np.array_equal(
                new_active,
                previous_active,
            )
        ):

            active = new_active

            break


        previous_active = (
            new_active.copy()
        )


        active = (
            new_active
        )


    # ========================================================
    # REFIT FINAL
    # ========================================================

    active_indices = np.where(
        active
    )[0]


    if len(active_indices) > 1:

        model = Ridge(
            alpha=alpha,
            fit_intercept=False,
        )


        model.fit(

            Theta[
                :,
                active_indices
            ],

            y,
        )


        beta[:] = 0.0


        beta[
            active_indices
        ] = model.coef_


    return (
        beta,
        active,
    )


# ============================================================
# 11. METRICAS
# ============================================================

def calculate_metrics(
    y_true,
    y_pred,
):

    mae = mean_absolute_error(
        y_true,
        y_pred,
    )


    rmse = np.sqrt(

        mean_squared_error(
            y_true,
            y_pred,
        )
    )


    r2 = r2_score(
        y_true,
        y_pred,
    )


    return (
        mae,
        rmse,
        r2,
    )


# ============================================================
# 12. DETECTAR TERMINOS CT / TA
# ============================================================

def contains_ct_or_ta(
    term,
):

    if term == "1":

        return False


    return (
        "z_CT"
        in term
        or
        "z_TA"
        in term
    )


# ============================================================
# 13. CV
# ============================================================

kf = KFold(

    n_splits=N_SPLITS,

    shuffle=True,

    random_state=SEED,
)


results_rows = []

fold_rows = []


# ============================================================
# 14. LOOP ALPHA / THRESHOLD
# ============================================================

for alpha in ALPHAS:


    for threshold in THRESHOLDS:


        current_rows = []


        print()

        print("=" * 120)

        print(
            f"ALPHA = {alpha} | "
            f"THRESHOLD = {threshold:.2f}"
        )

        print("=" * 120)


        # ====================================================
        # FOLDS
        # ====================================================

        for fold_number, (
            fold_train_idx,
            fold_val_idx,

        ) in enumerate(

            kf.split(
                X_train_raw
            ),

            start=1,
        ):


            # ================================================
            # DATOS
            # ================================================

            X_fold_train_raw = (
                X_train_raw[
                    fold_train_idx
                ]
            )


            X_fold_val_raw = (
                X_train_raw[
                    fold_val_idx
                ]
            )


            y_fold_train_raw = (
                y_train_raw[
                    fold_train_idx
                ]
            )


            y_fold_val_raw = (
                y_train_raw[
                    fold_val_idx
                ]
            )


            # ================================================
            # STANDARD SCALER INPUTS
            # ================================================

            scaler_X = StandardScaler()


            X_fold_train_z = (
                scaler_X
                .fit_transform(
                    X_fold_train_raw
                )
            )


            X_fold_val_z = (
                scaler_X
                .transform(
                    X_fold_val_raw
                )
            )


            # ================================================
            # STANDARD SCALER F0
            # ================================================

            scaler_y = StandardScaler()


            y_fold_train_z = (
                scaler_y
                .fit_transform(
                    y_fold_train_raw.reshape(
                        -1,
                        1,
                    )
                )
                .ravel()
            )


            y_fold_val_z = (
                scaler_y
                .transform(
                    y_fold_val_raw.reshape(
                        -1,
                        1,
                    )
                )
                .ravel()
            )


            # ================================================
            # THETA
            # ================================================

            Theta_train_raw = build_library(
                X_fold_train_z
            )


            Theta_val_raw = build_library(
                X_fold_val_z
            )


            # ================================================
            # NORMALIZAR COLUMNAS DE THETA
            # ================================================

            theta_scales = fit_theta_scaler(
                Theta_train_raw
            )


            Theta_train = transform_theta(

                Theta_train_raw,

                theta_scales,
            )


            Theta_val = transform_theta(

                Theta_val_raw,

                theta_scales,
            )


            # ================================================
            # RIDGE-STLSQ
            # ================================================

            beta_norm, active = ridge_stlsq(

                Theta_train,

                y_fold_train_z,

                alpha=
                    alpha,

                threshold=
                    threshold,

                max_iter=
                    MAX_ITER_STLSQ,
            )


            # ================================================
            # PREDICCION
            # ================================================

            y_pred_z = (

                Theta_val
                @
                beta_norm
            )


            y_pred_hz = (

                scaler_y

                .inverse_transform(

                    y_pred_z.reshape(
                        -1,
                        1,
                    )
                )

                .ravel()
            )


            # ================================================
            # METRICAS
            # ================================================

            (
                mae_hz,
                rmse_hz,
                r2,

            ) = calculate_metrics(

                y_fold_val_raw,

                y_pred_hz,
            )


            n_terms = int(

                np.sum(
                    active[1:]
                )
            )


            active_gradient_terms = [

                TERM_NAMES[i]

                for i in range(
                    1,
                    len(TERM_NAMES)
                )

                if (
                    active[i]
                    and
                    contains_ct_or_ta(
                        TERM_NAMES[i]
                    )
                )
            ]


            n_gradient_terms = len(
                active_gradient_terms
            )


            row = {

                "Alpha":
                    alpha,

                "Threshold":
                    threshold,

                "Fold":
                    fold_number,

                "R2":
                    r2,

                "MAE_Hz":
                    mae_hz,

                "RMSE_Hz":
                    rmse_hz,

                "N_terms":
                    n_terms,

                "N_CT_TA_terms":
                    n_gradient_terms,
            }


            fold_rows.append(
                row
            )


            current_rows.append(
                row
            )


            print(
                f"Fold {fold_number} | "
                f"R2={r2:.6f} | "
                f"RMSE={rmse_hz:.3f} Hz | "
                f"Terms={n_terms} | "
                f"CT/TA={n_gradient_terms}"
            )


        # ====================================================
        # RESUMEN COMBINACION
        # ====================================================

        current_df = pd.DataFrame(
            current_rows
        )


        mean_r2 = (
            current_df[
                "R2"
            ]
            .mean()
        )


        std_r2 = (
            current_df[
                "R2"
            ]
            .std()
        )


        mean_rmse = (
            current_df[
                "RMSE_Hz"
            ]
            .mean()
        )


        mean_mae = (
            current_df[
                "MAE_Hz"
            ]
            .mean()
        )


        mean_terms = (
            current_df[
                "N_terms"
            ]
            .mean()
        )


        mean_gradient_terms = (
            current_df[
                "N_CT_TA_terms"
            ]
            .mean()
        )


        min_r2 = (
            current_df[
                "R2"
            ]
            .min()
        )


        results_rows.append(
            {

                "Alpha":
                    alpha,

                "Threshold":
                    threshold,

                "CV_R2_mean":
                    mean_r2,

                "CV_R2_std":
                    std_r2,

                "CV_R2_min":
                    min_r2,

                "CV_RMSE_Hz_mean":
                    mean_rmse,

                "CV_MAE_Hz_mean":
                    mean_mae,

                "MeanActiveTerms":
                    mean_terms,

                "Mean_CT_TA_terms":
                    mean_gradient_terms,
            }
        )


# ============================================================
# 15. RESULTADOS CV
# ============================================================

results_df = pd.DataFrame(
    results_rows
)


results_df.to_csv(

    OUTPUT_DIR
    /
    "comparacion_alpha_threshold.csv",

    index=False,
)


fold_df = pd.DataFrame(
    fold_rows
)


fold_df.to_csv(

    OUTPUT_DIR
    /
    "resultados_folds.csv",

    index=False,
)


print()

print("=" * 150)

print(
    "COMPARACION ALPHA / THRESHOLD"
)

print("=" * 150)


print(

    results_df

    .sort_values(
        by=
            "CV_R2_mean",

        ascending=False,
    )

    .to_string(
        index=False
    )
)


# ============================================================
# 16. SELECCION DEL MEJOR MODELO
#
# Criterio:
#
# 1) mayor CV_R2_mean
# 2) menor CV_R2_std
# 3) menor numero de terminos
#
# ============================================================

best_row = (

    results_df

    .sort_values(

        by=[
            "CV_R2_mean",
            "CV_R2_std",
            "MeanActiveTerms",
        ],

        ascending=[
            False,
            True,
            True,
        ],
    )

    .iloc[0]
)


BEST_ALPHA = float(
    best_row[
        "Alpha"
    ]
)


BEST_THRESHOLD = float(
    best_row[
        "Threshold"
    ]
)


print()

print("=" * 120)

print(
    "MEJOR CONFIGURACION"
)

print("=" * 120)


print(
    f"Alpha = "
    f"{BEST_ALPHA}"
)


print(
    f"Threshold = "
    f"{BEST_THRESHOLD:.2f}"
)


print(
    f"CV R2 medio = "
    f"{best_row['CV_R2_mean']:.6f}"
)


print(
    f"CV R2 std = "
    f"{best_row['CV_R2_std']:.6f}"
)


print(
    f"CV R2 minimo = "
    f"{best_row['CV_R2_min']:.6f}"
)


print(
    f"CV RMSE = "
    f"{best_row['CV_RMSE_Hz_mean']:.6f} Hz"
)


print(
    f"Terminos medios = "
    f"{best_row['MeanActiveTerms']:.2f}"
)


print(
    f"Terminos CT/TA medios = "
    f"{best_row['Mean_CT_TA_terms']:.2f}"
)


# ============================================================
# 17. AJUSTE FINAL SOBRE TRAIN 425
# ============================================================

scaler_X_final = StandardScaler()


X_train_z = (
    scaler_X_final
    .fit_transform(
        X_train_raw
    )
)


X_val_z = (
    scaler_X_final
    .transform(
        X_val_raw
    )
)


X_test_z = (
    scaler_X_final
    .transform(
        X_test_raw
    )
)


scaler_y_final = StandardScaler()


y_train_z = (
    scaler_y_final
    .fit_transform(
        y_train_raw.reshape(
            -1,
            1,
        )
    )
    .ravel()
)


Theta_train_raw = build_library(
    X_train_z
)


Theta_val_raw = build_library(
    X_val_z
)


Theta_test_raw = build_library(
    X_test_z
)


theta_scales_final = fit_theta_scaler(
    Theta_train_raw
)


Theta_train = transform_theta(

    Theta_train_raw,

    theta_scales_final,
)


Theta_val = transform_theta(

    Theta_val_raw,

    theta_scales_final,
)


Theta_test = transform_theta(

    Theta_test_raw,

    theta_scales_final,
)


final_beta_norm, final_active = ridge_stlsq(

    Theta_train,

    y_train_z,

    alpha=
        BEST_ALPHA,

    threshold=
        BEST_THRESHOLD,

    max_iter=
        MAX_ITER_STLSQ,
)


# ============================================================
# 18. CONVERTIR COEFICIENTES A THETA ORIGINAL
#
# Como:
#
# Theta_norm = Theta_raw / scale
#
# entonces:
#
# beta_raw = beta_norm / scale
#
# ============================================================

final_beta_raw = (

    final_beta_norm
    /
    theta_scales_final
)


# ============================================================
# 19. ECUACION FINAL
# ============================================================

print()

print("=" * 120)

print(
    "ECUACION FINAL"
)

print("=" * 120)


print()

print(
    "z_F0 ="
)


for i in range(
    len(TERM_NAMES)
):


    if final_active[i]:

        print(

            f"    "
            f"{final_beta_raw[i]:+.12f} "
            f"* {TERM_NAMES[i]}"
        )


# ============================================================
# 20. TERMINOS CON CT / TA
# ============================================================

print()

print("=" * 120)

print(
    "TERMINOS CON CT Y/O TA"
)

print("=" * 120)


final_gradient_terms = []


for i in range(
    1,
    len(TERM_NAMES)
):


    if (
        final_active[i]

        and

        contains_ct_or_ta(
            TERM_NAMES[i]
        )
    ):


        final_gradient_terms.append(
            TERM_NAMES[i]
        )


        print(

            f"{final_beta_raw[i]:+.12f} "
            f"* {TERM_NAMES[i]}"
        )


# ============================================================
# 21. EVALUACION
# ============================================================

def evaluate(
    name,
    Theta,
    y_true_hz,
):


    y_pred_z = (

        Theta
        @
        final_beta_norm
    )


    y_pred_hz = (

        scaler_y_final

        .inverse_transform(

            y_pred_z.reshape(
                -1,
                1,
            )
        )

        .ravel()
    )


    mae = mean_absolute_error(

        y_true_hz,

        y_pred_hz,
    )


    rmse = np.sqrt(

        mean_squared_error(

            y_true_hz,

            y_pred_hz,
        )
    )


    r2 = r2_score(

        y_true_hz,

        y_pred_hz,
    )


    print()

    print(
        name
    )


    print(
        f"  MAE  = "
        f"{mae:.6f} Hz"
    )


    print(
        f"  RMSE = "
        f"{rmse:.6f} Hz"
    )


    print(
        f"  R2   = "
        f"{r2:.6f}"
    )


    return (
        y_pred_hz,
        mae,
        rmse,
        r2,
    )


print()

print("=" * 120)

print(
    "EVALUACION FINAL"
)

print("=" * 120)


train_pred, train_mae, train_rmse, train_r2 = evaluate(

    "TRAIN",

    Theta_train,

    y_train_raw,
)


val_pred, val_mae, val_rmse, val_r2 = evaluate(

    "VALIDATION",

    Theta_val,

    y_val_raw,
)


test_pred, test_mae, test_rmse, test_r2 = evaluate(

    "TEST",

    Theta_test,

    y_test_raw,
)


# ============================================================
# 22. GUARDAR ECUACION
# ============================================================

equation_rows = []


for (
    term,
    beta,
    active,
) in zip(

    TERM_NAMES,
    final_beta_raw,
    final_active,
):


    equation_rows.append(
        {

            "Term":
                term,

            "Coefficient":
                beta,

            "Active":
                bool(
                    active
                ),

            "Contains_CT_or_TA":
                contains_ct_or_ta(
                    term
                ),
        }
    )


equation_df = pd.DataFrame(
    equation_rows
)


equation_df.to_csv(

    OUTPUT_DIR
    /
    "ecuacion_final_Ridge_STLSQ.csv",

    index=False,
)


# ============================================================
# 23. GUARDAR SCALERS
# ============================================================

np.savez(

    OUTPUT_DIR
    /
    "scalers_Ridge_STLSQ.npz",

    X_mean=
        scaler_X_final.mean_,

    X_scale=
        scaler_X_final.scale_,

    Theta_scale=
        theta_scales_final,

    F0_mean=
        scaler_y_final.mean_,

    F0_scale=
        scaler_y_final.scale_,
)


# ============================================================
# 24. RESUMEN
# ============================================================

print()

print("=" * 120)

print(
    "RESUMEN FINAL"
)

print("=" * 120)


print()

print(
    f"Alpha seleccionado: "
    f"{BEST_ALPHA}"
)


print(
    f"Threshold seleccionado: "
    f"{BEST_THRESHOLD:.2f}"
)


print(
    f"Numero total de terminos activos: "
    f"{int(np.sum(final_active[1:]))}"
)


print(
    f"Numero de terminos con CT/TA: "
    f"{len(final_gradient_terms)}"
)


print()

print(
    "Terminos con gradiente hacia CT/TA:"
)


for term in final_gradient_terms:

    print(
        f"  {term}"
    )


print()

print(
    f"TRAIN R2 = "
    f"{train_r2:.6f}"
)


print(
    f"VAL   R2 = "
    f"{val_r2:.6f}"
)


print(
    f"TEST  R2 = "
    f"{test_r2:.6f}"
)


print()

print(
    "Resultados guardados en:"
)


print(
    OUTPUT_DIR
)