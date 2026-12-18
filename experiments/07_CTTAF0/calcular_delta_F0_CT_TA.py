# ============================================================
# CALCULO DE DELTA PARA LA RELACION:
#
#           F0 = f(CT, TA)
#
# OBJETIVO:
# Estimar el error normal de la relacion mediante predicciones
# out-of-fold dentro de las 425 muestras de TRAIN.
#
# Luego calcular:
# P50, P75, P80, P90 y P95
#
# Tanto en:
# - z_F0
# - Hz
#
# IMPORTANTE:
# Validation y Test NO participan en este procedimiento.
# ============================================================


# ============================================================
# 1. IMPORTS
# ============================================================

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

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

STLSQ_THRESHOLD = 0.05

MAX_ITER_STLSQ = 100


PERCENTILES = [
    50,
    75,
    80,
    90,
    95,
]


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


BASE_DIR = (
    Path(__file__).resolve().parent
)


SPLIT_PATH = (
    BASE_DIR.parent
    / "05_relaciones_entre_parametros"
    / "resultados_analisis_fisiologico"
    / "split_607"
    / "split_indices_607.npz"
)


OUTPUT_DIR = (
    BASE_DIR
    / "resultados_delta_F0_CT_TA"
)


OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# 4. COLUMNAS
# ============================================================

INPUT_COLUMNS = [
    "CT",
    "TA",
]


TARGET_COLUMN = "F0_Hz"


TERM_NAMES = [
    "1",
    "z_CT",
    "z_TA",
    "z_CT^2",
    "z_TA^2",
    "z_CT*z_TA",
]


# ============================================================
# 5. CARGAR DATASET Y SPLIT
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

print("=" * 100)

print(
    "CALCULO DE DELTA PARA F0 = f(CT, TA)"
)

print("=" * 100)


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
    f"Threshold STLSQ fijo: "
    f"{STLSQ_THRESHOLD}"
)


# ============================================================
# 6. EXTRAER DATOS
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


# ------------------------------------------------------------
# SOLO TRAIN
# ------------------------------------------------------------

X_train_raw = X_all[
    train_idx
]


y_train_raw = y_all[
    train_idx
]


print()

print(
    f"Muestras usadas para calcular delta: "
    f"{len(y_train_raw)}"
)


# ============================================================
# 7. LIBRERIA POLINOMIAL
# ============================================================

def build_library(
    X_scaled,
):

    """

    X_scaled[:, 0] = z_CT
    X_scaled[:, 1] = z_TA

    Retorna:

    [1,
     z_CT,
     z_TA,
     z_CT^2,
     z_TA^2,
     z_CT*z_TA]

    """

    z_ct = X_scaled[
        :,
        0
    ]


    z_ta = X_scaled[
        :,
        1
    ]


    Theta = np.column_stack(
        [

            np.ones(
                len(
                    X_scaled
                )
            ),

            z_ct,

            z_ta,

            z_ct ** 2,

            z_ta ** 2,

            z_ct * z_ta,
        ]
    )


    return Theta


# ============================================================
# 8. STLSQ
# ============================================================

def stlsq(
    Theta,
    y,
    threshold,
    max_iter=100,
):

    """

    Sequentially Thresholded Least Squares.

    El intercepto se mantiene siempre.

    """

    coefficients = np.linalg.lstsq(

        Theta,
        y,
        rcond=None,

    )[0]


    previous_active = None


    for _ in range(
        max_iter
    ):


        active = (

            np.abs(
                coefficients
            )

            >=

            threshold
        )


        # Intercepto siempre activo

        active[0] = True


        # Convergencia

        if (
            previous_active
            is not None

            and

            np.array_equal(
                active,
                previous_active
            )
        ):

            break


        previous_active = (
            active.copy()
        )


        # Si solo queda el intercepto

        if np.sum(
            active
        ) == 1:

            coefficients[:] = 0.0

            coefficients[0] = np.mean(
                y
            )

            break


        # Reajuste utilizando solo terminos activos

        new_coefficients = np.zeros_like(
            coefficients
        )


        new_coefficients[
            active
        ] = np.linalg.lstsq(

            Theta[
                :,
                active
            ],

            y,

            rcond=None,

        )[0]


        coefficients = (
            new_coefficients
        )


    final_active = (

        np.abs(
            coefficients
        )

        >=

        threshold
    )


    final_active[0] = True


    return (
        coefficients,
        final_active,
    )


# ============================================================
# 9. ARRAYS PARA PREDICCIONES OUT-OF-FOLD
# ============================================================

n_train = len(
    y_train_raw
)


oof_pred_hz = np.zeros(
    n_train,
    dtype=float,
)


oof_pred_z = np.zeros(
    n_train,
    dtype=float,
)


oof_true_z = np.zeros(
    n_train,
    dtype=float,
)


# Para guardar a que fold pertenece cada muestra

oof_fold = np.zeros(
    n_train,
    dtype=int,
)


# ============================================================
# 10. 5-FOLD CROSS-VALIDATION
# ============================================================

kf = KFold(

    n_splits=N_SPLITS,

    shuffle=True,

    random_state=SEED,
)


fold_rows = []


for fold_number, (
    idx_fit,
    idx_oof,

) in enumerate(

    kf.split(
        X_train_raw
    ),

    start=1,
):


    print()

    print("=" * 100)

    print(
        f"FOLD {fold_number}"
    )

    print("=" * 100)


    # ========================================================
    # DATOS
    # ========================================================

    X_fit_raw = X_train_raw[
        idx_fit
    ]


    X_oof_raw = X_train_raw[
        idx_oof
    ]


    y_fit_raw = y_train_raw[
        idx_fit
    ]


    y_oof_raw = y_train_raw[
        idx_oof
    ]


    # ========================================================
    # NORMALIZACION CT / TA
    #
    # SOLO TRAIN DEL FOLD
    # ========================================================

    scaler_X = StandardScaler()


    X_fit_z = (

        scaler_X

        .fit_transform(
            X_fit_raw
        )
    )


    X_oof_z = (

        scaler_X

        .transform(
            X_oof_raw
        )
    )


    # ========================================================
    # NORMALIZACION F0
    #
    # SOLO TRAIN DEL FOLD
    # ========================================================

    scaler_y = StandardScaler()


    y_fit_z = (

        scaler_y

        .fit_transform(

            y_fit_raw.reshape(
                -1,
                1,
            )
        )

        .ravel()
    )


    y_oof_z = (

        scaler_y

        .transform(

            y_oof_raw.reshape(
                -1,
                1,
            )
        )

        .ravel()
    )


    # ========================================================
    # CONSTRUIR LIBRERIAS
    # ========================================================

    Theta_fit = build_library(
        X_fit_z
    )


    Theta_oof = build_library(
        X_oof_z
    )


    # ========================================================
    # AJUSTE STLSQ
    # ========================================================

    beta, active = stlsq(

        Theta_fit,

        y_fit_z,

        threshold=
            STLSQ_THRESHOLD,

        max_iter=
            MAX_ITER_STLSQ,
    )


    # ========================================================
    # PREDICCION OOF EN ESCALA NORMALIZADA
    # ========================================================

    y_pred_oof_z = (

        Theta_oof
        @
        beta
    )


    # ========================================================
    # DESNORMALIZAR A Hz
    # ========================================================

    y_pred_oof_hz = (

        scaler_y

        .inverse_transform(

            y_pred_oof_z.reshape(
                -1,
                1,
            )
        )

        .ravel()
    )


    # ========================================================
    # GUARDAR PREDICCIONES
    # ========================================================

    oof_pred_z[
        idx_oof
    ] = y_pred_oof_z


    oof_true_z[
        idx_oof
    ] = y_oof_z


    oof_pred_hz[
        idx_oof
    ] = y_pred_oof_hz


    oof_fold[
        idx_oof
    ] = fold_number


    # ========================================================
    # METRICAS DEL FOLD EN Hz
    # ========================================================

    mae_hz = mean_absolute_error(

        y_oof_raw,

        y_pred_oof_hz,
    )


    rmse_hz = np.sqrt(

        mean_squared_error(

            y_oof_raw,

            y_pred_oof_hz,
        )
    )


    r2 = r2_score(

        y_oof_raw,

        y_pred_oof_hz,
    )


    # ========================================================
    # METRICAS EN z
    # ========================================================

    mae_z = mean_absolute_error(

        y_oof_z,

        y_pred_oof_z,
    )


    rmse_z = np.sqrt(

        mean_squared_error(

            y_oof_z,

            y_pred_oof_z,
        )
    )


    n_terms = int(

        np.sum(
            active[1:]
        )
    )


    print(
        f"R2      = {r2:.6f}"
    )


    print(
        f"MAE     = {mae_hz:.6f} Hz"
    )


    print(
        f"RMSE    = {rmse_hz:.6f} Hz"
    )


    print(
        f"MAE z   = {mae_z:.6f}"
    )


    print(
        f"RMSE z  = {rmse_z:.6f}"
    )


    print(
        f"Terminos activos = {n_terms}"
    )


    print()

    print(
        "Ecuacion del fold:"
    )


    for (
        term_name,
        coefficient,
        is_active,

    ) in zip(

        TERM_NAMES,
        beta,
        active,

    ):


        if is_active:

            print(

                f"  "
                f"{coefficient:+.6f} "
                f"* {term_name}"
            )


    fold_rows.append(
        {

            "Fold":
                fold_number,

            "R2":
                r2,

            "MAE_Hz":
                mae_hz,

            "RMSE_Hz":
                rmse_hz,

            "MAE_z":
                mae_z,

            "RMSE_z":
                rmse_z,

            "N_terms":
                n_terms,
        }
    )


# ============================================================
# 11. ERRORES ABSOLUTOS OOF
# ============================================================

errors_z = np.abs(

    oof_true_z
    -
    oof_pred_z
)


errors_hz = np.abs(

    y_train_raw
    -
    oof_pred_hz
)


# ============================================================
# 12. METRICAS GLOBALES OOF
# ============================================================

oof_mae_hz = mean_absolute_error(

    y_train_raw,

    oof_pred_hz,
)


oof_rmse_hz = np.sqrt(

    mean_squared_error(

        y_train_raw,

        oof_pred_hz,
    )
)


oof_r2 = r2_score(

    y_train_raw,

    oof_pred_hz,
)


oof_mae_z = np.mean(
    errors_z
)


oof_rmse_z = np.sqrt(

    np.mean(
        errors_z ** 2
    )
)


print()

print("=" * 100)

print(
    "METRICAS GLOBALES OUT-OF-FOLD"
)

print("=" * 100)


print(
    f"MAE      = {oof_mae_hz:.6f} Hz"
)


print(
    f"RMSE     = {oof_rmse_hz:.6f} Hz"
)


print(
    f"R2       = {oof_r2:.6f}"
)


print(
    f"MAE z    = {oof_mae_z:.6f}"
)


print(
    f"RMSE z   = {oof_rmse_z:.6f}"
)


# ============================================================
# 13. CALCULAR PERCENTILES
# ============================================================

percentile_rows = []


print()

print("=" * 100)

print(
    "PERCENTILES DEL ERROR ABSOLUTO OOF"
)

print("=" * 100)


print()

print(
    f"{'Percentil':<12}"
    f"{'Delta z':<20}"
    f"{'Delta Hz':<20}"
)


print("-" * 52)


for p in PERCENTILES:


    delta_z = np.percentile(

        errors_z,

        p,
    )


    delta_hz = np.percentile(

        errors_hz,

        p,
    )


    print(

        f"P{p:<10}"
        f"{delta_z:<20.6f}"
        f"{delta_hz:<20.6f}"
    )


    percentile_rows.append(
        {

            "Percentile":
                p,

            "Delta_z":
                delta_z,

            "Delta_Hz":
                delta_hz,
        }
    )


# ============================================================
# 14. GUARDAR PREDICCIONES OOF
# ============================================================

oof_df = pd.DataFrame(
    {

        "TrainPosition":
            np.arange(
                n_train
            ),

        "DatasetIndex":
            train_idx,

        "Fold":
            oof_fold,

        "CT":
            X_train_raw[
                :,
                0
            ],

        "TA":
            X_train_raw[
                :,
                1
            ],

        "F0_real_Hz":
            y_train_raw,

        "F0_pred_OOF_Hz":
            oof_pred_hz,

        "AbsError_Hz":
            errors_hz,

        "F0_real_z":
            oof_true_z,

        "F0_pred_OOF_z":
            oof_pred_z,

        "AbsError_z":
            errors_z,
    }
)


# OriginalIndex si existe

if (
    "OriginalIndex"
    in df.columns
):


    oof_df.insert(

        2,

        "OriginalIndex",

        df.iloc[
            train_idx
        ][
            "OriginalIndex"
        ].to_numpy()
    )


oof_df.to_csv(

    OUTPUT_DIR
    /
    "predicciones_OOF_F0_CT_TA.csv",

    index=False,
)


# ============================================================
# 15. GUARDAR PERCENTILES
# ============================================================

percentiles_df = pd.DataFrame(

    percentile_rows
)


percentiles_df.to_csv(

    OUTPUT_DIR
    /
    "deltas_F0_CT_TA.csv",

    index=False,
)


# ============================================================
# 16. GUARDAR METRICAS POR FOLD
# ============================================================

fold_df = pd.DataFrame(

    fold_rows
)


fold_df.to_csv(

    OUTPUT_DIR
    /
    "metricas_folds_F0_CT_TA.csv",

    index=False,
)


# ============================================================
# 17. RESUMEN FINAL
# ============================================================

print()

print("=" * 100)

print(
    "RESUMEN FINAL"
)

print("=" * 100)


print(
    f"Threshold STLSQ: "
    f"{STLSQ_THRESHOLD}"
)


print(
    f"Numero de muestras OOF: "
    f"{len(errors_z)}"
)


print()


for row in percentile_rows:


    print(

        f"P{row['Percentile']}: "

        f"delta_z = "
        f"{row['Delta_z']:.6f} | "

        f"delta_Hz = "
        f"{row['Delta_Hz']:.3f} Hz"
    )


print()

print(
    "Resultados guardados en:"
)


print(
    OUTPUT_DIR
)