# ============================================================
# ANALISIS STLSQ: F0 = f(CT, TA)
#
# TODAS LAS VARIABLES ESTANDARIZADAS:
#
# z_F0 =
#     beta0
#     + beta1 * z_CT
#     + beta2 * z_TA
#     + beta3 * z_CT^2
#     + beta4 * z_TA^2
#     + beta5 * z_CT * z_TA
#
#
# PROTOCOLO:
#
# - Dataset total: 607 muestras
# - Train: 425
# - Validation: 91
# - Test: 91
#
# - STLSQ se ajusta SOLO dentro de train.
# - Se realiza 5-fold CV dentro de las 425 muestras.
# - CT, TA y F0 se estandarizan usando SOLO train de cada fold.
# - Validation y test NO intervienen en la seleccion del threshold.
#
# Thresholds:
#
# 0.50
# 0.75
# 1.00
# 1.25
# 1.50
# 1.75
# 2.00
#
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

MAX_ITER_STLSQ = 100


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
    / "resultados_STLSQ_F0_CT_TA_normalizado"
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
# 5. CARGAR DATASET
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

print("=" * 110)

print(
    "ANALISIS STLSQ NORMALIZADO: F0 = f(CT, TA)"
)

print("=" * 110)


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
    "Thresholds:"
)

print(
    THRESHOLDS
)


# ============================================================
# 6. EXTRAER VARIABLES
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
# TRAIN
# ------------------------------------------------------------

X_train_raw = X_all[
    train_idx
]


y_train_raw = y_all[
    train_idx
]


# ------------------------------------------------------------
# VALIDATION
# ------------------------------------------------------------

X_val_raw = X_all[
    val_idx
]


y_val_raw = y_all[
    val_idx
]


# ------------------------------------------------------------
# TEST
# ------------------------------------------------------------

X_test_raw = X_all[
    test_idx
]


y_test_raw = y_all[
    test_idx
]


# ============================================================
# 7. LIBRERIA POLINOMIAL
# ============================================================

def build_library(
    X_scaled,
):

    """
    X_scaled[:, 0] = z_CT
    X_scaled[:, 1] = z_TA
    """

    z_ct = (
        X_scaled[:, 0]
    )


    z_ta = (
        X_scaled[:, 1]
    )


    Theta = np.column_stack(
        [

            np.ones(
                len(X_scaled)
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

    El intercepto se conserva siempre.

    Los demas coeficientes se eliminan si:

        abs(beta) < threshold
    """


    # --------------------------------------------------------
    # AJUSTE INICIAL
    # --------------------------------------------------------

    coefficients = np.linalg.lstsq(

        Theta,
        y,
        rcond=None,

    )[0]


    previous_active = None


    # ========================================================
    # ITERACIONES STLSQ
    # ========================================================

    for _ in range(
        max_iter
    ):


        # ----------------------------------------------------
        # DETERMINAR TERMINOS ACTIVOS
        # ----------------------------------------------------

        active = (

            np.abs(
                coefficients
            )

            >=

            threshold
        )


        # Intercepto siempre activo

        active[0] = True


        # ----------------------------------------------------
        # CONVERGENCIA
        # ----------------------------------------------------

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


        # ----------------------------------------------------
        # SOLO INTERCEPTO
        # ----------------------------------------------------

        if np.sum(
            active
        ) == 1:

            coefficients[:] = 0.0

            coefficients[0] = np.mean(
                y
            )

            break


        # ----------------------------------------------------
        # REAJUSTE
        # ----------------------------------------------------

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


    # --------------------------------------------------------
    # ACTIVE FINAL
    # --------------------------------------------------------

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
# 9. METRICAS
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
# 10. VALIDACION CRUZADA
# ============================================================

kf = KFold(

    n_splits=N_SPLITS,

    shuffle=True,

    random_state=SEED,
)


all_threshold_results = []

selection_frequency = {}

all_fold_results = []


# ============================================================
# 11. LOOP DE THRESHOLDS
# ============================================================

for threshold in THRESHOLDS:


    print()

    print("=" * 110)

    print(
        f"THRESHOLD STLSQ = {threshold:.2f}"
    )

    print("=" * 110)


    fold_metrics = []


    term_counts = {

        term: 0

        for term
        in TERM_NAMES
    }


    # ========================================================
    # 5-FOLD CV
    # ========================================================

    for fold_number, (
        fold_train_idx,
        fold_val_idx,

    ) in enumerate(

        kf.split(
            X_train_raw
        ),

        start=1,
    ):


        # ====================================================
        # DATOS DEL FOLD
        # ====================================================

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


        # ====================================================
        # NORMALIZAR CT Y TA
        #
        # SOLO usando train del fold
        # ====================================================

        scaler_X = StandardScaler()


        X_fold_train_scaled = (

            scaler_X
            .fit_transform(
                X_fold_train_raw
            )
        )


        X_fold_val_scaled = (

            scaler_X
            .transform(
                X_fold_val_raw
            )
        )


        # ====================================================
        # NORMALIZAR F0
        #
        # SOLO usando train del fold
        # ====================================================

        scaler_y = StandardScaler()


        y_fold_train_scaled = (

            scaler_y
            .fit_transform(

                y_fold_train_raw.reshape(
                    -1,
                    1,
                )
            )

            .ravel()
        )


        y_fold_val_scaled = (

            scaler_y
            .transform(

                y_fold_val_raw.reshape(
                    -1,
                    1,
                )
            )

            .ravel()
        )


        # ====================================================
        # LIBRERIA
        # ====================================================

        Theta_train = build_library(

            X_fold_train_scaled
        )


        Theta_val = build_library(

            X_fold_val_scaled
        )


        # ====================================================
        # STLSQ
        # ====================================================

        coefficients, active = stlsq(

            Theta_train,

            y_fold_train_scaled,

            threshold=
                threshold,

            max_iter=
                MAX_ITER_STLSQ,
        )


        # ====================================================
        # PREDICCION NORMALIZADA
        # ====================================================

        y_pred_scaled = (

            Theta_val
            @
            coefficients
        )


        # ====================================================
        # VOLVER A Hz
        # ====================================================

        y_pred_hz = (

            scaler_y
            .inverse_transform(

                y_pred_scaled.reshape(
                    -1,
                    1,
                )
            )

            .ravel()
        )


        # ====================================================
        # METRICAS EN Hz
        # ====================================================

        (
            mae,
            rmse,
            r2,

        ) = calculate_metrics(

            y_fold_val_raw,

            y_pred_hz,
        )


        # ====================================================
        # METRICAS NORMALIZADAS
        # ====================================================

        (
            mae_z,
            rmse_z,
            r2_z,

        ) = calculate_metrics(

            y_fold_val_scaled,

            y_pred_scaled,
        )


        n_terms = int(

            np.sum(
                active[1:]
            )
        )


        fold_metrics.append(
            {
                "Fold":
                    fold_number,

                "Threshold":
                    threshold,

                "MAE_Hz":
                    mae,

                "RMSE_Hz":
                    rmse,

                "R2":
                    r2,

                "MAE_z":
                    mae_z,

                "RMSE_z":
                    rmse_z,

                "N_terms":
                    n_terms,
            }
        )


        all_fold_results.append(
            {
                "Threshold":
                    threshold,

                "Fold":
                    fold_number,

                "MAE_Hz":
                    mae,

                "RMSE_Hz":
                    rmse,

                "R2":
                    r2,

                "MAE_z":
                    mae_z,

                "RMSE_z":
                    rmse_z,

                "N_terms":
                    n_terms,
            }
        )


        # ====================================================
        # CONTAR TERMINOS ACTIVOS
        # ====================================================

        for (
            term_name,
            is_active,

        ) in zip(

            TERM_NAMES,
            active,

        ):

            if is_active:

                term_counts[
                    term_name
                ] += 1


        # ====================================================
        # PRINT FOLD
        # ====================================================

        print()

        print(
            f"Fold {fold_number}"
        )


        print(
            f"  R2      = "
            f"{r2:.6f}"
        )


        print(
            f"  RMSE    = "
            f"{rmse:.6f} Hz"
        )


        print(
            f"  MAE     = "
            f"{mae:.6f} Hz"
        )


        print(
            f"  RMSE z  = "
            f"{rmse_z:.6f}"
        )


        print(
            f"  Terminos activos = "
            f"{n_terms}"
        )


        print(
            "  Ecuacion:"
        )


        for i in range(
            len(
                TERM_NAMES
            )
        ):

            if active[i]:

                print(

                    f"    "
                    f"{coefficients[i]:+.6f} "
                    f"* {TERM_NAMES[i]}"
                )


    # ========================================================
    # RESUMEN DEL THRESHOLD
    # ========================================================

    fold_df = pd.DataFrame(
        fold_metrics
    )


    mean_r2 = (
        fold_df[
            "R2"
        ]
        .mean()
    )


    std_r2 = (
        fold_df[
            "R2"
        ]
        .std()
    )


    mean_rmse = (
        fold_df[
            "RMSE_Hz"
        ]
        .mean()
    )


    mean_mae = (
        fold_df[
            "MAE_Hz"
        ]
        .mean()
    )


    mean_rmse_z = (
        fold_df[
            "RMSE_z"
        ]
        .mean()
    )


    mean_terms = (
        fold_df[
            "N_terms"
        ]
        .mean()
    )


    print()

    print("-" * 110)

    print(
        f"RESUMEN THRESHOLD {threshold:.2f}"
    )

    print("-" * 110)


    print(
        f"R2 medio     = "
        f"{mean_r2:.6f} "
        f"+/- "
        f"{std_r2:.6f}"
    )


    print(
        f"RMSE medio   = "
        f"{mean_rmse:.6f} Hz"
    )


    print(
        f"MAE medio    = "
        f"{mean_mae:.6f} Hz"
    )


    print(
        f"RMSE z medio = "
        f"{mean_rmse_z:.6f}"
    )


    print(
        f"Terminos medios = "
        f"{mean_terms:.2f}"
    )


    print()

    print(
        "Frecuencia de seleccion:"
    )


    for term_name in TERM_NAMES[1:]:


        count = term_counts[
            term_name
        ]


        frequency = (

            count
            /
            N_SPLITS
            *
            100.0
        )


        print(

            f"  "
            f"{term_name:12s} : "

            f"{count}/{N_SPLITS} "

            f"({frequency:.1f}%)"
        )


    # ========================================================
    # GUARDAR
    # ========================================================

    selection_frequency[
        threshold
    ] = term_counts


    all_threshold_results.append(
        {
            "Threshold":
                threshold,

            "CV_R2_mean":
                mean_r2,

            "CV_R2_std":
                std_r2,

            "CV_RMSE_Hz_mean":
                mean_rmse,

            "CV_MAE_Hz_mean":
                mean_mae,

            "CV_RMSE_z_mean":
                mean_rmse_z,

            "MeanActiveTerms":
                mean_terms,
        }
    )


# ============================================================
# 12. GUARDAR RESULTADOS DE TODOS LOS FOLDS
# ============================================================

all_fold_results_df = pd.DataFrame(
    all_fold_results
)


all_fold_results_df.to_csv(

    OUTPUT_DIR
    /
    "resultados_folds.csv",

    index=False,
)


# ============================================================
# 13. TABLA DE THRESHOLDS
# ============================================================

threshold_results_df = pd.DataFrame(

    all_threshold_results
)


threshold_results_df.to_csv(

    OUTPUT_DIR
    /
    "comparacion_thresholds.csv",

    index=False,
)


print()

print("=" * 125)

print(
    "COMPARACION DE THRESHOLDS"
)

print("=" * 125)


print(

    threshold_results_df

    .to_string(
        index=False
    )
)


# ============================================================
# 14. FRECUENCIA GLOBAL DE TERMINOS
# ============================================================

global_term_counts = {

    term: 0

    for term
    in TERM_NAMES[1:]
}


total_models = (

    len(
        THRESHOLDS
    )

    *
    N_SPLITS
)


for threshold in THRESHOLDS:


    counts = selection_frequency[
        threshold
    ]


    for term in TERM_NAMES[1:]:


        global_term_counts[
            term
        ] += counts[
            term
        ]


frequency_rows = []


for term in TERM_NAMES[1:]:


    count = global_term_counts[
        term
    ]


    percentage = (

        count
        /
        total_models
        *
        100.0
    )


    frequency_rows.append(
        {
            "Term":
                term,

            "Selections":
                count,

            "TotalModels":
                total_models,

            "FrequencyPercent":
                percentage,
        }
    )


frequency_df = pd.DataFrame(

    frequency_rows
)


frequency_df = (

    frequency_df

    .sort_values(

        by=
            "FrequencyPercent",

        ascending=False,
    )

    .reset_index(
        drop=True
    )
)


frequency_df.to_csv(

    OUTPUT_DIR
    /
    "frecuencia_global_terminos.csv",

    index=False,
)


print()

print("=" * 100)

print(
    "FRECUENCIA GLOBAL DE TERMINOS"
)

print("=" * 100)


print(

    frequency_df

    .to_string(
        index=False
    )
)


# ============================================================
# 15. RANKING DE TERMINOS
# ============================================================

print()

print("=" * 100)

print(
    "RANKING DE ESTABILIDAD"
)

print("=" * 100)


for position, row in frequency_df.iterrows():


    print(

        f"{position + 1}. "

        f"{row['Term']:12s} -> "

        f"{row['FrequencyPercent']:.2f}%"
    )


# ============================================================
# 16. SELECCION DEL THRESHOLD
#
# Criterio:
#
# 1) Mayor R2 medio en CV
# 2) En empate, menor numero de terminos
#
# TEST NO PARTICIPA
# ============================================================

best_row = (

    threshold_results_df

    .sort_values(

        by=[
            "CV_R2_mean",
            "MeanActiveTerms",
        ],

        ascending=[
            False,
            True,
        ],
    )

    .iloc[0]
)


BEST_THRESHOLD = float(

    best_row[
        "Threshold"
    ]
)


print()

print("=" * 100)

print(
    "THRESHOLD SELECCIONADO"
)

print("=" * 100)


print(
    f"Threshold = "
    f"{BEST_THRESHOLD:.2f}"
)


print(
    f"CV R2 medio = "
    f"{best_row['CV_R2_mean']:.6f}"
)


print(
    f"CV RMSE = "
    f"{best_row['CV_RMSE_Hz_mean']:.6f} Hz"
)


print(
    f"Numero medio de terminos = "
    f"{best_row['MeanActiveTerms']:.2f}"
)


# ============================================================
# 17. NORMALIZACION FINAL
#
# SOLO CON LAS 425 MUESTRAS TRAIN
# ============================================================

scaler_X_final = StandardScaler()


X_train_scaled = (

    scaler_X_final

    .fit_transform(
        X_train_raw
    )
)


X_val_scaled = (

    scaler_X_final

    .transform(
        X_val_raw
    )
)


X_test_scaled = (

    scaler_X_final

    .transform(
        X_test_raw
    )
)


# ============================================================
# F0
# ============================================================

scaler_y_final = StandardScaler()


y_train_scaled = (

    scaler_y_final

    .fit_transform(

        y_train_raw.reshape(
            -1,
            1,
        )
    )

    .ravel()
)


y_val_scaled = (

    scaler_y_final

    .transform(

        y_val_raw.reshape(
            -1,
            1,
        )
    )

    .ravel()
)


y_test_scaled = (

    scaler_y_final

    .transform(

        y_test_raw.reshape(
            -1,
            1,
        )
    )

    .ravel()
)


# ============================================================
# 18. LIBRERIAS FINALES
# ============================================================

Theta_train = build_library(
    X_train_scaled
)


Theta_val = build_library(
    X_val_scaled
)


Theta_test = build_library(
    X_test_scaled
)


# ============================================================
# 19. AJUSTE FINAL CON TRAIN 425
# ============================================================

final_coefficients, final_active = stlsq(

    Theta_train,

    y_train_scaled,

    threshold=
        BEST_THRESHOLD,

    max_iter=
        MAX_ITER_STLSQ,
)


# ============================================================
# 20. ECUACION FINAL NORMALIZADA
# ============================================================

print()

print("=" * 100)

print(
    "ECUACION FINAL - TRAIN 425"
)

print("=" * 100)


print()

print(
    "z_F0 ="
)


for i in range(
    len(
        TERM_NAMES
    )
):


    if final_active[i]:


        print(

            f"    "
            f"{final_coefficients[i]:+.12f} "
            f"* {TERM_NAMES[i]}"
        )


# ============================================================
# 21. PARAMETROS DE NORMALIZACION
# ============================================================

print()

print("=" * 100)

print(
    "NORMALIZACION FINAL"
)

print("=" * 100)


print()

print(
    "CT"
)


print(
    f"  mean = "
    f"{scaler_X_final.mean_[0]:.12f}"
)


print(
    f"  std  = "
    f"{scaler_X_final.scale_[0]:.12f}"
)


print()

print(
    "TA"
)


print(
    f"  mean = "
    f"{scaler_X_final.mean_[1]:.12f}"
)


print(
    f"  std  = "
    f"{scaler_X_final.scale_[1]:.12f}"
)


print()

print(
    "F0"
)


print(
    f"  mean = "
    f"{scaler_y_final.mean_[0]:.12f} Hz"
)


print(
    f"  std  = "
    f"{scaler_y_final.scale_[0]:.12f} Hz"
)


# ============================================================
# 22. FUNCION DE EVALUACION FINAL
# ============================================================

def evaluate_final_split(
    name,
    Theta,
    y_true_hz,
):


    # --------------------------------------------------------
    # Prediccion normalizada
    # --------------------------------------------------------

    y_pred_scaled = (

        Theta
        @
        final_coefficients
    )


    # --------------------------------------------------------
    # Volver a Hz
    # --------------------------------------------------------

    y_pred_hz = (

        scaler_y_final

        .inverse_transform(

            y_pred_scaled.reshape(
                -1,
                1,
            )
        )

        .ravel()
    )


    # --------------------------------------------------------
    # Metricas
    # --------------------------------------------------------

    (
        mae,
        rmse,
        r2,

    ) = calculate_metrics(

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
        y_pred_scaled,
        mae,
        rmse,
        r2,
    )


# ============================================================
# 23. EVALUACION FINAL
# ============================================================

print()

print("=" * 100)

print(
    "EVALUACION FINAL"
)

print("=" * 100)


(
    train_pred_hz,
    train_pred_z,
    train_mae,
    train_rmse,
    train_r2,

) = evaluate_final_split(

    "TRAIN",

    Theta_train,

    y_train_raw,
)


(
    val_pred_hz,
    val_pred_z,
    val_mae,
    val_rmse,
    val_r2,

) = evaluate_final_split(

    "VALIDATION",

    Theta_val,

    y_val_raw,
)


(
    test_pred_hz,
    test_pred_z,
    test_mae,
    test_rmse,
    test_r2,

) = evaluate_final_split(

    "TEST",

    Theta_test,

    y_test_raw,
)


# ============================================================
# 24. GUARDAR ECUACION FINAL
# ============================================================

equation_rows = []


for (

    term_name,
    coefficient,
    active,

) in zip(

    TERM_NAMES,

    final_coefficients,

    final_active,

):


    equation_rows.append(
        {

            "Term":
                term_name,

            "Coefficient":
                coefficient,

            "Active":
                bool(
                    active
                ),
        }
    )


equation_df = pd.DataFrame(
    equation_rows
)


equation_df.to_csv(

    OUTPUT_DIR
    /
    "ecuacion_final_F0_CT_TA_normalizada.csv",

    index=False,
)


# ============================================================
# 25. GUARDAR PREDICCIONES TEST
# ============================================================

test_predictions_df = pd.DataFrame(
    {

        "DatasetIndex":
            test_idx,

        "F0_real_Hz":
            y_test_raw,

        "F0_pred_Hz":
            test_pred_hz,

        "F0_real_z":
            y_test_scaled,

        "F0_pred_z":
            test_pred_z,

        "CT":
            X_test_raw[:, 0],

        "TA":
            X_test_raw[:, 1],
    }
)


if (
    "OriginalIndex"
    in df.columns
):


    test_predictions_df.insert(

        1,

        "OriginalIndex",

        df.iloc[
            test_idx
        ][
            "OriginalIndex"
        ].to_numpy()
    )


test_predictions_df.to_csv(

    OUTPUT_DIR
    /
    "predicciones_test_F0.csv",

    index=False,
)


# ============================================================
# 26. GUARDAR SCALERS
# ============================================================

np.savez(

    OUTPUT_DIR
    /
    "scalers_F0_CT_TA.npz",

    X_mean=
        scaler_X_final.mean_,

    X_scale=
        scaler_X_final.scale_,

    F0_mean=
        scaler_y_final.mean_,

    F0_scale=
        scaler_y_final.scale_,
)


# ============================================================
# 27. RESUMEN FINAL
# ============================================================

print()

print("=" * 110)

print(
    "RESUMEN FINAL"
)

print("=" * 110)


print()

print(
    f"Threshold seleccionado: "
    f"{BEST_THRESHOLD:.2f}"
)


print()

print(
    "Ranking global de estabilidad:"
)


for position, row in frequency_df.iterrows():


    print(

        f"  {position + 1}. "

        f"{row['Term']:12s} -> "

        f"{row['FrequencyPercent']:.2f}%"
    )


print()

print(
    "Terminos de la ecuacion final:"
)


for i in range(
    1,
    len(
        TERM_NAMES
    )
):


    if final_active[i]:

        print(

            f"  {TERM_NAMES[i]:12s} "

            f"beta = "
            f"{final_coefficients[i]:+.6f}"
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