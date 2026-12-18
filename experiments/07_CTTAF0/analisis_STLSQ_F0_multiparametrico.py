# ============================================================
# STLSQ MULTIPARAMETRICO:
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
# Encontrar una relacion dispersa entre F0 y:
#
# - CT
# - TA
# - variables observables
#
# para utilizar posteriormente la relacion como posible
# restriccion durante el entrenamiento de la red.
#
#
# IMPORTANTE:
#
# - Dataset total: 607
# - Train: 425
# - Validation: 91
# - Test: 91
#
# - Seleccion de threshold SOLO mediante CV dentro de TRAIN.
# - Validation y Test NO intervienen en la seleccion.
# - Todas las variables X se estandarizan.
# - F0 tambien se estandariza.
# - Los scalers se ajustan SOLO con train.
#
#
# LIBRERIA POLINOMIAL GRADO 2:
#
# 1
# términos lineales
# términos cuadrados
# interacciones de pares
#
# Con 8 variables:
#
# 1 + 8 + 8 + 28 = 45 términos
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


# Empezamos con el mismo rango que resulto informativo
# en el analisis F0 = f(CT, TA)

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
    / "resultados_STLSQ_F0_multiparametrico"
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


TARGET_COLUMN = "F0_Hz"


# Nombres cortos para que las ecuaciones sean legibles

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


# ============================================================
# 5. GENERAR NOMBRES DE TERMINOS
# ============================================================

def generate_term_names():

    names = ["1"]


    # --------------------------------------------------------
    # LINEALES
    # --------------------------------------------------------

    for name in SHORT_NAMES:

        names.append(
            f"z_{name}"
        )


    # --------------------------------------------------------
    # CUADRADOS
    # --------------------------------------------------------

    for name in SHORT_NAMES:

        names.append(
            f"z_{name}^2"
        )


    # --------------------------------------------------------
    # INTERACCIONES
    # --------------------------------------------------------

    for i, j in combinations(
        range(
            len(SHORT_NAMES)
        ),
        2,
    ):

        names.append(

            f"z_{SHORT_NAMES[i]}"
            f"*"
            f"z_{SHORT_NAMES[j]}"
        )


    return names


TERM_NAMES = generate_term_names()


print()

print(
    f"Numero total de terminos candidatos: "
    f"{len(TERM_NAMES)}"
)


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


# ------------------------------------------------------------
# COMPROBAR COLUMNAS
# ------------------------------------------------------------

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
        "Faltan columnas en el CSV:\n"
        +
        "\n".join(
            missing_columns
        )
    )


# ------------------------------------------------------------
# SPLIT
# ------------------------------------------------------------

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
    "STLSQ MULTIPARAMETRICO: F0 = f(CT, TA, FEATURES OBSERVABLES)"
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
    "Variables:"
)

for col in INPUT_COLUMNS:

    print(
        f"  - {col}"
    )


print()

print(
    "Thresholds:"
)

print(
    THRESHOLDS
)


# ============================================================
# 7. EXTRAER MATRICES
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
# 8. CONSTRUIR LIBRERIA POLINOMIAL
# ============================================================

def build_library(
    X_scaled,
):

    """

    X_scaled:
        [z_CT,
         z_TA,
         z_MFDR,
         z_OQ,
         z_SQ,
         z_ACFL,
         z_H1H2,
         z_SPL]

    Libreria:

        1
        términos lineales
        términos cuadrados
        interacciones de pares

    """

    n_samples = X_scaled.shape[0]

    n_features = X_scaled.shape[1]


    columns = []


    # --------------------------------------------------------
    # INTERCEPTO
    # --------------------------------------------------------

    columns.append(

        np.ones(
            n_samples
        )
    )


    # --------------------------------------------------------
    # LINEALES
    # --------------------------------------------------------

    for i in range(
        n_features
    ):

        columns.append(
            X_scaled[
                :,
                i
            ]
        )


    # --------------------------------------------------------
    # CUADRADOS
    # --------------------------------------------------------

    for i in range(
        n_features
    ):

        columns.append(

            X_scaled[
                :,
                i
            ] ** 2
        )


    # --------------------------------------------------------
    # INTERACCIONES
    # --------------------------------------------------------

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


    Theta = np.column_stack(
        columns
    )


    return Theta


# ============================================================
# 9. STLSQ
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
    # ITERACIONES
    # ========================================================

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
        # SI SOLO QUEDA INTERCEPTO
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
    # ACTIVOS FINALES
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
# 10. METRICAS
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
# 11. FUNCIONES AUXILIARES PARA ANALIZAR TERMINOS
# ============================================================

def contains_ct_or_ta(
    term_name,
):

    """

    Detecta si un termino contiene CT y/o TA.

    Estos son los terminos que posteriormente
    pueden generar gradiente respecto de las
    predicciones TA_hat y CT_hat.

    """

    if term_name == "1":

        return False


    contains_ct = (
        "z_CT"
        in term_name
    )


    contains_ta = (
        "z_TA"
        in term_name
    )


    return (
        contains_ct
        or
        contains_ta
    )


# ============================================================
# 12. CROSS VALIDATION
# ============================================================

kf = KFold(

    n_splits=N_SPLITS,

    shuffle=True,

    random_state=SEED,
)


threshold_rows = []

fold_rows = []


# Guardaremos frecuencia de selección

selection_counts = {

    threshold: {

        term: 0

        for term
        in TERM_NAMES[1:]
    }

    for threshold
    in THRESHOLDS
}


# ============================================================
# 13. LOOP DE THRESHOLDS
# ============================================================

for threshold in THRESHOLDS:


    print()

    print("=" * 120)

    print(
        f"THRESHOLD = {threshold:.2f}"
    )

    print("=" * 120)


    current_fold_rows = []


    # ========================================================
    # LOOP DE FOLDS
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
        # NORMALIZACION DE INPUTS
        #
        # SOLO TRAIN DEL FOLD
        # ====================================================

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


        # ====================================================
        # NORMALIZACION F0
        # ====================================================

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


        # ====================================================
        # LIBRERIA
        # ====================================================

        Theta_train = build_library(
            X_fold_train_z
        )


        Theta_val = build_library(
            X_fold_val_z
        )


        # ====================================================
        # STLSQ
        # ====================================================

        beta, active = stlsq(

            Theta_train,

            y_fold_train_z,

            threshold=
                threshold,

            max_iter=
                MAX_ITER_STLSQ,
        )


        # ====================================================
        # PREDICCION NORMALIZADA
        # ====================================================

        y_pred_z = (

            Theta_val
            @
            beta
        )


        # ====================================================
        # VOLVER A Hz
        # ====================================================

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


        # ====================================================
        # METRICAS
        # ====================================================

        (
            mae_hz,
            rmse_hz,
            r2,

        ) = calculate_metrics(

            y_fold_val_raw,

            y_pred_hz,
        )


        (
            mae_z,
            rmse_z,
            _,

        ) = calculate_metrics(

            y_fold_val_z,

            y_pred_z,
        )


        n_terms = int(

            np.sum(
                active[1:]
            )
        )


        # ----------------------------------------------------
        # TERMINOS QUE CONTIENEN CT/TA
        # ----------------------------------------------------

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


        # ====================================================
        # CONTAR FRECUENCIAS
        # ====================================================

        for i in range(
            1,
            len(TERM_NAMES)
        ):


            if active[i]:

                selection_counts[
                    threshold
                ][
                    TERM_NAMES[i]
                ] += 1


        # ====================================================
        # GUARDAR FOLD
        # ====================================================

        row = {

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

            "MAE_z":
                mae_z,

            "RMSE_z":
                rmse_z,

            "N_terms":
                n_terms,

            "N_CT_TA_terms":
                n_gradient_terms,
        }


        fold_rows.append(
            row
        )


        current_fold_rows.append(
            row
        )


        # ====================================================
        # PRINT
        # ====================================================

        print()

        print(
            f"Fold {fold_number}"
        )


        print(
            f"  R2      = {r2:.6f}"
        )


        print(
            f"  RMSE    = {rmse_hz:.6f} Hz"
        )


        print(
            f"  MAE     = {mae_hz:.6f} Hz"
        )


        print(
            f"  Terminos activos = {n_terms}"
        )


        print(
            f"  Terminos con CT/TA = "
            f"{n_gradient_terms}"
        )


        print()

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
                    f"{beta[i]:+.6f} "
                    f"* {TERM_NAMES[i]}"
                )


    # ========================================================
    # RESUMEN DEL THRESHOLD
    # ========================================================

    current_df = pd.DataFrame(
        current_fold_rows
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


    threshold_rows.append(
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

            "MeanActiveTerms":
                mean_terms,

            "Mean_CT_TA_terms":
                mean_gradient_terms,
        }
    )


    print()

    print("-" * 120)

    print(
        f"RESUMEN THRESHOLD {threshold:.2f}"
    )

    print("-" * 120)


    print(
        f"R2 medio              = "
        f"{mean_r2:.6f} +/- {std_r2:.6f}"
    )


    print(
        f"RMSE medio            = "
        f"{mean_rmse:.6f} Hz"
    )


    print(
        f"MAE medio             = "
        f"{mean_mae:.6f} Hz"
    )


    print(
        f"Terminos activos      = "
        f"{mean_terms:.2f}"
    )


    print(
        f"Terminos con CT/TA    = "
        f"{mean_gradient_terms:.2f}"
    )


# ============================================================
# 14. TABLA DE THRESHOLDS
# ============================================================

threshold_df = pd.DataFrame(
    threshold_rows
)


threshold_df.to_csv(

    OUTPUT_DIR
    /
    "comparacion_thresholds.csv",

    index=False,
)


print()

print("=" * 140)

print(
    "COMPARACION DE THRESHOLDS"
)

print("=" * 140)


print(

    threshold_df

    .to_string(
        index=False
    )
)


# ============================================================
# 15. FRECUENCIA GLOBAL DE TERMINOS
# ============================================================

global_counts = {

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


    for term in TERM_NAMES[1:]:


        global_counts[
            term
        ] += (

            selection_counts[
                threshold
            ][
                term
            ]
        )


frequency_rows = []


for term in TERM_NAMES[1:]:


    count = global_counts[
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

            "Contains_CT_or_TA":
                contains_ct_or_ta(
                    term
                ),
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

print("=" * 120)

print(
    "RANKING GLOBAL DE TERMINOS"
)

print("=" * 120)


print(

    frequency_df

    .to_string(
        index=False
    )
)


# ============================================================
# 16. RANKING SOLO TERMINOS CT / TA
# ============================================================

gradient_frequency_df = (

    frequency_df[

        frequency_df[
            "Contains_CT_or_TA"
        ]

    ]

    .copy()

    .reset_index(
        drop=True
    )
)


gradient_frequency_df.to_csv(

    OUTPUT_DIR
    /
    "frecuencia_terminos_CT_TA.csv",

    index=False,
)


print()

print("=" * 120)

print(
    "RANKING DE TERMINOS QUE CONTIENEN CT Y/O TA"
)

print("=" * 120)


print(

    gradient_frequency_df

    .to_string(
        index=False
    )
)


# ============================================================
# 17. SELECCION DEL THRESHOLD
#
# CRITERIO:
#
# 1) mayor R2 CV
# 2) menor numero de terminos
#
# ============================================================

best_row = (

    threshold_df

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

print("=" * 120)

print(
    "THRESHOLD SELECCIONADO"
)

print("=" * 120)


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
    f"Terminos medios = "
    f"{best_row['MeanActiveTerms']:.2f}"
)


print(
    f"Terminos CT/TA medios = "
    f"{best_row['Mean_CT_TA_terms']:.2f}"
)


# ============================================================
# 18. NORMALIZACION FINAL CON TRAIN 425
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


y_val_z = (

    scaler_y_final

    .transform(

        y_val_raw.reshape(
            -1,
            1,
        )
    )

    .ravel()
)


y_test_z = (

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
# 19. LIBRERIAS FINALES
# ============================================================

Theta_train = build_library(
    X_train_z
)


Theta_val = build_library(
    X_val_z
)


Theta_test = build_library(
    X_test_z
)


# ============================================================
# 20. AJUSTE FINAL
# ============================================================

final_beta, final_active = stlsq(

    Theta_train,

    y_train_z,

    threshold=
        BEST_THRESHOLD,

    max_iter=
        MAX_ITER_STLSQ,
)


# ============================================================
# 21. ECUACION FINAL
# ============================================================

print()

print("=" * 120)

print(
    "ECUACION FINAL - TRAIN 425"
)

print("=" * 120)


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
            f"{final_beta[i]:+.12f} "
            f"* {TERM_NAMES[i]}"
        )


# ============================================================
# 22. TERMINOS FINALES QUE AFECTAN CT/TA
# ============================================================

print()

print("=" * 120)

print(
    "TERMINOS ACTIVOS QUE CONTIENEN CT Y/O TA"
)

print("=" * 120)


final_gradient_terms = []


for i in range(
    1,
    len(
        TERM_NAMES
    )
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

            f"{final_beta[i]:+.12f} "
            f"* {TERM_NAMES[i]}"
        )


print()

print(
    f"Numero de terminos con gradiente TA/CT: "
    f"{len(final_gradient_terms)}"
)


# ============================================================
# 23. SCALERS
# ============================================================

print()

print("=" * 120)

print(
    "NORMALIZACION FINAL"
)

print("=" * 120)


for i, name in enumerate(
    SHORT_NAMES
):


    print(

        f"{name:8s} | "

        f"mean = "
        f"{scaler_X_final.mean_[i]:.12f} | "

        f"std = "
        f"{scaler_X_final.scale_[i]:.12f}"
    )


print()

print(

    f"F0       | "

    f"mean = "
    f"{scaler_y_final.mean_[0]:.12f} Hz | "

    f"std = "
    f"{scaler_y_final.scale_[0]:.12f} Hz"
)


# ============================================================
# 24. EVALUACION FINAL
# ============================================================

def evaluate(
    name,
    Theta,
    y_true_hz,
):


    y_pred_z = (

        Theta
        @
        final_beta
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
        y_pred_z,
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


(
    train_pred_hz,
    train_pred_z,
    train_mae,
    train_rmse,
    train_r2,

) = evaluate(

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

) = evaluate(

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

) = evaluate(

    "TEST",

    Theta_test,

    y_test_raw,
)


# ============================================================
# 25. GUARDAR ECUACION
# ============================================================

equation_rows = []


for (

    term,
    beta,
    active,

) in zip(

    TERM_NAMES,
    final_beta,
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
    "ecuacion_final_F0_multiparametrica.csv",

    index=False,
)


# ============================================================
# 26. GUARDAR SCALERS
# ============================================================

np.savez(

    OUTPUT_DIR
    /
    "scalers_F0_multiparametrico.npz",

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
# 27. GUARDAR FOLDS
# ============================================================

fold_df = pd.DataFrame(
    fold_rows
)


fold_df.to_csv(

    OUTPUT_DIR
    /
    "resultados_folds.csv",

    index=False,
)


# ============================================================
# 28. RESUMEN FINAL
# ============================================================

print()

print("=" * 120)

print(
    "RESUMEN FINAL"
)

print("=" * 120)


print()

print(
    f"Threshold seleccionado: "
    f"{BEST_THRESHOLD:.2f}"
)


print()

print(
    f"Numero total de terminos activos: "
    f"{int(np.sum(final_active[1:]))}"
)


print(
    f"Numero de terminos activos con CT/TA: "
    f"{len(final_gradient_terms)}"
)


print()

print(
    "Terminos que generan gradiente respecto de CT/TA:"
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