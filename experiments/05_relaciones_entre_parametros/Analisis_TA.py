"""
Analisis biomecanico univariado para TA.

Objetivo:
- Buscar variables biomecanicas del TBCM relacionadas con TA.
- Calcular Pearson y Spearman sobre las 516 muestras de development.
- Evaluar relaciones lineales y cuadraticas mediante 5-fold cross-validation.
- NO utilizar las 91 muestras de test durante esta etapa.

Dataset:
- dataset_features_1000_final.csv -> 607 muestras finales.
- dataset_sintetico_1000_completo.csv -> dataset original completo.

El alineamiento se realiza mediante OriginalIndex.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scipy.stats import pearsonr, spearmanr

from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures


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
    / "rama1_biomecanica_TA_607"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# TARGET
# ============================================================

TARGET = "TA"


# ============================================================
# VARIABLES BIOMECANICAS A ANALIZAR
# ============================================================

BIOMECH_VARIABLES = [

    # Area glotica
    "Ag_mean_cm2",
    "Ag_std_cm2",
    "Ag_min_cm2",
    "Ag_max_cm2",

    # Flujo glotico
    "Ug_mean_m3s",
    "Ug_min_m3s",
    "Ug_max_m3s",

    # Presion
    "Psub_mean_Pa",
    "Pout_rms_Pa",

    # Variables biomecanicas directas
    "StrainVF",
    "GlotticAngle",

    # Indicador de vibracion
    "Ag_CV_percent",
]


# ============================================================
# CROSS-VALIDATION
# ============================================================

N_SPLITS = 5
RANDOM_STATE = 42


# ============================================================
# FUNCIONES AUXILIARES
# ============================================================

def safe_pearson(x, y):

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    mask = (
        np.isfinite(x)
        & np.isfinite(y)
    )

    x = x[mask]
    y = y[mask]

    if (
        len(x) < 3
        or np.std(x) == 0
        or np.std(y) == 0
    ):

        return np.nan, np.nan

    r, p = pearsonr(
        x,
        y,
    )

    return float(r), float(p)


def safe_spearman(x, y):

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    mask = (
        np.isfinite(x)
        & np.isfinite(y)
    )

    x = x[mask]
    y = y[mask]

    if len(x) < 3:

        return np.nan, np.nan

    r, p = spearmanr(
        x,
        y,
    )

    return float(r), float(p)


def calculate_metrics(
    y_true,
    y_pred,
):

    return {

        "R2":
            r2_score(
                y_true,
                y_pred,
            ),

        "MAE":
            mean_absolute_error(
                y_true,
                y_pred,
            ),

        "RMSE":
            np.sqrt(
                mean_squared_error(
                    y_true,
                    y_pred,
                )
            ),
    }


# ============================================================
# ALINEAR DATASET COMPLETO CON LAS 607 MUESTRAS FINALES
# ============================================================

def align_complete_to_features(
    df_features,
    df_complete,
):

    # --------------------------------------------------------
    # Caso ideal:
    # ambos CSV tienen OriginalIndex.
    # --------------------------------------------------------

    if (
        "OriginalIndex" in df_features.columns
        and
        "OriginalIndex" in df_complete.columns
    ):

        aligned = (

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

        return aligned


    # --------------------------------------------------------
    # Si solamente features tiene OriginalIndex,
    # usar esos indices para recuperar las simulaciones
    # correspondientes del dataset completo.
    # --------------------------------------------------------

    if "OriginalIndex" in df_features.columns:

        original_idx = (

            df_features[
                "OriginalIndex"
            ]

            .astype(int)

            .to_numpy()
        )

        # OriginalIndex es 1-based.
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
                "con el dataset completo."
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
        "No se puede alinear el dataset porque "
        "dataset_features_1000_final.csv no contiene OriginalIndex."
    )


# ============================================================
# CROSS-VALIDATION UNIVARIADA
# ============================================================

def cross_validate_variable(
    x,
    y,
):

    """
    Evalua:

        TA = f(x)

    usando:
    - modelo lineal
    - modelo cuadratico

    mediante 5-fold CV.

    Devuelve metricas por fold y resumen.
    """

    x = np.asarray(
        x,
        dtype=float,
    )

    y = np.asarray(
        y,
        dtype=float,
    )

    valid_mask = (
        np.isfinite(x)
        & np.isfinite(y)
    )

    x = x[
        valid_mask
    ]

    y = y[
        valid_mask
    ]


    if len(x) < 20:

        return None, None


    folds = KFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )


    models = {

        "linear":
            LinearRegression(),

        "quadratic":
            make_pipeline(

                PolynomialFeatures(
                    degree=2,
                    include_bias=False,
                ),

                LinearRegression(),

            ),
    }


    records = []


    for fold, (
        train_idx,
        val_idx,

    ) in enumerate(

        folds.split(x),

        start=1,

    ):


        x_train = (
            x[
                train_idx
            ]
            .reshape(
                -1,
                1,
            )
        )

        y_train = y[
            train_idx
        ]


        x_val = (
            x[
                val_idx
            ]
            .reshape(
                -1,
                1,
            )
        )

        y_val = y[
            val_idx
        ]


        for model_name, model in models.items():

            model.fit(
                x_train,
                y_train,
            )

            prediction = model.predict(
                x_val
            )

            current_metrics = calculate_metrics(
                y_val,
                prediction,
            )


            records.append({

                "model":
                    model_name,

                "fold":
                    fold,

                "R2":
                    current_metrics[
                        "R2"
                    ],

                "MAE":
                    current_metrics[
                        "MAE"
                    ],

                "RMSE":
                    current_metrics[
                        "RMSE"
                    ],
            })


    fold_results = pd.DataFrame(
        records
    )


    summary = (

        fold_results

        .groupby(
            "model",
            as_index=False,
        )

        .agg(

            R2_mean=(
                "R2",
                "mean",
            ),

            R2_std=(
                "R2",
                "std",
            ),

            MAE_mean=(
                "MAE",
                "mean",
            ),

            MAE_std=(
                "MAE",
                "std",
            ),

            RMSE_mean=(
                "RMSE",
                "mean",
            ),

            RMSE_std=(
                "RMSE",
                "std",
            ),

        )
    )


    return (
        fold_results,
        summary,
    )


# ============================================================
# CARGAR DATOS
# ============================================================

print("=" * 110)
print("TA - ANALISIS DE RELACIONES BIOMECANICAS")
print("=" * 110)


df_features = pd.read_csv(
    FEATURES_CSV
)

df_complete = pd.read_csv(
    COMPLETE_CSV
)


print(
    f"Muestras dataset features: {len(df_features)}"
)

print(
    f"Muestras dataset completo: {len(df_complete)}"
)


# ============================================================
# ALINEAR 607 MUESTRAS
# ============================================================

df = align_complete_to_features(
    df_features,
    df_complete,
)


if len(df) != len(df_features):

    raise ValueError(
        "El dataset biomecanico alineado "
        "no tiene la misma longitud que features."
    )


# ============================================================
# AGREGAR TA DESDE DATASET FINAL
# ============================================================

df[TARGET] = (

    df_features[
        TARGET
    ]

    .to_numpy(
        dtype=float
    )
)


# ============================================================
# VARIABLES DISPONIBLES
# ============================================================

available = [

    variable

    for variable
    in BIOMECH_VARIABLES

    if variable
    in df.columns

]


missing = [

    variable

    for variable
    in BIOMECH_VARIABLES

    if variable
    not in df.columns

]


print()
print(
    "Variables biomecanicas disponibles:"
)

for variable in available:

    print(
        f"  - {variable}"
    )


if missing:

    print()
    print(
        "Variables biomecanicas NO encontradas:"
    )

    for variable in missing:

        print(
            f"  - {variable}"
        )


# ============================================================
# CARGAR SPLIT ORIGINAL 607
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


# ============================================================
# DEVELOPMENT = TRAIN + VALIDATION
# ============================================================

dev_idx = np.concatenate(
    [
        train_idx,
        val_idx,
    ]
)


if len(dev_idx) != 516:

    raise ValueError(
        "Se esperaban 516 muestras de development."
    )


if len(test_idx) != 91:

    raise ValueError(
        "Se esperaban 91 muestras de test."
    )


print()
print(
    f"Development = {len(dev_idx)} muestras"
)

print(
    f"Test congelado = {len(test_idx)} muestras"
)

print(
    "Test utilizado durante este analisis: NO"
)


# ============================================================
# DATASET DEVELOPMENT
# ============================================================

dev = (

    df

    .iloc[
        dev_idx
    ]

    .copy()
)


# ============================================================
# ANALISIS
# ============================================================

rows = []

fold_records = []


for variable in available:

    x = (
        dev[
            variable
        ]

        .to_numpy(
            dtype=float
        )
    )

    y = (
        dev[
            TARGET
        ]

        .to_numpy(
            dtype=float
        )
    )


    valid_mask = (
        np.isfinite(x)
        & np.isfinite(y)
    )


    x_valid = x[
        valid_mask
    ]

    y_valid = y[
        valid_mask
    ]


    if len(x_valid) < 20:

        print(
            f"Variable descartada por pocos datos: "
            f"{variable}"
        )

        continue


    # ========================================================
    # PEARSON Y SPEARMAN SOBRE DEVELOPMENT
    # ========================================================

    pearson_r, pearson_p = safe_pearson(
        x_valid,
        y_valid,
    )

    spearman_r, spearman_p = safe_spearman(
        x_valid,
        y_valid,
    )


    # ========================================================
    # 5-FOLD CROSS-VALIDATION
    # ========================================================

    fold_result, summary = (
        cross_validate_variable(
            x_valid,
            y_valid,
        )
    )


    if summary is None:

        continue


    # --------------------------------------------------------
    # Guardar resultados por fold.
    # --------------------------------------------------------

    fold_result.insert(
        0,
        "variable",
        variable,
    )

    fold_records.append(
        fold_result
    )


    # --------------------------------------------------------
    # Recuperar resumen lineal.
    # --------------------------------------------------------

    linear = (

        summary[
            summary[
                "model"
            ]
            == "linear"
        ]

        .iloc[0]
    )


    # --------------------------------------------------------
    # Recuperar resumen cuadratico.
    # --------------------------------------------------------

    quadratic = (

        summary[
            summary[
                "model"
            ]
            == "quadratic"
        ]

        .iloc[0]
    )


    rows.append({

        "variable":
            variable,

        "n_development":
            len(x_valid),

        # Correlaciones
        "pearson":
            pearson_r,

        "pearson_p":
            pearson_p,

        "spearman":
            spearman_r,

        "spearman_p":
            spearman_p,

        "abs_pearson":
            abs(pearson_r)
            if np.isfinite(pearson_r)
            else np.nan,

        "abs_spearman":
            abs(spearman_r)
            if np.isfinite(spearman_r)
            else np.nan,

        # Lineal
        "linear_R2_mean":
            linear[
                "R2_mean"
            ],

        "linear_R2_std":
            linear[
                "R2_std"
            ],

        "linear_MAE_mean":
            linear[
                "MAE_mean"
            ],

        "linear_RMSE_mean":
            linear[
                "RMSE_mean"
            ],

        # Cuadratica
        "quadratic_R2_mean":
            quadratic[
                "R2_mean"
            ],

        "quadratic_R2_std":
            quadratic[
                "R2_std"
            ],

        "quadratic_MAE_mean":
            quadratic[
                "MAE_mean"
            ],

        "quadratic_RMSE_mean":
            quadratic[
                "RMSE_mean"
            ],
    })


    # ========================================================
    # GRAFICO
    # ========================================================

    plt.figure(
        figsize=(
            7,
            5,
        )
    )


    plt.scatter(
        x_valid,
        y_valid,
        alpha=0.65,
    )


    plt.xlabel(
        variable
    )

    plt.ylabel(
        TARGET
    )

    plt.title(
        f"TA vs {variable}"
    )

    plt.tight_layout()


    plt.savefig(

        OUTPUT_DIR
        / f"TA_vs_{variable}.png",

        dpi=250,

    )


    plt.close()


# ============================================================
# CREAR TABLAS
# ============================================================

results = pd.DataFrame(
    rows
)


if not fold_records:

    raise RuntimeError(
        "No se pudo analizar ninguna variable."
    )


fold_results = pd.concat(
    fold_records,
    ignore_index=True,
)


# ============================================================
# RANKINGS
# ============================================================

results_by_spearman = (

    results

    .sort_values(
        "abs_spearman",
        ascending=False,
    )

    .reset_index(
        drop=True
    )
)


results_by_quadratic = (

    results

    .sort_values(
        "quadratic_R2_mean",
        ascending=False,
    )

    .reset_index(
        drop=True
    )
)


results_by_linear = (

    results

    .sort_values(
        "linear_R2_mean",
        ascending=False,
    )

    .reset_index(
        drop=True
    )
)


# ============================================================
# GUARDAR
# ============================================================

results.to_csv(

    OUTPUT_DIR
    / "resumen_TA_biomecanica.csv",

    index=False,
)


fold_results.to_csv(

    OUTPUT_DIR
    / "metricas_TA_por_fold.csv",

    index=False,
)


results_by_spearman.to_csv(

    OUTPUT_DIR
    / "ranking_TA_spearman.csv",

    index=False,
)


results_by_quadratic.to_csv(

    OUTPUT_DIR
    / "ranking_TA_R2_cuadratico.csv",

    index=False,
)


results_by_linear.to_csv(

    OUTPUT_DIR
    / "ranking_TA_R2_lineal.csv",

    index=False,
)


# ============================================================
# MOSTRAR RESULTADOS
# ============================================================

print()
print("=" * 110)
print("RANKING POR |SPEARMAN| - TA")
print("=" * 110)


print(

    results_by_spearman[
        [
            "variable",
            "pearson",
            "spearman",
            "linear_R2_mean",
            "linear_R2_std",
            "quadratic_R2_mean",
            "quadratic_R2_std",
        ]
    ]

    .to_string(
        index=False
    )
)


print()
print("=" * 110)
print("RANKING POR R2 CUADRATICO MEDIO - TA")
print("=" * 110)


print(

    results_by_quadratic[
        [
            "variable",
            "pearson",
            "spearman",
            "quadratic_R2_mean",
            "quadratic_R2_std",
            "quadratic_MAE_mean",
            "quadratic_RMSE_mean",
        ]
    ]

    .to_string(
        index=False
    )
)


print()
print("=" * 110)
print("TOP 5 VARIABLES PARA INVESTIGAR")
print("=" * 110)


top5 = (

    results_by_spearman

    .head(5)
)


print(

    top5[
        [
            "variable",
            "pearson",
            "spearman",
            "linear_R2_mean",
            "quadratic_R2_mean",
        ]
    ]

    .to_string(
        index=False
    )
)


print()
print("=" * 110)
print("ARCHIVOS GUARDADOS")
print("=" * 110)

print(
    OUTPUT_DIR
)

print(
    "\n- resumen_TA_biomecanica.csv"
)

print(
    "- metricas_TA_por_fold.csv"
)

print(
    "- ranking_TA_spearman.csv"
)

print(
    "- ranking_TA_R2_cuadratico.csv"
)

print(
    "- ranking_TA_R2_lineal.csv"
)

print(
    "- graficos TA_vs_variable.png"
)