# ============================================================
# RAMA 2 - RELACIONES ENTRE FEATURES Y ACTIVACIONES
#
# Objetivo:
#   Evaluar relaciones fisiologicamente plausibles entre:
#
#   Features:
#       F0, MFDR, OQ, SQ, ACFL, H1-H2, SPL
#
#   Activaciones:
#       LCA, TA, CT
#
# Metodologia:
#   - Usa el MISMO split train/validation/test del MLP.
#   - Descubre/ajusta relaciones SOLO con TRAIN.
#   - Evalua en VALIDATION y TEST.
#   - Pearson + Spearman.
#   - Ajuste lineal + cuadratico.
#   - Scatter plots.
#
# Este es el analisis mas importante para una futura
# restriccion que pueda usarse tambien fuera del TBCM.
# ============================================================

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import pearsonr, spearmanr

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


# ============================================================
# 1. RUTAS
# ============================================================

DATA_DIR = Path(
    r"C:\Users\sparv\OneDrive\Escritorio\PhonationModel"
)

BASE_DIR = Path(
    __file__
).resolve().parent


CSV_PATH = (
    DATA_DIR
    / "dataset_features_1000_final.csv"
)


# IMPORTANTE:
# Este script esta en:
#
# experiments/05_relaciones_entre_parametros/
#
# pero el split original esta en:
#
# experiments/04_parametric_pinns/resultados_mlp_200_v2/
#
SPLIT_PATH = (
    BASE_DIR
    / "resultados_analisis_fisiologico"
    / "split_607"
    / "split_indices_607.npz"
)


OUTPUT_DIR = (
    BASE_DIR
    / "resultados_analisis_fisiologico"
    / "rama2_features_activaciones"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# 2. VARIABLES
# ============================================================

FEATURE_COLUMNS = [
    "F0_Hz",
    "MFDR_L_s2",
    "OQ",
    "SQ",
    "ACFL_mL_s",
    "H1H2_dB",
    "SPL_dB",
]


ACTIVATIONS = [
    "LCA",
    "TA",
    "CT",
]


# ============================================================
# 3. HIPOTESIS PRIORITARIAS
#
# expected_direction:
#
#   +1 = esperamos tendencia positiva
#   -1 = esperamos tendencia negativa
#    0 = no fijamos direccion a priori
#
# ============================================================

HYPOTHESES = [

    {
        "name": "CT_F0",
        "activation": "CT",
        "feature": "F0_Hz",
        "expected_direction": 1,
        "description":
            "Mayor CT podria asociarse con mayor F0.",
    },

    {
        "name": "LCA_OQ",
        "activation": "LCA",
        "feature": "OQ",
        "expected_direction": -1,
        "description":
            "Mayor aduccion por LCA podria asociarse con menor OQ.",
    },

    {
        "name": "TA_H1H2",
        "activation": "TA",
        "feature": "H1H2_dB",
        "expected_direction": -1,
        "description":
            "Mayor TA / configuracion mas presionada "
            "podria asociarse con menor H1-H2.",
    },

    {
        "name": "LCA_H1H2",
        "activation": "LCA",
        "feature": "H1H2_dB",
        "expected_direction": -1,
        "description":
            "Mayor aduccion podria asociarse con menor H1-H2.",
    },

    {
        "name": "TA_MFDR",
        "activation": "TA",
        "feature": "MFDR_L_s2",
        "expected_direction": 0,
        "description":
            "Explorar relacion TA-MFDR.",
    },

    {
        "name": "LCA_MFDR",
        "activation": "LCA",
        "feature": "MFDR_L_s2",
        "expected_direction": 0,
        "description":
            "Explorar relacion LCA-MFDR.",
    },

    {
        "name": "TA_ACFL",
        "activation": "TA",
        "feature": "ACFL_mL_s",
        "expected_direction": 0,
        "description":
            "Explorar relacion TA-ACFL.",
    },

    {
        "name": "LCA_ACFL",
        "activation": "LCA",
        "feature": "ACFL_mL_s",
        "expected_direction": 0,
        "description":
            "Explorar relacion LCA-ACFL.",
    },

]


# ============================================================
# 4. FUNCIONES AUXILIARES
# ============================================================

def safe_pearson(
    x,
    y,
):

    mask = (
        np.isfinite(x)
        & np.isfinite(y)
    )

    x = np.asarray(
        x
    )[mask]

    y = np.asarray(
        y
    )[mask]


    if len(x) < 3:

        return (
            np.nan,
            np.nan,
        )


    if (
        np.std(x) == 0
        or
        np.std(y) == 0
    ):

        return (
            np.nan,
            np.nan,
        )


    r, p = pearsonr(
        x,
        y,
    )


    return (
        float(r),
        float(p),
    )


def safe_spearman(
    x,
    y,
):

    mask = (
        np.isfinite(x)
        & np.isfinite(y)
    )

    x = np.asarray(
        x
    )[mask]

    y = np.asarray(
        y
    )[mask]


    if len(x) < 3:

        return (
            np.nan,
            np.nan,
        )


    rho, p = spearmanr(
        x,
        y,
    )


    return (
        float(rho),
        float(p),
    )


def regression_metrics(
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


    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
    }


def fit_models(
    x_train,
    y_train,
    x_val,
    y_val,
    x_test,
    y_test,
):

    """
    Ajustamos:

        ACTIVACION = f(FEATURE)

    Esto es util pensando en una futura restriccion:

        activacion_predicha ~= f(feature_observada)
    """


    output = {}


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


    for model_name, model in models.items():

        model.fit(

            x_train.reshape(
                -1,
                1,
            ),

            y_train,

        )


        for (
            split_name,
            x_split,
            y_split,
        ) in [

            (
                "train",
                x_train,
                y_train,
            ),

            (
                "val",
                x_val,
                y_val,
            ),

            (
                "test",
                x_test,
                y_test,
            ),

        ]:

            pred = model.predict(

                x_split.reshape(
                    -1,
                    1,
                )

            )


            metrics = regression_metrics(
                y_split,
                pred,
            )


            for (
                metric_name,
                value,
            ) in metrics.items():

                output[
                    f"{model_name}_"
                    f"{split_name}_"
                    f"{metric_name}"
                ] = value


    return output


def expected_direction_matches(
    observed_rho,
    expected_direction,
):

    if expected_direction == 0:

        return "NO_DEFINIDA"


    if not np.isfinite(
        observed_rho
    ):

        return "NO_EVALUABLE"


    observed_sign = np.sign(
        observed_rho
    )


    if (
        observed_sign
        == expected_direction
    ):

        return "SI"


    return "NO"


def save_scatter(
    df,
    train_idx,
    val_idx,
    test_idx,
    hypothesis,
):

    feature = hypothesis[
        "feature"
    ]

    activation = hypothesis[
        "activation"
    ]


    plt.figure(
        figsize=(7, 5)
    )


    plt.scatter(

        df.iloc[
            train_idx
        ][feature],

        df.iloc[
            train_idx
        ][activation],

        label="Train",

        alpha=0.75,

    )


    plt.scatter(

        df.iloc[
            val_idx
        ][feature],

        df.iloc[
            val_idx
        ][activation],

        label="Validation",

        alpha=0.75,

    )


    plt.scatter(

        df.iloc[
            test_idx
        ][feature],

        df.iloc[
            test_idx
        ][activation],

        label="Test",

        alpha=0.75,

    )


    plt.xlabel(
        feature
    )


    plt.ylabel(
        activation
    )


    plt.title(
        hypothesis[
            "name"
        ]
    )


    plt.legend()


    plt.tight_layout()


    plt.savefig(

        OUTPUT_DIR
        / f"{hypothesis['name']}.png",

        dpi=250,

    )


    plt.close()


# ============================================================
# 5. CARGAR DATASET
# ============================================================

df = pd.read_csv(
    CSV_PATH
)


required_columns = (
    FEATURE_COLUMNS
    + ACTIVATIONS
)


missing_columns = [

    column

    for column
    in required_columns

    if column
    not in df.columns

]


if missing_columns:

    raise KeyError(

        "Faltan columnas en el dataset:\n"
        + "\n".join(
            missing_columns
        )

    )


# ============================================================
# 6. CARGAR MISMO SPLIT DEL MLP
# ============================================================

split = np.load(
    SPLIT_PATH
)


train_idx = split[
    "train_idx"
]


val_idx = split[
    "val_idx"
]


test_idx = split[
    "test_idx"
]


print(
    "=" * 90
)

print(
    "RAMA 2 - FEATURES VS ACTIVACIONES"
)

print(
    "=" * 90
)


print(
    f"Muestras: {len(df)}"
)


print(

    f"Train={len(train_idx)} | "

    f"Val={len(val_idx)} | "

    f"Test={len(test_idx)}"

)


# ============================================================
# 7. ANALISIS DE HIPOTESIS PRIORITARIAS
# ============================================================

rows = []


for hypothesis in HYPOTHESES:

    feature = hypothesis[
        "feature"
    ]


    activation = hypothesis[
        "activation"
    ]


    x = df[
        feature
    ].to_numpy(
        dtype=float
    )


    y = df[
        activation
    ].to_numpy(
        dtype=float
    )


    train_mask = (

        np.isfinite(
            x[train_idx]
        )

        &

        np.isfinite(
            y[train_idx]
        )

    )


    val_mask = (

        np.isfinite(
            x[val_idx]
        )

        &

        np.isfinite(
            y[val_idx]
        )

    )


    test_mask = (

        np.isfinite(
            x[test_idx]
        )

        &

        np.isfinite(
            y[test_idx]
        )

    )


    x_train = (
        x[
            train_idx
        ][
            train_mask
        ]
    )


    y_train = (
        y[
            train_idx
        ][
            train_mask
        ]
    )


    x_val = (
        x[
            val_idx
        ][
            val_mask
        ]
    )


    y_val = (
        y[
            val_idx
        ][
            val_mask
        ]
    )


    x_test = (
        x[
            test_idx
        ][
            test_mask
        ]
    )


    y_test = (
        y[
            test_idx
        ][
            test_mask
        ]
    )


    pearson_r, pearson_p = (
        safe_pearson(
            x_train,
            y_train,
        )
    )


    spearman_rho, spearman_p = (
        safe_spearman(
            x_train,
            y_train,
        )
    )


    model_results = fit_models(

        x_train,
        y_train,

        x_val,
        y_val,

        x_test,
        y_test,

    )


    direction_match = (
        expected_direction_matches(

            spearman_rho,

            hypothesis[
                "expected_direction"
            ],

        )
    )


    # ========================================================
    # ESTE ERA EL BLOQUE QUE TE ESTABA DANDO EL SYNTAX ERROR
    # ========================================================

    rows.append({

        "hypothesis":
            hypothesis["name"],

        "activation":
            activation,

        "feature":
            feature,

        "description":
            hypothesis["description"],

        "expected_direction":
            hypothesis["expected_direction"],

        "pearson_train":
            pearson_r,

        "pearson_p_train":
            pearson_p,

        "spearman_train":
            spearman_rho,

        "spearman_p_train":
            spearman_p,

        "direction_matches":
            direction_match,

        **model_results,

    })


    save_scatter(

        df,

        train_idx,

        val_idx,

        test_idx,

        hypothesis,

    )


# ============================================================
# 8. MATRIZ COMPLETA DE CORRELACIONES
#
# Ademas de las hipotesis prioritarias, probamos:
#
# 3 activaciones x 7 features = 21 relaciones
#
# ============================================================

full_rows = []


for activation in ACTIVATIONS:

    for feature in FEATURE_COLUMNS:

        x_train = (

            df.iloc[
                train_idx
            ][feature]

            .to_numpy(
                dtype=float
            )

        )


        y_train = (

            df.iloc[
                train_idx
            ][activation]

            .to_numpy(
                dtype=float
            )

        )


        pearson_r, pearson_p = (
            safe_pearson(
                x_train,
                y_train,
            )
        )


        spearman_rho, spearman_p = (
            safe_spearman(
                x_train,
                y_train,
            )
        )


        full_rows.append({

            "activation":
                activation,

            "feature":
                feature,

            "pearson_train":
                pearson_r,

            "pearson_p_train":
                pearson_p,

            "spearman_train":
                spearman_rho,

            "spearman_p_train":
                spearman_p,

        })


# ============================================================
# 9. GUARDAR RESULTADOS DE HIPOTESIS PRIORITARIAS
# ============================================================

hypothesis_results = pd.DataFrame(
    rows
)


hypothesis_results[
    "abs_spearman_train"
] = (

    hypothesis_results[
        "spearman_train"
    ].abs()

)


hypothesis_results = (

    hypothesis_results

    .sort_values(

        "abs_spearman_train",

        ascending=False,

    )

)


hypothesis_results.to_csv(

    OUTPUT_DIR
    / "hipotesis_prioritarias.csv",

    index=False,

)


# ============================================================
# 10. GUARDAR MATRIZ COMPLETA
# ============================================================

full_results = pd.DataFrame(
    full_rows
)


full_results[
    "abs_spearman_train"
] = (

    full_results[
        "spearman_train"
    ].abs()

)


full_results = (

    full_results

    .sort_values(

        "abs_spearman_train",

        ascending=False,

    )

)


full_results.to_csv(

    OUTPUT_DIR
    / "matriz_completa_correlaciones.csv",

    index=False,

)


# ============================================================
# 11. MOSTRAR HIPOTESIS PRIORITARIAS
# ============================================================

print()

print(
    "=" * 90
)

print(
    "HIPOTESIS PRIORITARIAS "
    "- ORDENADAS POR |SPEARMAN|"
)

print(
    "=" * 90
)


print(

    hypothesis_results[

        [

            "hypothesis",

            "pearson_train",

            "spearman_train",

            "direction_matches",

            "linear_test_R2",

            "quadratic_test_R2",

        ]

    ].to_string(
        index=False
    )

)


# ============================================================
# 12. MOSTRAR TOP 10 RELACIONES GLOBALES
# ============================================================

print()

print(
    "=" * 90
)

print(
    "TOP 10 RELACIONES ENTRE "
    "LAS 7 FEATURES Y LAS 3 ACTIVACIONES"
)

print(
    "=" * 90
)


print(

    full_results[

        [

            "activation",

            "feature",

            "pearson_train",

            "spearman_train",

        ]

    ]

    .head(10)

    .to_string(
        index=False
    )

)


# ============================================================
# 13. FIN
# ============================================================

print()

print(
    "=" * 90
)

print(
    "FIN RAMA 2"
)

print(
    "=" * 90
)


print(

    f"Resultados guardados en:\n"
    f"{OUTPUT_DIR}"

)
