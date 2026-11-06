"""
Busqueda multivariable de relaciones para TA.

Se comparan tres bloques:

1. Variables observables
2. Variables biomecanicas
3. Combinaciones mixtas

Para cada combinacion de 2, 3 y 4 variables se prueban:

- Regresion lineal
- Regresion cuadratica
- Ridge cuadratico con distintos alpha

Evaluacion:
- 5-fold cross-validation sobre development = 516 muestras.
- Test = 91 muestras completamente congeladas.

NO se utiliza test durante la seleccion.
"""

from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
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
    / "TA_multivariable_607"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


TARGET = "TA"

N_SPLITS = 5
RANDOM_STATE = 42

MIN_VARIABLES = 2
MAX_VARIABLES = 4


# ============================================================
# VARIABLES
# ============================================================

OBSERVABLES = [
    "F0_Hz",
    "MFDR_L_s2",
    "OQ",
    "SQ",
    "ACFL_mL_s",
    "H1H2_dB",
    "SPL_dB",
]


BIOMECHANICAL = [
    "GlotticAngle",
    "Ag_CV_percent",
    "StrainVF",
    "Ug_mean_m3s",
    "Psub_mean_Pa",
]


RIDGE_ALPHAS = [
    0.001,
    0.01,
    0.1,
    1.0,
    10.0,
    100.0,
]


# ============================================================
# FUNCIONES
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
        "No se pudo alinear el dataset."
    )


# ============================================================
# MODELOS
# ============================================================

def build_models():

    models = {}


    # --------------------------------------------------------
    # LINEAL
    # --------------------------------------------------------

    models["linear"] = Pipeline(
        [
            (
                "scaler",
                StandardScaler(),
            ),

            (
                "regression",
                LinearRegression(),
            ),
        ]
    )


    # --------------------------------------------------------
    # CUADRATICO OLS
    # --------------------------------------------------------

    models["quadratic"] = Pipeline(
        [
            (
                "input_scaler",
                StandardScaler(),
            ),

            (
                "poly",
                PolynomialFeatures(
                    degree=2,
                    include_bias=False,
                ),
            ),

            (
                "poly_scaler",
                StandardScaler(),
            ),

            (
                "regression",
                LinearRegression(),
            ),
        ]
    )


    # --------------------------------------------------------
    # RIDGE CUADRATICO
    # --------------------------------------------------------

    for alpha in RIDGE_ALPHAS:

        name = (
            f"ridge_quadratic_alpha_{alpha:g}"
        )


        models[name] = Pipeline(
            [
                (
                    "input_scaler",
                    StandardScaler(),
                ),

                (
                    "poly",
                    PolynomialFeatures(
                        degree=2,
                        include_bias=False,
                    ),
                ),

                (
                    "poly_scaler",
                    StandardScaler(),
                ),

                (
                    "regression",
                    Ridge(
                        alpha=alpha,
                    ),
                ),
            ]
        )


    return models


# ============================================================
# CROSS-VALIDATION
# ============================================================

def evaluate_combination(
    df_dev,
    features,
    target,
):

    X = (
        df_dev[
            list(features)
        ]
        .to_numpy(
            dtype=float
        )
    )

    y = (
        df_dev[
            target
        ]
        .to_numpy(
            dtype=float
        )
    )


    # --------------------------------------------------------
    # Eliminar filas con NaN/Inf para esta combinacion
    # --------------------------------------------------------

    valid = (
        np.all(
            np.isfinite(X),
            axis=1,
        )
        &
        np.isfinite(y)
    )


    X = X[
        valid
    ]

    y = y[
        valid
    ]


    if len(y) < 50:

        return []


    cv = KFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )


    models = build_models()

    rows = []


    for model_name, base_model in models.items():

        fold_metrics = []


        for fold, (
            train_idx,
            val_idx,

        ) in enumerate(
            cv.split(X),
            start=1,
        ):


            X_train = X[
                train_idx
            ]

            y_train = y[
                train_idx
            ]


            X_val = X[
                val_idx
            ]

            y_val = y[
                val_idx
            ]


            model = clone(
                base_model
            )


            model.fit(
                X_train,
                y_train,
            )


            prediction = model.predict(
                X_val
            )


            current = metrics(
                y_val,
                prediction,
            )


            fold_metrics.append(
                current
            )


        # ----------------------------------------------------
        # RESUMEN 5 FOLDS
        # ----------------------------------------------------

        r2 = np.array(
            [
                item["R2"]
                for item
                in fold_metrics
            ]
        )

        mae = np.array(
            [
                item["MAE"]
                for item
                in fold_metrics
            ]
        )

        rmse = np.array(
            [
                item["RMSE"]
                for item
                in fold_metrics
            ]
        )


        rows.append(
            {
                "features":
                    " + ".join(
                        features
                    ),

                "n_features":
                    len(features),

                "model":
                    model_name,

                "n_samples":
                    len(y),

                "R2_mean":
                    np.mean(r2),

                "R2_std":
                    np.std(
                        r2,
                        ddof=1,
                    ),

                "R2_min":
                    np.min(r2),

                "R2_max":
                    np.max(r2),

                "MAE_mean":
                    np.mean(mae),

                "MAE_std":
                    np.std(
                        mae,
                        ddof=1,
                    ),

                "RMSE_mean":
                    np.mean(rmse),

                "RMSE_std":
                    np.std(
                        rmse,
                        ddof=1,
                    ),
            }
        )


    return rows


# ============================================================
# GENERAR COMBINACIONES
# ============================================================

def create_combinations(
    variables,
):

    output = []


    for size in range(
        MIN_VARIABLES,
        MAX_VARIABLES + 1,
    ):

        output.extend(
            combinations(
                variables,
                size,
            )
        )


    return output


# ============================================================
# MAIN
# ============================================================

print("=" * 120)
print("TA - BUSQUEDA MULTIVARIABLE")
print("=" * 120)


# ============================================================
# CARGAR DATASETS
# ============================================================

df_features = pd.read_csv(
    FEATURES_CSV
)

df_complete = pd.read_csv(
    COMPLETE_CSV
)


print(
    f"Muestras features: {len(df_features)}"
)

print(
    f"Muestras dataset completo: {len(df_complete)}"
)


# ============================================================
# ALINEAR BIOMECANICA
# ============================================================

df_bio = align_complete_to_features(
    df_features,
    df_complete,
)


if len(df_bio) != len(df_features):

    raise ValueError(
        "Error de alineacion."
    )


# ============================================================
# CREAR DATAFRAME UNIFICADO
# ============================================================

df = pd.DataFrame()


df["OriginalIndex"] = (
    df_features[
        "OriginalIndex"
    ]
    .to_numpy()
)


df[TARGET] = (
    df_features[
        TARGET
    ]
    .to_numpy(
        dtype=float
    )
)


# ------------------------------------------------------------
# OBSERVABLES
# ------------------------------------------------------------

for feature in OBSERVABLES:

    if feature not in df_features.columns:

        raise ValueError(
            f"No existe {feature} "
            f"en dataset_features."
        )


    df[feature] = (
        df_features[
            feature
        ]
        .to_numpy(
            dtype=float
        )
    )


# ------------------------------------------------------------
# BIOMECANICAS
# ------------------------------------------------------------

for feature in BIOMECHANICAL:

    if feature not in df_bio.columns:

        raise ValueError(
            f"No existe {feature} "
            f"en dataset completo."
        )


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

    train_idx = split[
        "train_idx"
    ]

    val_idx = split[
        "val_idx"
    ]

    test_idx = split[
        "test_idx"
    ]


dev_idx = np.concatenate(
    [
        train_idx,
        val_idx,
    ]
)


if len(dev_idx) != 516:

    raise ValueError(
        "Development deberia tener 516 muestras."
    )


if len(test_idx) != 91:

    raise ValueError(
        "Test deberia tener 91 muestras."
    )


df_dev = (
    df
    .iloc[
        dev_idx
    ]
    .reset_index(
        drop=True
    )
    .copy()
)


print()
print(
    f"Development: {len(df_dev)}"
)

print(
    f"Test congelado: {len(test_idx)}"
)

print(
    "Test utilizado durante la seleccion: NO"
)


# ============================================================
# BLOQUE 1
# SOLO OBSERVABLES
# ============================================================

observable_combinations = (
    create_combinations(
        OBSERVABLES
    )
)


# ============================================================
# BLOQUE 2
# SOLO BIOMECANICAS
# ============================================================

biomechanical_combinations = (
    create_combinations(
        BIOMECHANICAL
    )
)


# ============================================================
# BLOQUE 3
# MIXTAS
# ============================================================

all_variables = (
    OBSERVABLES
    + BIOMECHANICAL
)


all_combinations = (
    create_combinations(
        all_variables
    )
)


mixed_combinations = []


for combo in all_combinations:

    has_observable = any(
        feature in OBSERVABLES
        for feature
        in combo
    )

    has_biomechanical = any(
        feature in BIOMECHANICAL
        for feature
        in combo
    )


    if (
        has_observable
        and
        has_biomechanical
    ):

        mixed_combinations.append(
            combo
        )


print()
print("=" * 120)
print("COMBINACIONES A EVALUAR")
print("=" * 120)

print(
    f"Solo observables:   "
    f"{len(observable_combinations)}"
)

print(
    f"Solo biomecanicas:  "
    f"{len(biomechanical_combinations)}"
)

print(
    f"Mixtas:             "
    f"{len(mixed_combinations)}"
)

print(
    f"TOTAL:              "
    f"{len(observable_combinations) + len(biomechanical_combinations) + len(mixed_combinations)}"
)


# ============================================================
# EVALUAR BLOQUE
# ============================================================

def evaluate_block(
    block_name,
    combinations_list,
):

    print()
    print("=" * 120)
    print(
        f"EVALUANDO: {block_name}"
    )
    print("=" * 120)


    block_rows = []


    total = len(
        combinations_list
    )


    for index, combo in enumerate(
        combinations_list,
        start=1,
    ):

        if (
            index == 1
            or
            index % 50 == 0
            or
            index == total
        ):

            print(
                f"{block_name}: "
                f"{index}/{total}"
            )


        current_rows = (
            evaluate_combination(
                df_dev=df_dev,
                features=combo,
                target=TARGET,
            )
        )


        for row in current_rows:

            row["block"] = (
                block_name
            )


        block_rows.extend(
            current_rows
        )


    return block_rows


# ============================================================
# EJECUTAR
# ============================================================

rows = []


rows.extend(
    evaluate_block(
        "OBSERVABLE",
        observable_combinations,
    )
)


rows.extend(
    evaluate_block(
        "BIOMECHANICAL",
        biomechanical_combinations,
    )
)


rows.extend(
    evaluate_block(
        "MIXED",
        mixed_combinations,
    )
)


# ============================================================
# RESULTADOS
# ============================================================

results = pd.DataFrame(
    rows
)


if results.empty:

    raise RuntimeError(
        "No se generaron resultados."
    )


# ============================================================
# ORDENAR
# ============================================================

results = (
    results
    .sort_values(
        [
            "R2_mean",
            "R2_std",
        ],
        ascending=[
            False,
            True,
        ],
    )
    .reset_index(
        drop=True
    )
)


# ============================================================
# GUARDAR TODO
# ============================================================

results.to_csv(
    OUTPUT_DIR
    / "resultados_TA_multivariable_completos.csv",
    index=False,
)


# ============================================================
# TOP GLOBAL
# ============================================================

top_global = (
    results
    .head(50)
)


top_global.to_csv(
    OUTPUT_DIR
    / "top50_global.csv",
    index=False,
)


# ============================================================
# TOP POR BLOQUE
# ============================================================

for block in [
    "OBSERVABLE",
    "BIOMECHANICAL",
    "MIXED",
]:

    current = (
        results[
            results[
                "block"
            ]
            == block
        ]
        .head(30)
    )


    current.to_csv(
        OUTPUT_DIR
        / f"top30_{block.lower()}.csv",
        index=False,
    )


# ============================================================
# MEJOR RESULTADO DE CADA COMBINACION
#
# Esto evita que una misma combinacion aparezca varias veces
# solamente porque se probaron varios alpha.
# ============================================================

best_per_combination = (

    results

    .sort_values(
        "R2_mean",
        ascending=False,
    )

    .drop_duplicates(
        subset=[
            "block",
            "features",
        ],
        keep="first",
    )

    .reset_index(
        drop=True
    )
)


best_per_combination.to_csv(
    OUTPUT_DIR
    / "mejor_modelo_por_combinacion.csv",
    index=False,
)


# ============================================================
# MOSTRAR TOP GLOBAL
# ============================================================

print()
print("=" * 120)
print("TOP 20 GLOBAL")
print("=" * 120)


print(

    results[
        [
            "block",
            "features",
            "model",
            "R2_mean",
            "R2_std",
            "R2_min",
            "MAE_mean",
            "RMSE_mean",
        ]
    ]

    .head(20)

    .to_string(
        index=False
    )
)


# ============================================================
# MEJOR POR BLOQUE
# ============================================================

print()
print("=" * 120)
print("MEJOR RESULTADO POR BLOQUE")
print("=" * 120)


for block in [
    "OBSERVABLE",
    "BIOMECHANICAL",
    "MIXED",
]:

    current = (
        results[
            results[
                "block"
            ]
            == block
        ]
    )


    if len(current) == 0:

        continue


    best = current.iloc[0]


    print()
    print(
        f"[{block}]"
    )

    print(
        f"Variables: {best['features']}"
    )

    print(
        f"Modelo:    {best['model']}"
    )

    print(
        f"R2 CV:     "
        f"{best['R2_mean']:.6f} "
        f"+/- "
        f"{best['R2_std']:.6f}"
    )

    print(
        f"R2 min:    "
        f"{best['R2_min']:.6f}"
    )

    print(
        f"MAE:       "
        f"{best['MAE_mean']:.6f}"
    )

    print(
        f"RMSE:      "
        f"{best['RMSE_mean']:.6f}"
    )


# ============================================================
# REFERENCIA PREVIA
# ============================================================

print()
print("=" * 120)
print("REFERENCIA PREVIA")
print("=" * 120)

print(
    "Ridge cuadratico previo para TA:"
)

print(
    "F0_Hz + MFDR_L_s2 + OQ + ACFL_mL_s"
)

print(
    "R2 CV aproximado = 0.276"
)


print()
print("=" * 120)
print("ARCHIVOS GUARDADOS")
print("=" * 120)

print(
    OUTPUT_DIR
)

print(
    "\n- resultados_TA_multivariable_completos.csv"
)

print(
    "- top50_global.csv"
)

print(
    "- top30_observable.csv"
)

print(
    "- top30_biomechanical.csv"
)

print(
    "- top30_mixed.csv"
)

print(
    "- mejor_modelo_por_combinacion.csv"
)