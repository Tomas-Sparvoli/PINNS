"""Evaluacion final de CT con STLSQ y threshold = 0.60.

Procedimiento:
1. Combina train + validation originales = 516 muestras de development.
2. Ajusta StandardScaler y biblioteca polinomica grado 2 SOLO en development.
3. Ajusta STLSQ con threshold = 0.60 sobre las 516 muestras.
4. Evalua UNA SOLA VEZ sobre las 91 muestras de test originales.
5. Reporta:
   - R2
   - MAE
   - RMSE
   - min/max de CT predicho
   - cantidad de predicciones fuera de [0,1]
   - 10 mayores errores
   - contribucion de cada error al SSE total
"""

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


# ============================================================
# CONFIGURACION
# ============================================================

BASE = Path(__file__).resolve().parent

DATASET = (
    Path.home()
    / "OneDrive/Escritorio/PhonationModel/dataset_features_1000_final.csv"
)

SPLIT = (
    BASE
    / "resultados_analisis_fisiologico/split_607/split_indices_607.npz"
)

OUTPUT = (
    BASE
    / "resultados_analisis_fisiologico/ct_stlsq_test_final"
)

FEATURES = [
    "F0_Hz",
    "MFDR_L_s2",
    "OQ",
    "SQ",
    "ACFL_mL_s",
    "H1H2_dB",
    "SPL_dB",
]

TARGET = "CT"

THRESHOLD = 0.60


# ============================================================
# CARGA DE PARTICIONES
# ============================================================

def load_partitions():

    with np.load(SPLIT) as split:

        train_idx = split["train_idx"]
        val_idx = split["val_idx"]
        test_idx = split["test_idx"]

        train_original = split["train_original_idx"]
        val_original = split["val_original_idx"]
        test_original = split["test_original_idx"]

    dev_idx = np.concatenate([
        train_idx,
        val_idx,
    ])

    dev_original = np.concatenate([
        train_original,
        val_original,
    ])

    # --------------------------------------------------------
    # Leer CSV completo una sola vez.
    # --------------------------------------------------------

    data = pd.read_csv(
        DATASET,
        usecols=[
            "OriginalIndex",
            *FEATURES,
            TARGET,
        ],
    )

    if len(data) != 607:
        raise ValueError(
            f"Se esperaban 607 muestras y se encontraron {len(data)}."
        )

    # --------------------------------------------------------
    # Development.
    # --------------------------------------------------------

    dev = data.iloc[
        dev_idx
    ].copy()

    if not np.array_equal(
        dev["OriginalIndex"].to_numpy(),
        dev_original,
    ):
        raise ValueError(
            "OriginalIndex no coincide con development."
        )

    # --------------------------------------------------------
    # Test.
    # --------------------------------------------------------

    test = data.iloc[
        test_idx
    ].copy()

    if not np.array_equal(
        test["OriginalIndex"].to_numpy(),
        test_original,
    ):
        raise ValueError(
            "OriginalIndex no coincide con test."
        )

    # --------------------------------------------------------
    # Validar valores.
    # --------------------------------------------------------

    if not np.isfinite(
        dev[
            FEATURES + [TARGET]
        ].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Development contiene valores no finitos."
        )

    if not np.isfinite(
        test[
            FEATURES + [TARGET]
        ].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Test contiene valores no finitos."
        )

    return dev, test


# ============================================================
# CONSTRUIR BIBLIOTECA POLINOMICA
# ============================================================

def make_library(
    dev,
    test,
):

    # --------------------------------------------------------
    # Estandarizacion de inputs.
    #
    # MUY IMPORTANTE:
    # el scaler se ajusta solo sobre development.
    # --------------------------------------------------------

    input_scaler = StandardScaler()

    X_dev_z = input_scaler.fit_transform(
        dev[
            FEATURES
        ]
    )

    X_test_z = input_scaler.transform(
        test[
            FEATURES
        ]
    )

    # --------------------------------------------------------
    # Biblioteca polinomica grado 2.
    # --------------------------------------------------------

    polynomial = PolynomialFeatures(
        degree=2,
        include_bias=False,
    )

    raw_dev = polynomial.fit_transform(
        X_dev_z
    )

    raw_test = polynomial.transform(
        X_test_z
    )

    # --------------------------------------------------------
    # Estandarizacion de los terminos polinomicos.
    #
    # Tambien se ajusta SOLO con development.
    # --------------------------------------------------------

    term_scaler = StandardScaler()

    library_dev = term_scaler.fit_transform(
        raw_dev
    )

    library_test = term_scaler.transform(
        raw_test
    )

    return (
        library_dev,
        library_test,
        input_scaler,
        polynomial,
        term_scaler,
    )


# ============================================================
# STLSQ
# ============================================================

def stlsq(
    library,
    y,
    threshold,
):

    center = y.mean()
    scale = y.std()

    if scale == 0:

        return (
            center,
            np.zeros(
                library.shape[1]
            ),
        )

    active = np.flatnonzero(
        library.std(
            axis=0
        ) > 0
    )

    while active.size:

        model = LinearRegression()

        model.fit(
            library[
                :,
                active
            ],
            (
                y - center
            ) / scale,
        )

        keep = (
            np.abs(
                model.coef_
            )
            >= threshold
        )

        if keep.all():

            coefficients = np.zeros(
                library.shape[1]
            )

            coefficients[
                active
            ] = (
                model.coef_
                * scale
            )

            intercept = (
                center
                + model.intercept_
                * scale
            )

            return (
                intercept,
                coefficients,
            )

        active = active[
            keep
        ]

    return (
        center,
        np.zeros(
            library.shape[1]
        ),
    )


# ============================================================
# CONVERTIR ECUACION A VARIABLES z
# ============================================================

def convert_equation_to_z(
    intercept_scaled,
    coefficients_scaled,
    polynomial,
    term_scaler,
):

    term_names = [
        term.replace(
            " ",
            "*",
        )
        for term in polynomial.get_feature_names_out(
            [
                f"z_{name}"
                for name in FEATURES
            ]
        )
    ]

    coefficients_z = (
        coefficients_scaled
        / term_scaler.scale_
    )

    intercept_z = (
        intercept_scaled
        - term_scaler.mean_
        @ coefficients_z
    )

    equation = (
        f"CT = {intercept_z:.12g}"
    )

    active_terms = []

    for term, coef in zip(
        term_names,
        coefficients_z,
    ):

        if coef == 0:
            continue

        equation += (
            f" {coef:+.12g}*{term}"
        )

        active_terms.append({
            "term": term,
            "coefficient": coef,
        })

    return (
        intercept_z,
        coefficients_z,
        equation,
        active_terms,
    )


# ============================================================
# MAIN
# ============================================================

def main():

    # ========================================================
    # 1. CARGAR DEVELOPMENT Y TEST
    # ========================================================

    dev, test = load_partitions()

    print()
    print("=" * 110)
    print("CT - EVALUACION FINAL STLSQ")
    print("=" * 110)

    print(
        f"Development: {len(dev)} muestras"
    )

    print(
        f"Test:        {len(test)} muestras"
    )

    print(
        f"Threshold:   {THRESHOLD}"
    )

    print(
        "Test usado durante entrenamiento/seleccion: NO"
    )

    # ========================================================
    # 2. CONSTRUIR BIBLIOTECA
    # ========================================================

    (
        library_dev,
        library_test,
        input_scaler,
        polynomial,
        term_scaler,
    ) = make_library(
        dev,
        test,
    )

    # ========================================================
    # 3. AJUSTAR STLSQ SOBRE LAS 516 MUESTRAS
    # ========================================================

    y_dev = (
        dev[
            TARGET
        ]
        .to_numpy(
            dtype=float
        )
    )

    (
        intercept_scaled,
        coefficients_scaled,
    ) = stlsq(
        library_dev,
        y_dev,
        THRESHOLD,
    )

    # ========================================================
    # 4. ECUACION FINAL
    # ========================================================

    (
        intercept_z,
        coefficients_z,
        equation,
        active_terms,
    ) = convert_equation_to_z(
        intercept_scaled,
        coefficients_scaled,
        polynomial,
        term_scaler,
    )

    n_terms = len(
        active_terms
    )

    # ========================================================
    # 5. PREDICCION SOBRE TEST
    # ========================================================

    y_test = (
        test[
            TARGET
        ]
        .to_numpy(
            dtype=float
        )
    )

    prediction = (
        intercept_scaled
        + library_test
        @ coefficients_scaled
    )

    # ========================================================
    # 6. METRICAS
    # ========================================================

    R2 = r2_score(
        y_test,
        prediction,
    )

    MAE = mean_absolute_error(
        y_test,
        prediction,
    )

    RMSE = np.sqrt(
        mean_squared_error(
            y_test,
            prediction,
        )
    )

    pred_min = prediction.min()
    pred_max = prediction.max()

    outside_mask = (
        (prediction < 0)
        | (prediction > 1)
    )

    n_outside = int(
        outside_mask.sum()
    )

    pct_outside = (
        100
        * n_outside
        / len(test)
    )

    # ========================================================
    # 7. ERRORES INDIVIDUALES
    # ========================================================

    error = (
        prediction
        - y_test
    )

    abs_error = np.abs(
        error
    )

    sq_error = (
        error ** 2
    )

    SSE = sq_error.sum()

    if SSE > 0:

        sse_percentage = (
            100
            * sq_error
            / SSE
        )

    else:

        sse_percentage = np.zeros_like(
            sq_error
        )

    predictions_df = pd.DataFrame({
        "OriginalIndex":
            test[
                "OriginalIndex"
            ].to_numpy(),

        "CT_real":
            y_test,

        "CT_pred":
            prediction,

        "error":
            error,

        "error_abs":
            abs_error,

        "error_sq":
            sq_error,

        "SSE_percent":
            sse_percentage,

        "fuera_0_1":
            outside_mask,
    })

    top_errors = (
        predictions_df
        .sort_values(
            "error_abs",
            ascending=False,
        )
        .head(10)
        .copy()
    )

    # ========================================================
    # 8. RESUMEN DE METRICAS
    # ========================================================

    metrics = pd.DataFrame([
        {
            "threshold":
                THRESHOLD,

            "n_development":
                len(dev),

            "n_test":
                len(test),

            "n_terms":
                n_terms,

            "test_R2":
                R2,

            "test_MAE":
                MAE,

            "test_RMSE":
                RMSE,

            "CT_pred_min":
                pred_min,

            "CT_pred_max":
                pred_max,

            "predicciones_fuera_0_1":
                n_outside,

            "porcentaje_fuera_0_1":
                pct_outside,

            "SSE_total":
                SSE,
        }
    ])

    # ========================================================
    # 9. GUARDAR RESULTADOS
    # ========================================================

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    metrics.to_csv(
        OUTPUT
        / "metricas_test_final.csv",
        index=False,
    )

    predictions_df.to_csv(
        OUTPUT
        / "predicciones_test.csv",
        index=False,
    )

    top_errors.to_csv(
        OUTPUT
        / "top10_errores.csv",
        index=False,
    )

    pd.DataFrame(
        active_terms
    ).to_csv(
        OUTPUT
        / "terminos_ecuacion_final.csv",
        index=False,
    )

    (
        OUTPUT
        / "ecuacion_final.txt"
    ).write_text(
        equation,
        encoding="utf-8",
    )

    # ========================================================
    # 10. IMPRIMIR RESULTADOS
    # ========================================================

    print()
    print("=" * 110)
    print("ECUACION FINAL AJUSTADA SOBRE DEVELOPMENT")
    print("=" * 110)

    print()
    print(
        equation
    )

    print()

    print(
        f"Numero de terminos activos: {n_terms}"
    )

    print()
    print("=" * 110)
    print("RESULTADOS EN TEST")
    print("=" * 110)

    print(
        f"R2 test:   {R2:.6f}"
    )

    print(
        f"MAE test:  {MAE:.6f}"
    )

    print(
        f"RMSE test: {RMSE:.6f}"
    )

    print()
    print(
        f"CT pred minimo: {pred_min:.6f}"
    )

    print(
        f"CT pred maximo: {pred_max:.6f}"
    )

    print()

    print(
        f"Predicciones fuera de [0,1]: "
        f"{n_outside}/{len(test)} "
        f"({pct_outside:.2f}%)"
    )

    print()
    print("=" * 110)
    print("10 MAYORES ERRORES")
    print("=" * 110)

    print(
        top_errors[
            [
                "OriginalIndex",
                "CT_real",
                "CT_pred",
                "error_abs",
                "error_sq",
                "SSE_percent",
                "fuera_0_1",
            ]
        ].to_string(
            index=False
        )
    )

    print()
    print("=" * 110)
    print("ARCHIVOS GUARDADOS")
    print("=" * 110)

    print(
        OUTPUT
    )

    print(
        "\n- metricas_test_final.csv"
    )

    print(
        "- predicciones_test.csv"
    )

    print(
        "- top10_errores.csv"
    )

    print(
        "- terminos_ecuacion_final.csv"
    )

    print(
        "- ecuacion_final.txt"
    )


if __name__ == "__main__":
    main()