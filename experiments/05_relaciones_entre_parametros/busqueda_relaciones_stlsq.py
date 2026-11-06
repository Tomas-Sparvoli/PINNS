"""Busca relaciones estaticas STLSQ.

La seleccion se realiza exclusivamente sobre las 516 muestras de desarrollo
(train + validation originales) mediante 5-fold cross-validation.

El conjunto de 91 muestras de test permanece completamente congelado.

Use:
    python busqueda_relaciones_stlsq.py

para realizar el barrido y seleccionar modelos.

Solo despues de cerrar la seleccion use:
    python busqueda_relaciones_stlsq.py --evaluar-test
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


# ============================================================
# CONFIGURACION
# ============================================================

BASE = Path(__file__).resolve().parent

DATASET = (
    Path.home()
    / "OneDrive/Escritorio/PhonationModel/"
      "dataset_features_1000_final.csv"
)

SPLIT = (
    BASE
    / "resultados_analisis_fisiologico/"
      "split_607/"
      "split_indices_607.npz"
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


TARGETS = [
    "LCA",
    "TA",
    "CT",
]


THRESHOLDS = [
    0,
    0.005,
    0.01,
    0.02,
    0.03,
    0.04,
    0.05,
    0.075,
    0.10,
    0.125,
    0.15,
    0.20,
    0.25,
    0.30,
    0.40,
    0.50,
    0.75,
    1.0,
    1.5,
    2.0,
    3.0,
]


N_SPLITS_CV = 5
RANDOM_STATE = 42


# ============================================================
# CARGA DEL SPLIT
# ============================================================

def load_partition(
    dataset,
    split_path,
    test,
):

    with np.load(split_path) as split:

        train, val, holdout = (
            split[f"{name}_idx"]
            for name in (
                "train",
                "val",
                "test",
            )
        )

        parts = (
            train,
            val,
            holdout,
        )

        if (
            any(
                idx.ndim != 1
                or idx.dtype.kind not in "iu"
                for idx in parts
            )
            or tuple(
                map(len, parts)
            ) != (
                425,
                91,
                91,
            )
            or not np.array_equal(
                np.sort(
                    np.concatenate(parts)
                ),
                np.arange(607),
            )
        ):

            raise ValueError(
                "Se requiere el split original "
                "de 425/91/91 sin solapamiento."
            )

        if test:

            names = (
                "test",
            )

            indices = holdout

        else:

            names = (
                "train",
                "val",
            )

            indices = np.concatenate(
                [
                    train,
                    val,
                ]
            )

        original = np.concatenate(
            [
                split[
                    f"{name}_original_idx"
                ]
                for name in names
            ]
        )


    # ========================================================
    # El CSV tiene una fila fisica por muestra.
    # Se leen solamente las filas correspondientes
    # a la particion solicitada.
    # ========================================================

    excluded = (
        set(range(607))
        - set(indices)
    )


    rows = pd.read_csv(

        dataset,

        skiprows=[
            idx + 1
            for idx in excluded
        ],

        usecols=[
            "OriginalIndex",
            *FEATURES,
            *TARGETS,
        ],

    )


    if len(rows) != len(indices):

        raise ValueError(
            "El CSV no coincide con "
            "el dataset de 607 muestras."
        )


    rows.index = np.sort(
        indices
    )


    rows = rows.loc[
        indices
    ]


    if not np.array_equal(
        rows[
            "OriginalIndex"
        ],
        original,
    ):

        raise ValueError(
            "OriginalIndex no coincide "
            "con la particion solicitada."
        )


    if not np.isfinite(
        rows[
            FEATURES
            + TARGETS
        ].to_numpy(
            dtype=float
        )
    ).all():

        raise ValueError(
            "La particion solicitada "
            "contiene valores no finitos."
        )


    return rows


# ============================================================
# CONSTRUCCION DE LA BIBLIOTECA
# ============================================================

def make_library(
    train,
    valid,
):

    # --------------------------------------------------------
    # Primer escalado:
    # estandarizacion de las siete features.
    #
    # z_x = (x - media) / sigma
    # --------------------------------------------------------

    inputs = StandardScaler()

    inputs.fit(
        train[
            FEATURES
        ]
    )


    X_train_z = inputs.transform(
        train[
            FEATURES
        ]
    )


    X_valid_z = inputs.transform(
        valid[
            FEATURES
        ]
    )


    # --------------------------------------------------------
    # Biblioteca polinomica de grado 2.
    #
    # Incluye:
    #
    # z_i
    # z_i^2
    # z_i * z_j
    #
    # No incluye termino constante porque el modelo
    # ya tiene intercepto.
    # --------------------------------------------------------

    polynomial = PolynomialFeatures(
        degree=2,
        include_bias=False,
    )


    raw_train = polynomial.fit_transform(
        X_train_z
    )


    raw_valid = polynomial.transform(
        X_valid_z
    )


    # --------------------------------------------------------
    # Segundo escalado:
    # estandarizacion de las columnas de la biblioteca.
    #
    # Esto hace comparable el threshold entre terminos.
    # --------------------------------------------------------

    terms = StandardScaler()

    terms.fit(
        raw_train
    )


    library_train = terms.transform(
        raw_train
    )


    library_valid = terms.transform(
        raw_valid
    )


    return (

        library_train,
        library_valid,

        (
            inputs,
            polynomial,
            terms,
        ),

    )


# ============================================================
# STLSQ
# ============================================================

def stlsq(
    library,
    y,
    threshold,
):

    # --------------------------------------------------------
    # El target tambien se normaliza internamente para que
    # el threshold tenga una interpretacion comparable.
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # Sequentially Thresholded Least Squares
    #
    # 1. Ajustar LS
    # 2. Eliminar coeficientes pequeños
    # 3. Reajustar
    # 4. Repetir hasta convergencia
    # --------------------------------------------------------

    while active.size:


        model = LinearRegression()

        model.fit(

            library[
                :,
                active
            ],

            (
                y
                - center
            )
            / scale,

        )


        keep = (

            np.abs(
                model.coef_
            )
            >= threshold

        )


        # ----------------------------------------------------
        # Si todos los terminos activos sobreviven,
        # terminamos.
        # ----------------------------------------------------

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


        # ----------------------------------------------------
        # Eliminar terminos pequeños y repetir.
        # ----------------------------------------------------

        active = active[
            keep
        ]


    # --------------------------------------------------------
    # Si todos los terminos fueron eliminados,
    # queda solamente la media.
    # --------------------------------------------------------

    return (

        center,

        np.zeros(
            library.shape[1]
        ),

    )


# ============================================================
# CONVERTIR MODELO A ECUACION EN VARIABLES z
# ============================================================

def convert_to_z_equation(
    target,
    intercept_scaled_library,
    coefficients_scaled_library,
    term_names,
    terms_scaler,
):

    # --------------------------------------------------------
    # Durante STLSQ trabajamos con las columnas polinomicas
    # nuevamente estandarizadas:
    #
    # p_std = (p - mu_p) / sigma_p
    #
    # Para publicar una ecuacion interpretable queremos:
    #
    # target = b0 + b1*z_F0 + b2*z_OQ^2 + ...
    #
    # Por eso deshacemos el segundo escalado.
    # --------------------------------------------------------

    coefficients_z = (

        coefficients_scaled_library
        / terms_scaler.scale_

    )


    intercept_z = (

        intercept_scaled_library
        - terms_scaler.mean_
        @ coefficients_z

    )


    equation = (

        f"{target} = "
        f"{intercept_z:.12g}"

    )


    active_terms = []


    for term, coef in zip(
        term_names,
        coefficients_z,
    ):

        if coef == 0:

            continue


        equation += (

            f" "
            f"{coef:+.12g}"
            f"*{term}"

        )


        active_terms.append(
            term
        )


    return (

        float(intercept_z),
        coefficients_z,
        equation,
        active_terms,

    )


# ============================================================
# BUSQUEDA PRINCIPAL
# ============================================================

def search(
    dev,
    output,
    split_digest,
):

    print(
        "=" * 120
    )

    print(
        "STLSQ - BUSQUEDA DE RELACIONES ESTATICAS"
    )

    print(
        "=" * 120
    )

    print(
        f"Muestras de desarrollo: {len(dev)}"
    )

    print(
        f"Cross-validation: {N_SPLITS_CV} folds"
    )

    print(
        f"Thresholds evaluados: {len(THRESHOLDS)}"
    )

    print(
        "Test utilizado durante seleccion: NO"
    )


    # ========================================================
    # 1. CROSS-VALIDATION
    # ========================================================

    folds = KFold(

        n_splits=N_SPLITS_CV,

        shuffle=True,

        random_state=RANDOM_STATE,

    )


    records = []


    for fold, (
        train_idx,
        val_idx,

    ) in enumerate(

        folds.split(dev),

        start=1,

    ):


        train = dev.iloc[
            train_idx
        ]


        valid = dev.iloc[
            val_idx
        ]


        (
            library,
            validation,
            _,

        ) = make_library(

            train,
            valid,

        )


        for target in TARGETS:


            y_train = (

                train[
                    target
                ]
                .to_numpy(
                    dtype=float
                )

            )


            y_valid = (

                valid[
                    target
                ]
                .to_numpy(
                    dtype=float
                )

            )


            for threshold in THRESHOLDS:


                (
                    intercept,
                    coefficients,

                ) = stlsq(

                    library,
                    y_train,
                    threshold,

                )


                prediction = (

                    intercept
                    + validation
                    @ coefficients

                )


                records.append(
                    dict(

                        target=target,

                        threshold=threshold,

                        fold=fold,

                        R2=r2_score(
                            y_valid,
                            prediction,
                        ),

                        MAE=mean_absolute_error(
                            y_valid,
                            prediction,
                        ),

                        n_terms=np.count_nonzero(
                            coefficients
                        ),

                    )
                )


    # ========================================================
    # 2. METRICAS POR FOLD
    # ========================================================

    scores = pd.DataFrame(
        records
    )


    # ========================================================
    # 3. RESUMEN DE CROSS-VALIDATION
    # ========================================================

    summary = (

        scores

        .groupby(
            [
                "target",
                "threshold",
            ],
            as_index=False,
        )

        .agg(

            cv_R2_mean=(
                "R2",
                "mean",
            ),

            cv_R2_std=(
                "R2",
                "std",
            ),

            cv_MAE_mean=(
                "MAE",
                "mean",
            ),

            cv_MAE_std=(
                "MAE",
                "std",
            ),

            cv_n_terms_mean=(
                "n_terms",
                "mean",
            ),

            cv_n_terms_std=(
                "n_terms",
                "std",
            ),

        )

    )


    # ========================================================
    # 4. AJUSTE FINAL DE CADA THRESHOLD SOBRE LAS 516 MUESTRAS
    #
    # Esto NO toca test.
    #
    # Sirve para obtener la ecuacion correspondiente a cada
    # punto de la curva rendimiento-vs-sparsity.
    # ========================================================

    (
        library_dev,
        _,
        (
            inputs,
            polynomial,
            terms,
        ),

    ) = make_library(

        dev,
        dev,

    )


    term_names = [

        term.replace(
            " ",
            "*",
        )

        for term
        in polynomial.get_feature_names_out(

            [
                f"z_{name}"
                for name in FEATURES
            ]

        )

    ]


    detailed_records = []

    all_models = {}


    for target in TARGETS:


        y_dev = (

            dev[
                target
            ]
            .to_numpy(
                dtype=float
            )

        )


        all_models[
            target
        ] = {}


        target_summary = (

            summary[
                summary[
                    "target"
                ]
                == target
            ]

            .copy()

        )


        for _, row in target_summary.iterrows():


            threshold = float(
                row[
                    "threshold"
                ]
            )


            (
                intercept_scaled,
                coefficients_scaled,

            ) = stlsq(

                library_dev,
                y_dev,
                threshold,

            )


            (
                intercept_z,
                coefficients_z,
                equation,
                active_terms,

            ) = convert_to_z_equation(

                target,

                intercept_scaled,

                coefficients_scaled,

                term_names,

                terms,

            )


            n_terms_final = (

                np.count_nonzero(
                    coefficients_z
                )

            )


            detailed_records.append(
                {

                    "target":
                        target,

                    "threshold":
                        threshold,

                    "cv_R2_mean":
                        row[
                            "cv_R2_mean"
                        ],

                    "cv_R2_std":
                        row[
                            "cv_R2_std"
                        ],

                    "cv_MAE_mean":
                        row[
                            "cv_MAE_mean"
                        ],

                    "cv_MAE_std":
                        row[
                            "cv_MAE_std"
                        ],

                    "cv_n_terms_mean":
                        row[
                            "cv_n_terms_mean"
                        ],

                    "cv_n_terms_std":
                        row[
                            "cv_n_terms_std"
                        ],

                    "n_terms":
                        n_terms_final,

                    "active_terms":
                        " | ".join(
                            active_terms
                        ),

                    "equation":
                        equation,

                }
            )


            all_models[
                target
            ][
                str(threshold)
            ] = {

                "intercept":
                    intercept_z,

                "coefficients":
                    coefficients_z.tolist(),

                "n_terms":
                    int(
                        n_terms_final
                    ),

                "equation":
                    equation,

            }


    detailed = pd.DataFrame(
        detailed_records
    )


    # ========================================================
    # 5. SELECCION AUTOMATICA
    #
    # Regla:
    #
    # - encontrar mejor R2 medio
    # - calcular limite de una desviacion estandar del error
    #   de la media
    # - entre candidatos dentro de ese margen:
    #       preferir menos terminos
    #
    # IMPORTANTE:
    # esta seleccion sirve como referencia.
    # Nosotros tambien vamos a inspeccionar manualmente
    # la curva rendimiento-vs-sparsity.
    # ========================================================

    winners = []

    selected_models = {}


    for target in TARGETS:


        candidates = (

            detailed[
                detailed[
                    "target"
                ]
                == target
            ]

            .copy()

        )


        best = candidates.loc[

            candidates[
                "cv_R2_mean"
            ]
            .idxmax()

        ]


        standard_error = (

            best[
                "cv_R2_std"
            ]
            / np.sqrt(
                N_SPLITS_CV
            )

        )


        cutoff = (

            best[
                "cv_R2_mean"
            ]
            - standard_error

        )


        eligible = candidates[

            candidates[
                "cv_R2_mean"
            ]
            >= cutoff

        ]


        winner = (

            eligible

            .sort_values(

                [
                    "n_terms",
                    "cv_n_terms_mean",
                    "cv_R2_std",
                    "cv_MAE_mean",
                    "threshold",
                ],

                ascending=[
                    True,
                    True,
                    True,
                    True,
                    False,
                ],

            )

            .iloc[0]

        )


        winner_dict = (
            winner.to_dict()
        )


        winner_dict[
            "R2_cutoff"
        ] = cutoff


        winner_dict[
            "best_cv_R2"
        ] = best[
            "cv_R2_mean"
        ]


        winners.append(
            winner_dict
        )


        threshold_key = str(
            float(
                winner[
                    "threshold"
                ]
            )
        )


        selected_models[
            target
        ] = (

            all_models[
                target
            ][
                threshold_key
            ]

        )


        selected_models[
            target
        ][
            "threshold"
        ] = float(
            winner[
                "threshold"
            ]
        )


    selected = pd.DataFrame(
        winners
    )


    # ========================================================
    # 6. GUARDAR RESULTADOS
    # ========================================================

    output.mkdir(
        parents=True,
        exist_ok=True,
    )


    scores.to_csv(

        output
        / "metricas_por_fold.csv",

        index=False,

    )


    # --------------------------------------------------------
    # Tabla resumida original
    # --------------------------------------------------------

    summary.to_csv(

        output
        / "barrido_stlsq.csv",

        index=False,

    )


    # --------------------------------------------------------
    # NUEVA TABLA:
    #
    # metricas + n_terms final + active_terms + equation
    # para CADA threshold.
    # --------------------------------------------------------

    detailed.to_csv(

        output
        / "barrido_stlsq_detallado.csv",

        index=False,

    )


    selected.to_csv(

        output
        / "modelos_seleccionados.csv",

        index=False,

    )


    # ========================================================
    # 7. MANIFEST PARA EVALUACION FINAL DE TEST
    # ========================================================

    manifest = {

        "split_sha256":
            split_digest,

        "features":
            FEATURES,

        "terms":
            term_names,

        "input_mean":
            inputs.mean_.tolist(),

        "input_scale":
            inputs.scale_.tolist(),

        "selected_models":
            selected_models,

        "all_models":
            all_models,

        "selection_method":
            "5-fold CV + one-standard-error sparsity rule",

        "n_development":
            len(dev),

        "n_test":
            91,

        "random_state":
            RANDOM_STATE,

    }


    (
        output
        / "modelos_stlsq.json"
    ).write_text(

        json.dumps(
            manifest,
            indent=2,
        ),

        encoding="utf-8",

    )


    # ========================================================
    # 8. MOSTRAR BARRIDO COMPLETO
    # ========================================================

    for target in TARGETS:


        current = (

            detailed[
                detailed[
                    "target"
                ]
                == target
            ]

            .sort_values(
                "threshold"
            )

        )


        print()

        print(
            "=" * 120
        )

        print(
            f"RENDIMIENTO VS SPARSITY - {target}"
        )

        print(
            "=" * 120
        )


        print(

            current[
                [
                    "threshold",

                    "cv_R2_mean",
                    "cv_R2_std",

                    "cv_MAE_mean",

                    "cv_n_terms_mean",
                    "cv_n_terms_std",

                    "n_terms",
                ]
            ]

            .to_string(
                index=False,
            )

        )


        print()

        print(
            "-" * 120
        )

        print(
            f"ECUACIONES POR THRESHOLD - {target}"
        )

        print(
            "-" * 120
        )


        for _, row in current.iterrows():


            print()

            print(

                f"threshold = "
                f"{row['threshold']:.4g}"

                f" | R2 CV = "
                f"{row['cv_R2_mean']:.4f}"

                f" +/- "
                f"{row['cv_R2_std']:.4f}"

                f" | terminos = "
                f"{int(row['n_terms'])}"

            )


            print(
                row[
                    "equation"
                ]
            )


    # ========================================================
    # 9. MOSTRAR SELECCION AUTOMATICA
    # ========================================================

    print()

    print(
        "=" * 120
    )

    print(
        "MODELOS SELECCIONADOS AUTOMATICAMENTE"
    )

    print(
        "=" * 120
    )


    print(

        selected[
            [
                "target",
                "threshold",

                "cv_R2_mean",
                "cv_R2_std",

                "cv_MAE_mean",

                "n_terms",

                "equation",
            ]
        ]

        .to_string(
            index=False,
        )

    )


    print()

    print(
        "=" * 120
    )

    print(
        "ARCHIVOS GUARDADOS"
    )

    print(
        "=" * 120
    )


    print(
        output
    )


    print(
        "\n- metricas_por_fold.csv"
    )

    print(
        "- barrido_stlsq.csv"
    )

    print(
        "- barrido_stlsq_detallado.csv"
    )

    print(
        "- modelos_seleccionados.csv"
    )

    print(
        "- modelos_stlsq.json"
    )


# ============================================================
# EVALUACION FINAL DE TEST
# ============================================================

def evaluate_test(
    args,
    split_digest,
):

    result = (

        args.output
        / "metricas_test.csv"

    )


    if result.exists():

        raise ValueError(

            "La evaluacion final ya existe en "
            f"{result}."

        )


    manifest_path = (

        args.output
        / "modelos_stlsq.json"

    )


    if not manifest_path.exists():

        raise ValueError(

            "No existe modelos_stlsq.json. "
            "Primero ejecute la busqueda STLSQ."

        )


    saved = json.loads(

        manifest_path.read_text(
            encoding="utf-8"
        )

    )


    if (

        saved[
            "split_sha256"
        ]
        != split_digest

        or saved[
            "features"
        ]
        != FEATURES

    ):

        raise ValueError(

            "El split o las features "
            "no coinciden con la seleccion guardada."

        )


    test = load_partition(

        args.dataset,
        args.split,

        test=True,

    )


    # --------------------------------------------------------
    # Estandarizacion usando exclusivamente parametros
    # aprendidos en las 516 muestras de development.
    # --------------------------------------------------------

    input_mean = np.asarray(
        saved[
            "input_mean"
        ]
    )


    input_scale = np.asarray(
        saved[
            "input_scale"
        ]
    )


    inputs = (

        test[
            FEATURES
        ]
        .to_numpy(
            dtype=float
        )

        - input_mean

    ) / input_scale


    polynomial = PolynomialFeatures(

        degree=2,
        include_bias=False,

    )


    polynomial.fit(

        np.zeros(
            (
                1,
                len(FEATURES),
            )
        )

    )


    library = polynomial.transform(
        inputs
    )


    rows = []


    for target in TARGETS:


        model = saved[
            "selected_models"
        ][
            target
        ]


        coefficients = np.asarray(

            model[
                "coefficients"
            ],

            dtype=float,

        )


        prediction = (

            model[
                "intercept"
            ]

            + library
            @ coefficients

        )


        rows.append(
            {

                "target":
                    target,

                "threshold":
                    model[
                        "threshold"
                    ],

                "n_terms":
                    model[
                        "n_terms"
                    ],

                "test_R2":
                    r2_score(

                        test[
                            target
                        ],

                        prediction,

                    ),

                "test_MAE":
                    mean_absolute_error(

                        test[
                            target
                        ],

                        prediction,

                    ),

                "n_test":
                    len(test),

            }
        )


    metrics = pd.DataFrame(
        rows
    )


    with result.open(

        "x",

        encoding="utf-8",

        newline="",

    ) as handle:


        metrics.to_csv(

            handle,

            index=False,

        )


    print()

    print(
        "=" * 100
    )

    print(
        "EVALUACION FINAL EN TEST"
    )

    print(
        "=" * 100
    )


    print(

        metrics.to_string(
            index=False
        )

    )


# ============================================================
# MAIN
# ============================================================

def main():


    parser = argparse.ArgumentParser(

        description=__doc__

    )


    parser.add_argument(

        "--dataset",

        type=Path,

        default=DATASET,

    )


    parser.add_argument(

        "--split",

        type=Path,

        default=SPLIT,

    )


    parser.add_argument(

        "--output",

        type=Path,

        default=(

            BASE
            / "resultados_analisis_fisiologico/"
              "stlsq_607"

        ),

    )


    parser.add_argument(

        "--evaluar-test",

        action="store_true",

        help=(

            "Evalua una sola vez por carpeta "
            "los tres modelos seleccionados."

        ),

    )


    args = parser.parse_args()


    split_digest = hashlib.sha256(

        args.split.read_bytes()

    ).hexdigest()


    if args.evaluar_test:


        evaluate_test(

            args,
            split_digest,

        )


    else:


        if (

            args.output
            / "metricas_test.csv"

        ).exists():


            parser.error(

                "La carpeta ya contiene una "
                "evaluacion final de test. "
                "Conserve ese registro."

            )


        development = load_partition(

            args.dataset,
            args.split,

            test=False,

        )


        search(

            development,
            args.output,
            split_digest,

        )


# ============================================================
# EJECUCION
# ============================================================

if __name__ == "__main__":

    main()
