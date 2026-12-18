# ============================================================
# EXPERIMENTO MLP + RESTRICCION CIRCULAR TA-CT
# Base grande: 607 muestras
#
# Circunferencia:
#     (TA - 1)^2 + (CT - 1)^2 = 1
#
# Loss:
#     L_total = L_sup + lambda_circle * L_circle
#
# IMPORTANTE:
# - No se utilizan las losses fisiologicas anteriores de TA/CT.
# - El early stopping usa SIEMPRE validation supervisada.
# - Se usa exactamente el mismo split para todos los lambdas.
# - Se reinicia la seed antes de cada entrenamiento.
# ============================================================


# ============================================================
# 1. IMPORTS
# ============================================================

from pathlib import Path
import copy
import random

import numpy as np
import pandas as pd

import torch
import torch.nn as nn

from torch.utils.data import (
    DataLoader,
    TensorDataset,
)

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

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


BATCH_SIZE = 16

LEARNING_RATE = 1e-3

EPOCHS = 2000

PATIENCE = 150

MIN_DELTA = 1e-6


# Lambdas a comparar
LAMBDA_CIRCLE_VALUES = [
    0.0,
    0.01,
    0.1,
    0.5,
    1.0,
]


# ============================================================
# 3. FEATURES Y TARGETS
# ============================================================

NETWORK_FEATURES = [

    "F0_Hz",

    "MFDR_L_s2",

    "OQ",

    "SQ",

    "ACFL_mL_s",

    "H1H2_dB",

    "SPL_dB",
]


TARGET_COLUMNS = [

    "TA",

    "CT",
]


# ============================================================
# 4. PATHS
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
    / "resultados_circunferencia_TA_CT"
)


OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

# ============================================================
# 5. SEEDS
# ============================================================

def set_seed(seed):

    random.seed(
        seed
    )

    np.random.seed(
        seed
    )

    torch.manual_seed(
        seed
    )

    if torch.cuda.is_available():

        torch.cuda.manual_seed(
            seed
        )

        torch.cuda.manual_seed_all(
            seed
        )


# ============================================================
# 6. MODELO
# ============================================================

class MLP(nn.Module):

    def __init__(self):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(
                7,
                64,
            ),

            nn.ReLU(),

            nn.Linear(
                64,
                64,
            ),

            nn.ReLU(),

            nn.Linear(
                64,
                32,
            ),

            nn.ReLU(),

            nn.Linear(
                32,
                2,
            ),

            nn.Sigmoid(),
        )


    def forward(
        self,
        x,
    ):

        return self.network(
            x
        )


# ============================================================
# 7. LOSS SUPERVISADA
# ============================================================

def supervised_loss(
    prediction,
    target,
):

    # --------------------------------
    # TA
    # --------------------------------

    loss_ta = torch.mean(

        (
            prediction[:, 0]
            -
            target[:, 0]
        )
        ** 2
    )


    # --------------------------------
    # CT
    # --------------------------------

    loss_ct = torch.mean(

        (
            prediction[:, 1]
            -
            target[:, 1]
        )
        ** 2
    )


    # Igual importancia para TA y CT

    loss_sup = (

        loss_ta
        +
        loss_ct

    ) / 2.0


    return (
        loss_sup,
        loss_ta,
        loss_ct,
    )


# ============================================================
# 8. LOSS DE CIRCUNFERENCIA
# ============================================================

def circle_loss(
    prediction,
):

    """
    Restriccion:

        (TA - 1)^2 + (CT - 1)^2 = 1

    Centro:
        (1, 1)

    Radio:
        1

    prediction[:, 0] = TA_hat
    prediction[:, 1] = CT_hat
    """

    ta_hat = (
        prediction[:, 0]
    )

    ct_hat = (
        prediction[:, 1]
    )


    # Distancia radial respecto del centro (1,1)

    radius_pred = torch.sqrt(

        (
            ta_hat
            -
            1.0
        )
        ** 2

        +

        (
            ct_hat
            -
            1.0
        )
        ** 2

        +

        1e-8
    )


    # Queremos radius = 1

    loss = torch.mean(

        (
            radius_pred
            -
            1.0
        )
        ** 2
    )


    return loss


# ============================================================
# 9. DISTANCIA A LA CIRCUNFERENCIA
# ============================================================

def circle_distance_numpy(
    prediction,
):

    ta_hat = (
        prediction[:, 0]
    )

    ct_hat = (
        prediction[:, 1]
    )


    radius = np.sqrt(

        (
            ta_hat
            -
            1.0
        )
        ** 2

        +

        (
            ct_hat
            -
            1.0
        )
        ** 2
    )


    distance = np.abs(

        radius
        -
        1.0
    )


    return distance


# ============================================================
# 10. CARGA DEL DATASET
# ============================================================

print()

print("=" * 100)

print(
    "EXPERIMENTO CIRCUNFERENCIA TA-CT"
)

print("=" * 100)

print(
    f"Device: {DEVICE}"
)

print(
    f"Seed: {SEED}"
)

print(
    "Circunferencia:"
)

print(
    "(TA - 1)^2 + (CT - 1)^2 = 1"
)


if not FEATURES_CSV.exists():

    raise FileNotFoundError(

        f"No se encontro:\n"
        f"{FEATURES_CSV}\n\n"
        f"Si tu DATA_DIR es distinto, "
        f"usa la misma ruta del script anterior."
    )


df = pd.read_csv(
    FEATURES_CSV
)


print()

print("=" * 100)

print(
    "DATASET"
)

print("=" * 100)

print(
    f"Muestras: {len(df)}"
)


# ============================================================
# 11. VERIFICAR COLUMNAS
# ============================================================

required_columns = (

    NETWORK_FEATURES
    +
    TARGET_COLUMNS
)


missing_columns = [

    column

    for column
    in required_columns

    if column
    not in df.columns
]


if missing_columns:

    raise ValueError(

        "Faltan columnas en el CSV:\n"

        +

        "\n".join(
            missing_columns
        )
    )


# ============================================================
# 12. X / Y
# ============================================================

X = (

    df[
        NETWORK_FEATURES
    ]

    .to_numpy(
        dtype=np.float32
    )
)


y = (

    df[
        TARGET_COLUMNS
    ]

    .to_numpy(
        dtype=np.float32
    )
)


# ============================================================
# 13. CARGAR SPLIT 607
# ============================================================

if not SPLIT_PATH.exists():

    raise FileNotFoundError(

        f"No se encontro el split:\n"
        f"{SPLIT_PATH}"
    )


split_data = np.load(
    SPLIT_PATH
)


train_idx = (
    split_data[
        "train_idx"
    ]
)


val_idx = (
    split_data[
        "val_idx"
    ]
)


test_idx = (
    split_data[
        "test_idx"
    ]
)


print()

print("=" * 100)

print(
    "SPLIT"
)

print("=" * 100)

print(
    f"Train:      {len(train_idx)}"
)

print(
    f"Validation: {len(val_idx)}"
)

print(
    f"Test:       {len(test_idx)}"
)


# ============================================================
# 14. NORMALIZACION
# ============================================================

# MUY IMPORTANTE:
# scaler ajustado solamente con train

scaler_X = StandardScaler()


X_train = (
    scaler_X
    .fit_transform(
        X[
            train_idx
        ]
    )
)


X_val = (
    scaler_X
    .transform(
        X[
            val_idx
        ]
    )
)


X_test = (
    scaler_X
    .transform(
        X[
            test_idx
        ]
    )
)


y_train = (
    y[
        train_idx
    ]
)


y_val = (
    y[
        val_idx
    ]
)


y_test = (
    y[
        test_idx
    ]
)


# ============================================================
# 15. TENSORES VALIDATION Y TEST
# ============================================================

X_val_tensor = torch.tensor(

    X_val,

    dtype=torch.float32,

    device=DEVICE,
)


y_val_tensor = torch.tensor(

    y_val,

    dtype=torch.float32,

    device=DEVICE,
)


X_test_tensor = torch.tensor(

    X_test,

    dtype=torch.float32,

    device=DEVICE,
)


# ============================================================
# 16. FUNCION DE ENTRENAMIENTO
# ============================================================

def train_model(
    lambda_circle,
):

    # --------------------------------------------------------
    # Seed
    # --------------------------------------------------------

    set_seed(
        SEED
    )


    # --------------------------------------------------------
    # Dataset train
    # --------------------------------------------------------

    X_train_tensor = torch.tensor(

        X_train,

        dtype=torch.float32,
    )


    y_train_tensor = torch.tensor(

        y_train,

        dtype=torch.float32,
    )


    train_dataset = TensorDataset(

        X_train_tensor,

        y_train_tensor,
    )


    # --------------------------------------------------------
    # DataLoader
    # --------------------------------------------------------

    generator = torch.Generator()

    generator.manual_seed(
        SEED
    )


    train_loader = DataLoader(

        train_dataset,

        batch_size=BATCH_SIZE,

        shuffle=True,

        generator=generator,
    )


    # --------------------------------------------------------
    # Modelo
    # --------------------------------------------------------

    # Reiniciar seed otra vez para garantizar
    # mismas condiciones iniciales

    set_seed(
        SEED
    )


    model = MLP().to(
        DEVICE
    )


    optimizer = torch.optim.Adam(

        model.parameters(),

        lr=LEARNING_RATE,
    )


    # --------------------------------------------------------
    # Early stopping
    # --------------------------------------------------------

    best_val_sup = np.inf

    best_state = None

    best_epoch = 0

    epochs_without_improvement = 0


    history = []


    # ========================================================
    # LOOP
    # ========================================================

    for epoch in range(
        1,
        EPOCHS + 1,
    ):

        model.train()


        train_total_sum = 0.0

        train_sup_sum = 0.0

        train_circle_sum = 0.0

        n_train = 0


        # ----------------------------------------------------
        # TRAIN
        # ----------------------------------------------------

        for (
            X_batch,
            y_batch,

        ) in train_loader:


            X_batch = X_batch.to(
                DEVICE
            )


            y_batch = y_batch.to(
                DEVICE
            )


            optimizer.zero_grad()


            prediction = model(
                X_batch
            )


            (
                loss_sup,
                loss_ta,
                loss_ct,

            ) = supervised_loss(

                prediction,
                y_batch,
            )


            loss_circle = circle_loss(
                prediction
            )


            loss_total = (

                loss_sup

                +

                lambda_circle
                *
                loss_circle
            )


            loss_total.backward()


            optimizer.step()


            batch_size = (
                X_batch.shape[0]
            )


            train_total_sum += (

                loss_total.item()
                *
                batch_size
            )


            train_sup_sum += (

                loss_sup.item()
                *
                batch_size
            )


            train_circle_sum += (

                loss_circle.item()
                *
                batch_size
            )


            n_train += (
                batch_size
            )


        # ----------------------------------------------------
        # PROMEDIOS TRAIN
        # ----------------------------------------------------

        train_total_epoch = (

            train_total_sum
            /
            n_train
        )


        train_sup_epoch = (

            train_sup_sum
            /
            n_train
        )


        train_circle_epoch = (

            train_circle_sum
            /
            n_train
        )


        # ----------------------------------------------------
        # VALIDATION
        # ----------------------------------------------------

        model.eval()


        with torch.no_grad():


            val_prediction = model(
                X_val_tensor
            )


            (
                val_sup,
                val_ta,
                val_ct,

            ) = supervised_loss(

                val_prediction,
                y_val_tensor,
            )


            val_circle = circle_loss(
                val_prediction
            )


            val_total = (

                val_sup

                +

                lambda_circle
                *
                val_circle
            )


        # ----------------------------------------------------
        # GUARDAR HISTORY
        # ----------------------------------------------------

        history.append(
            {
                "epoch":
                    epoch,

                "train_total":
                    train_total_epoch,

                "train_sup":
                    train_sup_epoch,

                "train_circle":
                    train_circle_epoch,

                "val_total":
                    val_total.item(),

                "val_sup":
                    val_sup.item(),

                "val_circle":
                    val_circle.item(),
            }
        )


        # ----------------------------------------------------
        # PRINT
        # ----------------------------------------------------

        if (
            epoch == 1
            or
            epoch % 50 == 0
        ):

            print(

                f"Epoch {epoch:4d} | "

                f"TrainTotal="
                f"{train_total_epoch:.6f} | "

                f"Sup="
                f"{train_sup_epoch:.6f} | "

                f"Circle="
                f"{train_circle_epoch:.6f} | "

                f"ValSup="
                f"{val_sup.item():.6f} | "

                f"ValCircle="
                f"{val_circle.item():.6f}"
            )


        # ----------------------------------------------------
        # EARLY STOPPING
        #
        # IMPORTANTE:
        # seleccionamos SIEMPRE por validation supervisada
        # ----------------------------------------------------

        current_val = (
            val_sup.item()
        )


        if current_val < (

            best_val_sup
            -
            MIN_DELTA
        ):

            best_val_sup = (
                current_val
            )


            best_epoch = (
                epoch
            )


            best_state = copy.deepcopy(
                model.state_dict()
            )


            epochs_without_improvement = 0


        else:

            epochs_without_improvement += 1


        if (
            epochs_without_improvement
            >= PATIENCE
        ):

            print()

            print(
                f"Early stopping epoch {epoch}"
            )

            break


    # ========================================================
    # RECUPERAR MEJOR MODELO
    # ========================================================

    if best_state is None:

        raise RuntimeError(
            "No se encontro best_state."
        )


    model.load_state_dict(
        best_state
    )


    model = model.to(
        DEVICE
    )


    print(
        f"Mejor epoch = {best_epoch}"
    )

    print(
        f"Mejor val supervisada = "
        f"{best_val_sup:.6f}"
    )


    return (
        model,
        history,
        best_epoch,
        best_val_sup,
    )


# ============================================================
# 17. FUNCION DE EVALUACION
# ============================================================

def evaluate_model(
    model,
    X_tensor,
    y_true,
):

    model.eval()


    with torch.no_grad():

        prediction = (

            model(
                X_tensor
            )

            .cpu()

            .numpy()
        )


    results = {}


    # --------------------------------------------------------
    # TA
    # --------------------------------------------------------

    ta_true = (
        y_true[:, 0]
    )


    ta_pred = (
        prediction[:, 0]
    )


    results[
        "TA_MAE"
    ] = mean_absolute_error(

        ta_true,
        ta_pred,
    )


    results[
        "TA_RMSE"
    ] = np.sqrt(

        mean_squared_error(

            ta_true,
            ta_pred,
        )
    )


    results[
        "TA_R2"
    ] = r2_score(

        ta_true,
        ta_pred,
    )


    # --------------------------------------------------------
    # CT
    # --------------------------------------------------------

    ct_true = (
        y_true[:, 1]
    )


    ct_pred = (
        prediction[:, 1]
    )


    results[
        "CT_MAE"
    ] = mean_absolute_error(

        ct_true,
        ct_pred,
    )


    results[
        "CT_RMSE"
    ] = np.sqrt(

        mean_squared_error(

            ct_true,
            ct_pred,
        )
    )


    results[
        "CT_R2"
    ] = r2_score(

        ct_true,
        ct_pred,
    )


    # --------------------------------------------------------
    # CIRCUNFERENCIA
    # --------------------------------------------------------

    circle_dist = (
        circle_distance_numpy(
            prediction
        )
    )


    results[
        "CircleDistanceMean"
    ] = np.mean(
        circle_dist
    )


    results[
        "CircleDistanceMedian"
    ] = np.median(
        circle_dist
    )


    results[
        "CircleDistanceMax"
    ] = np.max(
        circle_dist
    )


    return (
        results,
        prediction,
        circle_dist,
    )


# ============================================================
# 18. LOOP DE EXPERIMENTOS
# ============================================================

all_results = []


for lambda_circle in LAMBDA_CIRCLE_VALUES:


    print()

    print("=" * 100)

    print(
        f"LAMBDA CIRCLE = "
        f"{lambda_circle}"
    )

    print("=" * 100)


    # --------------------------------------------------------
    # ENTRENAR
    # --------------------------------------------------------

    (
        model,
        history,
        best_epoch,
        best_val_sup,

    ) = train_model(

        lambda_circle=lambda_circle
    )


    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    (
        val_results,
        val_prediction,
        val_circle_dist,

    ) = evaluate_model(

        model,
        X_val_tensor,
        y_val,
    )


    # --------------------------------------------------------
    # TEST
    # --------------------------------------------------------

    (
        test_results,
        test_prediction,
        test_circle_dist,

    ) = evaluate_model(

        model,
        X_test_tensor,
        y_test,
    )


    # ========================================================
    # PRINT VALIDATION
    # ========================================================

    print()

    print("-" * 100)

    print(
        "VALIDATION"
    )

    print("-" * 100)


    print()

    print(
        "TA"
    )

    print(
        f"  MAE  = "
        f"{val_results['TA_MAE']:.6f}"
    )

    print(
        f"  RMSE = "
        f"{val_results['TA_RMSE']:.6f}"
    )

    print(
        f"  R2   = "
        f"{val_results['TA_R2']:.6f}"
    )


    print()

    print(
        "CT"
    )

    print(
        f"  MAE  = "
        f"{val_results['CT_MAE']:.6f}"
    )

    print(
        f"  RMSE = "
        f"{val_results['CT_RMSE']:.6f}"
    )

    print(
        f"  R2   = "
        f"{val_results['CT_R2']:.6f}"
    )


    print()

    print(
        "Circunferencia"
    )

    print(

        f"  Distancia media = "
        f"{val_results['CircleDistanceMean']:.6f}"
    )

    print(

        f"  Distancia mediana = "
        f"{val_results['CircleDistanceMedian']:.6f}"
    )


    # ========================================================
    # PRINT TEST
    # ========================================================

    print()

    print("-" * 100)

    print(
        "TEST"
    )

    print("-" * 100)


    print()

    print(
        "TA"
    )

    print(
        f"  MAE  = "
        f"{test_results['TA_MAE']:.6f}"
    )

    print(
        f"  RMSE = "
        f"{test_results['TA_RMSE']:.6f}"
    )

    print(
        f"  R2   = "
        f"{test_results['TA_R2']:.6f}"
    )


    print()

    print(
        "CT"
    )

    print(
        f"  MAE  = "
        f"{test_results['CT_MAE']:.6f}"
    )

    print(
        f"  RMSE = "
        f"{test_results['CT_RMSE']:.6f}"
    )

    print(
        f"  R2   = "
        f"{test_results['CT_R2']:.6f}"
    )


    print()

    print(
        "Circunferencia"
    )

    print(

        f"  Distancia media = "
        f"{test_results['CircleDistanceMean']:.6f}"
    )

    print(

        f"  Distancia mediana = "
        f"{test_results['CircleDistanceMedian']:.6f}"
    )


    # ========================================================
    # GUARDAR RESULTADOS
    # ========================================================

    experiment_name = (

        f"lambda_circle_"
        f"{str(lambda_circle).replace('.', '_')}"
    )


    experiment_dir = (

        OUTPUT_DIR
        /
        experiment_name
    )


    experiment_dir.mkdir(

        parents=True,
        exist_ok=True,
    )


    # --------------------------------------------------------
    # HISTORY
    # --------------------------------------------------------

    pd.DataFrame(
        history
    ).to_csv(

        experiment_dir
        /
        "history.csv",

        index=False,
    )


    # --------------------------------------------------------
    # PREDICCIONES TEST
    # --------------------------------------------------------

    predictions_df = pd.DataFrame(
        {
            "DatasetIndex":
                test_idx,

            "TA_real":
                y_test[:, 0],

            "TA_pred":
                test_prediction[:, 0],

            "CT_real":
                y_test[:, 1],

            "CT_pred":
                test_prediction[:, 1],

            "CircleDistance":
                test_circle_dist,
        }
    )


    # Si existe OriginalIndex, también lo guardamos

    if (
        "OriginalIndex"
        in df.columns
    ):

        predictions_df.insert(

            1,

            "OriginalIndex",

            df.iloc[
                test_idx
            ][
                "OriginalIndex"
            ].to_numpy()
        )


    predictions_df.to_csv(

        experiment_dir
        /
        "predicciones_test.csv",

        index=False,
    )


    # --------------------------------------------------------
    # MODELO
    # --------------------------------------------------------

    torch.save(

        model.state_dict(),

        experiment_dir
        /
        "best_model.pt",
    )


    # --------------------------------------------------------
    # SCALER
    # --------------------------------------------------------

    np.savez(

        experiment_dir
        /
        "scaler_X.npz",

        mean=scaler_X.mean_,

        scale=scaler_X.scale_,
    )


    # --------------------------------------------------------
    # RESUMEN
    # --------------------------------------------------------

    row = {

        "LambdaCircle":
            lambda_circle,

        "BestEpoch":
            best_epoch,

        "BestValSup":
            best_val_sup,


        # VALIDATION

        "Val_TA_MAE":
            val_results[
                "TA_MAE"
            ],

        "Val_TA_RMSE":
            val_results[
                "TA_RMSE"
            ],

        "Val_TA_R2":
            val_results[
                "TA_R2"
            ],

        "Val_CT_MAE":
            val_results[
                "CT_MAE"
            ],

        "Val_CT_RMSE":
            val_results[
                "CT_RMSE"
            ],

        "Val_CT_R2":
            val_results[
                "CT_R2"
            ],

        "Val_CircleDistanceMean":
            val_results[
                "CircleDistanceMean"
            ],


        # TEST

        "Test_TA_MAE":
            test_results[
                "TA_MAE"
            ],

        "Test_TA_RMSE":
            test_results[
                "TA_RMSE"
            ],

        "Test_TA_R2":
            test_results[
                "TA_R2"
            ],

        "Test_CT_MAE":
            test_results[
                "CT_MAE"
            ],

        "Test_CT_RMSE":
            test_results[
                "CT_RMSE"
            ],

        "Test_CT_R2":
            test_results[
                "CT_R2"
            ],

        "Test_CircleDistanceMean":
            test_results[
                "CircleDistanceMean"
            ],

        "Test_CircleDistanceMedian":
            test_results[
                "CircleDistanceMedian"
            ],
    }


    all_results.append(
        row
    )


# ============================================================
# 19. TABLA FINAL
# ============================================================

results_df = pd.DataFrame(
    all_results
)


results_df.to_csv(

    OUTPUT_DIR
    /
    "comparacion_lambda_circle.csv",

    index=False,
)


# ============================================================
# 20. CAMBIOS RESPECTO DEL BASELINE
# ============================================================

baseline = (

    results_df[
        results_df[
            "LambdaCircle"
        ]
        ==
        0.0
    ]

    .iloc[0]
)


results_df[
    "Delta_TA_R2"
] = (

    results_df[
        "Test_TA_R2"
    ]

    -

    baseline[
        "Test_TA_R2"
    ]
)


results_df[
    "Delta_CT_R2"
] = (

    results_df[
        "Test_CT_R2"
    ]

    -

    baseline[
        "Test_CT_R2"
    ]
)


results_df[
    "TA_RMSE_change_percent"
] = (

    (
        results_df[
            "Test_TA_RMSE"
        ]

        -

        baseline[
            "Test_TA_RMSE"
        ]
    )

    /

    baseline[
        "Test_TA_RMSE"
    ]

    *

    100.0
)


results_df[
    "CT_RMSE_change_percent"
] = (

    (
        results_df[
            "Test_CT_RMSE"
        ]

        -

        baseline[
            "Test_CT_RMSE"
        ]
    )

    /

    baseline[
        "Test_CT_RMSE"
    ]

    *

    100.0
)


results_df.to_csv(

    OUTPUT_DIR
    /
    "comparacion_lambda_circle_con_cambios.csv",

    index=False,
)


# ============================================================
# 21. PRINT FINAL
# ============================================================

print()

print("=" * 140)

print(
    "COMPARACION FINAL"
)

print("=" * 140)


columns_to_print = [

    "LambdaCircle",

    "Test_TA_RMSE",

    "Test_TA_R2",

    "Delta_TA_R2",

    "TA_RMSE_change_percent",

    "Test_CT_RMSE",

    "Test_CT_R2",

    "Delta_CT_R2",

    "CT_RMSE_change_percent",

    "Test_CircleDistanceMean",
]


print(

    results_df[
        columns_to_print
    ]

    .to_string(
        index=False
    )
)


print()

print(
    "Interpretacion:"
)

print(
    "  Delta_R2 > 0 -> mejora respecto del baseline"
)

print(
    "  RMSE_change_percent < 0 -> mejora respecto del baseline"
)

print(
    "  CircleDistance menor -> mayor cumplimiento de la circunferencia"
)


print()

print(
    "Resultados guardados en:"
)

print(
    OUTPUT_DIR
)