# ============================================================
# EXPERIMENTO MLP + RESTRICCION PRODUCTO TA-CT
# Base grande: 607 muestras
#
# Restriccion:
#     L_product = mean((TA_hat * CT_hat)^2)
#
# Loss total:
#     L_total = L_sup + lambda_product * L_product
#
# PROTOCOLO:
# - Todos los modelos entrenan EXACTAMENTE 1000 epocas.
# - NO hay early stopping.
# - Durante las 1000 epocas se guarda el modelo con menor
#   perdida supervisada de validacion (val_sup).
# - Al finalizar las 1000 epocas se recupera ese mejor modelo.
# - Todos usan:
#       mismo split
#       misma arquitectura
#       misma seed
#       mismo optimizador
#       mismo numero de epocas
#       mismo criterio de seleccion
#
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


# Todos entrenan exactamente 1000 epocas
EPOCHS = 1000


# Valores de lambda a comparar
LAMBDA_PRODUCT_VALUES = [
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
    / "resultados_producto_TA_CT_1000_epochs"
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

    # --------------------------------------------------------
    # TA
    # --------------------------------------------------------

    loss_ta = torch.mean(

        (
            prediction[:, 0]
            -
            target[:, 0]
        )
        ** 2
    )


    # --------------------------------------------------------
    # CT
    # --------------------------------------------------------

    loss_ct = torch.mean(

        (
            prediction[:, 1]
            -
            target[:, 1]
        )
        ** 2
    )


    # --------------------------------------------------------
    # PROMEDIO
    # --------------------------------------------------------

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
# 8. LOSS DEL PRODUCTO TA * CT
# ============================================================

def product_loss(
    prediction,
):

    """
    Penaliza activacion simultanea alta de TA y CT.

    prediction[:, 0] = TA_hat
    prediction[:, 1] = CT_hat

    L_product =
        mean((TA_hat * CT_hat)^2)
    """

    ta_hat = (
        prediction[:, 0]
    )

    ct_hat = (
        prediction[:, 1]
    )


    product = (

        ta_hat
        *
        ct_hat
    )


    loss = torch.mean(

        product
        ** 2
    )


    return loss


# ============================================================
# 9. METRICA PRODUCTO TA * CT
# ============================================================

def product_metric_numpy(
    prediction,
):

    ta_hat = (
        prediction[:, 0]
    )

    ct_hat = (
        prediction[:, 1]
    )


    product = (

        ta_hat
        *
        ct_hat
    )


    return product


# ============================================================
# 10. CARGA DEL DATASET
# ============================================================

print()

print("=" * 100)

print(
    "EXPERIMENTO PRODUCTO TA-CT"
)

print("=" * 100)

print(
    f"Device: {DEVICE}"
)

print(
    f"Seed: {SEED}"
)

print(
    f"Epocas fijas: {EPOCHS}"
)

print(
    "Restriccion:"
)

print(
    "L_product = mean((TA_hat * CT_hat)^2)"
)


if not FEATURES_CSV.exists():

    raise FileNotFoundError(

        f"No se encontro:\n"
        f"{FEATURES_CSV}"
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

# El scaler se ajusta SOLO con train.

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
    lambda_product,
):

    # ========================================================
    # MISMA SEED EN CADA EXPERIMENTO
    # ========================================================

    set_seed(
        SEED
    )


    # ========================================================
    # DATASET DE TRAIN
    # ========================================================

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


    # ========================================================
    # DATALOADER
    # ========================================================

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


    # ========================================================
    # MODELO
    # ========================================================

    # Reiniciamos nuevamente la seed para asegurar
    # exactamente la misma inicializacion.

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


    # ========================================================
    # MEJOR MODELO SEGUN VALIDACION SUPERVISADA
    # ========================================================

    best_val_sup = np.inf

    best_state = None

    best_epoch = 0


    history = []


    # ========================================================
    # ENTRENAMIENTO FIJO DE 1000 EPOCAS
    # ========================================================

    for epoch in range(
        1,
        EPOCHS + 1,
    ):

        model.train()


        train_total_sum = 0.0

        train_sup_sum = 0.0

        train_product_sum = 0.0

        n_train = 0


        # ====================================================
        # TRAIN
        # ====================================================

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


            loss_product = product_loss(
                prediction
            )


            loss_total = (

                loss_sup

                +

                lambda_product
                *
                loss_product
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


            train_product_sum += (

                loss_product.item()
                *
                batch_size
            )


            n_train += (
                batch_size
            )


        # ====================================================
        # PROMEDIOS TRAIN
        # ====================================================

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


        train_product_epoch = (

            train_product_sum
            /
            n_train
        )


        # ====================================================
        # VALIDATION
        # ====================================================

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


            val_product = product_loss(
                val_prediction
            )


            val_total = (

                val_sup

                +

                lambda_product
                *
                val_product
            )


        # ====================================================
        # GUARDAR HISTORY
        # ====================================================

        history.append(
            {
                "epoch":
                    epoch,

                "train_total":
                    train_total_epoch,

                "train_sup":
                    train_sup_epoch,

                "train_product":
                    train_product_epoch,

                "val_total":
                    val_total.item(),

                "val_sup":
                    val_sup.item(),

                "val_ta":
                    val_ta.item(),

                "val_ct":
                    val_ct.item(),

                "val_product":
                    val_product.item(),
            }
        )


        # ====================================================
        # GUARDAR MEJOR MODELO
        #
        # IMPORTANTE:
        # SOLO usamos val_sup para seleccionar.
        # ====================================================

        current_val_sup = (
            val_sup.item()
        )


        if current_val_sup < best_val_sup:

            best_val_sup = (
                current_val_sup
            )


            best_epoch = (
                epoch
            )


            best_state = copy.deepcopy(
                model.state_dict()
            )


        # ====================================================
        # PRINT
        # ====================================================

        if (
            epoch == 1
            or
            epoch % 50 == 0
            or
            epoch == EPOCHS
        ):

            print(

                f"Epoch {epoch:4d}/{EPOCHS} | "

                f"TrainTotal="
                f"{train_total_epoch:.6f} | "

                f"Sup="
                f"{train_sup_epoch:.6f} | "

                f"Product="
                f"{train_product_epoch:.6f} | "

                f"ValSup="
                f"{val_sup.item():.6f} | "

                f"ValProduct="
                f"{val_product.item():.6f} | "

                f"BestEpoch="
                f"{best_epoch}"
            )


    # ========================================================
    # FIN DE LAS 1000 EPOCAS
    # ========================================================

    if best_state is None:

        raise RuntimeError(
            "No se encontro best_state."
        )


    # ========================================================
    # RECUPERAR EL MEJOR MODELO DE LAS 1000 EPOCAS
    # ========================================================

    model.load_state_dict(
        best_state
    )


    model = model.to(
        DEVICE
    )


    print()

    print(
        f"Entrenamiento completado: "
        f"{EPOCHS} epocas"
    )


    print(
        f"Mejor epoch dentro de "
        f"las {EPOCHS}: "
        f"{best_epoch}"
    )


    print(
        f"Mejor val supervisada: "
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


    # ========================================================
    # TA
    # ========================================================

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


    # ========================================================
    # CT
    # ========================================================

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


    # ========================================================
    # PRODUCTO TA * CT
    # ========================================================

    product_values = (

        product_metric_numpy(
            prediction
        )
    )


    results[
        "ProductMean"
    ] = np.mean(
        product_values
    )


    results[
        "ProductMedian"
    ] = np.median(
        product_values
    )


    results[
        "ProductMax"
    ] = np.max(
        product_values
    )


    return (
        results,
        prediction,
        product_values,
    )


# ============================================================
# 18. LOOP DE EXPERIMENTOS
# ============================================================

all_results = []


for lambda_product in LAMBDA_PRODUCT_VALUES:


    print()

    print("=" * 110)

    print(
        f"LAMBDA PRODUCT = "
        f"{lambda_product}"
    )

    print("=" * 110)


    # ========================================================
    # ENTRENAMIENTO
    # ========================================================

    (
        model,
        history,
        best_epoch,
        best_val_sup,

    ) = train_model(

        lambda_product=
            lambda_product
    )


    # ========================================================
    # VALIDATION
    # ========================================================

    (
        val_results,
        val_prediction,
        val_product_values,

    ) = evaluate_model(

        model,
        X_val_tensor,
        y_val,
    )


    # ========================================================
    # TEST
    # ========================================================

    (
        test_results,
        test_prediction,
        test_product_values,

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
        "Producto TA*CT"
    )


    print(
        f"  Producto medio   = "
        f"{val_results['ProductMean']:.6f}"
    )


    print(
        f"  Producto mediano = "
        f"{val_results['ProductMedian']:.6f}"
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
        "Producto TA*CT"
    )


    print(
        f"  Producto medio   = "
        f"{test_results['ProductMean']:.6f}"
    )


    print(
        f"  Producto mediano = "
        f"{test_results['ProductMedian']:.6f}"
    )


    # ========================================================
    # CARPETA DEL EXPERIMENTO
    # ========================================================

    experiment_name = (

        f"lambda_product_"
        f"{str(lambda_product).replace('.', '_')}"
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


    # ========================================================
    # GUARDAR HISTORY
    # ========================================================

    pd.DataFrame(
        history
    ).to_csv(

        experiment_dir
        /
        "history.csv",

        index=False,
    )


    # ========================================================
    # GUARDAR PREDICCIONES TEST
    # ========================================================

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

            "TAxCT":
                test_product_values,
        }
    )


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


    # ========================================================
    # GUARDAR MODELO
    # ========================================================

    torch.save(

        model.state_dict(),

        experiment_dir
        /
        "best_model.pt",
    )


    # ========================================================
    # GUARDAR SCALER
    # ========================================================

    np.savez(

        experiment_dir
        /
        "scaler_X.npz",

        mean=
            scaler_X.mean_,

        scale=
            scaler_X.scale_,
    )


    # ========================================================
    # GUARDAR RESUMEN
    # ========================================================

    row = {

        "LambdaProduct":
            lambda_product,

        "TotalEpochs":
            EPOCHS,

        "BestEpoch":
            best_epoch,

        "BestValSup":
            best_val_sup,


        # ----------------------------------------------------
        # VALIDATION
        # ----------------------------------------------------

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

        "Val_ProductMean":
            val_results[
                "ProductMean"
            ],

        "Val_ProductMedian":
            val_results[
                "ProductMedian"
            ],


        # ----------------------------------------------------
        # TEST
        # ----------------------------------------------------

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

        "Test_ProductMean":
            test_results[
                "ProductMean"
            ],

        "Test_ProductMedian":
            test_results[
                "ProductMedian"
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


# ============================================================
# 20. BASELINE
# ============================================================

baseline = (

    results_df[
        results_df[
            "LambdaProduct"
        ]
        ==
        0.0
    ]

    .iloc[0]
)


# ============================================================
# 21. DELTA R2
# ============================================================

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


# ============================================================
# 22. CAMBIO RMSE %
# ============================================================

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


# ============================================================
# 23. CAMBIO DEL PRODUCTO %
# ============================================================

results_df[
    "ProductMean_change_percent"
] = (

    (
        results_df[
            "Test_ProductMean"
        ]

        -

        baseline[
            "Test_ProductMean"
        ]
    )

    /

    baseline[
        "Test_ProductMean"
    ]

    *

    100.0
)


# ============================================================
# 24. GUARDAR RESULTADOS
# ============================================================

results_df.to_csv(

    OUTPUT_DIR
    /
    "comparacion_lambda_product_1000_epochs.csv",

    index=False,
)


# ============================================================
# 25. PRINT FINAL
# ============================================================

print()

print("=" * 160)

print(
    "COMPARACION FINAL - 1000 EPOCAS"
)

print("=" * 160)


columns_to_print = [

    "LambdaProduct",

    "TotalEpochs",

    "BestEpoch",

    "BestValSup",

    "Test_TA_RMSE",

    "Test_TA_R2",

    "Delta_TA_R2",

    "TA_RMSE_change_percent",

    "Test_CT_RMSE",

    "Test_CT_R2",

    "Delta_CT_R2",

    "CT_RMSE_change_percent",

    "Test_ProductMean",

    "ProductMean_change_percent",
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
    "  Todos los modelos entrenaron exactamente "
    f"{EPOCHS} epocas."
)

print(
    "  BestEpoch indica la epoca con menor "
    "validation supervisada dentro de las 1000."
)

print(
    "  Delta_R2 > 0 -> mejora respecto del baseline."
)

print(
    "  RMSE_change_percent < 0 -> mejora respecto del baseline."
)

print(
    "  ProductMean_change_percent < 0 -> "
    "menor coactivacion simultanea TA-CT."
)


print()

print(
    "Resultados guardados en:"
)

print(
    OUTPUT_DIR
)