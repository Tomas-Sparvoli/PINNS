# ============================================================
# EXPERIMENTO: TRANSFERENCIA DE GUIA FISIOLOGICA
#
# BASE GRANDE (607):
#   Se utiliza SOLAMENTE para construir las relaciones
#   fisiologicas CT y TA.
#
#   CT:
#       STLSQ cuadratico
#       threshold = 0.60
#
#   TA:
#       Ridge cuadratico
#       alpha = 0.1
#
#   Ambas relaciones se ajustan sobre las 425 muestras TRAIN
#   de la base de 607 y luego quedan CONGELADAS.
#
#
# BASE PEQUEÑA (122):
#   Se utiliza SOLAMENTE para entrenar/evaluar la MLP.
#
#   Split:
#       Train      = 84
#       Validation = 19
#       Test       = 19
#
#
# COMPARACION:
#
#   1) SIN FISICA
#       lambda_CT = 0
#       lambda_TA = 0
#
#   2) CON FISICA
#       lambda_CT = 1
#       lambda_TA = 1
#
#
# IMPORTANTE:
#   Las ecuaciones NO se reajustan con las 122 muestras.
# ============================================================


import random
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn

from torch.utils.data import (
    TensorDataset,
    DataLoader,
)

from sklearn.model_selection import train_test_split

from sklearn.preprocessing import (
    StandardScaler,
    PolynomialFeatures,
)

from sklearn.linear_model import (
    LinearRegression,
    Ridge,
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


# ============================================================
# 1. CONFIGURACION
# ============================================================

SEED = 42


DATA_DIR = (
    Path.home()
    / "OneDrive"
    / "Escritorio"
    / "PhonationModel"
)


BASE_DIR = (
    Path(__file__).resolve().parent
)


# ============================================================
# BASE GRANDE DE 607
# ============================================================

FEATURES_607_CSV = (
    DATA_DIR
    / "dataset_features_1000_final.csv"
)

COMPLETE_1000_CSV = (
    DATA_DIR
    / "dataset_sintetico_1000_completo.csv"
)


SPLIT_607_PATH = (
    BASE_DIR.parent
    / "05_relaciones_entre_parametros"
    / "resultados_analisis_fisiologico"
    / "split_607"
    / "split_indices_607.npz"
)


# ============================================================
# BASE PEQUEÑA DE 122
# ============================================================

FEATURES_122_CSV = (
    DATA_DIR
    / "dataset_features_200_final.csv"
)

COMPLETE_200_CSV = (
    DATA_DIR
    / "dataset_sintetico_200_completo.csv"
)


# ============================================================
# OUTPUT
# ============================================================

OUTPUT_DIR = (
    BASE_DIR
    / "resultados_transferencia_607_a_122"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# 2. HIPERPARAMETROS
# ============================================================

BATCH_SIZE = 16

LEARNING_RATE = 1e-3

EPOCHS = 2000

PATIENCE = 150

MIN_DELTA = 1e-6


# ============================================================
# 3. RELACIONES FISIOLOGICAS
# ============================================================

CT_THRESHOLD = 0.60

TA_ALPHA = 0.1


# P80 OOF calculado SOLO dentro de las 425 muestras train
# de la base grande.

DELTA_CT = 0.200895

DELTA_TA = 0.225648


# ============================================================
# 4. EXPERIMENTOS
# ============================================================

EXPERIMENTS = {

    "sin_fisica": {
        "lambda_CT": 0.0,
        "lambda_TA": 0.0,
    },

    "con_fisica": {
        "lambda_CT": 1.0,
        "lambda_TA": 1.0,
    },
}


# ============================================================
# 5. FEATURES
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


CT_FEATURES = NETWORK_FEATURES.copy()


TA_FEATURES = [
    "GlotticAngle",
    "Ag_CV_percent",
    "StrainVF",
    "Psub_mean_Pa",
]


TARGET_COLUMNS = [
    "TA",
    "CT",
]


# ============================================================
# 6. REPRODUCIBILIDAD
# ============================================================

def set_seed():

    random.seed(SEED)

    np.random.seed(SEED)

    torch.manual_seed(SEED)

    if torch.cuda.is_available():

        torch.cuda.manual_seed(SEED)

        torch.cuda.manual_seed_all(SEED)


set_seed()


# ============================================================
# 7. DEVICE
# ============================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


print()

print("=" * 100)
print("EXPERIMENTO TRANSFERENCIA 607 -> 122")
print("=" * 100)

print(
    f"Device: {device}"
)

print(
    f"Seed: {SEED}"
)

print(
    f"Delta CT: {DELTA_CT}"
)

print(
    f"Delta TA: {DELTA_TA}"
)

print(
    "LCA fijo = 0.5"
)


# ============================================================
# 8. ALINEAR DATASET COMPLETO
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
                "OriginalIndex incompatible con dataset completo."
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
# 9. STLSQ
# ============================================================

def stlsq(
    X,
    y,
    threshold,
    max_iter=100,
):

    active = np.ones(
        X.shape[1],
        dtype=bool,
    )


    coef = np.zeros(
        X.shape[1],
        dtype=float,
    )


    intercept = 0.0


    for _ in range(max_iter):

        previous_active = (
            active.copy()
        )


        if not np.any(active):

            intercept = float(
                np.mean(y)
            )

            coef[:] = 0.0

            break


        model = LinearRegression()


        model.fit(
            X[:, active],
            y,
        )


        current_coef = (
            model.coef_
        )


        indices_active = (
            np.where(active)[0]
        )


        keep = (
            np.abs(
                current_coef
            )
            >= threshold
        )


        active[:] = False


        active[
            indices_active[
                keep
            ]
        ] = True


        if np.array_equal(
            active,
            previous_active,
        ):

            break


    coef[:] = 0.0


    if np.any(active):

        model = LinearRegression()


        model.fit(
            X[:, active],
            y,
        )


        coef[
            active
        ] = (
            model.coef_
        )


        intercept = float(
            model.intercept_
        )


    else:

        intercept = float(
            np.mean(y)
        )


    return (
        intercept,
        coef,
        active,
    )


# ============================================================
# 10. MODELO REFERENCIA CT
# ============================================================

def fit_ct_reference(
    X_train,
    y_train,
):

    input_scaler = (
        StandardScaler()
    )


    Z = (
        input_scaler
        .fit_transform(
            X_train
        )
    )


    poly = PolynomialFeatures(
        degree=2,
        include_bias=False,
    )


    Phi = (
        poly
        .fit_transform(Z)
    )


    poly_scaler = (
        StandardScaler()
    )


    Phi_std = (
        poly_scaler
        .fit_transform(
            Phi
        )
    )


    y_mean = float(
        np.mean(y_train)
    )


    y_std = float(
        np.std(y_train)
    )


    y_scaled = (
        y_train
        - y_mean
    ) / y_std


    (
        intercept,
        coef,
        active,

    ) = stlsq(

        Phi_std,
        y_scaled,

        threshold=CT_THRESHOLD,
    )


    return {

        "input_scaler":
            input_scaler,

        "poly":
            poly,

        "poly_scaler":
            poly_scaler,

        "y_mean":
            y_mean,

        "y_std":
            y_std,

        "intercept":
            intercept,

        "coef":
            coef,

        "active":
            active,
    }


def predict_ct_reference(
    model,
    X,
):

    Z = (
        model["input_scaler"]
        .transform(X)
    )


    Phi = (
        model["poly"]
        .transform(Z)
    )


    Phi_std = (
        model["poly_scaler"]
        .transform(Phi)
    )


    y_scaled = (

        model["intercept"]

        +

        Phi_std
        @
        model["coef"]
    )


    prediction = (

        model["y_mean"]

        +

        model["y_std"]
        *
        y_scaled
    )


    return prediction


# ============================================================
# 11. MODELO REFERENCIA TA
# ============================================================

def fit_ta_reference(
    X_train,
    y_train,
):

    input_scaler = (
        StandardScaler()
    )


    Z = (
        input_scaler
        .fit_transform(
            X_train
        )
    )


    poly = PolynomialFeatures(
        degree=2,
        include_bias=False,
    )


    Phi = (
        poly
        .fit_transform(Z)
    )


    poly_scaler = (
        StandardScaler()
    )


    Phi_std = (
        poly_scaler
        .fit_transform(Phi)
    )


    ridge = Ridge(
        alpha=TA_ALPHA
    )


    ridge.fit(
        Phi_std,
        y_train,
    )


    return {

        "input_scaler":
            input_scaler,

        "poly":
            poly,

        "poly_scaler":
            poly_scaler,

        "ridge":
            ridge,
    }


def predict_ta_reference(
    model,
    X,
):

    Z = (
        model["input_scaler"]
        .transform(X)
    )


    Phi = (
        model["poly"]
        .transform(Z)
    )


    Phi_std = (
        model["poly_scaler"]
        .transform(Phi)
    )


    return (
        model["ridge"]
        .predict(Phi_std)
    )


# ============================================================
# 12. CARGAR BASE GRANDE
# ============================================================

print()

print("=" * 100)
print("BASE DE CONOCIMIENTO - 607")
print("=" * 100)


df_607 = pd.read_csv(
    FEATURES_607_CSV
)


df_1000 = pd.read_csv(
    COMPLETE_1000_CSV
)


bio_607 = align_complete_to_features(
    df_607,
    df_1000,
)


print(
    f"Muestras features: {len(df_607)}"
)


# ============================================================
# 13. SPLIT BASE GRANDE
# ============================================================

with np.load(
    SPLIT_607_PATH
) as split:

    train_607_idx = (
        split["train_idx"]
    )

    val_607_idx = (
        split["val_idx"]
    )

    test_607_idx = (
        split["test_idx"]
    )


print(
    f"Train usado para referencias: "
    f"{len(train_607_idx)}"
)


print(
    f"Validation NO usada: "
    f"{len(val_607_idx)}"
)


print(
    f"Test NO usado: "
    f"{len(test_607_idx)}"
)


# ============================================================
# 14. AJUSTAR Y CONGELAR CT CON 607
# ============================================================

X_ct_607 = (

    df_607[
        CT_FEATURES
    ]

    .to_numpy(
        dtype=float
    )
)


y_ct_607 = (

    df_607[
        "CT"
    ]

    .to_numpy(
        dtype=float
    )
)


ct_reference_model = (
    fit_ct_reference(

        X_ct_607[
            train_607_idx
        ],

        y_ct_607[
            train_607_idx
        ],
    )
)


print()

print(
    "CT reference:"
)

print(
    f"  STLSQ threshold = "
    f"{CT_THRESHOLD}"
)

print(
    f"  Terminos activos = "
    f"{np.sum(ct_reference_model['active'])}"
)


# ============================================================
# 15. AJUSTAR Y CONGELAR TA CON 607
# ============================================================

X_ta_607 = (

    bio_607[
        TA_FEATURES
    ]

    .to_numpy(
        dtype=float
    )
)


y_ta_607 = (

    df_607[
        "TA"
    ]

    .to_numpy(
        dtype=float
    )
)


ta_reference_model = (
    fit_ta_reference(

        X_ta_607[
            train_607_idx
        ],

        y_ta_607[
            train_607_idx
        ],
    )
)


print()

print(
    "TA reference:"
)

print(
    f"  Ridge alpha = "
    f"{TA_ALPHA}"
)


print()

print(
    "RELACIONES CONGELADAS."
)

print(
    "A partir de este punto NO se vuelven a ajustar."
)


# ============================================================
# 16. CARGAR BASE PEQUEÑA
# ============================================================

print()

print("=" * 100)
print("BASE PARA ENTRENAMIENTO DE LA MLP - 122")
print("=" * 100)


df_122 = pd.read_csv(
    FEATURES_122_CSV
)


df_200 = pd.read_csv(
    COMPLETE_200_CSV
)


bio_122 = align_complete_to_features(
    df_122,
    df_200,
)


print(
    f"Features finales: "
    f"{len(df_122)}"
)


print(
    f"Dataset completo: "
    f"{len(df_200)}"
)


# ============================================================
# 17. GENERAR REFERENCIAS EN LAS 122
#
# IMPORTANTE:
# solamente PREDICT.
# NO FIT.
# ============================================================

X_ct_122 = (

    df_122[
        CT_FEATURES
    ]

    .to_numpy(
        dtype=float
    )
)


X_ta_122 = (

    bio_122[
        TA_FEATURES
    ]

    .to_numpy(
        dtype=float
    )
)


ct_ref_raw = (
    predict_ct_reference(
        ct_reference_model,
        X_ct_122,
    )
)


ta_ref_raw = (
    predict_ta_reference(
        ta_reference_model,
        X_ta_122,
    )
)


ct_ref = np.clip(
    ct_ref_raw,
    0.0,
    1.0,
)


ta_ref = np.clip(
    ta_ref_raw,
    0.0,
    1.0,
)


print()

print(
    f"CT ref 122 min/max: "
    f"{np.min(ct_ref):.4f} / "
    f"{np.max(ct_ref):.4f}"
)


print(
    f"TA ref 122 min/max: "
    f"{np.min(ta_ref):.4f} / "
    f"{np.max(ta_ref):.4f}"
)


# ============================================================
# 18. DATOS DE LA MLP
# ============================================================

X = (

    df_122[
        NETWORK_FEATURES
    ]

    .to_numpy(
        dtype=np.float32
    )
)


y = (

    df_122[
        TARGET_COLUMNS
    ]

    .to_numpy(
        dtype=np.float32
    )
)


# ============================================================
# EXPERIMENTO MULTISEMILLA
# ============================================================

SEEDS = [
    10,
    20,
    30,
    40,
    42,
    50,
    60,
    70,
    80,
    90,
]


EXPERIMENTS = {

    "sin_fisica": {
        "lambda_CT": 0.0,
        "lambda_TA": 0.0,
    },

    "con_fisica": {
        "lambda_CT": 1.0,
        "lambda_TA": 1.0,
    },
}


# ============================================================
# MODELO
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

        return self.network(x)


# ============================================================
# LOSSES
# ============================================================

def supervised_loss(
    prediction,
    target,
):

    loss_ta = torch.mean(
        (
            prediction[:, 0]
            -
            target[:, 0]
        ) ** 2
    )


    loss_ct = torch.mean(
        (
            prediction[:, 1]
            -
            target[:, 1]
        ) ** 2
    )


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


def band_loss(
    prediction,
    reference,
    delta,
):

    distance = torch.abs(
        prediction
        -
        reference
    )


    violation = torch.relu(
        distance
        -
        delta
    )


    return torch.mean(
        violation ** 2
    )


# ============================================================
# SEED
# ============================================================

def set_seed(
    seed,
):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed(seed)

        torch.cuda.manual_seed_all(seed)


# ============================================================
# ENTRENAR UN MODELO
# ============================================================

def train_one_model(
    seed,
    lambda_CT,
    lambda_TA,
    X_train_scaled,
    X_val_scaled,
    y_train,
    y_val,
    ct_ref_train,
    ct_ref_val,
    ta_ref_train,
    ta_ref_val,
):

    set_seed(seed)


    X_train_tensor = torch.tensor(
        X_train_scaled,
        dtype=torch.float32,
    )


    y_train_tensor = torch.tensor(
        y_train,
        dtype=torch.float32,
    )


    ct_train_tensor = torch.tensor(
        ct_ref_train,
        dtype=torch.float32,
    )


    ta_train_tensor = torch.tensor(
        ta_ref_train,
        dtype=torch.float32,
    )


    X_val_tensor = torch.tensor(
        X_val_scaled,
        dtype=torch.float32,
        device=device,
    )


    y_val_tensor = torch.tensor(
        y_val,
        dtype=torch.float32,
        device=device,
    )


    ct_val_tensor = torch.tensor(
        ct_ref_val,
        dtype=torch.float32,
        device=device,
    )


    ta_val_tensor = torch.tensor(
        ta_ref_val,
        dtype=torch.float32,
        device=device,
    )


    train_dataset = TensorDataset(

        X_train_tensor,

        y_train_tensor,

        ct_train_tensor,

        ta_train_tensor,
    )


    generator = torch.Generator()

    generator.manual_seed(
        seed
    )


    train_loader = DataLoader(

        train_dataset,

        batch_size=BATCH_SIZE,

        shuffle=True,

        generator=generator,
    )


    set_seed(seed)


    model = MLP().to(
        device
    )


    optimizer = torch.optim.Adam(

        model.parameters(),

        lr=LEARNING_RATE,
    )


    best_val_sup = np.inf

    best_state = None

    best_epoch = 0

    epochs_without_improvement = 0


    for epoch in range(
        1,
        EPOCHS + 1,
    ):

        # ====================================================
        # TRAIN
        # ====================================================

        model.train()


        for (
            X_batch,
            y_batch,
            ct_batch,
            ta_batch,

        ) in train_loader:


            X_batch = X_batch.to(
                device
            )


            y_batch = y_batch.to(
                device
            )


            ct_batch = ct_batch.to(
                device
            )


            ta_batch = ta_batch.to(
                device
            )


            optimizer.zero_grad()


            prediction = model(
                X_batch
            )


            (
                loss_sup,
                _,
                _,

            ) = supervised_loss(

                prediction,
                y_batch,
            )


            loss_ta_phys = band_loss(

                prediction[:, 0],

                ta_batch,

                DELTA_TA,
            )


            loss_ct_phys = band_loss(

                prediction[:, 1],

                ct_batch,

                DELTA_CT,
            )


            loss_total = (

                loss_sup

                +

                lambda_TA
                *
                loss_ta_phys

                +

                lambda_CT
                *
                loss_ct_phys
            )


            loss_total.backward()

            optimizer.step()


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
                _,
                _,

            ) = supervised_loss(

                val_prediction,
                y_val_tensor,
            )


        current_val = (
            val_sup.item()
        )


        # ====================================================
        # EARLY STOPPING:
        # SIEMPRE VALIDATION SUPERVISADA
        # ====================================================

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


            best_state = {

                key:
                    value
                    .cpu()
                    .clone()

                for key, value
                in model.state_dict().items()
            }


            epochs_without_improvement = 0


        else:

            epochs_without_improvement += 1


        if (
            epochs_without_improvement
            >= PATIENCE
        ):

            break


    if best_state is None:

        raise RuntimeError(
            "No se encontro best_state."
        )


    model.load_state_dict(
        best_state
    )


    model = model.to(
        device
    )


    return (
        model,
        best_epoch,
        best_val_sup,
    )


# ============================================================
# DATOS BASE 122
# ============================================================

X = (

    df_122[
        NETWORK_FEATURES
    ]

    .to_numpy(
        dtype=np.float32
    )
)


y = (

    df_122[
        TARGET_COLUMNS
    ]

    .to_numpy(
        dtype=np.float32
    )
)


# ============================================================
# RESULTADOS
# ============================================================

all_results = []


# ============================================================
# LOOP DE SEEDS
# ============================================================

for seed in SEEDS:

    print()

    print("=" * 110)

    print(
        f"SEED {seed}"
    )

    print("=" * 110)


    # ========================================================
    # SPLIT
    # ========================================================

    indices = np.arange(
        len(df_122)
    )


    train_val_idx, test_idx = (
        train_test_split(

            indices,

            test_size=0.15,

            random_state=seed,

            shuffle=True,
        )
    )


    val_relative_size = (
        0.15
        /
        0.85
    )


    train_idx, val_idx = (
        train_test_split(

            train_val_idx,

            test_size=val_relative_size,

            random_state=seed,

            shuffle=True,
        )
    )


    print(
        f"Train={len(train_idx)} | "
        f"Val={len(val_idx)} | "
        f"Test={len(test_idx)}"
    )


    # ========================================================
    # NORMALIZACION:
    # SOLO TRAIN DEL SPLIT ACTUAL
    # ========================================================

    scaler_X = StandardScaler()


    X_train_scaled = (
        scaler_X
        .fit_transform(
            X[train_idx]
        )
    )


    X_val_scaled = (
        scaler_X
        .transform(
            X[val_idx]
        )
    )


    X_test_scaled = (
        scaler_X
        .transform(
            X[test_idx]
        )
    )


    y_train = (
        y[train_idx]
    )


    y_val = (
        y[val_idx]
    )


    y_test = (
        y[test_idx]
    )


    ct_ref_train = (
        ct_ref[train_idx]
        .astype(np.float32)
    )


    ct_ref_val = (
        ct_ref[val_idx]
        .astype(np.float32)
    )


    ct_ref_test = (
        ct_ref[test_idx]
        .astype(np.float32)
    )


    ta_ref_train = (
        ta_ref[train_idx]
        .astype(np.float32)
    )


    ta_ref_val = (
        ta_ref[val_idx]
        .astype(np.float32)
    )


    ta_ref_test = (
        ta_ref[test_idx]
        .astype(np.float32)
    )


    # ========================================================
    # DOS EXPERIMENTOS PARA EL MISMO SPLIT
    # ========================================================

    for (
        experiment_name,
        config,

    ) in EXPERIMENTS.items():


        print()

        print(
            f"{experiment_name}"
        )


        model, best_epoch, best_val = (
            train_one_model(

                seed=seed,

                lambda_CT=config[
                    "lambda_CT"
                ],

                lambda_TA=config[
                    "lambda_TA"
                ],

                X_train_scaled=
                    X_train_scaled,

                X_val_scaled=
                    X_val_scaled,

                y_train=
                    y_train,

                y_val=
                    y_val,

                ct_ref_train=
                    ct_ref_train,

                ct_ref_val=
                    ct_ref_val,

                ta_ref_train=
                    ta_ref_train,

                ta_ref_val=
                    ta_ref_val,
            )
        )


        # ====================================================
        # TEST
        # ====================================================

        X_test_tensor = torch.tensor(

            X_test_scaled,

            dtype=torch.float32,

            device=device,
        )


        model.eval()


        with torch.no_grad():

            prediction = (

                model(
                    X_test_tensor
                )

                .cpu()

                .numpy()
            )


        # ====================================================
        # METRICAS TA / CT
        # ====================================================

        for i, target in enumerate(
            TARGET_COLUMNS
        ):

            true_values = (
                y_test[:, i]
            )


            pred_values = (
                prediction[:, i]
            )


            mae = mean_absolute_error(

                true_values,

                pred_values,
            )


            rmse = np.sqrt(

                mean_squared_error(

                    true_values,

                    pred_values,
                )
            )


            r2 = r2_score(

                true_values,

                pred_values,
            )


            all_results.append(
                {
                    "Seed":
                        seed,

                    "Experiment":
                        experiment_name,

                    "Target":
                        target,

                    "MAE":
                        mae,

                    "RMSE":
                        rmse,

                    "R2":
                        r2,

                    "BestEpoch":
                        best_epoch,

                    "BestValSup":
                        best_val,
                }
            )


            print(

                f"  {target}: "

                f"MAE={mae:.4f} | "

                f"RMSE={rmse:.4f} | "

                f"R2={r2:.4f}"
            )


# ============================================================
# DATAFRAME COMPLETO
# ============================================================

results_df = pd.DataFrame(
    all_results
)


results_df.to_csv(

    OUTPUT_DIR
    /
    "resultados_multiseed.csv",

    index=False,
)


# ============================================================
# COMPARACION PAREADA
# ============================================================

baseline = (

    results_df[
        results_df[
            "Experiment"
        ]
        ==
        "sin_fisica"
    ]

    .set_index(
        [
            "Seed",
            "Target",
        ]
    )
)


physics = (

    results_df[
        results_df[
            "Experiment"
        ]
        ==
        "con_fisica"
    ]

    .set_index(
        [
            "Seed",
            "Target",
        ]
    )
)


comparison = (
    physics[
        [
            "MAE",
            "RMSE",
            "R2",
        ]
    ]

    .rename(
        columns={
            "MAE":
                "MAE_fisica",

            "RMSE":
                "RMSE_fisica",

            "R2":
                "R2_fisica",
        }
    )

    .join(

        baseline[
            [
                "MAE",
                "RMSE",
                "R2",
            ]
        ]

        .rename(
            columns={
                "MAE":
                    "MAE_base",

                "RMSE":
                    "RMSE_base",

                "R2":
                    "R2_base",
            }
        )
    )

    .reset_index()
)


comparison[
    "Delta_R2"
] = (

    comparison[
        "R2_fisica"
    ]

    -

    comparison[
        "R2_base"
    ]
)


comparison[
    "Delta_RMSE"
] = (

    comparison[
        "RMSE_fisica"
    ]

    -

    comparison[
        "RMSE_base"
    ]
)


comparison[
    "Delta_MAE"
] = (

    comparison[
        "MAE_fisica"
    ]

    -

    comparison[
        "MAE_base"
    ]
)


comparison.to_csv(

    OUTPUT_DIR
    /
    "comparacion_pareada_multiseed.csv",

    index=False,
)


# ============================================================
# RESUMEN
# ============================================================

summary_rows = []


for target in TARGET_COLUMNS:

    subset = comparison[
        comparison[
            "Target"
        ]
        ==
        target
    ]


    summary_rows.append(
        {

            "Target":
                target,

            "R2_base_mean":
                subset[
                    "R2_base"
                ].mean(),

            "R2_base_std":
                subset[
                    "R2_base"
                ].std(),

            "R2_fisica_mean":
                subset[
                    "R2_fisica"
                ].mean(),

            "R2_fisica_std":
                subset[
                    "R2_fisica"
                ].std(),

            "Delta_R2_mean":
                subset[
                    "Delta_R2"
                ].mean(),

            "Delta_R2_std":
                subset[
                    "Delta_R2"
                ].std(),

            "RMSE_base_mean":
                subset[
                    "RMSE_base"
                ].mean(),

            "RMSE_fisica_mean":
                subset[
                    "RMSE_fisica"
                ].mean(),

            "Delta_RMSE_mean":
                subset[
                    "Delta_RMSE"
                ].mean(),

            "Seeds_R2_mejora":
                int(
                    np.sum(
                        subset[
                            "Delta_R2"
                        ]
                        >
                        0
                    )
                ),

            "Total_seeds":
                len(subset),
        }
    )


summary_df = pd.DataFrame(
    summary_rows
)


summary_df.to_csv(

    OUTPUT_DIR
    /
    "resumen_multiseed.csv",

    index=False,
)


# ============================================================
# PRINT FINAL
# ============================================================

print()

print("=" * 120)

print(
    "COMPARACION PAREADA POR SEED"
)

print("=" * 120)


print(

    comparison[
        [
            "Seed",
            "Target",
            "R2_base",
            "R2_fisica",
            "Delta_R2",
            "RMSE_base",
            "RMSE_fisica",
            "Delta_RMSE",
        ]
    ]

    .to_string(
        index=False
    )
)


print()

print("=" * 120)

print(
    "RESUMEN MULTISEED"
)

print("=" * 120)


print(

    summary_df.to_string(
        index=False
    )
)


print()

print(
    "Interpretacion Delta_R2:"
)

print(
    "  Delta_R2 > 0  -> mejora con fisica"
)

print(
    "  Delta_R2 < 0  -> empeora con fisica"
)


print()

print(
    "Interpretacion Delta_RMSE:"
)

print(
    "  Delta_RMSE < 0 -> mejora con fisica"
)

print(
    "  Delta_RMSE > 0 -> empeora con fisica"
)


print()

print(
    "Resultados guardados en:"
)

print(
    OUTPUT_DIR
)