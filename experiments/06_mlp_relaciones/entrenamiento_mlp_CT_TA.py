# ============================================================
# MLP PARA ESTIMACION DE TA Y CT
#
# COMPARACION:
#   - SIN GUIA FISIOLOGICA:
#         LAMBDA_CT = 0
#         LAMBDA_TA = 0
#
#   - CON GUIA FISIOLOGICA:
#         LAMBDA_CT > 0
#         LAMBDA_TA > 0
#
#
# ENTRADAS DE LA RED:
#   F0
#   MFDR
#   OQ
#   SQ
#   ACFL
#   H1-H2
#   SPL
#
#
# SALIDAS:
#   TA
#   CT
#
#
# LCA:
#   se considera fijo en:
#
#       LCA = 0.5
#
#
# GUIA CT:
#   STLSQ cuadratico
#   threshold = 0.60
#
# GUIA TA:
#   Ridge cuadratico
#   alpha = 0.1
#
#
# BANDAS:
#
#   delta_CT = P80 OOF train-only = 0.200895
#   delta_TA = P80 OOF train-only = 0.225648
#
#
# LOSS:
#
# L_total =
#
#       L_supervisada
#       +
#       lambda_CT * L_CT
#       +
#       lambda_TA * L_TA
#
#
# donde:
#
# L_CT =
# mean[
#     ReLU(
#         |CT_NN - CT_ref|
#         - delta_CT
#     )^2
# ]
#
#
# L_TA =
# mean[
#     ReLU(
#         |TA_NN - TA_ref|
#         - delta_TA
#     )^2
# ]
#
#
# IMPORTANTE:
#
# Las relaciones CT y TA se ajustan SOLO con TRAIN.
#
# Validation:
#   se usa para early stopping.
#
# Test:
#   se utiliza solamente al final.
#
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

from sklearn.linear_model import (
    LinearRegression,
    Ridge,
)

from sklearn.preprocessing import (
    StandardScaler,
    PolynomialFeatures,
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


FEATURES_CSV = (
    DATA_DIR
    / "dataset_features_1000_final.csv"
)


COMPLETE_CSV = (
    DATA_DIR
    / "dataset_sintetico_1000_completo.csv"
)


BASE_DIR = (
    Path(__file__).resolve().parent
)


# Si el script se guarda en otra carpeta,
# ajustar esta ruta según corresponda.

SPLIT_PATH = (
    BASE_DIR.parent
    / "05_relaciones_entre_parametros"
    / "resultados_analisis_fisiologico"
    / "split_607"
    / "split_indices_607.npz"
)


OUTPUT_DIR = (
    BASE_DIR
    / "resultados_mlp_CT_TA"
)


OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# 2. HIPERPARAMETROS DE LA RED
# ============================================================

BATCH_SIZE = 16

LEARNING_RATE = 1e-3

EPOCHS = 2000

PATIENCE = 150

MIN_DELTA = 1e-6


# ============================================================
# 3. PESOS DE LAS LOSSES FISIOLOGICAS
#
# PRIMER EXPERIMENTO:
# SIN FISICA / SIN GUIA FISIOLOGICA
# ============================================================

LAMBDA_CT = 1.0
LAMBDA_TA = 1.00


# ============================================================
# 4. BANDAS DE TOLERANCIA
#
# P80 calculado mediante OOF
# solamente dentro de TRAIN.
# ============================================================

DELTA_CT = 0.200895

DELTA_TA = 0.225648


# ============================================================
# 5. PARAMETROS DE LAS RELACIONES
# ============================================================

CT_THRESHOLD = 0.60

TA_ALPHA = 0.1


# ============================================================
# 6. FEATURES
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


CT_FEATURES = [
    "F0_Hz",
    "MFDR_L_s2",
    "OQ",
    "SQ",
    "ACFL_mL_s",
    "H1H2_dB",
    "SPL_dB",
]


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
# 7. REPRODUCIBILIDAD
# ============================================================

random.seed(
    SEED
)

np.random.seed(
    SEED
)

torch.manual_seed(
    SEED
)


if torch.cuda.is_available():

    torch.cuda.manual_seed(
        SEED
    )

    torch.cuda.manual_seed_all(
        SEED
    )


# ============================================================
# 8. DISPOSITIVO
# ============================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


print()

print("=" * 90)
print("CONFIGURACION")
print("=" * 90)

print(
    f"Dispositivo: {device}"
)

print(
    f"Seed: {SEED}"
)

print(
    f"Lambda CT: {LAMBDA_CT}"
)

print(
    f"Lambda TA: {LAMBDA_TA}"
)

print(
    f"Delta CT: {DELTA_CT}"
)

print(
    f"Delta TA: {DELTA_TA}"
)

print(
    "LCA fijo: 0.5"
)


# ============================================================
# 9. CARGAR DATOS
# ============================================================

df_features = pd.read_csv(
    FEATURES_CSV
)


df_complete = pd.read_csv(
    COMPLETE_CSV
)


print()

print("=" * 90)
print("DATASET")
print("=" * 90)

print(
    f"Features finales: {len(df_features)}"
)

print(
    f"Dataset completo: {len(df_complete)}"
)


# ============================================================
# 10. ALINEAR DATASET COMPLETO CON LAS 607 MUESTRAS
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
            .iloc[zero_based]
            .reset_index(drop=True)
            .copy()
        )


        aligned.insert(
            0,
            "OriginalIndex",
            original_idx,
        )


        return aligned


    raise ValueError(
        "No se pudo alinear el dataset completo."
    )


df_bio = align_complete_to_features(
    df_features,
    df_complete,
)


# ============================================================
# 11. VERIFICAR COLUMNAS
# ============================================================

required_features = (
    NETWORK_FEATURES
    +
    TARGET_COLUMNS
)


for column in required_features:

    if column not in df_features.columns:

        raise ValueError(
            f"Falta columna en dataset features: {column}"
        )


for column in TA_FEATURES:

    if column not in df_bio.columns:

        raise ValueError(
            f"Falta columna biomecanica: {column}"
        )


# ============================================================
# 12. SPLIT FIJO 425 / 91 / 91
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


print()

print("=" * 90)
print("SPLIT")
print("=" * 90)

print(
    f"Train:      {len(train_idx)}"
)

print(
    f"Validation: {len(val_idx)}"
)

print(
    f"Test:       {len(test_idx)}"
)


if len(train_idx) != 425:

    raise ValueError(
        "Train deberia tener 425 muestras."
    )


if len(val_idx) != 91:

    raise ValueError(
        "Validation deberia tener 91 muestras."
    )


if len(test_idx) != 91:

    raise ValueError(
        "Test deberia tener 91 muestras."
    )


# ============================================================
# 13. DATOS PARA LA RED
# ============================================================

X = (

    df_features[
        NETWORK_FEATURES
    ]

    .to_numpy(
        dtype=np.float32
    )
)


y = (

    df_features[
        TARGET_COLUMNS
    ]

    .to_numpy(
        dtype=np.float32
    )
)


X_train = X[
    train_idx
]

X_val = X[
    val_idx
]

X_test = X[
    test_idx
]


y_train = y[
    train_idx
]

y_val = y[
    val_idx
]

y_test = y[
    test_idx
]


# ============================================================
# 14. NORMALIZACION DE ENTRADAS DE LA RED
#
# SOLO SE AJUSTA CON TRAIN
# ============================================================

scaler_X = StandardScaler()


X_train_scaled = (
    scaler_X
    .fit_transform(
        X_train
    )
)


X_val_scaled = (
    scaler_X
    .transform(
        X_val
    )
)


X_test_scaled = (
    scaler_X
    .transform(
        X_test
    )
)


# ============================================================
# 15. STLSQ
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


    for _ in range(
        max_iter
    ):

        old_active = (
            active.copy()
        )


        if not np.any(
            active
        ):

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


        active_indices = (
            np.where(
                active
            )[0]
        )


        keep = (
            np.abs(
                current_coef
            )
            >= threshold
        )


        active[:] = False


        active[
            active_indices[
                keep
            ]
        ] = True


        if np.array_equal(
            active,
            old_active,
        ):

            break


    coef[:] = 0.0


    if np.any(
        active
    ):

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
# 16. AJUSTAR RELACION CT SOLO CON TRAIN
# ============================================================

def fit_ct_reference_model(
    X_train_ct,
    y_train_ct,
):

    input_scaler = (
        StandardScaler()
    )


    Z = (
        input_scaler
        .fit_transform(
            X_train_ct
        )
    )


    poly = (
        PolynomialFeatures(
            degree=2,
            include_bias=False,
        )
    )


    Phi = (
        poly
        .fit_transform(
            Z
        )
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
        np.mean(
            y_train_ct
        )
    )


    y_std = float(
        np.std(
            y_train_ct
        )
    )


    y_scaled = (
        y_train_ct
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

        model[
            "input_scaler"
        ]

        .transform(
            X
        )
    )


    Phi = (

        model[
            "poly"
        ]

        .transform(
            Z
        )
    )


    Phi_std = (

        model[
            "poly_scaler"
        ]

        .transform(
            Phi
        )
    )


    y_scaled = (

        model[
            "intercept"
        ]

        +

        Phi_std
        @
        model[
            "coef"
        ]
    )


    prediction = (

        model[
            "y_mean"
        ]

        +

        model[
            "y_std"
        ]
        *
        y_scaled
    )


    return prediction


# ============================================================
# 17. AJUSTAR RELACION TA SOLO CON TRAIN
# ============================================================

def fit_ta_reference_model(
    X_train_ta,
    y_train_ta,
):

    input_scaler = (
        StandardScaler()
    )


    Z = (

        input_scaler
        .fit_transform(
            X_train_ta
        )
    )


    poly = (
        PolynomialFeatures(
            degree=2,
            include_bias=False,
        )
    )


    Phi = (

        poly
        .fit_transform(
            Z
        )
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


    ridge = (
        Ridge(
            alpha=TA_ALPHA,
        )
    )


    ridge.fit(
        Phi_std,
        y_train_ta,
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

        model[
            "input_scaler"
        ]

        .transform(
            X
        )
    )


    Phi = (

        model[
            "poly"
        ]

        .transform(
            Z
        )
    )


    Phi_std = (

        model[
            "poly_scaler"
        ]

        .transform(
            Phi
        )
    )


    prediction = (

        model[
            "ridge"
        ]

        .predict(
            Phi_std
        )
    )


    return prediction


# ============================================================
# 18. DATOS CT PARA LA RELACION
# ============================================================

X_ct_all = (

    df_features[
        CT_FEATURES
    ]

    .to_numpy(
        dtype=float
    )
)


y_ct_all = (

    df_features[
        "CT"
    ]

    .to_numpy(
        dtype=float
    )
)


ct_reference_model = (
    fit_ct_reference_model(

        X_ct_all[
            train_idx
        ],

        y_ct_all[
            train_idx
        ],
    )
)


# ============================================================
# 19. DATOS TA PARA LA RELACION
# ============================================================

X_ta_all = (

    df_bio[
        TA_FEATURES
    ]

    .to_numpy(
        dtype=float
    )
)


y_ta_all = (

    df_features[
        "TA"
    ]

    .to_numpy(
        dtype=float
    )
)


ta_reference_model = (
    fit_ta_reference_model(

        X_ta_all[
            train_idx
        ],

        y_ta_all[
            train_idx
        ],
    )
)


# ============================================================
# 20. GENERAR REFERENCIAS CT / TA
# ============================================================

ct_ref_all_raw = (
    predict_ct_reference(
        ct_reference_model,
        X_ct_all,
    )
)


ta_ref_all_raw = (
    predict_ta_reference(
        ta_reference_model,
        X_ta_all,
    )
)


# Limitar activaciones al rango fisico [0,1]

ct_ref_all = np.clip(
    ct_ref_all_raw,
    0.0,
    1.0,
)


ta_ref_all = np.clip(
    ta_ref_all_raw,
    0.0,
    1.0,
)


# ============================================================
# 21. REFERENCIAS POR SPLIT
# ============================================================

ct_ref_train = (
    ct_ref_all[
        train_idx
    ]
    .astype(
        np.float32
    )
)


ct_ref_val = (
    ct_ref_all[
        val_idx
    ]
    .astype(
        np.float32
    )
)


ct_ref_test = (
    ct_ref_all[
        test_idx
    ]
    .astype(
        np.float32
    )
)


ta_ref_train = (
    ta_ref_all[
        train_idx
    ]
    .astype(
        np.float32
    )
)


ta_ref_val = (
    ta_ref_all[
        val_idx
    ]
    .astype(
        np.float32
    )
)


ta_ref_test = (
    ta_ref_all[
        test_idx
    ]
    .astype(
        np.float32
    )
)


# ============================================================
# 22. DIAGNOSTICO DE LAS REFERENCIAS
# ============================================================

print()

print("=" * 90)
print("REFERENCIAS FISIOLOGICAS")
print("=" * 90)


print(
    f"CT STLSQ terminos activos: "
    f"{np.sum(ct_reference_model['active'])}"
)


print()

print(
    f"CT ref TRAIN min/max: "
    f"{np.min(ct_ref_train):.4f} / "
    f"{np.max(ct_ref_train):.4f}"
)


print(
    f"TA ref TRAIN min/max: "
    f"{np.min(ta_ref_train):.4f} / "
    f"{np.max(ta_ref_train):.4f}"
)


# ============================================================
# 23. TENSORES
# ============================================================

X_train_tensor = torch.tensor(
    X_train_scaled,
    dtype=torch.float32,
)


y_train_tensor = torch.tensor(
    y_train,
    dtype=torch.float32,
)


ct_ref_train_tensor = torch.tensor(
    ct_ref_train,
    dtype=torch.float32,
)


ta_ref_train_tensor = torch.tensor(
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


ct_ref_val_tensor = torch.tensor(
    ct_ref_val,
    dtype=torch.float32,
    device=device,
)


ta_ref_val_tensor = torch.tensor(
    ta_ref_val,
    dtype=torch.float32,
    device=device,
)


X_test_tensor = torch.tensor(
    X_test_scaled,
    dtype=torch.float32,
    device=device,
)


y_test_tensor = torch.tensor(
    y_test,
    dtype=torch.float32,
    device=device,
)


ct_ref_test_tensor = torch.tensor(
    ct_ref_test,
    dtype=torch.float32,
    device=device,
)


ta_ref_test_tensor = torch.tensor(
    ta_ref_test,
    dtype=torch.float32,
    device=device,
)


# ============================================================
# 24. DATALOADER
# ============================================================

train_dataset = TensorDataset(

    X_train_tensor,

    y_train_tensor,

    ct_ref_train_tensor,

    ta_ref_train_tensor,
)


generator = (
    torch.Generator()
)


generator.manual_seed(
    SEED
)


train_loader = DataLoader(

    train_dataset,

    batch_size=BATCH_SIZE,

    shuffle=True,

    generator=generator,
)


# ============================================================
# 25. MODELO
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
# 26. LOSS SUPERVISADA
#
# salida:
# prediction[:,0] = TA
# prediction[:,1] = CT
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


# ============================================================
# 27. LOSS DE BANDA
# ============================================================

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


    loss = torch.mean(
        violation ** 2
    )


    return (
        loss,
        distance,
        violation,
    )


# ============================================================
# 28. INICIALIZAR MODELO
# ============================================================

torch.manual_seed(
    SEED
)


model = (
    MLP()
    .to(
        device
    )
)


optimizer = torch.optim.Adam(

    model.parameters(),

    lr=LEARNING_RATE,
)


# ============================================================
# 29. ENTRENAMIENTO
# ============================================================

best_val_loss = np.inf

best_state = None

best_epoch = 0

epochs_without_improvement = 0


history = []


print()

print("=" * 90)
print("ENTRENAMIENTO")
print("=" * 90)


for epoch in range(
    1,
    EPOCHS + 1,
):

    # ========================================================
    # TRAIN
    # ========================================================

    model.train()


    train_total_sum = 0.0

    train_sup_sum = 0.0

    train_ta_sup_sum = 0.0

    train_ct_sup_sum = 0.0

    train_ta_phys_sum = 0.0

    train_ct_phys_sum = 0.0


    for (
        X_batch,
        y_batch,
        ct_ref_batch,
        ta_ref_batch,

    ) in train_loader:


        X_batch = X_batch.to(
            device
        )


        y_batch = y_batch.to(
            device
        )


        ct_ref_batch = ct_ref_batch.to(
            device
        )


        ta_ref_batch = ta_ref_batch.to(
            device
        )


        optimizer.zero_grad()


        prediction = model(
            X_batch
        )


        # ----------------------------------------------------
        # Supervisada
        # ----------------------------------------------------

        (
            loss_sup,
            loss_ta_sup,
            loss_ct_sup,

        ) = supervised_loss(

            prediction,
            y_batch,
        )


        # ----------------------------------------------------
        # TA fisiologica
        # ----------------------------------------------------

        (
            loss_ta_phys,
            _,
            _,

        ) = band_loss(

            prediction[:, 0],

            ta_ref_batch,

            DELTA_TA,
        )


        # ----------------------------------------------------
        # CT fisiologica
        # ----------------------------------------------------

        (
            loss_ct_phys,
            _,
            _,

        ) = band_loss(

            prediction[:, 1],

            ct_ref_batch,

            DELTA_CT,
        )


        # ----------------------------------------------------
        # TOTAL
        # ----------------------------------------------------

        loss_total = (

            loss_sup

            +

            LAMBDA_TA
            * loss_ta_phys

            +

            LAMBDA_CT
            * loss_ct_phys
        )


        loss_total.backward()


        optimizer.step()


        batch_size = X_batch.size(
            0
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


        train_ta_sup_sum += (
            loss_ta_sup.item()
            *
            batch_size
        )


        train_ct_sup_sum += (
            loss_ct_sup.item()
            *
            batch_size
        )


        train_ta_phys_sum += (
            loss_ta_phys.item()
            *
            batch_size
        )


        train_ct_phys_sum += (
            loss_ct_phys.item()
            *
            batch_size
        )


    n_train = len(
        train_loader.dataset
    )


    train_total = (
        train_total_sum
        /
        n_train
    )


    train_sup = (
        train_sup_sum
        /
        n_train
    )


    train_ta_sup = (
        train_ta_sup_sum
        /
        n_train
    )


    train_ct_sup = (
        train_ct_sup_sum
        /
        n_train
    )


    train_ta_phys = (
        train_ta_phys_sum
        /
        n_train
    )


    train_ct_phys = (
        train_ct_phys_sum
        /
        n_train
    )


    # ========================================================
    # VALIDATION
    # ========================================================

    model.eval()


    with torch.no_grad():

        val_prediction = model(
            X_val_tensor
        )


        (
            val_sup,
            val_ta_sup,
            val_ct_sup,

        ) = supervised_loss(

            val_prediction,
            y_val_tensor,
        )


        (
            val_ta_phys,
            _,
            _,

        ) = band_loss(

            val_prediction[:, 0],

            ta_ref_val_tensor,

            DELTA_TA,
        )


        (
            val_ct_phys,
            _,
            _,

        ) = band_loss(

            val_prediction[:, 1],

            ct_ref_val_tensor,

            DELTA_CT,
        )


        val_total = (

            val_sup

            +

            LAMBDA_TA
            * val_ta_phys

            +

            LAMBDA_CT
            * val_ct_phys
        )


    val_total_value = (
        val_total.item()
    )


    # ========================================================
    # HISTORIAL
    # ========================================================

    history.append(
        {
            "epoch":
                epoch,

            "train_total":
                train_total,

            "train_sup":
                train_sup,

            "train_TA_sup":
                train_ta_sup,

            "train_CT_sup":
                train_ct_sup,

            "train_TA_phys":
                train_ta_phys,

            "train_CT_phys":
                train_ct_phys,

            "val_total":
                val_total.item(),

            "val_sup":
                val_sup.item(),

            "val_TA_sup":
                val_ta_sup.item(),

            "val_CT_sup":
                val_ct_sup.item(),

            "val_TA_phys":
                val_ta_phys.item(),

            "val_CT_phys":
                val_ct_phys.item(),
        }
    )


    # ========================================================
    # EARLY STOPPING
    # ========================================================

    if val_total_value < (

        best_val_loss
        -
        MIN_DELTA
    ):

        best_val_loss = (
            val_total_value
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


    # ========================================================
    # PRINT
    # ========================================================

    if (
        epoch == 1
        or
        epoch % 50 == 0
    ):

        print(

            f"Epoch {epoch:4d} | "

            f"Train total={train_total:.6f} | "

            f"Sup={train_sup:.6f} | "

            f"TAphys={train_ta_phys:.6f} | "

            f"CTphys={train_ct_phys:.6f} | "

            f"Val total={val_total_value:.6f} | "

            f"Val sup={val_sup.item():.6f}"
        )


    if (
        epochs_without_improvement
        >= PATIENCE
    ):

        print()

        print(
            f"Early stopping en epoch {epoch}"
        )

        break


# ============================================================
# 30. RECUPERAR MEJOR MODELO
# ============================================================

if best_state is None:

    raise RuntimeError(
        "No se encontro un modelo valido."
    )


model.load_state_dict(
    best_state
)


model = model.to(
    device
)


print()

print(
    f"Mejor epoch: {best_epoch}"
)

print(
    f"Mejor validation loss: "
    f"{best_val_loss:.6f}"
)


# ============================================================
# 31. FUNCION DE EVALUACION
# ============================================================

def evaluate_split(
    name,
    X_tensor,
    y_true,
    ct_ref,
    ta_ref,
):

    model.eval()


    with torch.no_grad():

        prediction_tensor = model(
            X_tensor
        )


    prediction = (

        prediction_tensor
        .cpu()
        .numpy()
    )


    rows = []


    print()

    print("=" * 90)

    print(
        f"RESULTADOS {name}"
    )

    print("=" * 90)


    for i, target in enumerate(
        TARGET_COLUMNS
    ):

        true_values = (
            y_true[:, i]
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


        print()

        print(
            target
        )


        print(
            f"  MAE  = {mae:.6f}"
        )


        print(
            f"  RMSE = {rmse:.6f}"
        )


        print(
            f"  R2   = {r2:.6f}"
        )


        rows.append(
            {
                "Split":
                    name,

                "Target":
                    target,

                "MAE":
                    mae,

                "RMSE":
                    rmse,

                "R2":
                    r2,
            }
        )


    # --------------------------------------------------------
    # Analisis de bandas
    # --------------------------------------------------------

    ta_pred = (
        prediction[:, 0]
    )


    ct_pred = (
        prediction[:, 1]
    )


    ta_distance = np.abs(
        ta_pred
        -
        ta_ref
    )


    ct_distance = np.abs(
        ct_pred
        -
        ct_ref
    )


    ta_violation = np.maximum(
        ta_distance
        -
        DELTA_TA,
        0.0,
    )


    ct_violation = np.maximum(
        ct_distance
        -
        DELTA_CT,
        0.0,
    )


    ta_outside = (
        ta_distance
        >
        DELTA_TA
    )


    ct_outside = (
        ct_distance
        >
        DELTA_CT
    )


    print()

    print("-" * 90)

    print(
        "CONSISTENCIA CON LAS RELACIONES"
    )

    print("-" * 90)


    print(
        f"TA fuera de banda: "
        f"{np.sum(ta_outside)} / "
        f"{len(ta_outside)} "
        f"({100*np.mean(ta_outside):.2f}%)"
    )


    print(
        f"CT fuera de banda: "
        f"{np.sum(ct_outside)} / "
        f"{len(ct_outside)} "
        f"({100*np.mean(ct_outside):.2f}%)"
    )


    print(
        f"Distancia media TA-ref: "
        f"{np.mean(ta_distance):.6f}"
    )


    print(
        f"Distancia media CT-ref: "
        f"{np.mean(ct_distance):.6f}"
    )


    print(
        f"Loss banda TA: "
        f"{np.mean(ta_violation ** 2):.8f}"
    )


    print(
        f"Loss banda CT: "
        f"{np.mean(ct_violation ** 2):.8f}"
    )


    diagnostics = {

        "TA_outside_band_percent":
            100
            *
            np.mean(
                ta_outside
            ),

        "CT_outside_band_percent":
            100
            *
            np.mean(
                ct_outside
            ),

        "TA_mean_distance":
            np.mean(
                ta_distance
            ),

        "CT_mean_distance":
            np.mean(
                ct_distance
            ),

        "TA_band_loss":
            np.mean(
                ta_violation ** 2
            ),

        "CT_band_loss":
            np.mean(
                ct_violation ** 2
            ),
    }


    return (
        prediction,
        rows,
        diagnostics,
    )


# ============================================================
# 32. EVALUAR VALIDATION
# ============================================================

(
    y_pred_val,
    metrics_val,
    diagnostics_val,

) = evaluate_split(

    "VALIDATION",

    X_val_tensor,

    y_val,

    ct_ref_val,

    ta_ref_val,
)


# ============================================================
# 33. EVALUAR TEST
# ============================================================

(
    y_pred_test,
    metrics_test,
    diagnostics_test,

) = evaluate_split(

    "TEST",

    X_test_tensor,

    y_test,

    ct_ref_test,

    ta_ref_test,
)


# ============================================================
# 34. GUARDAR METRICAS
# ============================================================

metrics_df = pd.DataFrame(

    metrics_val
    +
    metrics_test
)


metrics_df.to_csv(

    OUTPUT_DIR
    / "metricas.csv",

    index=False,
)


# ============================================================
# 35. GUARDAR DIAGNOSTICOS
# ============================================================

diagnostics_df = pd.DataFrame(
    [
        {
            "Split":
                "VALIDATION",

            **diagnostics_val,
        },

        {
            "Split":
                "TEST",

            **diagnostics_test,
        },
    ]
)


diagnostics_df.to_csv(

    OUTPUT_DIR
    / "diagnosticos_bandas.csv",

    index=False,
)


# ============================================================
# 36. GUARDAR PREDICCIONES TEST
# ============================================================

results_test = pd.DataFrame(
    {

        "OriginalIndex":
            df_features
            .iloc[
                test_idx
            ][
                "OriginalIndex"
            ]
            .to_numpy(),

        "LCA_fixed":
            np.full(
                len(test_idx),
                0.5,
            ),

        "TA_real":
            y_test[:, 0],

        "TA_pred":
            y_pred_test[:, 0],

        "TA_ref":
            ta_ref_test,

        "TA_distance_ref":
            np.abs(
                y_pred_test[:, 0]
                -
                ta_ref_test
            ),

        "CT_real":
            y_test[:, 1],

        "CT_pred":
            y_pred_test[:, 1],

        "CT_ref":
            ct_ref_test,

        "CT_distance_ref":
            np.abs(
                y_pred_test[:, 1]
                -
                ct_ref_test
            ),
    }
)


results_test.to_csv(

    OUTPUT_DIR
    / "predicciones_test.csv",

    index=False,
)


# ============================================================
# 37. GUARDAR REFERENCIAS DE TODO EL DATASET
# ============================================================

reference_df = pd.DataFrame(
    {

        "OriginalIndex":
            df_features[
                "OriginalIndex"
            ]
            .to_numpy(),

        "TA_real":
            y_ta_all,

        "TA_ref_raw":
            ta_ref_all_raw,

        "TA_ref_clipped":
            ta_ref_all,

        "CT_real":
            y_ct_all,

        "CT_ref_raw":
            ct_ref_all_raw,

        "CT_ref_clipped":
            ct_ref_all,
    }
)


reference_df.to_csv(

    OUTPUT_DIR
    / "referencias_CT_TA.csv",

    index=False,
)


# ============================================================
# 38. GUARDAR HISTORIAL
# ============================================================

history_df = pd.DataFrame(
    history
)


history_df.to_csv(

    OUTPUT_DIR
    / "historial_entrenamiento.csv",

    index=False,
)


# ============================================================
# 39. GUARDAR MODELO
# ============================================================

torch.save(

    {

        "model_state_dict":
            model.state_dict(),

        "network_features":
            NETWORK_FEATURES,

        "target_columns":
            TARGET_COLUMNS,

        "LCA_fixed":
            0.5,

        "lambda_CT":
            LAMBDA_CT,

        "lambda_TA":
            LAMBDA_TA,

        "delta_CT":
            DELTA_CT,

        "delta_TA":
            DELTA_TA,

        "CT_threshold":
            CT_THRESHOLD,

        "TA_alpha":
            TA_ALPHA,

        "train_idx":
            train_idx,

        "val_idx":
            val_idx,

        "test_idx":
            test_idx,

        "scaler_mean":
            scaler_X.mean_,

        "scaler_scale":
            scaler_X.scale_,

        "seed":
            SEED,

        "best_epoch":
            best_epoch,

        "best_val_loss":
            best_val_loss,
    },

    OUTPUT_DIR
    / "modelo_mlp_CT_TA.pt",
)


# ============================================================
# 40. CURVA DE ENTRENAMIENTO
# ============================================================

plt.figure(
    figsize=(8, 5)
)


plt.plot(

    history_df[
        "train_total"
    ],

    label="Train total",
)


plt.plot(

    history_df[
        "val_total"
    ],

    label="Validation total",
)


plt.plot(

    history_df[
        "train_sup"
    ],

    linestyle="--",

    label="Train supervised",
)


plt.plot(

    history_df[
        "val_sup"
    ],

    linestyle="--",

    label="Validation supervised",
)


plt.xlabel(
    "Epoch"
)


plt.ylabel(
    "Loss"
)


plt.title(
    "MLP TA-CT"
)


plt.legend()


plt.tight_layout()


plt.savefig(

    OUTPUT_DIR
    / "loss_training.png",

    dpi=300,
)


plt.close()


# ============================================================
# 41. REAL VS PREDICHO
# ============================================================

for i, target in enumerate(
    TARGET_COLUMNS
):

    plt.figure(
        figsize=(6, 6)
    )


    plt.scatter(

        y_test[:, i],

        y_pred_test[:, i],

        alpha=0.8,
    )


    plt.plot(

        [0, 1],

        [0, 1],

        linestyle="--",
    )


    plt.xlim(
        0,
        1,
    )


    plt.ylim(
        0,
        1,
    )


    plt.xlabel(
        f"{target} real"
    )


    plt.ylabel(
        f"{target} predicho"
    )


    plt.title(
        f"{target}: real vs predicho"
    )


    plt.tight_layout()


    plt.savefig(

        OUTPUT_DIR
        / f"{target}_real_vs_predicho.png",

        dpi=300,
    )


    plt.close()


# ============================================================
# 42. MOSTRAR PREDICCIONES TEST
# ============================================================

print()

print("=" * 150)
print("PREDICCIONES TEST")
print("=" * 150)


for i in range(
    len(test_idx)
):

    original_index = int(

        df_features
        .iloc[
            test_idx[i]
        ][
            "OriginalIndex"
        ]
    )


    print(

        f"Index {original_index:4d} | "

        f"LCA=0.5000 | "

        f"TA "
        f"{y_test[i,0]:.4f}"
        f" -> "
        f"{y_pred_test[i,0]:.4f} "
        f"(ref={ta_ref_test[i]:.4f}) | "

        f"CT "
        f"{y_test[i,1]:.4f}"
        f" -> "
        f"{y_pred_test[i,1]:.4f} "
        f"(ref={ct_ref_test[i]:.4f})"
    )


# ============================================================
# 43. FIN
# ============================================================

print()

print("=" * 90)
print("FIN")
print("=" * 90)


print()

print(
    "Configuracion utilizada:"
)


print(
    f"  LCA fijo     = 0.5"
)

print(
    f"  Lambda TA    = {LAMBDA_TA}"
)

print(
    f"  Lambda CT    = {LAMBDA_CT}"
)

print(
    f"  Delta TA     = {DELTA_TA}"
)

print(
    f"  Delta CT     = {DELTA_CT}"
)

print()

print(
    "Resultados guardados en:"
)

print(
    OUTPUT_DIR
)