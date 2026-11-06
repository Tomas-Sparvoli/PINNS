
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA_DIR = Path(r"C:\Users\sparv\OneDrive\Escritorio\PhonationModel")
BASE_DIR = Path(__file__).resolve().parent
FEATURES_CSV = DATA_DIR / "dataset_features_200_final.csv"
COMPLETE_CSV = DATA_DIR / "dataset_sintetico_200_completo.csv"
SPLIT_PATH = (
    BASE_DIR
    .parent
    / "04_parametric_pinns"
    / "resultados_mlp_200_v2"
    / "split_indices.npz"
)
OUTPUT_DIR = BASE_DIR / "resultados_analisis_fisiologico" / "rama1_biomecanica"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ACTIVATIONS = ["LCA", "TA", "CT"]
BIOMECH_VARIABLES = [
    "Ag_mean_cm2", "Ag_std_cm2", "Ag_min_cm2", "Ag_max_cm2",
    "Ug_mean_m3s", "Ug_min_m3s", "Ug_max_m3s",
    "Psub_mean_Pa", "Pout_rms_Pa", "StrainVF",
    "GlotticAngle", "Ag_CV_percent",
]

def safe_pearson(x, y):
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = np.asarray(x)[mask], np.asarray(y)[mask]
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return np.nan, np.nan
    return tuple(map(float, pearsonr(x, y)))

def safe_spearman(x, y):
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = np.asarray(x)[mask], np.asarray(y)[mask]
    if len(x) < 3:
        return np.nan, np.nan
    return tuple(map(float, spearmanr(x, y)))

def metrics(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2": r2_score(y_true, y_pred),
    }

def align_complete_to_features(df_features, df_complete):
    if "OriginalIndex" in df_features.columns and "OriginalIndex" in df_complete.columns:
        return df_features[["OriginalIndex"]].merge(
            df_complete, on="OriginalIndex", how="left", validate="one_to_one"
        )

    if "OriginalIndex" in df_features.columns:
        original_idx = df_features["OriginalIndex"].astype(int).to_numpy()
        zero_based = original_idx - 1
        if np.min(zero_based) < 0 or np.max(zero_based) >= len(df_complete):
            raise ValueError("OriginalIndex incompatible con el dataset completo.")
        aligned = df_complete.iloc[zero_based].reset_index(drop=True).copy()
        aligned.insert(0, "OriginalIndex", original_idx)
        return aligned

    if len(df_features) == len(df_complete):
        return df_complete.reset_index(drop=True).copy()
    
    raise ValueError("No se pudo alinear el dataset final con el dataset completo.")

def fit_models(x_train, y_train, x_val, y_val, x_test, y_test):
    out = {}
    models = {
        "linear": LinearRegression(),
        "quadratic": make_pipeline(
            PolynomialFeatures(degree=2, include_bias=False),
            LinearRegression(),
        ),
    }

    for model_name, model in models.items():
        model.fit(x_train.reshape(-1, 1), y_train)
        for split_name, x_split, y_split in [
            ("train", x_train, y_train),
            ("val", x_val, y_val),
            ("test", x_test, y_test),
        ]:
            pred = model.predict(x_split.reshape(-1, 1))
            for metric_name, value in metrics(y_split, pred).items():
                out[f"{model_name}_{split_name}_{metric_name}"] = value
    return out

df_features = pd.read_csv(FEATURES_CSV)
df_complete = pd.read_csv(COMPLETE_CSV)
df = align_complete_to_features(df_features, df_complete)

for activation in ACTIVATIONS:
    df[activation] = df_features[activation].to_numpy()

available = [c for c in BIOMECH_VARIABLES if c in df.columns]
missing = [c for c in BIOMECH_VARIABLES if c not in df.columns]

split = np.load(SPLIT_PATH)
train_idx, val_idx, test_idx = split["train_idx"], split["val_idx"], split["test_idx"]

print("=" * 90)
print("RAMA 1 - RELACIONES BIOMECANICAS")
print("=" * 90)
print(f"Muestras: {len(df)}")
print(f"Train={len(train_idx)} | Val={len(val_idx)} | Test={len(test_idx)}")
if missing:
    print("Columnas biomecanicas no encontradas:", missing)

rows = []

for activation in ACTIVATIONS:
    for variable in available:
        x = df[variable].to_numpy(dtype=float)
        y = df[activation].to_numpy(dtype=float)

        def get_split(idx):
            mask = np.isfinite(x[idx]) & np.isfinite(y[idx])
            return x[idx][mask], y[idx][mask]

        x_train, y_train = get_split(train_idx)
        x_val, y_val = get_split(val_idx)
        x_test, y_test = get_split(test_idx)

        if len(x_train) < 5 or len(x_val) < 2 or len(x_test) < 2:
            continue

        pr, pp = safe_pearson(x_train, y_train)
        sr, sp = safe_spearman(x_train, y_train)

        row = {
            "activation": activation,
            "variable": variable,
            "pearson_train": pr,
            "pearson_p_train": pp,
            "spearman_train": sr,
            "spearman_p_train": sp,
            **fit_models(x_train, y_train, x_val, y_val, x_test, y_test),
        }
        rows.append(row)

        plt.figure(figsize=(7, 5))
        plt.scatter(df.iloc[train_idx][variable], df.iloc[train_idx][activation], label="Train", alpha=0.75)
        plt.scatter(df.iloc[val_idx][variable], df.iloc[val_idx][activation], label="Validation", alpha=0.75)
        plt.scatter(df.iloc[test_idx][variable], df.iloc[test_idx][activation], label="Test", alpha=0.75)
        plt.xlabel(variable)
        plt.ylabel(activation)
        plt.title(f"{activation} vs {variable}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / f"{activation}_vs_{variable}.png", dpi=250)
        plt.close()

results = pd.DataFrame(rows)
results["abs_spearman_train"] = results["spearman_train"].abs()
results = results.sort_values("abs_spearman_train", ascending=False)

results.to_csv(OUTPUT_DIR / "resumen_relaciones_biomecanicas.csv", index=False)
results.groupby("activation", group_keys=False).head(10).to_csv(
    OUTPUT_DIR / "top10_por_activacion.csv", index=False
)

for activation in ACTIVATIONS:
    print()
    print("=" * 90)
    print(f"TOP RELACIONES PARA {activation}")
    print("=" * 90)
    current = results[results["activation"] == activation].head(10)
    print(current[
        ["variable", "pearson_train", "spearman_train", "linear_test_R2", "quadratic_test_R2"]
    ].to_string(index=False))

print()
print(f"Resultados guardados en: {OUTPUT_DIR}")
