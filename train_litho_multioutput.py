"""Training and inference CLI for lithography multi-output regression."""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler

try:
    import seaborn as sns  # type: ignore

    _HAVE_SEABORN = True
except Exception:  # pragma: no cover
    _HAVE_SEABORN = False

try:
    import shap  # type: ignore

    _HAVE_SHAP = True
except Exception:  # pragma: no cover
    _HAVE_SHAP = False

try:
    from lightgbm import LGBMRegressor

    _HAVE_LGBM = True
except Exception:  # pragma: no cover
    _HAVE_LGBM = False

try:
    from xgboost import XGBRegressor

    _HAVE_XGB = True
except Exception:  # pragma: no cover
    _HAVE_XGB = False

try:
    from catboost import CatBoostRegressor

    _HAVE_CATBOOST = True
except Exception:  # pragma: no cover
    _HAVE_CATBOOST = False

TARGET_COLS = [
    "dof",
    "best_dose",
    "best_focus",
    "lwr",
    "el",
    "slope",
    "el2",
    "slope2",
    "best_dose2",
    "lwr2",
]

ORIGINAL_FEATURES = {
    "s_features": ["s1", "s2", "s3", "s4", "s5"],
    "f_features": ["f1", "f2", "f3", "f4", "f5", "film"],
    "p_features": [
        "p1",
        "p2",
        "p3",
        "p4",
        "p5",
        "p6",
        "p7",
        "p8",
        "p9",
        "p10",
        "p11",
        "p12",
    ],
    "q_features": ["q1", "q2", "q3", "q4"],
}

DEFAULT_LOW_CARD_THRESHOLD = 20


def setup_logging(outdir: Path, log_level: str = "INFO") -> None:
    """Configure logging to stdout and a rotating file."""

    outdir.mkdir(parents=True, exist_ok=True)
    log_file = outdir / "training.log"
    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_file, mode="w", encoding="utf-8"),
        ],
    )


def read_csv_with_cleaning(path: Path) -> pd.DataFrame:
    """Load CSV while normalising NA tokens."""

    logging.info("Loading data from %s", path)
    df = pd.read_csv(path)
    df = df.applymap(lambda x: x.strip() if isinstance(x, str) else x)
    df.replace({"": np.nan, "NA": np.nan, "N/A": np.nan}, inplace=True)
    return df


def normalise_boolean_columns(df: pd.DataFrame) -> None:
    """Convert known Yes/No columns to binary with missing indicators."""

    for col in ["if_hmds", "if_barc"]:
        if col in df.columns:
            logging.debug("Normalising boolean column %s", col)
            indicator = f"{col}_isnull"
            df[indicator] = df[col].isna().astype(int)
            df[col] = (
                df[col]
                .astype(str)
                .str.strip()
                .str.lower()
                .map({"yes": 1, "no": 0})
            )
            df[col] = df[col].astype(float)


def _split_temperature_time(value: Any) -> Tuple[float, float]:
    if pd.isna(value):
        return (np.nan, np.nan)
    text = str(value).replace("\\n", "/").replace("<br>", "/")
    text = re.sub(r"\\s+", "", text)
    match = re.match(r"(-?\d+(?:\.\d+)?)c/?(\d+(?:\.\d+)?)s", text, re.IGNORECASE)
    if match:
        return (float(match.group(1)), float(match.group(2)))
    parts = text.split("/")
    temp = np.nan
    duration = np.nan
    for part in parts:
        if part.lower().endswith("c"):
            try:
                temp = float(part[:-1])
            except ValueError:
                temp = np.nan
        elif part.lower().endswith("s"):
            try:
                duration = float(part[:-1])
            except ValueError:
                duration = np.nan
    return (temp, duration)


def _split_na_sigma(value: Any) -> Tuple[float, float, float]:
    if pd.isna(value):
        return (np.nan, np.nan, np.nan)
    text = str(value).strip().replace(" ", "")
    parts = re.split(r"[\\/|]", text)
    parts = [p for p in parts if p]
    while len(parts) < 3:
        parts.append(np.nan)
    values: List[float] = []
    for part in parts[:3]:
        try:
            values.append(float(part))
        except Exception:
            values.append(np.nan)
    while len(values) < 3:
        values.append(np.nan)
    return tuple(values)  # type: ignore[return-value]


def _parse_thickness(value: Any) -> float:
    if pd.isna(value):
        return np.nan
    text = str(value).strip().lower()
    text = text.replace("å", "a")
    match = re.match(r"(-?\d+(?:\.\d+)?)a", text)
    if match:
        return float(match.group(1)) * 0.1
    try:
        return float(text)
    except ValueError:
        return np.nan


def _parse_iii_mode(value: Any) -> Tuple[Any, Any, Any]:
    if pd.isna(value):
        return (np.nan, np.nan, np.nan)
    text = str(value).strip()
    text = re.sub(r"<br>", " ", text)
    match = re.match(r"([a-zA-Z]+)\s*(\d+(?:\.\d+)?)x\s*(.*)", text)
    if match:
        orient = match.group(3).strip() or np.nan
        return (match.group(1), float(match.group(2)), orient)
    parts = text.split()
    illum = parts[0] if parts else np.nan
    angle = np.nan
    orient = np.nan
    for token in parts:
        token_lower = token.lower()
        if token_lower.endswith("x"):
            try:
                angle = float(token_lower[:-1])
            except ValueError:
                angle = np.nan
        elif token_lower in {"horizontal", "vertical", "dipole"}:
            orient = token_lower
    return (illum, angle, orient)


def _split_anchor_condition(value: Any) -> Tuple[Any, Any]:
    if pd.isna(value):
        return (np.nan, np.nan)
    text = str(value).replace("<br>", "\n")
    parts = [p.strip() for p in text.splitlines() if p.strip()]
    mask = np.nan
    wafer = np.nan
    for part in parts:
        if part.lower().startswith("mask"):
            mask = part.split(" ", 1)[-1]
        elif part.lower().startswith("wafer"):
            wafer = part.split(" ", 1)[-1]
    return (mask, wafer)


def _split_identifier_with_date(value: Any) -> Tuple[Any, Any]:
    if pd.isna(value):
        return (np.nan, np.nan)
    text = str(value).strip()
    match = re.search(r"(\d{6})", text)
    if not match:
        return (text, np.nan)
    base = text[: match.start()].rstrip("_- ")
    date_code = match.group(1)
    try:
        parsed = datetime.strptime(date_code, "%y%m%d")
        formatted = parsed.strftime("20%y-%m-%d")
    except ValueError:
        formatted = np.nan
    return (base or np.nan, formatted)


def parse_composite_columns(df: pd.DataFrame) -> List[str]:
    """Parse composite columns and return newly generated columns."""

    generated: List[str] = []
    if "na_sigma" in df.columns:
        cols = ["na", "sigma_in", "sigma_out"]
        df[cols] = pd.DataFrame(df["na_sigma"].apply(_split_na_sigma).tolist(), index=df.index)
        generated.extend(cols)
    for composite in ["_pab", "peb_condition", "dev_condition"]:
        if composite in df.columns:
            temp_col = f"{composite}_temp_C"
            time_col = f"{composite}_time_s"
            df[[temp_col, time_col]] = pd.DataFrame(
                df[composite].apply(_split_temperature_time).tolist(), index=df.index
            )
            generated.extend([temp_col, time_col])
    for thickness in ["pr_thickness", "barc_thickness"]:
        if thickness in df.columns:
            nm_col = f"{thickness}_nm"
            df[nm_col] = df[thickness].apply(_parse_thickness)
            generated.append(nm_col)
    if "iii_mode" in df.columns:
        cols = ["illumination_type", "illumination_angle", "illumination_orient"]
        df[cols] = pd.DataFrame(df["iii_mode"].apply(_parse_iii_mode).tolist(), index=df.index)
        generated.extend(cols)
    if "anchor_condition" in df.columns:
        cols = ["anchor_mask", "anchor_wafer"]
        df[cols] = pd.DataFrame(
            df["anchor_condition"].apply(_split_anchor_condition).tolist(), index=df.index
        )
        generated.extend(cols)
    for column in [
        "overall_photoresist_identifier",
        "resin_polymer",
        "sample_number",
    ]:
        if column in df.columns:
            base_col = f"{column}_base"
            date_col = f"{column}_date"
            df[[base_col, date_col]] = pd.DataFrame(
                df[column].apply(_split_identifier_with_date).tolist(), index=df.index
            )
            generated.extend([base_col, date_col])
    return generated


def compute_feature_report(
    df: pd.DataFrame, missing_threshold: float = 0.9
) -> Tuple[pd.DataFrame, List[str]]:
    rows: List[Dict[str, Any]] = []
    drops: List[str] = []
    for column in df.columns:
        unique_count = df[column].nunique(dropna=True)
        missing_ratio = df[column].isna().mean()
        rows.append(
            {
                "feature": column,
                "unique_count": unique_count,
                "missing_ratio": missing_ratio,
            }
        )
        if unique_count <= 1 or missing_ratio >= missing_threshold:
            drops.append(column)
    return pd.DataFrame(rows), drops


def clr_transform(values: np.ndarray, pseudo: float) -> np.ndarray:
    adjusted = values + pseudo
    adjusted[adjusted <= 0] = pseudo
    logs = np.log(adjusted)
    mean_logs = np.mean(logs, axis=1, keepdims=True)
    return logs - mean_logs


class TargetEncoderCV(BaseEstimator, TransformerMixin):
    """Simple K-fold target encoder for categorical features."""

    def __init__(self, n_splits: int = 5, smoothing: float = 1.0, random_state: int = 42):
        self.n_splits = n_splits
        self.smoothing = smoothing
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> "TargetEncoderCV":
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)
        if isinstance(y, pd.DataFrame):
            y_mean = y.mean(axis=1)
        elif isinstance(y, np.ndarray) and y.ndim == 2:
            y_mean = y.mean(axis=1)
        else:
            y_mean = np.asarray(y)
        self.global_mean_ = float(np.mean(y_mean))
        self.columns_ = list(X.columns)
        df = X.reset_index(drop=True)
        y_mean = pd.Series(y_mean).reset_index(drop=True)
        self.encoding_maps_: Dict[str, pd.Series] = {}
        self.oof_ = np.zeros((len(df), len(self.columns_)))
        kf = KFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        for idx, column in enumerate(self.columns_):
            oof = np.zeros(len(df))
            for train_idx, valid_idx in kf.split(df):
                stats = y_mean.iloc[train_idx].groupby(df[column].iloc[train_idx]).mean()
                oof[valid_idx] = df[column].iloc[valid_idx].map(stats)
            oof = np.where(np.isnan(oof), self.global_mean_, oof)
            self.oof_[:, idx] = oof
            full_stats = y_mean.groupby(df[column]).mean()
            counts = df[column].value_counts()
            smooth = (full_stats * counts + self.global_mean_ * self.smoothing) / (
                counts + self.smoothing
            )
            self.encoding_maps_[column] = smooth
        return self

    def transform(self, X: Any) -> np.ndarray:
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)
        X = X.reset_index(drop=True)
        encoded = np.zeros((len(X), len(self.columns_)))
        for idx, column in enumerate(self.columns_):
            mapping = self.encoding_maps_.get(column, pd.Series(dtype=float))
            encoded[:, idx] = X[column].map(mapping).fillna(self.global_mean_)
        return encoded

    def fit_transform(self, X: Any, y: Any) -> np.ndarray:
        self.fit(X, y)
        return self.oof_


class CatBoostRegressorWrapper(CatBoostRegressor):
    """Expose cat_features to sklearn clone."""

    def __init__(self, cat_features: Optional[List[int]] = None, **params: Any) -> None:
        params.setdefault("loss_function", "RMSE")
        params.setdefault("verbose", False)
        super().__init__(**params)
        self.cat_features = cat_features

    def get_params(self, deep: bool = True) -> Dict[str, Any]:
        params = super().get_params(deep)
        params["cat_features"] = self.cat_features
        return params

    def set_params(self, **params: Any) -> "CatBoostRegressorWrapper":
        self.cat_features = params.pop("cat_features", self.cat_features)
        super().set_params(**params)
        return self

    def fit(self, X: Any, y: Any, **kwargs: Any) -> "CatBoostRegressorWrapper":
        kwargs.setdefault("cat_features", self.cat_features)
        kwargs.setdefault("use_best_model", True)
        kwargs.setdefault("od_type", "Iter")
        kwargs.setdefault("od_wait", 50)
        return super().fit(X, y, **kwargs)


class LithoPreprocessor(BaseEstimator, TransformerMixin):
    """Feature engineering and encoding for lithography dataset."""

    def __init__(
        self,
        model_type: str,
        keep_composite_original: bool = False,
        missing_threshold: float = 0.9,
        scaler: str = "standard",
        composition_closure: bool = True,
        coda_clr: bool = False,
        low_card_threshold: int = DEFAULT_LOW_CARD_THRESHOLD,
        random_state: int = 42,
    ) -> None:
        self.model_type = model_type
        self.keep_composite_original = keep_composite_original
        self.missing_threshold = missing_threshold
        self.scaler = scaler
        self.composition_closure = composition_closure
        self.coda_clr = coda_clr
        self.low_card_threshold = low_card_threshold
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Optional[pd.DataFrame] = None) -> "LithoPreprocessor":
        df = self._prepare_dataframe(X.copy(), fit=True)
        feature_report, drops = compute_feature_report(df, self.missing_threshold)
        self.feature_report_ = feature_report
        self.drop_columns_ = drops
        df = df.drop(columns=self.drop_columns_, errors="ignore")
        self.comp_cols_ = [col for col in self._comp_candidates if col in df.columns]
        if self.comp_cols_:
            estimator = BayesianRidge()
            self.comp_imputer_ = IterativeImputer(
                estimator=estimator,
                max_iter=10,
                random_state=self.random_state,
            )
            self.comp_imputer_.fit(df[self.comp_cols_])
            df = self._apply_compositions(df)
        else:
            df["comp_missing_count"] = 0
            df["comp_missing_ratio"] = 0.0
        df = df.drop(columns=self.drop_columns_, errors="ignore")
        if self.model_type == "catboost":
            self.numeric_cols_ = df.select_dtypes(include=[np.number]).columns.tolist()
            self.categorical_cols_ = df.select_dtypes(exclude=[np.number]).columns.tolist()
            scaler_cls = RobustScaler if self.scaler == "robust" else StandardScaler
            if self.numeric_cols_:
                self.numeric_scaler_ = scaler_cls().fit(df[self.numeric_cols_])
            else:
                self.numeric_scaler_ = None
            self.feature_order_ = self.numeric_cols_ + self.categorical_cols_
            return self
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
        low_card = [
            col for col in categorical_cols if df[col].nunique(dropna=False) <= self.low_card_threshold
        ]
        high_card = [col for col in categorical_cols if col not in low_card]
        scaler_cls = RobustScaler if self.scaler == "robust" else StandardScaler
        transformers: List[Tuple[str, Any, List[str]]] = []
        if numeric_cols:
            transformers.append(("num", scaler_cls(), numeric_cols))
        if low_card:
            transformers.append(
                (
                    "low_card",
                    OneHotEncoder(handle_unknown="ignore", sparse=False),
                    low_card,
                )
            )
        if high_card:
            transformers.append(
                (
                    "high_card",
                    TargetEncoderCV(n_splits=5, random_state=self.random_state),
                    high_card,
                )
            )
        self.column_transformer_ = ColumnTransformer(transformers, remainder="drop")
        self.column_transformer_.fit(df, y)
        self.numeric_cols_ = numeric_cols
        self.categorical_low_ = low_card
        self.categorical_high_ = high_card
        self.feature_order_ = list(df.columns)
        return self

    def transform(self, X: pd.DataFrame) -> Any:
        df = self._prepare_dataframe(X.copy(), fit=False)
        df = df.drop(columns=self.drop_columns_, errors="ignore")
        if self.comp_cols_:
            df = self._apply_compositions(df)
        else:
            if "comp_missing_count" not in df.columns:
                df["comp_missing_count"] = 0
            if "comp_missing_ratio" not in df.columns:
                df["comp_missing_ratio"] = 0.0
        df = df.drop(columns=self.drop_columns_, errors="ignore")
        if self.model_type == "catboost":
            numeric_df = df[self.numeric_cols_].copy() if self.numeric_cols_ else pd.DataFrame()
            if self.numeric_cols_ and self.numeric_scaler_ is not None:
                scaled = self.numeric_scaler_.transform(numeric_df)
                numeric_df = pd.DataFrame(scaled, columns=self.numeric_cols_, index=df.index)
            categorical_df = df[self.categorical_cols_].copy() if self.categorical_cols_ else pd.DataFrame()
            for column in categorical_df.columns:
                categorical_df[column] = categorical_df[column].astype(str)
            final = pd.concat([numeric_df, categorical_df], axis=1)
            final = final.reindex(columns=self.feature_order_)
            return final
        df = df.reindex(columns=self.feature_order_, fill_value=0)
        return self.column_transformer_.transform(df)

    def fit_transform(self, X: pd.DataFrame, y: Optional[pd.DataFrame] = None) -> Any:
        self.fit(X, y)
        return self.transform(X)

    def _prepare_dataframe(self, df: pd.DataFrame, fit: bool) -> pd.DataFrame:
        normalise_boolean_columns(df)
        generated = parse_composite_columns(df)
        if fit:
            self.generated_columns_ = generated
        else:
            for column in getattr(self, "generated_columns_", []):
                if column not in df.columns:
                    df[column] = np.nan
        if not self.keep_composite_original:
            drop = [
                col
                for col in [
                    "na_sigma",
                    "iii_mode",
                    "anchor_condition",
                    "overall_photoresist_identifier",
                    "resin_polymer",
                    "sample_number",
                    "pr_thickness",
                    "barc_thickness",
                    "peb_condition",
                    "dev_condition",
                ]
                if col in df.columns
            ]
            df.drop(columns=drop, inplace=True)
        self._comp_candidates = [col for cols in ORIGINAL_FEATURES.values() for col in cols]
        for col in self._comp_candidates:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        return df

    def _apply_compositions(self, df: pd.DataFrame) -> pd.DataFrame:
        comp_cols = [col for col in self.comp_cols_ if col in df.columns]
        if not comp_cols:
            df["comp_missing_count"] = 0
            df["comp_missing_ratio"] = 0.0
            return df
        missing_count = df[comp_cols].isna().sum(axis=1)
        df["comp_missing_count"] = missing_count
        df["comp_missing_ratio"] = missing_count / max(len(comp_cols), 1)
        df[comp_cols] = self.comp_imputer_.transform(df[comp_cols])
        for group_name, columns in ORIGINAL_FEATURES.items():
            cols = [col for col in columns if col in comp_cols]
            if not cols:
                continue
            group_sum = df[cols].sum(axis=1)
            df[f"{group_name}_sum"] = group_sum
            if self.composition_closure:
                with np.errstate(divide="ignore", invalid="ignore"):
                    df[cols] = df[cols].div(group_sum.replace(0, np.nan), axis=0)
                df[cols] = df[cols].fillna(0)
            if self.coda_clr:
                pseudo = 1e-6
                if np.any(group_sum > 0):
                    pseudo = 1e-6 * np.nanmedian(group_sum[group_sum > 0])
                df[cols] = clr_transform(df[cols].to_numpy(), pseudo)
        return df


def prepare_targets(df: pd.DataFrame, target_cols: List[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    missing = [col for col in target_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing target columns: {missing}")
    y = df[target_cols].astype(float)
    X = df.drop(columns=target_cols)
    return X, y


def get_model(model_name: str, random_state: int, cat_features: Optional[List[int]] = None) -> Any:
    if model_name == "catboost":
        if not _HAVE_CATBOOST:
            raise ImportError("catboost is not installed")
        base = CatBoostRegressorWrapper(
            cat_features=cat_features,
            depth=7,
            learning_rate=0.08,
            iterations=1000,
            l2_leaf_reg=3.0,
            random_seed=random_state,
        )
        return MultiOutputRegressor(base)
    if model_name == "lightgbm":
        if not _HAVE_LGBM:
            raise ImportError("lightgbm is not installed")
        estimator = LGBMRegressor(
            n_estimators=2000,
            learning_rate=0.03,
            num_leaves=63,
            reg_lambda=1.0,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=random_state,
        )
        return MultiOutputRegressor(estimator)
    if model_name == "xgboost":
        if not _HAVE_XGB:
            raise ImportError("xgboost is not installed")
        estimator = XGBRegressor(
            tree_method="hist",
            max_depth=7,
            n_estimators=2000,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            random_state=random_state,
        )
        return MultiOutputRegressor(estimator)
    if model_name == "mlp":
        from sklearn.neural_network import MLPRegressor

        estimator = MLPRegressor(
            hidden_layer_sizes=(256, 128),
            activation="relu",
            alpha=1e-4,
            batch_size=32,
            learning_rate_init=1e-3,
            max_iter=1000,
            early_stopping=True,
            n_iter_no_change=50,
            random_state=random_state,
        )
        return MultiOutputRegressor(estimator)
    raise ValueError(f"Unsupported model type: {model_name}")


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_cols: List[str],
    weights: Optional[Dict[str, float]] = None,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    rows: List[Dict[str, Any]] = []
    for idx, column in enumerate(target_cols):
        mae = mean_absolute_error(y_true[:, idx], y_pred[:, idx])
        rmse = math.sqrt(mean_squared_error(y_true[:, idx], y_pred[:, idx]))
        r2 = r2_score(y_true[:, idx], y_pred[:, idx])
        rows.append({"target": column, "mae": mae, "rmse": rmse, "r2": r2})
    metrics_df = pd.DataFrame(rows)
    if weights is None:
        inv_var = 1.0 / (np.std(y_true, axis=0) ** 2 + 1e-8)
        weights = {col: float(inv_var[idx]) for idx, col in enumerate(target_cols)}
    scores: Dict[str, float] = {}
    for metric in ["mae", "rmse", "r2"]:
        weighted = sum(
            metrics_df.loc[metrics_df["target"] == col, metric].values[0] * weights.get(col, 1.0)
            for col in target_cols
        ) / max(sum(weights.values()), 1e-8)
        scores[f"weighted_{metric}"] = weighted
    return metrics_df, scores


def generate_plots(
    outdir: Path,
    target_cols: List[str],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    do_plots: bool,
) -> None:
    if not do_plots:
        return
    if not _HAVE_SEABORN:
        logging.warning("Seaborn is not installed; skip plotting")
        return
    plots_dir = outdir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    for idx, column in enumerate(target_cols):
        residuals = y_pred[:, idx] - y_true[:, idx]
        ax = sns.histplot(residuals, kde=True)
        ax.set_title(f"Error distribution for {column}")
        ax.figure.savefig(plots_dir / f"{column}_error_hist.png", bbox_inches="tight")
        ax.figure.clf()
        scatter_ax = sns.scatterplot(x=y_true[:, idx], y=y_pred[:, idx])
        scatter_ax.set_xlabel("True")
        scatter_ax.set_ylabel("Predicted")
        scatter_ax.set_title(f"True vs Pred for {column}")
        scatter_ax.figure.savefig(plots_dir / f"{column}_scatter.png", bbox_inches="tight")
        scatter_ax.figure.clf()


def train_model(args: argparse.Namespace) -> None:
    data_path = Path(args.data)
    outdir = Path(args.outdir)
    setup_logging(outdir, args.log_level)
    df = read_csv_with_cleaning(data_path)
    target_cols = args.targets or TARGET_COLS
    X, y = prepare_targets(df, target_cols)
    groups = df[args.group_col] if args.group_col and args.group_col in df.columns else None
    if args.process_col and args.process_col in df.columns:
        logging.info(
            "Process column %s unique categories: %d",
            args.process_col,
            df[args.process_col].nunique(dropna=True),
        )
    logging.info("Dataset shape: X=%s, y=%s", X.shape, y.shape)
    weights = None
    if args.weight_json:
        raw_weights = json.loads(Path(args.weight_json).read_text())
        weights = {str(k): float(v) for k, v in raw_weights.items()}
    preprocessor = LithoPreprocessor(
        model_type=args.model,
        keep_composite_original=args.keep_composite,
        missing_threshold=args.missing_threshold,
        scaler=args.scaler,
        composition_closure=args.composition_closure,
        coda_clr=args.coda_clr,
        low_card_threshold=args.low_card_threshold,
        random_state=args.seed,
    )
    y_scaler = StandardScaler()
    cv = (
        GroupKFold(n_splits=args.n_splits)
        if groups is not None
        else KFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed)
    )
    metrics_records: List[pd.DataFrame] = []
    fold_scores: List[Dict[str, float]] = []
    all_valid_idx: List[int] = []
    all_true: List[np.ndarray] = []
    all_pred: List[np.ndarray] = []
    for fold, (train_idx, valid_idx) in enumerate(cv.split(X, y, groups)):
        logging.info("Starting fold %d", fold)
        X_train, X_valid = X.iloc[train_idx], X.iloc[valid_idx]
        y_train, y_valid = y.iloc[train_idx], y.iloc[valid_idx]
        fold_preprocessor = clone(preprocessor)
        X_train_proc = fold_preprocessor.fit_transform(X_train, y_train)
        X_valid_proc = fold_preprocessor.transform(X_valid)
        y_scaler_fold = clone(y_scaler)
        y_train_scaled = y_scaler_fold.fit_transform(y_train)
        model = get_model(
            args.model,
            random_state=args.seed,
            cat_features=[
                idx
                for idx, col in enumerate(fold_preprocessor.feature_order_)
                if col in getattr(fold_preprocessor, "categorical_cols_", [])
            ]
            if args.model == "catboost"
            else None,
        )
        model.fit(X_train_proc, y_train_scaled)
        y_valid_scaled_pred = model.predict(X_valid_proc)
        y_valid_pred = y_scaler_fold.inverse_transform(y_valid_scaled_pred)
        metrics_df, scores = evaluate_predictions(
            y_valid.to_numpy(), y_valid_pred, target_cols, weights
        )
        metrics_df["fold"] = fold
        metrics_records.append(metrics_df)
        fold_scores.append(scores)
        all_valid_idx.extend(valid_idx)
        all_true.append(y_valid.to_numpy())
        all_pred.append(y_valid_pred)
        logging.info("Fold %d weighted metrics: %s", fold, scores)
    metrics_concat = pd.concat(metrics_records, ignore_index=True)
    if fold_scores:
        aggregated = {
            key: float(np.mean([score[key] for score in fold_scores]))
            for key in fold_scores[0]
        }
        logging.info("Average weighted metrics across folds: %s", aggregated)
    metrics_pivot = metrics_concat.pivot_table(
        index="target", values=["mae", "rmse", "r2"], aggfunc="mean"
    )
    logging.info("CV summary:\n%s", metrics_pivot)
    metrics_concat.to_csv(outdir / "cv_metrics.csv", index=False)
    feature_report = preprocessor.fit(X, y).feature_report_
    feature_report.to_csv(outdir / "feature_report.csv", index=False)
    y_scaler.fit(y)
    final_preprocessor = preprocessor
    if args.model == "catboost":
        logging.info(
            "Preprocessor configured with %d numeric and %d categorical features",
            len(getattr(final_preprocessor, "numeric_cols_", [])),
            len(getattr(final_preprocessor, "categorical_cols_", [])),
        )
    else:
        logging.info(
            "Preprocessor feature counts -> numeric: %d, low-card: %d, high-card: %d",
            len(getattr(final_preprocessor, "numeric_cols_", [])),
            len(getattr(final_preprocessor, "categorical_low_", [])),
            len(getattr(final_preprocessor, "categorical_high_", [])),
        )
    X_processed = final_preprocessor.transform(X)
    model = get_model(
        args.model,
        random_state=args.seed,
        cat_features=[
            idx
            for idx, col in enumerate(final_preprocessor.feature_order_)
            if col in getattr(final_preprocessor, "categorical_cols_", [])
        ]
        if args.model == "catboost"
        else None,
    )
    model.fit(X_processed, y_scaler.transform(y))
    logging.info("Final model trained")
    y_true_all = np.concatenate(all_true, axis=0)
    y_pred_all = np.concatenate(all_pred, axis=0)
    residual_std = np.std(y_true_all - y_pred_all, axis=0)
    logging.info(
        "Residual standard deviation per target: %s",
        {col: float(residual_std[idx]) for idx, col in enumerate(target_cols)},
    )
    if args.save_model:
        joblib.dump(final_preprocessor, outdir / "preprocess.joblib")
        joblib.dump(y_scaler, outdir / "target_scaler.joblib")
        joblib.dump(model, outdir / "model.joblib")
        metadata = {
            "target_cols": target_cols,
            "residual_std": residual_std.tolist(),
            "model_type": args.model,
            "timestamp": datetime.utcnow().isoformat(),
        }
        (outdir / "metadata.json").write_text(json.dumps(metadata, indent=2))
        logging.info("Saved model assets to %s", outdir)
    generate_plots(outdir, target_cols, y_true_all, y_pred_all, args.do_plots)


def predict_cli(args: argparse.Namespace) -> None:
    model_dir = Path(args.model_dir)
    preprocessor: LithoPreprocessor = joblib.load(model_dir / "preprocess.joblib")
    y_scaler: StandardScaler = joblib.load(model_dir / "target_scaler.joblib")
    model = joblib.load(model_dir / "model.joblib")
    metadata_path = model_dir / "metadata.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        target_cols = metadata.get("target_cols", TARGET_COLS)
        residual_std = np.asarray(metadata.get("residual_std", [0.0] * len(target_cols)))
    else:
        logging.warning("metadata.json not found; falling back to default targets")
        target_cols = TARGET_COLS
        residual_std = np.zeros(len(target_cols))
    df = read_csv_with_cleaning(Path(args.predict))
    X = df.drop(columns=[col for col in target_cols if col in df.columns], errors="ignore")
    X_processed = preprocessor.transform(X)
    preds_scaled = model.predict(X_processed)
    preds = y_scaler.inverse_transform(preds_scaled)
    output = pd.DataFrame(preds, columns=target_cols)
    if args.with_intervals:
        lower = preds - residual_std
        upper = preds + residual_std
        for idx, column in enumerate(target_cols):
            output[f"{column}_lower"] = lower[:, idx]
            output[f"{column}_upper"] = upper[:, idx]
    output_path = Path(args.outdir) / "predictions.csv"
    Path(args.outdir).mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    logging.info("Predictions saved to %s", output_path)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Lithography multi-output regression trainer")
    parser.add_argument("--data", help="Path to training CSV")
    parser.add_argument("--outdir", default="outputs", help="Output directory")
    parser.add_argument("--model", default="lightgbm", help="Model type")
    parser.add_argument("--process-col", dest="process_col", default=None, help="Process column")
    parser.add_argument("--group-col", dest="group_col", default=None, help="Group column for CV")
    parser.add_argument("--targets", nargs="*", default=None, help="Target columns")
    parser.add_argument("--n-splits", type=int, default=5, help="Number of CV splits")
    parser.add_argument("--save-model", action="store_true", help="Persist model and preprocess")
    parser.add_argument("--do-plots", action="store_true", help="Save diagnostic plots")
    parser.add_argument("--keep-composite", action="store_true", help="Keep original composite columns")
    parser.add_argument("--missing-threshold", type=float, default=0.9, help="Missing threshold")
    parser.add_argument(
        "--scaler", choices=["standard", "robust"], default="standard", help="Scaler type"
    )
    parser.add_argument(
        "--composition-closure",
        dest="composition_closure",
        action="store_true",
        help="Apply composition closure to component groups",
    )
    parser.add_argument(
        "--no-composition-closure",
        dest="composition_closure",
        action="store_false",
        help="Disable composition closure",
    )
    parser.set_defaults(composition_closure=True)
    parser.add_argument("--coda-clr", action="store_true", help="Apply CLR transform")
    parser.add_argument(
        "--low-card-threshold", type=int, default=DEFAULT_LOW_CARD_THRESHOLD, help="Low card threshold"
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--weight-json", help="JSON file with metric weights", default=None)
    parser.add_argument("--log-level", default="INFO", help="Logging level")
    parser.add_argument("--predict", help="Prediction CSV path", default=None)
    parser.add_argument("--model-dir", help="Model directory for prediction", default=None)
    parser.add_argument("--with-intervals", action="store_true", help="Output prediction intervals")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    if args.predict:
        if not args.model_dir:
            parser.error("--model-dir is required when using --predict")
        setup_logging(Path(args.outdir or args.model_dir), args.log_level)
        predict_cli(args)
    else:
        if not args.data:
            parser.error("--data is required for training")
        train_model(args)


if __name__ == "__main__":
    main()
