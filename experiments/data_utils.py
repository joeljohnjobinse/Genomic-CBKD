"""Shared data loading: parquet -> tensors, feature scaling fit on train only."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from preprocessing.dbnsfp import FEATURE_COLUMNS


class GenomicDataset:
    def __init__(self, parquet_path: str, feature_columns=None):
        self.df = pd.read_parquet(parquet_path)

        requested = feature_columns or FEATURE_COLUMNS
        available = [c for c in requested if c in self.df.columns]
        if not available:
            raise ValueError(
                "None of the configured feature columns were found in the dataset. "
                f"Expected columns include: {requested}"
            )

        # Always make model features numeric. dbNSFP/MyVariant parquet files can
        # contain object/string columns when values such as "." or mixed types
        # are present.
        for col in available:
            self.df[col] = pd.to_numeric(self.df[col], errors="coerce")

        # Treat +/-inf as missing as well.
        self.df[available] = self.df[available].replace([np.inf, -np.inf], np.nan)

        train_mask = self.df["split"].eq("train")
        train = self.df.loc[train_mask, available]

        if train.empty:
            raise ValueError("The dataset contains no rows with split == 'train'.")

        # A feature cannot be imputed/scaled if it has no finite training values.
        # Drop such columns using TRAIN data only to avoid leakage.
        usable = []
        dropped_all_missing = []
        for col in available:
            values = train[col].to_numpy(dtype=np.float64)
            finite = np.isfinite(values)
            if finite.sum() == 0:
                dropped_all_missing.append(col)
            else:
                usable.append(col)

        if dropped_all_missing:
            print(
                "[data_utils] Dropping features with no finite training values: "
                + ", ".join(dropped_all_missing)
            )

        if not usable:
            raise ValueError(
                "No usable numeric features remain after removing all-missing "
                "training columns."
            )

        self.feature_columns = usable

        train = self.df.loc[train_mask, self.feature_columns].copy()

        # Median-impute using TRAIN statistics only.
        self.medians = train.median()
        self.medians = self.medians.fillna(0.0)

        self.df[self.feature_columns] = (
            self.df[self.feature_columns]
            .fillna(self.medians)
            .replace([np.inf, -np.inf], 0.0)
        )

        # Remove zero-variance columns. StandardScaler produces scale_=1 for
        # constant columns, but explicitly removing them keeps the feature set
        # clean and prevents degenerate inputs.
        train_after_impute = self.df.loc[train_mask, self.feature_columns]
        std = train_after_impute.std(axis=0, ddof=0)
        constant = std[~np.isfinite(std) | (std <= 0)].index.tolist()

        if constant:
            print(
                "[data_utils] Dropping constant/non-finite training features: "
                + ", ".join(constant)
            )
            self.feature_columns = [
                c for c in self.feature_columns if c not in constant
            ]

        if not self.feature_columns:
            raise ValueError(
                "No usable features remain after removing constant features."
            )

        self.scaler = StandardScaler()
        self.scaler.fit(self.df.loc[train_mask, self.feature_columns].to_numpy(dtype=np.float64))

        # Final sanity check: scaler parameters must be finite.
        if (
            not np.isfinite(self.scaler.mean_).all()
            or not np.isfinite(self.scaler.scale_).all()
        ):
            bad = [
                c
                for c, m, s in zip(
                    self.feature_columns, self.scaler.mean_, self.scaler.scale_
                )
                if not (np.isfinite(m) and np.isfinite(s))
            ]
            raise ValueError(
                "StandardScaler contains non-finite parameters for features: "
                + ", ".join(bad)
            )

    def get_split(self, split: str):
        sub = self.df[self.df["split"] == split]

        X_raw = sub[self.feature_columns].to_numpy(dtype=np.float64)
        X = self.scaler.transform(X_raw)

        # This should never happen after the preprocessing above. Keep the
        # explicit check because NaNs reaching PyTorch otherwise become NaN
        # logits and silently poison training.
        if not np.isfinite(X).all():
            bad_rows, bad_cols = np.where(~np.isfinite(X))
            bad_features = sorted(
                {self.feature_columns[i] for i in np.unique(bad_cols)}
            )
            raise ValueError(
                f"Non-finite values remain in the {split} feature matrix. "
                f"Features: {bad_features}"
            )

        y = sub["label"].to_numpy(dtype=np.int64)
        af = pd.to_numeric(sub["af"], errors="coerce").to_numpy(dtype=np.float32)
        rarity_bin = sub["rarity_bin"].values

        if not np.isfinite(af).all():
            # Missing AF is allowed for some datasets, but rarity-aware methods
            # need a finite value. Use 0.0 as the conservative "very rare"
            # fallback rather than allowing NaN into loss calculations.
            af = np.nan_to_num(af, nan=0.0, posinf=1.0, neginf=0.0)

        return (
            torch.tensor(X, dtype=torch.float32),
            torch.tensor(y, dtype=torch.int64),
            torch.tensor(af, dtype=torch.float32),
            rarity_bin,
        )

    @property
    def n_features(self):
        return len(self.feature_columns)

    def class_counts(self, split="train"):
        sub = self.df[self.df["split"] == split]
        counts = sub["label"].value_counts().sort_index()
        # ensure both classes present even if count is 0
        return torch.tensor(
            [counts.get(0, 0), counts.get(1, 0)], dtype=torch.float32
        )
