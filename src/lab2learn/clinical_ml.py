"""Missingness mechanisms (MCAR/MAR/MNAR), Apriori Association Rules & Clinical ML."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# --- 1. Missing Data (MCAR / MAR / MNAR) Diagnostics & Recovery --------------


@dataclass(frozen=True)
class MissingnessRecoveryReport:
    """Comparison of mean & variance bias across missing-data handling strategies."""

    mechanism: str
    missing_rate: float
    missingness_auc: float
    true_mean: float
    complete_case_mean: float
    mean_imputed_std: float
    true_std: float
    ipw_mean: float
    mice_mean: float


def evaluate_missingness_recovery(
    complete_df: pl.DataFrame,
    incomplete_df: pl.DataFrame,
    target_col: str,
    covariate_cols: list[str],
    mechanism_label: str,
) -> MissingnessRecoveryReport:
    """Diagnose MCAR vs. MAR/MNAR via missingness-indicator AUC and compare recovery estimators."""
    y_true = complete_df[target_col].cast(pl.Float64).to_numpy()
    y_obs = incomplete_df[target_col].cast(pl.Float64).to_numpy()
    is_missing = np.isnan(y_obs).astype(int)
    miss_rate = float(is_missing.mean())

    x_cov = np.column_stack(
        [
            incomplete_df[c].cast(pl.Float64).fill_null(strategy="mean").to_numpy()
            for c in covariate_cols
        ]
    )

    # Diagnostic: can observed covariates predict missingness R?
    # Under MCAR: AUC ~ 0.50. Under MAR: AUC >> 0.50!
    if 0 < is_missing.sum() < len(is_missing):
        clf = Pipeline(
            [
                ("scale", StandardScaler()),
                ("lr", LogisticRegression(max_iter=500, random_state=42)),
            ]
        )
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        p_miss = cross_val_predict(clf, x_cov, is_missing, cv=cv, method="predict_proba")[:, 1]
        miss_auc = float(roc_auc_score(is_missing, p_miss))
    else:
        p_miss = np.full(len(is_missing), miss_rate)
        miss_auc = 0.5

    obs_mask = is_missing == 0
    cc_mean = float(np.mean(y_obs[obs_mask]))

    # Naive mean imputation artificially shrinks variance
    y_mean_imp = np.where(obs_mask, y_obs, cc_mean)
    mean_imp_std = float(np.std(y_mean_imp, ddof=1))

    # Inverse Probability Weighting (IPW) for observed records: w_i = 1 / P(R=0 | X)
    p_obs = np.clip(1.0 - p_miss[obs_mask], 0.05, 0.99)
    weights = 1.0 / p_obs
    ipw_mean = float(np.sum(weights * y_obs[obs_mask]) / np.sum(weights))

    # Iterative Ridge MICE imputation
    full_mat = np.column_stack([x_cov, y_obs])
    imputer = IterativeImputer(estimator=Ridge(alpha=1.0), random_state=42, max_iter=15)
    imputed_mat = imputer.fit_transform(full_mat)
    mice_mean = float(np.mean(imputed_mat[:, -1]))

    return MissingnessRecoveryReport(
        mechanism=mechanism_label,
        missing_rate=miss_rate,
        missingness_auc=miss_auc,
        true_mean=float(np.mean(y_true)),
        complete_case_mean=cc_mean,
        mean_imputed_std=mean_imp_std,
        true_std=float(np.std(y_true, ddof=1)),
        ipw_mean=ipw_mean,
        mice_mean=mice_mean,
    )


# --- 2. Apriori Association Rule Mining (Support, Confidence, Lift, Conviction, Zhang) ---


@dataclass(frozen=True)
class AssociationRule:
    """Association rule A => B with classical and bias-resistant interestingness metrics."""

    antecedent: tuple[str, ...]
    consequent: tuple[str, ...]
    support: float
    confidence: float
    lift: float
    conviction: float
    zhang: float


def mine_association_rules(
    transactions: list[set[str]],
    min_support: float = 0.1,
    min_confidence: float = 0.5,
    max_itemset_len: int = 3,
) -> list[AssociationRule]:
    """From-scratch Apriori frequent itemset & association rule miner.

    Computes Support, Confidence, Lift, Conviction (1 - P(B)) / (1 - conf), and
    Zhang's metric in [-1, +1] to expose high-Confidence / Lift < 1 illusions.
    """
    n_tx = len(transactions)
    if n_tx == 0:
        return []

    min_count = max(1, int(np.ceil(min_support * n_tx)))
    item_counts = Counter(item for tx in transactions for item in tx)
    freq_sets: dict[frozenset[str], float] = {
        frozenset([item]): cnt / n_tx for item, cnt in item_counts.items() if cnt >= min_count
    }

    current_level = list(freq_sets.keys())
    for k in range(2, max_itemset_len + 1):
        candidates: set[frozenset[str]] = set()
        for i in range(len(current_level)):
            for j in range(i + 1, len(current_level)):
                union = current_level[i] | current_level[j]
                if len(union) == k:
                    # Apriori downward-closure pruning
                    if all(frozenset(sub) in freq_sets for sub in combinations(union, k - 1)):
                        candidates.add(union)
        next_level: list[frozenset[str]] = []
        for cand in candidates:
            cnt = sum(1 for tx in transactions if cand.issubset(tx))
            if cnt >= min_count:
                freq_sets[cand] = cnt / n_tx
                next_level.append(cand)
        if not next_level:
            break
        current_level = next_level

    rules: list[AssociationRule] = []
    for itemset, sup_ab in freq_sets.items():
        if len(itemset) < 2:
            continue
        items_sorted = sorted(itemset)
        for r_len in range(1, len(items_sorted)):
            for ant_tuple in combinations(items_sorted, r_len):
                ant = frozenset(ant_tuple)
                cons = itemset - ant
                sup_a = freq_sets[ant]
                sup_b = freq_sets[cons]
                conf = sup_ab / sup_a
                if conf < min_confidence:
                    continue
                lift = conf / sup_b
                conviction = (
                    float("inf") if abs(1.0 - conf) < 1e-12 else (1.0 - sup_b) / (1.0 - conf)
                )
                denom = max(sup_ab * (1.0 - sup_a), sup_a * (sup_b - sup_ab))
                zhang = (sup_ab - sup_a * sup_b) / denom if denom > 1e-12 else 0.0
                rules.append(
                    AssociationRule(
                        antecedent=tuple(sorted(ant)),
                        consequent=tuple(sorted(cons)),
                        support=round(sup_ab, 4),
                        confidence=round(conf, 4),
                        lift=round(lift, 4),
                        conviction=round(conviction, 4) if np.isfinite(conviction) else 999.0,
                        zhang=round(zhang, 4),
                    )
                )
    rules.sort(key=lambda r: (-r.lift, -r.confidence, -r.support))
    return rules


# --- 3. Leak-Free Calibrated Clinical Prognostic Pipelines -------------------


@dataclass(frozen=True)
class ModelEvalSummary:
    """Cross-validated discrimination, calibration, and cost-optimal triage threshold."""

    model_name: str
    roc_auc: float
    pr_auc: float
    brier_score: float
    optimal_threshold: float
    sensitivity_at_opt: float
    specificity_at_opt: float


def benchmark_heart_failure_models(
    df: pl.DataFrame,
    include_leaky_time: bool = False,
    fn_cost: float = 5.0,
    fp_cost: float = 1.0,
) -> list[ModelEvalSummary]:
    """Compare leak-free baseline clinical predictors vs. leaky follow-up `time` feature.

    In the UCI Heart Failure dataset (Chicco & Jurman, 2020), `time` is the follow-up window
    until death or censoring — including it in an admission triage model is classic temporal
    target leakage! Setting `include_leaky_time=False` trains strictly on admission biomarkers.
    """
    target_col = "DEATH_EVENT"
    feature_cols = [
        c for c in df.columns if c != target_col and (include_leaky_time or c != "time")
    ]
    x = df.select(feature_cols).to_numpy().astype(np.float64)
    y = df[target_col].to_numpy().astype(int)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    models: dict[str, Any] = {
        "LogisticRegression (L2)": Pipeline(
            [
                ("scale", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        ),
        "RandomForest (200 trees)": RandomForestClassifier(
            n_estimators=200, max_depth=6, random_state=42
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_depth=4, learning_rate=0.05, max_iter=120, random_state=42
        ),
    }

    summaries: list[ModelEvalSummary] = []
    thresholds = np.linspace(0.05, 0.90, 86)
    for name, est in models.items():
        probs = cross_val_predict(est, x, y, cv=cv, method="predict_proba")[:, 1]
        roc = float(roc_auc_score(y, probs))
        pr = float(average_precision_score(y, probs))
        brier = float(brier_score_loss(y, probs))

        best_t = 0.5
        best_cost = float("inf")
        best_sens = 0.0
        best_spec = 0.0
        for t in thresholds:
            preds = (probs >= t).astype(int)
            tp = int(np.sum((preds == 1) & (y == 1)))
            fn = int(np.sum((preds == 0) & (y == 1)))
            fp = int(np.sum((preds == 1) & (y == 0)))
            tn = int(np.sum((preds == 0) & (y == 0)))
            cost = fn_cost * fn + fp_cost * fp
            if cost < best_cost:
                best_cost = cost
                best_t = float(t)
                best_sens = tp / max(tp + fn, 1)
                best_spec = tn / max(tn + fp, 1)

        summaries.append(
            ModelEvalSummary(
                model_name=name,
                roc_auc=round(roc, 4),
                pr_auc=round(pr, 4),
                brier_score=round(brier, 4),
                optimal_threshold=round(best_t, 2),
                sensitivity_at_opt=round(best_sens, 4),
                specificity_at_opt=round(best_spec, 4),
            )
        )
    return summaries
