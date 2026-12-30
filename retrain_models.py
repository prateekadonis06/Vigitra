"""Leakage-aware retraining for Vigitra's existing Random Forest + Isolation Forest.

Default behavior writes candidate models only. Review the report, then explicitly
promote with --promote. Evaluation uses real-source, registrable-domain-grouped
calibration and test sets; synthetic examples are training-only.

Isolation Forest still detects lexical domain anomalies, not DNS traffic tunnels.
"""
from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
import os
import shutil
import sqlite3
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold

from features_v2 import (
    BRANDS, FEATURE_NAMES, FEATURE_SCHEMA_VERSION, PHISH_KEYWORDS,
    extract_features, levenshtein,
)

ROOT = Path(__file__).resolve().parent
DB_DEFAULT = ROOT / "dns_filter.db"
MODEL_DIR = ROOT / "models"
RANDOM_STATE = 42
MIN_HOLDOUT_PER_CLASS_FOR_PROMOTION = 500

# Approximate eTLD+1 grouping. This is not a complete Public Suffix List.
COMPOUND_SUFFIXES = {
    "ac.in", "co.in", "com.in", "edu.in", "firm.in", "gen.in", "gov.in",
    "ind.in", "mil.in", "net.in", "org.in", "res.in",
    "ac.uk", "co.uk", "gov.uk", "ltd.uk", "me.uk", "net.uk", "org.uk",
    "plc.uk", "sch.uk", "asn.au", "com.au", "edu.au", "gov.au", "id.au",
    "net.au", "org.au", "co.jp", "ac.jp", "go.jp", "ne.jp", "or.jp",
    "com.br", "net.br", "org.br", "gov.br", "co.nz", "ac.nz", "govt.nz",
    "net.nz", "org.nz", "com.cn", "net.cn", "org.cn", "gov.cn",
    "com.sg", "net.sg", "org.sg", "gov.sg", "com.mx", "com.tr", "com.tw",
    "com.hk", "com.ar", "com.pl",
}


def normalize_domain(value: object) -> str | None:
    """Normalize a hostname or URL to a valid ASCII hostname."""
    if value is None or pd.isna(value):
        return None
    raw = str(value).strip()
    if not raw:
        return None
    if raw.startswith("*."):
        raw = raw[2:]
    candidate = raw if "://" in raw or raw.startswith("//") else "//" + raw
    try:
        host = (urlsplit(candidate).hostname or "").rstrip(".").lower()
        host = host.encode("idna").decode("ascii")
        ipaddress.ip_address(host)
        return None
    except ValueError:
        pass
    except (UnicodeError, TypeError):
        return None
    if not host or "." not in host or len(host) > 253:
        return None
    labels = host.split(".")
    if any(
        not label or len(label) > 63 or label.startswith("-") or label.endswith("-")
        or not all(char.isalnum() or char == "-" for char in label)
        for label in labels
    ):
        return None
    return host


def registrable_group(host: str) -> str:
    """Approximate eTLD+1 to keep siblings and subdomains in one split."""
    labels = host.lower().rstrip(".").split(".")
    if len(labels) <= 2:
        return ".".join(labels)
    suffix = ".".join(labels[-2:])
    return ".".join(labels[-3:]) if suffix in COMPOUND_SUFFIXES else suffix


def is_synthetic_source(source: object) -> bool:
    value = str(source or "").strip().lower()
    return "synthetic" in value or "generated" in value


def load_training_data(db_path: Path) -> tuple[pd.DataFrame, dict]:
    if not db_path.exists():
        raise FileNotFoundError(
            f"Training database not found: {db_path}. Provide the local dns_filter.db "
            "containing a training_domains table."
        )
    with sqlite3.connect(str(db_path)) as conn:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(training_domains)")}
        if not {"domain", "label"}.issubset(columns):
            raise RuntimeError("training_domains must contain domain and label columns.")
        source_expr = "source" if "source" in columns else "'' AS source"
        family_expr = "family" if "family" in columns else "'' AS family"
        frame = pd.read_sql_query(
            f"SELECT domain, label, {source_expr}, {family_expr} FROM training_domains",
            conn,
        )

    rows_read = len(frame)
    frame["domain"] = frame["domain"].map(normalize_domain)
    frame["label"] = pd.to_numeric(frame["label"], errors="coerce")
    frame = frame.dropna(subset=["domain", "label"])
    frame = frame[frame["label"].isin([0, 1])].copy()
    frame["label"] = frame["label"].astype(int)
    frame["source"] = frame["source"].fillna("").astype(str)
    frame["family"] = frame["family"].fillna("").astype(str)
    valid_rows = len(frame)

    # Remove any hostname whose labels conflict; never guess its ground truth.
    label_counts = frame.groupby("domain")["label"].nunique()
    conflicting = set(label_counts[label_counts > 1].index)
    conflicting_rows = int(frame["domain"].isin(conflicting).sum())

    # If a domain has both real and generated provenance, keep it in the real
    # pool (it is not synthetic-only). Prefer an actual source name.
    frame["is_synthetic"] = frame["source"].map(is_synthetic_source)
    rows = []
    for domain, group in frame[~frame["domain"].isin(conflicting)].groupby("domain", sort=True):
        chosen = group.sort_values("is_synthetic").iloc[0].copy()
        chosen["is_synthetic"] = bool(group["is_synthetic"].all())
        rows.append(chosen)
    frame = pd.DataFrame(rows).reset_index(drop=True)
    frame["group"] = frame["domain"].map(registrable_group)

    if frame["label"].nunique() != 2:
        raise RuntimeError("After cleaning, both benign (0) and malicious (1) labels are required.")

    stats = {
        "rows_read": int(rows_read),
        "rows_after_cleaning": int(len(frame)),
        "invalid_or_non_binary_rows": int(rows_read - valid_rows),
        "conflicting_domains_removed": int(len(conflicting)),
        "conflicting_rows_removed": conflicting_rows,
        "real_rows": int((~frame["is_synthetic"]).sum()),
        "synthetic_only_rows": int(frame["is_synthetic"].sum()),
        "class_counts": {
            str(label): int(count)
            for label, count in frame["label"].value_counts().sort_index().items()
        },
        "source_counts": {
            str(source): int(count)
            for source, count in frame["source"].value_counts().items()
        },
    }
    return frame, stats


def choose_group_fold(
    y: np.ndarray, groups: np.ndarray, n_splits: int,
    validation_fraction: float, seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    counts = [len(set(groups[y == label])) for label in (0, 1)]
    n_splits = min(n_splits, min(counts))
    if n_splits < 2:
        raise RuntimeError(
            "Too few independent registrable-domain groups for grouped evaluation. "
            "Add more labelled real-source domains; no random-row fallback is used."
        )
    splitter = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=seed
    )
    dummy = np.zeros((len(y), 1), dtype=np.float32)
    options = []
    for train_idx, holdout_idx in splitter.split(dummy, y, groups):
        if len(np.unique(y[train_idx])) < 2 or len(np.unique(y[holdout_idx])) < 2:
            continue
        score = (
            abs(len(holdout_idx) / len(y) - validation_fraction)
            + abs(float(y[holdout_idx].mean()) - float(y.mean()))
        )
        options.append((score, train_idx, holdout_idx))
    if not options:
        raise RuntimeError("Could not construct grouped folds containing both classes.")
    _, train_idx, holdout_idx = min(options, key=lambda item: item[0])
    return train_idx, holdout_idx


def make_group_splits(frame: pd.DataFrame):
    """Return train/calibration/test; only train may contain synthetic-only data."""
    real = frame[~frame["is_synthetic"]].reset_index(drop=True)
    generated = frame[frame["is_synthetic"]].copy()
    y = real["label"].to_numpy(dtype=int)
    groups = real["group"].to_numpy()

    trainval_idx, test_idx = choose_group_fold(
        y, groups, n_splits=5, validation_fraction=0.20, seed=RANDOM_STATE
    )
    trainval = real.iloc[trainval_idx].reset_index(drop=True)
    test = real.iloc[test_idx].reset_index(drop=True)

    train_idx, cal_idx = choose_group_fold(
        trainval["label"].to_numpy(dtype=int),
        trainval["group"].to_numpy(),
        n_splits=4, validation_fraction=0.25, seed=RANDOM_STATE + 1,
    )
    real_train = trainval.iloc[train_idx].reset_index(drop=True)
    calibration = trainval.iloc[cal_idx].reset_index(drop=True)

    reserved_groups = set(calibration["group"]) | set(test["group"])
    generated_train = generated[~generated["group"].isin(reserved_groups)]
    train = pd.concat([real_train, generated_train], ignore_index=True)

    train_groups = set(train["group"])
    cal_groups = set(calibration["group"])
    test_groups = set(test["group"])
    if train_groups & cal_groups or train_groups & test_groups or cal_groups & test_groups:
        raise AssertionError("Registrable-domain leakage detected between splits.")
    for name, part in (("train", train), ("calibration", calibration), ("test", test)):
        if part["label"].nunique() != 2:
            raise RuntimeError(f"{name} split must contain both label classes.")

    return train, calibration, test, {
        "train_rows": int(len(train)),
        "calibration_real_rows": int(len(calibration)),
        "test_real_rows": int(len(test)),
        "train_synthetic_rows": int(train["is_synthetic"].sum()),
        "test_benign_rows": int((test["label"] == 0).sum()),
        "test_malicious_rows": int((test["label"] == 1).sum()),
        "group_overlap": False,
    }


def feature_matrix(frame: pd.DataFrame) -> np.ndarray:
    matrix = np.asarray(
        [extract_features(domain) for domain in frame["domain"]],
        dtype=np.float32,
    )
    if matrix.ndim != 2 or matrix.shape[1] != len(FEATURE_NAMES):
        raise RuntimeError(f"Expected {len(FEATURE_NAMES)} features; received {matrix.shape}.")
    if not np.isfinite(matrix).all():
        raise RuntimeError("Feature extraction produced NaN or infinite values.")
    return matrix


def choose_threshold_at_fpr(y_true: np.ndarray, scores: np.ndarray, target_fpr: float) -> float:
    """Maximize recall subject to the requested benign FPR on calibration data."""
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    benign = int(np.sum(y_true == 0))
    malicious = int(np.sum(y_true == 1))
    if benign == 0 or malicious == 0:
        raise ValueError("Threshold calibration requires both labels.")
    thresholds = np.append(np.unique(scores), np.nextafter(float(scores.max()), np.inf))
    best = None
    for threshold in thresholds:
        pred = scores >= threshold
        fp = int(np.sum((y_true == 0) & pred))
        tp = int(np.sum((y_true == 1) & pred))
        if fp / benign <= target_fpr:
            candidate = (tp / malicious, tp / max(tp + fp, 1), float(threshold))
            if best is None or candidate > best:
                best = candidate
    return best[2] if best else float(np.nextafter(float(scores.max()), np.inf))


def score_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    result = {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "false_positive_rate": float(fp / max(tn + fp, 1)),
        "false_negative_rate": float(fn / max(fn + tp, 1)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
    if len(np.unique(y_true)) == 2:
        result["roc_auc"] = float(roc_auc_score(y_true, scores))
        result["pr_auc"] = float(average_precision_score(y_true, scores))
    return result


def binary_metrics(y_true: np.ndarray, pred: np.ndarray) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    pred = np.asarray(pred, dtype=int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "false_positive_rate": float(fp / max(tn + fp, 1)),
        "false_negative_rate": float(fn / max(fn + tp, 1)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def combined_model_score(
    rf_scores: np.ndarray,
    iso_anomaly_scores: np.ndarray,
    rf_threshold: float,
    iso_threshold: float,
    iso_scale: float,
) -> np.ndarray:
    """Fuse model evidence relative to their individually calibrated thresholds."""
    rf_component = np.asarray(rf_scores, dtype=float) / max(float(rf_threshold), 1e-6)
    iso_component = 1.0 + (
        np.asarray(iso_anomaly_scores, dtype=float) - float(iso_threshold)
    ) / max(float(iso_scale), 1e-6)
    return np.maximum(rf_component, iso_component)


def runtime_block_scores(
    domains: list[str], x: np.ndarray, rf_scores: np.ndarray, iso_scores: np.ndarray,
    rf_threshold: float, iso_threshold: float, iso_scale: float,
    combined_threshold: float,
) -> np.ndarray:
    """Mirror ThreatEngine's jointly calibrated lexical block decision."""
    results = []
    joint_scores = combined_model_score(
        rf_scores, iso_scores, rf_threshold, iso_threshold, iso_scale
    )
    for domain, row, rf_score, iso_score, joint_score in zip(
        domains, x, rf_scores, iso_scores, joint_scores
    ):
        rf_alert = float(rf_score) >= rf_threshold
        iso_alert = float(iso_score) >= iso_threshold
        iso_strength = float(np.clip(
            (float(iso_score) - iso_threshold) / max(iso_scale, 1e-6), 0.0, 1.0
        ))
        score = (
            float(rf_score) * 45 + iso_strength * 20 + float(row[6]) * 15
            + float(row[11]) * 10 + float(row[9]) * 10 + float(row[15]) * 5
        )
        if float(row[11]) > 0.5:
            score += 15
        if float(rf_score) > max(0.70, rf_threshold + 0.15):
            score += 15
        elif rf_alert:
            score += 10
        lowered = str(domain).lower()
        hits = sum(1 for keyword in PHISH_KEYWORDS if keyword in lowered)
        if hits:
            score += min(hits * 8, 20)
        first_label = lowered.split(".")[0]
        min_distance = min((levenshtein(first_label, brand) for brand in BRANDS), default=99)
        if 0 < min_distance <= 2:
            score += 15
        if float(joint_score) >= combined_threshold:
            score = max(score, 60)
        results.append(min(int(score), 100))
    return np.asarray(results, dtype=np.int16)


def atomic_joblib_dump(model, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=destination.name, suffix=".tmp", dir=destination.parent)
    os.close(fd)
    try:
        joblib.dump(model, temp_name, compress=3)
        os.replace(temp_name, destination)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def atomic_json_dump(payload: dict, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=destination.name, suffix=".tmp", dir=destination.parent)
    os.close(fd)
    try:
        with open(temp_name, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(temp_name, destination)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def retrain(db_path: Path, target_fpr: float = 0.01, promote: bool = False) -> dict:
    if not 0 < target_fpr < 0.5:
        raise ValueError("--target-fpr must be between 0 and 0.5.")
    data, data_stats = load_training_data(db_path)
    train, calibration, test, split_stats = make_group_splits(data)
    x_train, y_train = feature_matrix(train), train["label"].to_numpy(dtype=int)
    x_cal, y_cal = feature_matrix(calibration), calibration["label"].to_numpy(dtype=int)
    x_test, y_test = feature_matrix(test), test["label"].to_numpy(dtype=int)

    rf = RandomForestClassifier(
        n_estimators=400, max_depth=25, min_samples_split=4, min_samples_leaf=2,
        max_features="sqrt", class_weight="balanced_subsample",
        random_state=RANDOM_STATE, n_jobs=-1,
    )
    rf.fit(x_train, y_train)
    positive_index = list(rf.classes_).index(1)
    rf_cal = rf.predict_proba(x_cal)[:, positive_index]
    rf_threshold = choose_threshold_at_fpr(y_cal, rf_cal, target_fpr)
    rf_test = rf.predict_proba(x_test)[:, positive_index]
    rf_cal_metrics = score_metrics(y_cal, rf_cal, rf_threshold)
    rf_test_metrics = score_metrics(y_test, rf_test, rf_threshold)

    benign_train = x_train[y_train == 0]
    if len(benign_train) < 32:
        raise RuntimeError("At least 32 benign training samples are required for Isolation Forest.")
    iso = IsolationForest(
        n_estimators=400, max_samples=min(512, len(benign_train)),
        contamination="auto", max_features=1.0,
        random_state=RANDOM_STATE, n_jobs=-1,
    )
    iso.fit(benign_train)
    # Negative decision_function means more anomalous.
    iso_cal = -iso.decision_function(x_cal)
    iso_threshold = choose_threshold_at_fpr(y_cal, iso_cal, target_fpr)
    benign_cal = iso_cal[y_cal == 0]
    q99, q999 = float(np.quantile(benign_cal, 0.99)), float(np.quantile(benign_cal, 0.999))
    iso_scale = max(q999 - q99, float(np.std(benign_cal)) * 0.05, 1e-6)
    iso_test = -iso.decision_function(x_test)
    iso_cal_metrics = score_metrics(y_cal, iso_cal, iso_threshold)
    iso_test_metrics = score_metrics(y_test, iso_test, iso_threshold)

    joint_cal_scores = combined_model_score(
        rf_cal, iso_cal, rf_threshold, iso_threshold, iso_scale
    )
    combined_threshold = choose_threshold_at_fpr(y_cal, joint_cal_scores, target_fpr)
    joint_test_scores = combined_model_score(
        rf_test, iso_test, rf_threshold, iso_threshold, iso_scale
    )
    joint_model_test_metrics = score_metrics(y_test, joint_test_scores, combined_threshold)

    combined_cal = runtime_block_scores(
        calibration["domain"].tolist(), x_cal, rf_cal, iso_cal,
        rf_threshold, iso_threshold, iso_scale, combined_threshold,
    )
    combined_test = runtime_block_scores(
        test["domain"].tolist(), x_test, rf_test, iso_test,
        rf_threshold, iso_threshold, iso_scale, combined_threshold,
    )
    combined_cal_metrics = binary_metrics(y_cal, combined_cal >= 60)
    combined_test_metrics = binary_metrics(y_test, combined_test >= 60)

    promotion_fpr_limit = min(1.0, max(target_fpr * 2, target_fpr + 0.01))
    promotion_failures = []
    if split_stats["test_benign_rows"] < MIN_HOLDOUT_PER_CLASS_FOR_PROMOTION:
        promotion_failures.append(
            f"test benign rows {split_stats['test_benign_rows']} is below "
            f"the minimum {MIN_HOLDOUT_PER_CLASS_FOR_PROMOTION}"
        )
    if split_stats["test_malicious_rows"] < MIN_HOLDOUT_PER_CLASS_FOR_PROMOTION:
        promotion_failures.append(
            f"test malicious rows {split_stats['test_malicious_rows']} is below "
            f"the minimum {MIN_HOLDOUT_PER_CLASS_FOR_PROMOTION}"
        )
    if combined_test_metrics["false_positive_rate"] > promotion_fpr_limit:
        promotion_failures.append(
            f"combined holdout FPR {combined_test_metrics['false_positive_rate']:.4f} "
            f"exceeds gate {promotion_fpr_limit:.4f}"
        )
    promotion_eligible = not promotion_failures

    candidate_dir = MODEL_DIR / "candidates"
    rf_candidate = candidate_dir / "dga_rf_model_candidate.pkl"
    iso_candidate = candidate_dir / "tunneling_iso_model_candidate.pkl"
    atomic_joblib_dump(rf, rf_candidate)
    atomic_joblib_dump(iso, iso_candidate)

    metadata = {
        "model_version": "2.0",
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_count": len(FEATURE_NAMES),
        "feature_names": FEATURE_NAMES,
        "rf_threshold": float(rf_threshold),
        "iso_anomaly_threshold": float(iso_threshold),
        "iso_score_scale": float(iso_scale),
        "combined_threshold": float(combined_threshold),
        "target_false_positive_rate": float(target_fpr),
        "scikit_learn_version": sklearn.__version__,
        "rf_model_sha256": sha256_file(rf_candidate),
        "iso_model_sha256": sha256_file(iso_candidate),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_data": data_stats,
        "split": split_stats,
        "calibration_metrics_not_independent": {
            "random_forest": rf_cal_metrics,
            "isolation_forest": iso_cal_metrics,
            "combined_joint_score": score_metrics(y_cal, joint_cal_scores, combined_threshold),
            "combined_runtime_decision": combined_cal_metrics,
        },
        "test_metrics_real_sources_only": {
            "random_forest": rf_test_metrics,
            "isolation_forest": iso_test_metrics,
            "combined_joint_score": joint_model_test_metrics,
            "combined_runtime_decision": combined_test_metrics,
        },
        "grouping_method": (
            "Approximate eTLD+1 grouping with documented compound suffixes; "
            "not a complete Public Suffix List implementation."
        ),
        "test_scope": (
            "Offline domain lexical features only. Dynamic DNS-shadowing and "
            "fast-flux heuristics requiring live observations are not included."
        ),
        "interpretation": (
            "Random Forest is binary benign-vs-malicious on training-table labels, "
            "not a multiclass threat-family classifier. Isolation Forest scores "
            "lexical anomalies, not DNS query-sequence tunnelling."
        ),
    }
    report = {
        "data": data_stats,
        "split": split_stats,
        "random_forest_calibration_not_independent": rf_cal_metrics,
        "isolation_forest_calibration_not_independent": iso_cal_metrics,
        "combined_joint_score_calibration_not_independent": score_metrics(y_cal, joint_cal_scores, combined_threshold),
        "combined_runtime_calibration_not_independent": combined_cal_metrics,
        "random_forest_test_real_sources_only": rf_test_metrics,
        "isolation_forest_test_real_sources_only": iso_test_metrics,
        "combined_joint_score_test_real_sources_only": joint_model_test_metrics,
        "combined_runtime_decision_test_real_sources_only": combined_test_metrics,
        "combined_threshold": float(combined_threshold),
        "rf_feature_importance": sorted(
            [
                {"feature": name, "importance": float(value)}
                for name, value in zip(FEATURE_NAMES, rf.feature_importances_)
            ],
            key=lambda item: item["importance"], reverse=True,
        ),
        "promotion_eligible": bool(promotion_eligible),
        "promotion_limit_test_fpr": float(promotion_fpr_limit),
        "minimum_test_rows_per_class_for_promotion": MIN_HOLDOUT_PER_CLASS_FOR_PROMOTION,
        "promotion_failures": promotion_failures,
        "promotion": (
            "promoted" if promote and promotion_eligible
            else "blocked_by_holdout_gate" if promote
            else "candidate_only"
        ),
    }
    atomic_json_dump(report, candidate_dir / "evaluation_report.json")
    atomic_json_dump(metadata, candidate_dir / "model_metadata_candidate.json")

    if promote and promotion_eligible:
        # Write metadata first. During partial replacement, runtime hash checks
        # fail closed rather than accepting a mismatched model pair.
        atomic_json_dump(metadata, MODEL_DIR / "model_metadata.json")
        for source, destination in (
            (rf_candidate, MODEL_DIR / "dga_rf_model.pkl"),
            (iso_candidate, MODEL_DIR / "tunneling_iso_model.pkl"),
        ):
            temp = destination.with_suffix(destination.suffix + ".tmp")
            shutil.copy2(source, temp)
            os.replace(temp, destination)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Leakage-aware Vigitra model retraining")
    parser.add_argument("--db", type=Path, default=DB_DEFAULT)
    parser.add_argument("--target-fpr", type=float, default=0.01)
    parser.add_argument("--promote", action="store_true")
    args = parser.parse_args()
    report = retrain(args.db, args.target_fpr, args.promote)
    print(json.dumps(report, indent=2))
    if report["promotion"] == "promoted":
        print("\n[OK] Calibrated candidate models promoted. Restart Vigitra.")
    elif report["promotion"] == "blocked_by_holdout_gate":
        print("\n[BLOCKED] Active models were not changed.")
        for failure in report["promotion_failures"]:
            print(f"  - {failure}")
        print("Review models/candidates/evaluation_report.json.")
    else:
        print("\nCandidate models saved; active models were not changed.")
        print("Review models/candidates/evaluation_report.json before promotion.")


if __name__ == "__main__":
    main()
