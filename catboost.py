"""Tune CatBoost on folds 1-2 using preprocessing.py, evaluate on 3-4, and save artifacts."""

import argparse
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import pyarrow
import sklearn
from sklearn.metrics import average_precision_score, roc_auc_score

# Avoid shadowing the installed `catboost` package with this script (`catboost.py`).
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
_ORIG_SYS_PATH = sys.path.copy()
sys.path = [p for p in sys.path if Path(p or ".").resolve() != Path(_SCRIPT_DIR)]
try:
    import catboost as catboost_pkg
    from catboost import CatBoostClassifier, Pool
finally:
    sys.path = _ORIG_SYS_PATH

from preprocessing import (
    CATEGORICAL,
    FEATURES,
    TARGET,
    development_folds,
    load_development,
    model_pipeline,
)

SEEDS = (11, 23, 42)
ITERATION_CHECKPOINTS = [150, 300, 450, 600]
BASE_GRID = {
    "depth": [5, 7],
    "l2_leaf_reg": [3.0, 10.0],
    "learning_rate": [0.05, 0.1],
}
BOUNDARIES = {
    "depth": (4, 8),
    "l2_leaf_reg": (1.0, 20.0),
    "learning_rate": (0.025, 0.15),
    "iterations": (None, 1000),
}
EXTENDED_CHECKPOINTS = [150, 300, 450, 600, 800, 1000]
FIXED_PARAMS = {
    "loss_function": "Logloss",
    "eval_metric": "Logloss",
    "max_ctr_complexity": 4,
    "bootstrap_type": "Bayesian",
    "rsm": 1.0,
    "allow_writing_files": False,
    "verbose": 0,
}


def make_catboost(seed, params, threads=-1):
    """Build an unfitted CatBoostClassifier with locked fixed settings."""
    return CatBoostClassifier(
        iterations=int(params["iterations"]),
        depth=int(params["depth"]),
        l2_leaf_reg=float(params["l2_leaf_reg"]),
        learning_rate=float(params["learning_rate"]),
        random_seed=int(seed),
        thread_count=int(threads),
        **FIXED_PARAMS,
    )


def _base_configs_from_grid():
    configs = []
    for depth in BASE_GRID["depth"]:
        for l2 in BASE_GRID["l2_leaf_reg"]:
            for lr in BASE_GRID["learning_rate"]:
                configs.append(
                    {
                        "depth": int(depth),
                        "l2_leaf_reg": float(l2),
                        "learning_rate": float(lr),
                    }
                )
    return configs


def _run_staged_fit(train_pool, val_pool, train_rows, target, base_params, checkpoints, fold, seed, threads):
    """Fit one CatBoost ensemble up to max(checkpoints) and score each checkpoint via ntree_end."""
    val_rows = len(target)
    late_rate = float(target.mean())
    max_iters = max(checkpoints)
    rows = []

    start = perf_counter()
    try:
        model = make_catboost(seed, {**base_params, "iterations": max_iters}, threads=threads)
        model.set_params(cat_features=list(CATEGORICAL))
        model.fit(train_pool)
        fit_elapsed = perf_counter() - start
        actual_iters = model.tree_count_

        pred_start = perf_counter()
        probs_by_ckpt = {}
        for k in checkpoints:
            used_k = min(k, actual_iters)
            if used_k > 0:
                probs_by_ckpt[k] = model.predict_proba(val_pool, ntree_end=used_k)[:, 1]
        pred_elapsed = perf_counter() - pred_start

        for k in checkpoints:
            used_k = min(k, actual_iters)
            if used_k == 0:
                rows.append(
                    {
                        **base_params,
                        "iterations": k,
                        "fold": fold,
                        "seed": seed,
                        "train_rows": train_rows,
                        "validation_rows": val_rows,
                        "late_rate": late_rate,
                        "ap": np.nan,
                        "roc_auc": np.nan,
                        "seconds": round(fit_elapsed + pred_elapsed, 4),
                        "error": "CatBoost stopped with 0 trees",
                    }
                )
                continue
            prob = probs_by_ckpt[k]
            ap = float(average_precision_score(target, prob))
            auc = float(roc_auc_score(target, prob))
            est_seconds = fit_elapsed * (used_k / max(actual_iters, 1)) + pred_elapsed / len(checkpoints)
            rows.append(
                {
                    **base_params,
                    "iterations": k,
                    "fold": fold,
                    "seed": seed,
                    "train_rows": train_rows,
                    "validation_rows": val_rows,
                    "late_rate": late_rate,
                    "ap": ap,
                    "roc_auc": auc,
                    "seconds": round(est_seconds, 4),
                    "error": "" if actual_iters >= k else f"stopped_early_at_{actual_iters}",
                }
            )
    except Exception as exc:  # noqa: BLE001
        elapsed = perf_counter() - start
        for k in checkpoints:
            rows.append(
                {
                    **base_params,
                    "iterations": k,
                    "fold": fold,
                    "seed": seed,
                    "train_rows": train_rows,
                    "validation_rows": val_rows,
                    "late_rate": late_rate,
                    "ap": np.nan,
                    "roc_auc": np.nan,
                    "seconds": round(elapsed, 4),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
    return rows


def _select_winner(tuning_df):
    valid = tuning_df.dropna(subset=["ap", "roc_auc"]).copy()
    group_cols = ["depth", "l2_leaf_reg", "learning_rate", "iterations"]
    ranking = valid.groupby(group_cols, as_index=False)[["ap", "roc_auc"]].mean()
    winner = ranking.sort_values(
        ["ap", "roc_auc", "iterations", "depth"],
        ascending=[False, False, True, True],
    ).iloc[0]
    return {
        "depth": int(winner.depth),
        "l2_leaf_reg": float(winner.l2_leaf_reg),
        "learning_rate": float(winner.learning_rate),
        "iterations": int(winner.iterations),
    }


def _boundary_extensions(best):
    """Return extra (base_params, checkpoints) tasks if winner hits a grid boundary."""
    extensions = []
    base = {k: best[k] for k in ("depth", "l2_leaf_reg", "learning_rate")}
    for param in ("depth", "l2_leaf_reg", "learning_rate"):
        vals = BASE_GRID[param]
        low, high = BOUNDARIES[param]
        if best[param] == min(vals) and low is not None:
            extensions.append(({**base, param: low}, ITERATION_CHECKPOINTS))
        if best[param] == max(vals) and high is not None:
            extensions.append(({**base, param: high}, ITERATION_CHECKPOINTS))
    if best["iterations"] == max(ITERATION_CHECKPOINTS) and BOUNDARIES["iterations"][1]:
        extensions.append((base, EXTENDED_CHECKPOINTS))
    return extensions


def _write_boosting_analysis(output, tuning_df, best):
    """Save iteration curve CSV and PNG from tuning folds 1-2."""
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sub = tuning_df[
        (tuning_df["depth"] == best["depth"])
        & (tuning_df["l2_leaf_reg"] == best["l2_leaf_reg"])
    ]
    curve = (
        sub.groupby(["learning_rate", "iterations"], as_index=False)[["ap", "roc_auc"]]
        .mean()
        .sort_values(["learning_rate", "iterations"])
    )
    curve.to_csv(output / "iteration_curve.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for lr, grp in curve.groupby("learning_rate"):
        ax.plot(grp["iterations"], grp["ap"], marker="o", label=f"lr={lr}")
    ax.axvline(
        best["iterations"],
        color="gray",
        linestyle="--",
        label=f"selected iterations={best['iterations']}",
    )
    ax.set(
        xlabel="iterations",
        ylabel="Mean Folds 1-2 AP",
        title=f"CatBoost tuning AP vs iterations (depth={best['depth']}, l2={best['l2_leaf_reg']})",
    )
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "iteration_curve.png", dpi=160)
    plt.close(fig)


def _git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def run(output, threads=-1, resume=False):
    """Execute full CatBoost tuning, evaluation, refit, and analysis."""
    if not resume and output.exists() and any(output.iterdir()):
        raise ValueError(f"Choose an empty output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)

    dev = load_development()
    base_configs = _base_configs_from_grid()
    tuning_path = output / "tuning.csv"
    if resume and tuning_path.exists():
        tuning_df_existing = pd.read_csv(tuning_path)
        tuning_df_existing["error"] = tuning_df_existing["error"].fillna("")
        tuning_rows = tuning_df_existing.to_dict("records")
    else:
        tuning_rows = []
    done_tuning = {
        (
            int(r["fold"]),
            int(r["depth"]),
            float(r["l2_leaf_reg"]),
            float(r["learning_rate"]),
            int(r["iterations"]),
        )
        for r in tuning_rows
    }
    fold_cache = {}

    # Tune on folds 1-2 with seed 11 using 100% of each fold's eligible training rows.
    for fold, train, val in development_folds(dev):
        if fold > 2:
            continue
        prep = model_pipeline("catboost", make_catboost(SEEDS[0], {**base_configs[0], "iterations": 100}, threads=threads))["prep"]
        X = prep.fit_transform(train[FEATURES])
        V = prep.transform(val[FEATURES])
        y = train[TARGET].to_numpy()
        target = val[TARGET].to_numpy()
        train_pool = Pool(X, y, cat_features=list(CATEGORICAL))
        val_pool = Pool(V, cat_features=list(CATEGORICAL))
        fold_cache[fold] = (train_pool, val_pool, len(y), target)
        del X, V

        t0 = perf_counter()
        for idx, cfg in enumerate(base_configs, start=1):
            missing_ckpts = [
                k
                for k in ITERATION_CHECKPOINTS
                if (fold, cfg["depth"], cfg["l2_leaf_reg"], cfg["learning_rate"], k) not in done_tuning
            ]
            if not missing_ckpts:
                print(f"[Fold {fold} {idx}/{len(base_configs)}] {cfg} -> cached", flush=True)
                continue
            cfg_t0 = perf_counter()
            batch = _run_staged_fit(
                train_pool,
                val_pool,
                len(y),
                target,
                cfg,
                ITERATION_CHECKPOINTS,
                fold,
                SEEDS[0],
                threads,
            )
            missing_set = set(missing_ckpts)
            new_rows = [r for r in batch if int(r["iterations"]) in missing_set]
            tuning_rows.extend(new_rows)
            for r in new_rows:
                done_tuning.add(
                    (fold, int(r["depth"]), float(r["l2_leaf_reg"]), float(r["learning_rate"]), int(r["iterations"]))
                )
            pd.DataFrame(tuning_rows).to_csv(tuning_path, index=False)
            best_ckpt = max(batch, key=lambda r: r["ap"] if pd.notna(r["ap"]) else -1.0)
            print(
                f"[Fold {fold} {idx}/{len(base_configs)}] {cfg} -> best ckpt iters={best_ckpt['iterations']} "
                f"AP={best_ckpt['ap']:.6f} AUC={best_ckpt['roc_auc']:.6f} ({perf_counter() - cfg_t0:.1f}s)",
                flush=True,
            )
        print(
            f"Finished tuning fold {fold} ({len(base_configs)} base fits x {len(ITERATION_CHECKPOINTS)} ckpts) "
            f"in {perf_counter() - t0:.1f}s",
            flush=True,
        )

    tuning_df = pd.DataFrame(tuning_rows)
    best = _select_winner(tuning_df)
    print("Initial tuning winner:", best, flush=True)

    # Check boundary extensions on folds 1-2 if winner hit a grid boundary.
    extensions = _boundary_extensions(best)
    tested_extensions = []
    if extensions:
        seen_any_fold = {
            (
                int(r["depth"]),
                float(r["l2_leaf_reg"]),
                float(r["learning_rate"]),
                int(r["iterations"]),
            )
            for r in tuning_rows
        }
        filtered_ext = []
        for base_p, ckpts in extensions:
            new_ckpts = [
                k
                for k in ckpts
                if (int(base_p["depth"]), float(base_p["l2_leaf_reg"]), float(base_p["learning_rate"]), int(k))
                not in seen_any_fold
            ]
            # Also include if partially completed on only one fold during an interrupted resume.
            missing_on_folds = [
                k
                for k in ckpts
                if any(
                    (f, int(base_p["depth"]), float(base_p["l2_leaf_reg"]), float(base_p["learning_rate"]), int(k))
                    not in done_tuning
                    for f in (1, 2)
                )
            ]
            target_ckpts = sorted(set(new_ckpts) | set(missing_on_folds))
            if target_ckpts:
                filtered_ext.append((base_p, ckpts, target_ckpts))
                tested_extensions.append({"base": base_p, "checkpoints": target_ckpts})

        if filtered_ext:
            print("Testing boundary extensions:", tested_extensions, flush=True)
            for fold in (1, 2):
                train_pool, val_pool, train_rows, target = fold_cache[fold]
                for base_p, full_ckpts, target_ckpts in filtered_ext:
                    fold_missing = [
                        k
                        for k in target_ckpts
                        if (fold, int(base_p["depth"]), float(base_p["l2_leaf_reg"]), float(base_p["learning_rate"]), int(k))
                        not in done_tuning
                    ]
                    if not fold_missing:
                        continue
                    batch = _run_staged_fit(
                        train_pool,
                        val_pool,
                        train_rows,
                        target,
                        base_p,
                        fold_missing if max(fold_missing) == max(full_ckpts) else full_ckpts,
                        fold,
                        SEEDS[0],
                        threads,
                    )
                    missing_set = set(fold_missing)
                    new_rows = [r for r in batch if int(r["iterations"]) in missing_set]
                    tuning_rows.extend(new_rows)
                    for r in new_rows:
                        done_tuning.add(
                            (fold, int(r["depth"]), float(r["l2_leaf_reg"]), float(r["learning_rate"]), int(r["iterations"]))
                        )
                    pd.DataFrame(tuning_rows).to_csv(tuning_path, index=False)
            tuning_df = pd.DataFrame(tuning_rows)
            best = _select_winner(tuning_df)
            print("Final selected after boundary check:", best, flush=True)

    fold_cache.clear()
    tuning_df.to_csv(tuning_path, index=False)

    # Evaluate locked parameters on folds 3-4 across seeds 11, 23, 42.
    eval_path = output / "evaluation.csv"
    if resume and eval_path.exists():
        eval_rows = pd.read_csv(eval_path).to_dict("records")
    else:
        eval_rows = []
    done_eval = {(int(r["fold"]), int(r["seed"])) for r in eval_rows}

    expected_val_rows = {3: 49882, 4: 58899}
    for fold, train, val in development_folds(dev):
        if fold <= 2:
            continue
        if len(val) != expected_val_rows[fold]:
            raise ValueError(f"Fold {fold} expected {expected_val_rows[fold]} rows, got {len(val)}")

        need_seeds = [
            seed
            for seed in SEEDS
            if (fold, seed) not in done_eval or not (output / f"_pred_{fold}_{seed}.parquet").exists()
        ]
        if not need_seeds:
            print(f"Evaluation fold {fold} already cached.", flush=True)
            continue

        prep = model_pipeline("catboost", make_catboost(SEEDS[0], best, threads=threads))["prep"]
        X = prep.fit_transform(train[FEATURES])
        V = prep.transform(val[FEATURES])
        y = train[TARGET].to_numpy()
        target = val[TARGET].to_numpy()
        train_pool = Pool(X, y, cat_features=list(CATEGORICAL))
        val_pool = Pool(V, cat_features=list(CATEGORICAL))
        del X, V

        t0 = perf_counter()
        for seed in need_seeds:
            fit_start = perf_counter()
            model = make_catboost(seed, best, threads=threads)
            model.set_params(cat_features=list(CATEGORICAL))
            model.fit(train_pool)
            prob = model.predict_proba(val_pool)[:, 1].astype(np.float32)
            elapsed = perf_counter() - fit_start

            ap = float(average_precision_score(target, prob))
            auc = float(roc_auc_score(target, prob))
            late_rate = float(target.mean())
            eval_rows = [r for r in eval_rows if not (int(r["fold"]) == fold and int(r["seed"]) == seed)]
            eval_rows.append(
                {
                    "fold": fold,
                    "seed": seed,
                    "train_rows": len(y),
                    "validation_rows": len(target),
                    "late_rate": late_rate,
                    "ap": ap,
                    "roc_auc": auc,
                    "lift": ap / late_rate,
                    "seconds": round(elapsed, 4),
                }
            )
            pd.DataFrame(
                {
                    "row_id": val.index.to_numpy(),
                    "fold": np.int32(fold),
                    "seed": np.int32(seed),
                    TARGET: val[TARGET].to_numpy(dtype=np.int8),
                    "p_late": prob,
                }
            ).to_parquet(output / f"_pred_{fold}_{seed}.parquet", index=False)
            pd.DataFrame(eval_rows).sort_values(["fold", "seed"]).to_csv(eval_path, index=False)
            print(f"[Eval Fold {fold} seed={seed}] AP={ap:.6f} AUC={auc:.6f} in {elapsed:.1f}s", flush=True)
        print(f"Finished evaluation fold {fold} in {perf_counter() - t0:.1f}s", flush=True)

    eval_df = pd.DataFrame(eval_rows).sort_values(["fold", "seed"]).reset_index(drop=True)
    eval_df.to_csv(eval_path, index=False)

    pred_paths = [output / f"_pred_{fold}_{seed}.parquet" for fold in (3, 4) for seed in SEEDS]
    predictions = pd.concat([pd.read_parquet(p) for p in pred_paths], ignore_index=True)
    predictions.to_parquet(output / "predictions.parquet", index=False)
    for p in pred_paths:
        p.unlink(missing_ok=True)

    means = eval_df.groupby("fold")[["ap", "roc_auc", "lift", "late_rate"]].mean()
    overall = means.mean()
    print(means.to_string(), flush=True)
    print("Mean across folds 3-4:", overall.to_dict(), flush=True)

    # Refit complete preprocessing + CatBoost pipeline on all development rows with seed 11.
    t_refit = perf_counter()
    final_pipe = model_pipeline("catboost", make_catboost(SEEDS[0], best, threads=threads)).fit(
        dev[FEATURES], dev[TARGET]
    )
    refit_seconds = round(perf_counter() - t_refit, 2)
    joblib.dump(final_pipe, output / "model.joblib", compress=3)

    # Native feature importances from CatBoostClassifier (PredictionValuesChange, normalized to sum to 100).
    importances = final_pipe.named_steps["model"].get_feature_importance(type="PredictionValuesChange")
    fi_df = (
        pd.DataFrame(
            {
                "feature": FEATURES,
                "importance": importances,
            }
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    fi_df.to_csv(output / "feature_importances.csv", index=False)

    # Boosting analysis curve.
    _write_boosting_analysis(output, tuning_df, best)

    settings = {
        "model_key": "catboost",
        "code_commit": _git_commit(),
        "run_command": " ".join([Path(sys.executable).name, *sys.argv]),
        "package_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
            "catboost": catboost_pkg.__version__,
            "joblib": joblib.__version__,
            "pyarrow": pyarrow.__version__,
        },
        "features": FEATURES,
        "estimator_settings": {**FIXED_PARAMS, "thread_count": threads, "cat_features": list(CATEGORICAL)},
        "grid": {**BASE_GRID, "iterations": ITERATION_CHECKPOINTS},
        "boundary_extensions_tested": tested_extensions,
        "best_params": best,
        "selected_iterations": best["iterations"],
        "seeds": list(SEEDS),
        "tuning_seed": SEEDS[0],
        "refit_seed": SEEDS[0],
        "refit_seconds": refit_seconds,
        "development_rows": len(dev),
        "early_stopping": "none (exact ntree_end staged evaluation on Folds 1-2 with max_ctr_complexity=4 using 100% of training rows)",
        "approved_exceptions": [],
        "importance_method": "CatBoostClassifier.get_feature_importance(type='PredictionValuesChange') (mean prediction value change across symmetric trees, normalized to sum to 100)",
        "fold_summary": {
            "fold_3": means.loc[3].to_dict(),
            "fold_4": means.loc[4].to_dict(),
            "mean_folds_3_4": overall.to_dict(),
        },
        "predictions_rows": int(len(predictions)),
    }
    (output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/catboost"))
    parser.add_argument("--threads", type=int, default=-1)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run(args.out, threads=args.threads, resume=args.resume)
