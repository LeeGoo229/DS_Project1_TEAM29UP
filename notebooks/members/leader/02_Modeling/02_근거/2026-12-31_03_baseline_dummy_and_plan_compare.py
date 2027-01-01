"""
Project 01 (기업 부도 위험 예측) - WBS 3.1 / 3.2
Dummy 기준선(Baseline) 설정 및 전처리 안1 vs 안2 5-Fold Stratified CV 비교 파이프라인

원칙:
- 팀 공식 분할본 X_train.csv / y_train.csv (6,623행, 80:20, seed=42)만 사용.
- X_test.csv / y_test.csv는 일절 로드·참조하지 않음 (Test 미접촉 원칙).
- 모든 통계치(중앙값, 스케일러, 결측 플래그 선정)는 각 CV Fold의 학습 구간에서만 fit (누수 방지).
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

PROJECT_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "requirements.txt").exists())
PROC_DIR = PROJECT_ROOT / "data" / "processed"
OUT_DIR = Path(__file__).resolve().parent
OUT_CSV = OUT_DIR / "2026-12-31_03_baseline_dummy_plan_compare_metrics.csv"


class Plan1Preprocessor(BaseEstimator, TransformerMixin):
    """안 1 (기본): 결측률 >5% 플래그(*_isna, 중복 플래그 제거) + Fold별 중앙값 대치."""

    def __init__(self, flag_threshold: float = 0.05):
        self.flag_threshold = flag_threshold

    def fit(self, X: pd.DataFrame, y=None):
        df = pd.DataFrame(X).copy()
        self.base_cols_ = list(df.columns)
        na_rate = df.isna().mean()
        cand_flags = na_rate[na_rate > self.flag_threshold].index.tolist()
        # 중복 플래그 제거 (예: TTLTNW_isna == TOLTNW_isna)
        seen = {}
        self.flag_cols_ = []
        for c in cand_flags:
            sig = tuple(df[c].isna().values.tolist())
            if sig not in seen:
                seen[sig] = c
                self.flag_cols_.append(c)
        self.imputer_ = SimpleImputer(strategy="median")
        self.imputer_.fit(df[self.base_cols_])
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = pd.DataFrame(X)[self.base_cols_].copy()
        flags = pd.DataFrame(
            {f"{c}_isna": df[c].isna().astype("int8") for c in self.flag_cols_},
            index=df.index,
        )
        imputed = pd.DataFrame(
            self.imputer_.transform(df), columns=self.base_cols_, index=df.index
        )
        return pd.concat([imputed, flags], axis=1)


class Plan2Preprocessor(BaseEstimator, TransformerMixin):
    """
    안 2 (Tier 1 복원 + 검증된 신규 파생컬럼):
      1) 원본 결측 플래그(*_isna) 선행 생성
      2) Tier 1a: 정확 교차비율 항등식 복원 (PATTA, PATCE)
      3) Tier 1b: 0 인코딩 결측 복원 (PATTA, PATCE, PATNW, CASHCA, INVCA)
      4) 검증된 스케일 독립 파생컬럼 10개 추가 (TNW_to_TA, Insolvency_flag 등)
      5) 잔여 결측은 Fold별 중앙값 대치
    """

    def __init__(self, flag_threshold: float = 0.05):
        self.flag_threshold = flag_threshold

    @staticmethod
    def _apply_rowwise_tier1_and_features(df_in: pd.DataFrame) -> pd.DataFrame:
        df = df_in.copy()

        # --- Tier 1a: 정확 교차비율 항등식 (이익 정의 소거, 상대오차 중앙값 <0.02%) ---
        m_patta_1 = df["PATTA"].isna() & df["PATCE"].notna() & df["RTA"].notna() & (df["ROCE"].abs() > 1e-6)
        df.loc[m_patta_1, "PATTA"] = df.loc[m_patta_1, "PATCE"] * (df.loc[m_patta_1, "RTA"] / df.loc[m_patta_1, "ROCE"])

        m_patta_2 = df["PATTA"].isna() & df["PATNW"].notna() & df["RTA"].notna() & (df["RNW"].abs() > 1e-6)
        df.loc[m_patta_2, "PATTA"] = df.loc[m_patta_2, "PATNW"] * (df.loc[m_patta_2, "RTA"] / df.loc[m_patta_2, "RNW"])

        m_patce_1 = df["PATCE"].isna() & df["PATNW"].notna() & df["ROCE"].notna() & (df["RNW"].abs() > 1e-6)
        df.loc[m_patce_1, "PATCE"] = df.loc[m_patce_1, "PATNW"] * (df.loc[m_patce_1, "ROCE"] / df.loc[m_patce_1, "RNW"])

        # --- Tier 1b: '0 -> NaN' 인코딩 복원 ---
        df.loc[df["PATTA"].isna() & (df["RTA"] == 0), "PATTA"] = 0.0
        df.loc[df["PATCE"].isna() & (df["ROCE"] == 0), "PATCE"] = 0.0
        df.loc[df["PATNW"].isna() & (df["RNW"] == 0), "PATNW"] = 0.0
        df.loc[df["CASHCA"].isna() & (df["CTCL"] == 0) & (df["CURRENT"] > 0), "CASHCA"] = 0.0
        df.loc[df["INVCA"].isna() & (df["QUICK"] == df["CURRENT"]) & (df["CURRENT"] > 0), "INVCA"] = 0.0

        # --- 검증된 신규 파생컬럼 10개 (행 단위 계산 -> 누수 없음) ---
        ta = np.exp(df["LNTA"])
        tc = np.exp(df["LNTC"])
        tnw_proxy = tc + df["CRP"]

        df["TNW_to_TA"] = tnw_proxy / ta
        df["Insolvency_flag"] = (tnw_proxy <= 0).where(tnw_proxy.notna()).astype(float)
        df["NW_to_TA"] = df["RTA"] / df["RNW"].replace(0, np.nan)
        df["Tax_to_TI"] = df["PBTTI"] - df["PATTI"]
        df["CL_to_TNW"] = df["TOLTNW"] - df["TTLTNW"]
        df["Debt_to_TOL"] = df["DER"] / df["TOLTNW"].replace(0, np.nan)
        df["OtherCA_to_CA"] = 1.0 - (df["QUICK"] / df["CURRENT"].replace(0, np.nan)) - df["INVCA"]
        df["Asset_Turnover"] = np.exp(df["LNTI"] - df["LNTA"])
        df["NonCash_to_TI"] = df["CPTI"] - df["PATTI"]
        df["TTL_to_TOL"] = df["TTLTNW"] / df["TOLTNW"].replace(0, np.nan)

        return df.replace([np.inf, -np.inf], np.nan)

    def fit(self, X: pd.DataFrame, y=None):
        df = pd.DataFrame(X).copy()
        self.base_cols_ = list(df.columns)
        na_rate = df.isna().mean()
        cand_flags = na_rate[na_rate > self.flag_threshold].index.tolist()
        seen = {}
        self.flag_cols_ = []
        for c in cand_flags:
            sig = tuple(df[c].isna().values.tolist())
            if sig not in seen:
                seen[sig] = c
                self.flag_cols_.append(c)

        eng = self._apply_rowwise_tier1_and_features(df[self.base_cols_])
        self.eng_cols_ = list(eng.columns)
        self.imputer_ = SimpleImputer(strategy="median")
        self.imputer_.fit(eng)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = pd.DataFrame(X)[self.base_cols_].copy()
        flags = pd.DataFrame(
            {f"{c}_isna": df[c].isna().astype("int8") for c in self.flag_cols_},
            index=df.index,
        )
        eng = self._apply_rowwise_tier1_and_features(df)
        imputed = pd.DataFrame(
            self.imputer_.transform(eng[self.eng_cols_]),
            columns=self.eng_cols_,
            index=df.index,
        )
        return pd.concat([imputed, flags], axis=1)


def evaluate_cv(name: str, plan: str, pipe: Pipeline, X: pd.DataFrame, y: pd.Series, cv: StratifiedKFold) -> dict:
    fold_metrics = {k: [] for k in ["pr_auc", "roc_auc", "recall", "precision", "f1", "accuracy"]}
    oof_pred = np.zeros(len(y), dtype=int)
    oof_prob = np.zeros(len(y), dtype=float)

    for tr_idx, va_idx in cv.split(X, y):
        X_tr, y_tr = X.iloc[tr_idx], y.iloc[tr_idx]
        X_va, y_va = X.iloc[va_idx], y.iloc[va_idx]
        pipe.fit(X_tr, y_tr)
        pred = pipe.predict(X_va)
        if hasattr(pipe, "predict_proba"):
            prob = pipe.predict_proba(X_va)[:, 1]
        else:
            prob = pred.astype(float)

        oof_pred[va_idx] = pred
        oof_prob[va_idx] = prob

        fold_metrics["pr_auc"].append(average_precision_score(y_va, prob))
        fold_metrics["roc_auc"].append(roc_auc_score(y_va, prob))
        fold_metrics["recall"].append(recall_score(y_va, pred, zero_division=0))
        fold_metrics["precision"].append(precision_score(y_va, pred, zero_division=0))
        fold_metrics["f1"].append(f1_score(y_va, pred, zero_division=0))
        fold_metrics["accuracy"].append(accuracy_score(y_va, pred))

    tn, fp, fn, tp = confusion_matrix(y, oof_pred).ravel()
    row = {
        "Plan": plan,
        "Model": name,
        "PR_AUC_mean": float(np.mean(fold_metrics["pr_auc"])),
        "PR_AUC_std": float(np.std(fold_metrics["pr_auc"])),
        "ROC_AUC_mean": float(np.mean(fold_metrics["roc_auc"])),
        "ROC_AUC_std": float(np.std(fold_metrics["roc_auc"])),
        "Recall_mean": float(np.mean(fold_metrics["recall"])),
        "Recall_std": float(np.std(fold_metrics["recall"])),
        "Precision_mean": float(np.mean(fold_metrics["precision"])),
        "Precision_std": float(np.std(fold_metrics["precision"])),
        "F1_mean": float(np.mean(fold_metrics["f1"])),
        "F1_std": float(np.std(fold_metrics["f1"])),
        "Accuracy_mean": float(np.mean(fold_metrics["accuracy"])),
        "OOF_TN": int(tn),
        "OOF_FP": int(fp),
        "OOF_FN": int(fn),
        "OOF_TP": int(tp),
    }
    return row


def main():
    X_train = pd.read_csv(PROC_DIR / "X_train.csv")
    y_train = pd.read_csv(PROC_DIR / "y_train.csv").squeeze()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())
    print(f"Loaded X_train: {X_train.shape}, y_train defaults: {int(y_train.sum())} ({y_train.mean()*100:.2f}%), scale_pos_weight={pos_weight:.2f}")

    results = []

    # 1. Dummy Baselines (기준선 초안 3종 - 안 1 파이프라인 기준)
    dummies = [
        ("Dummy (most_frequent)", DummyClassifier(strategy="most_frequent")),
        ("Dummy (stratified, seed=42)", DummyClassifier(strategy="stratified", random_state=42)),
        ("Dummy (constant=1, 전부 부도)", DummyClassifier(strategy="constant", constant=1)),
    ]
    for name, clf in dummies:
        pipe = Pipeline([("prep", Plan1Preprocessor()), ("clf", clf)])
        results.append(evaluate_cv(name, "Dummy_Baseline", pipe, X_train, y_train, cv))

    # 2. Plan 1 vs Plan 2 comparison across 4 representative models
    model_specs = [
        ("LogisticRegression (balanced)", True, lambda: LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
        ("RandomForest (balanced)", False, lambda: RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1)),
        ("HistGradientBoosting", False, lambda: HistGradientBoostingClassifier(max_iter=200, random_state=42)),
        ("XGBoost (default)", False, lambda: XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42, eval_metric="logloss", n_jobs=-1)),
        ("XGBoost (scale_pos_weight)", False, lambda: XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=pos_weight, random_state=42, eval_metric="logloss", n_jobs=-1)),
    ]

    for plan_name, prep_cls in [("Plan1_기본(플래그+중앙값)", Plan1Preprocessor), ("Plan2_Tier1복원+파생10개", Plan2Preprocessor)]:
        for mname, need_scaler, clf_fn in model_specs:
            steps = [("prep", prep_cls())]
            if need_scaler:
                steps.append(("scaler", RobustScaler()))
            steps.append(("clf", clf_fn()))
            pipe = Pipeline(steps)
            res = evaluate_cv(mname, plan_name, pipe, X_train, y_train, cv)
            results.append(res)
            print(f"[{plan_name:24s}] {mname:30s} | PR-AUC={res['PR_AUC_mean']:.4f} | ROC-AUC={res['ROC_AUC_mean']:.4f} | Recall={res['Recall_mean']:.4f} | F1={res['F1_mean']:.4f}")

    df_res = pd.DataFrame(results)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df_res.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"\nSaved metrics CSV -> {OUT_CSV}")
    print("\n=== Full Comparison Table ===")
    cols_show = ["Plan", "Model", "PR_AUC_mean", "ROC_AUC_mean", "Recall_mean", "Precision_mean", "F1_mean", "Accuracy_mean", "OOF_TP", "OOF_FN", "OOF_FP"]
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 15)
    print(df_res[cols_show].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
