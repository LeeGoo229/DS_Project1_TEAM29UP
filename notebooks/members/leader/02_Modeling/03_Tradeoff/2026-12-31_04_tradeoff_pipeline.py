"""
[리더 · 2026-12-31 · v1.0] 파생 그룹 · 전처리 · 불균형 처리 trade-off 실험 (WBS 3.1 / 3.2 / 4.1)

실행:  python <이 파일> feature      # 실험 1. 파생 그룹 A/B/C/D 16조합 x Baseline 4종 (+Dummy)
       python <이 파일> preprocess   # 실험 2. 전처리 파이프라인 11종 x 특성 2종 x Baseline 4종
       python <이 파일> imbalance PP01_median "" 1    # 실험 3. 불균형 처리 10종 x Baseline 4종 x 임계값 3종 (인자: 전처리 그룹 반복수)
       python <이 파일> stats        # 분포·왜곡·공선성 비교표, 조합별 데이터 CSV 저장

원칙
- X_train/y_train(6,623행)만 읽는다. X_test/y_test는 열지 않는다.
- 공식 분할은 층화 5분할 seed=42. 우연 여부 판단용으로 seed 1~4를 더해 25개 폴드를 만든다.
- 대체값, 절단 경계, 스케일, 플래그 선정, 재표본, 임계값은 모두 학습 폴드 안에서만 정한다.
- Risk: 0 정상, 1 부도(양성).
"""
import hashlib, json, os, sys, time, warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn import FunctionSampler
from imblearn.over_sampling import SMOTE, SMOTENC
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import KNNImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             precision_recall_curve, roc_auc_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
SHARED = next(p for p in Path(__file__).resolve().parents if (p / "requirements.txt").exists())
PROC = SHARED / "data" / "processed"
OUT = Path(__file__).resolve().parent / "04_tradeoff_results"
SEEDS = [42, 1, 2, 3, 4]          # 42 = 팀 공식 분할
RATIOS = {"1:3": 1 / 3, "1:2": 1 / 2, "1:1": 1.0}   # 부도:정상 (공용 함수 v0.3과 동일)
N_JOBS = int(os.environ.get("TRADEOFF_JOBS", 20))   # 여러 개를 동시에 돌릴 때는 합계 20 이하로 나눈다

# ---------------------------------------------------------------- 1. 행 단위 복원과 파생
GROUPS = {
    "A": ["TNW_to_TA", "Insolvency_flag", "NW_to_TA", "CL_to_TNW", "Debt_to_TOL", "TTL_to_TOL"],
    "B": ["Tax_to_TI", "NonCash_to_TI"],
    "C": ["Asset_Turnover", "OtherCA_to_CA"],
    "D": ["PATNW_cross_TA", "PATNW_cross_CE", "PATCE_cross_TA", "PATCE_cross_NW", "PATTA_cross_CE", "PATTA_cross_NW"],
}


def nz(s, eps=0.0):
    """분모용: 0(또는 |s|<=eps)은 결측으로 바꾼다."""
    return s.where(s.abs() > eps)


def restore_tier1(df):
    """교차비율 항등식 + 0 인코딩 결측 복원. 같은 행의 값만 쓴다."""
    d = df.copy()
    d["PATTA"] = d.PATTA.fillna(d.PATCE * d.RTA / nz(d.ROCE, 1e-6)).fillna(d.PATNW * d.RTA / nz(d.RNW, 1e-6))
    d["PATCE"] = d.PATCE.fillna(d.PATNW * d.ROCE / nz(d.RNW, 1e-6))
    for col, cond in {"PATTA": d.RTA == 0, "PATCE": d.ROCE == 0, "PATNW": d.RNW == 0,
                      "CASHCA": (d.CTCL == 0) & (d.CURRENT > 0),
                      "INVCA": (d.QUICK == d.CURRENT) & (d.CURRENT > 0)}.items():
        d.loc[d[col].isna() & cond, col] = 0.0
    return d


def derive(d, groups):
    """A/B/C/D 파생 열. 같은 행의 값만 쓰므로 폴드 간 누수가 없다."""
    tnw = np.exp(d.LNTC) + d.CRP
    e = 1e-6
    f = {
        "TNW_to_TA": lambda: tnw / np.exp(d.LNTA),
        "Insolvency_flag": lambda: (tnw <= 0).astype(float).where(tnw.notna()),
        "NW_to_TA": lambda: d.RTA / nz(d.RNW),
        "CL_to_TNW": lambda: d.TOLTNW - d.TTLTNW,
        "Debt_to_TOL": lambda: d.DER / nz(d.TOLTNW),
        "TTL_to_TOL": lambda: d.TTLTNW / nz(d.TOLTNW),
        "Tax_to_TI": lambda: d.PBTTI - d.PATTI,
        "NonCash_to_TI": lambda: d.CPTI - d.PATTI,
        "Asset_Turnover": lambda: np.exp(d.LNTI - d.LNTA),
        "OtherCA_to_CA": lambda: 1 - d.QUICK / nz(d.CURRENT) - d.INVCA,
        "PATNW_cross_TA": lambda: d.PATTA * d.RNW / nz(d.RTA, e),
        "PATNW_cross_CE": lambda: d.PATCE * d.RNW / nz(d.ROCE, e),
        "PATCE_cross_TA": lambda: d.PATTA * d.ROCE / nz(d.RTA, e),
        "PATCE_cross_NW": lambda: d.PATNW * d.ROCE / nz(d.RNW, e),
        "PATTA_cross_CE": lambda: d.PATCE * d.RTA / nz(d.ROCE, e),
        "PATTA_cross_NW": lambda: d.PATNW * d.RTA / nz(d.RNW, e),
    }
    return pd.DataFrame({c: f[c]() for g in groups for c in GROUPS[g]}, index=d.index)


# ---------------------------------------------------------------- 2. 전처리 단계
def is_flag(c):
    return c.endswith("_isna") or c == "Insolvency_flag"


class FeatureBuilder(TransformerMixin, BaseEstimator):
    """원본 결측 플래그 → (선택) Tier 1 복원 → 파생 그룹 추가."""
    def __init__(self, groups="", restore=False, flags=False, flag_min=0.05):
        self.groups, self.restore, self.flags, self.flag_min = groups, restore, flags, flag_min

    def fit(self, X, y=None):
        na = X.isna()
        keep = [c for c in X if na[c].mean() > self.flag_min] if self.flags else []
        self.flag_cols_ = list(na[keep].T.drop_duplicates().index) if keep else []
        return self

    def transform(self, X):
        d = restore_tier1(X) if self.restore else X
        out = pd.concat([d, derive(d, self.groups)], axis=1).replace([np.inf, -np.inf], np.nan)
        for c in self.flag_cols_:
            out[f"{c}_isna"] = X[c].isna().astype(float)
        return out


class Imputer(TransformerMixin, BaseEstimator):
    """median / mean / mode / knn / none. 학습 폴드 통계만 저장한다."""
    def __init__(self, how="median"):
        self.how = how

    def _z(self, X):
        return (np.arcsinh(X[self.num_]) - self.mu_) / self.sd_

    def fit(self, X, y=None):
        self.fill_ = {"mean": X.mean, "mode": lambda: X.mode().iloc[0]}.get(self.how, X.median)()
        for c in filter(is_flag, X.columns):       # 0/1 열은 평균 대신 최빈값
            self.fill_[c] = X[c].mode().iloc[0]
        if self.how == "knn":                       # 꼬리가 길어 asinh·표준화 거리에서 이웃을 찾는다
            self.num_ = [c for c in X if not is_flag(c)]
            z = np.arcsinh(X[self.num_])
            self.mu_, self.sd_ = z.mean(), z.std().replace(0, 1)
            self.knn_ = KNNImputer(n_neighbors=10, weights="distance").fit(self._z(X))
        return self

    def transform(self, X):
        if self.how == "none":
            return X
        if self.how == "knn":
            z = pd.DataFrame(self.knn_.transform(self._z(X)), columns=self.num_, index=X.index)
            X = X.fillna(np.sinh(z * self.sd_ + self.mu_))
        return X.fillna(self.fill_)


class Outlier(TransformerMixin, BaseEstimator):
    """none / winsor(1~99%) / iqr(1.5배 절단) / asinh(부호 보존 로그형 압축). 0/1 열은 제외."""
    def __init__(self, how="none"):
        self.how = how

    def fit(self, X, y=None):
        self.num_ = [c for c in X if not is_flag(c)]
        n = X[self.num_]
        if self.how == "winsor":
            self.lo_, self.hi_ = n.quantile(.01), n.quantile(.99)
        elif self.how == "iqr":
            q1, q3 = n.quantile(.25), n.quantile(.75)
            w = (q3 - q1).replace(0, np.inf)        # IQR=0이면 제한하지 않음
            self.lo_, self.hi_ = q1 - 1.5 * w, q3 + 1.5 * w
        return self

    def transform(self, X):
        if self.how == "none":
            return X
        X = X.copy()
        X[self.num_] = np.arcsinh(X[self.num_]) if self.how == "asinh" else \
            X[self.num_].clip(self.lo_, self.hi_, axis=1)
        return X


PREP = {  # 이름: (설명, FeatureBuilder 옵션, 대체, 이상치)
    "PP01_median": ("중앙값 대체 (팀 기준선)", {}, "median", "none"),
    "PP02_mean": ("평균 대체", {}, "mean", "none"),
    "PP03_mode": ("최빈값 대체", {}, "mode", "none"),
    "PP04_median_flag": ("결측 플래그 + 중앙값 (안 1)", {"flags": True}, "median", "none"),
    "PP05_T1_median": ("Tier 1 복원 + 중앙값", {"restore": True}, "median", "none"),
    "PP06_T1_flag_median": ("플래그 + Tier 1 + 중앙값 (안 2 기본형)", {"restore": True, "flags": True}, "median", "none"),
    "PP07_PP06_winsor": ("PP06 + 1~99% 윈저라이징", {"restore": True, "flags": True}, "median", "winsor"),
    "PP08_PP06_iqr": ("PP06 + IQR 1.5배 절단", {"restore": True, "flags": True}, "median", "iqr"),
    "PP09_PP06_asinh": ("PP06 + asinh 변환", {"restore": True, "flags": True}, "median", "asinh"),
    "PP10_T1_flag_knn": ("플래그 + Tier 1 + KNN(k=10)", {"restore": True, "flags": True}, "knn", "none"),
    "PP11_T1_native": ("Tier 1 + 결측 유지 (XGBoost 전용)", {"restore": True}, "none", "none"),
}
MODELS = {  # 공식 Baseline(EXP-002~005)과 같은 설정
    "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
    "DecisionTree": DecisionTreeClassifier(random_state=42),
    "RandomForest": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=1),
    "XGBoost": XGBClassifier(random_state=42, eval_metric="logloss", n_jobs=1),
}


def smote_mixed(X, y, ratio):
    """0/1 열이 있으면 SMOTENC로 0/1을 유지한다(공용 함수 v0.3의 일반 SMOTE 금지 규칙 준수)."""
    cat = [i for i, c in enumerate(X.columns) if is_flag(c)]
    s = SMOTENC(cat, sampling_strategy=ratio, random_state=42) if cat else SMOTE(sampling_strategy=ratio, random_state=42)
    return s.fit_resample(X, y)


def build_pipeline(model="XGBoost", prep="PP01_median", groups="", method="none", ratio=None):
    """전처리 → (스케일) → 불균형 처리(학습 때만) → 모델. fit/predict_proba 가능한 Pipeline을 돌려준다."""
    _, fb, imp, out = PREP[prep]
    est = clone(MODELS[model]) if model in MODELS else DummyClassifier(strategy="most_frequent")
    steps = [("features", FeatureBuilder(groups, **fb)), ("impute", Imputer(imp)), ("outlier", Outlier(out))]
    if model == "LogisticRegression" or method == "smote":      # SMOTE 거리 계산에 스케일 필요
        steps.append(("scale", StandardScaler().set_output(transform="pandas")))
    if method == "under":
        steps.append(("sampler", RandomUnderSampler(sampling_strategy=RATIOS[ratio], random_state=42)))
    elif method == "smote":
        steps.append(("sampler", FunctionSampler(func=smote_mixed, kw_args={"ratio": RATIOS[ratio]}, validate=False)))
    return Pipeline([*steps, ("model", est)])


def fit(cfg, X, y):
    pipe = build_pipeline(**cfg)
    if cfg.get("method") == "class_weight":                      # 가중치는 해당 학습 폴드 건수로 계산
        w = RATIOS[cfg["ratio"]] * (y == 0).sum() / (y == 1).sum()
        m = pipe.named_steps["model"]
        m.set_params(**({"scale_pos_weight": w} if "scale_pos_weight" in m.get_params() else {"class_weight": {0: 1, 1: w}}))
    return pipe.fit(X, y)


# ---------------------------------------------------------------- 3. 평가
def scores(y, p, t=0.5):
    tn, fp, fn, tp = confusion_matrix(y, p >= t, labels=[0, 1]).ravel()
    r, pr = tp / (tp + fn), tp / (tp + fp) if tp + fp else 0.0
    return dict(threshold=t, recall=r, precision=pr, f1=2 * pr * r / (pr + r) if pr + r else 0.0,
                accuracy=(tp + tn) / len(y), TN=tn, FP=fp, FN=fn, TP=tp)


def inner_thresholds(cfg, X, y):
    """학습 폴드 안 3분할 OOF로 임계값 결정: F1 최대 / Recall 0.80 이상 중 가장 높은 값."""
    p = np.zeros(len(y))
    for a, b in StratifiedKFold(3, shuffle=True, random_state=42).split(X, y):
        p[b] = fit(cfg, X.iloc[a], y.iloc[a]).predict_proba(X.iloc[b])[:, 1]
    pr, rc, th = precision_recall_curve(y, p)
    pr, rc = pr[:-1], rc[:-1]
    f1 = 2 * pr * rc / np.maximum(pr + rc, 1e-12)
    return float(th[f1.argmax()]), float(th[rc >= .80].max())


def one_fold(cfg, seed, k, tr, va, X, y, tune):
    Xa, ya, Xb, yb = X.iloc[tr], y.iloc[tr], X.iloc[va], y.iloc[va]
    t0 = time.perf_counter()
    pipe = fit(cfg, Xa, ya)
    sec = time.perf_counter() - t0
    p = pipe.predict_proba(Xb)[:, 1]
    base = {**cfg, "seed": seed, "fold": k, "pr_auc": average_precision_score(yb, p),
            "roc_auc": roc_auc_score(yb, p), "brier": brier_score_loss(yb, p), "fit_sec": sec}
    rules = {"0.5": 0.5}
    if tune:
        rules["F1최대"], rules["Recall80"] = inner_thresholds(cfg, Xa, ya)
    return [{**base, "rule": r, **scores(yb.to_numpy(), p, t)} for r, t in rules.items()]


def run(cfgs, name, tune=False, seeds=SEEDS):
    X, y = load()
    jobs = [(c, s, k, tr, va) for s in seeds
            for k, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=s).split(X, y)) for c in cfgs]
    t0 = time.time()
    res = Parallel(n_jobs=N_JOBS, batch_size=1)(delayed(one_fold)(*j, X, y, tune) for j in jobs)
    df = pd.DataFrame([r for rs in res for r in rs])
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"{name}_folds.csv", index=False, encoding="utf-8-sig")
    print(f"{name}: {len(jobs)} outer fits, {time.time()-t0:.0f}s")
    return df


def load():
    man = json.loads((PROC / "split_manifest.json").read_text(encoding="utf-8"))
    for f in ("X_train.csv", "y_train.csv"):
        assert hashlib.sha256((PROC / f).read_bytes()).hexdigest() == man["files_sha256"][f], f
    X, y = pd.read_csv(PROC / "X_train.csv"), pd.read_csv(PROC / "y_train.csv").squeeze("columns")
    assert X.shape == (6623, 23) and y.sum() == 663
    return X, y


COMBOS = ["".join(c) for n in range(5) for c in combinations("ABCD", n)]


def combo_name(g):
    return "+".join(["Base", *g])


# ---------------------------------------------------------------- 4. 분포·왜곡·공선성
def dist(df, n_ref=None):
    num = [c for c in df if not is_flag(c)]
    d = df[num]
    q1, q3 = d.quantile(.25), d.quantile(.75)
    w = 1.5 * (q3 - q1)
    out = ((d.lt(q1 - w) | d.gt(q3 + w)).sum() / d.notna().sum() * 100)
    return dict(결측률=d.isna().mean().mean() * 100, 평균절대왜도=d.skew().abs().mean(), 중앙표준편차=d.std().median(),
                중앙분산=d.var().median(), 평균이상치율=out.mean())


def stats():
    from scipy.stats import ks_2samp
    X, y = load()
    (OUT / "datasets").mkdir(parents=True, exist_ok=True)
    rows = []
    for g in COMBOS:
        raw = FeatureBuilder(g).fit(X).transform(X)
        med = Imputer("median").fit(raw).transform(raw)
        raw.to_csv(OUT / "datasets" / f"X_train_{combo_name(g)}.csv", index=False)
        rk = med.rank().corr().abs().to_numpy()
        iu = np.triu_indices_from(rk, 1)
        z = med.rank()
        z = (z - z.mean()) / z.std()
        vif = np.diag(np.linalg.pinv(z.corr().to_numpy()))
        rows.append({"조합": combo_name(g), "열수": raw.shape[1],
                     **{f"원본상태_{k}": v for k, v in dist(raw).items()},
                     **{f"중앙값후_{k}": v for k, v in dist(med).items()},
                     "순위상관0.95이상_쌍": int((rk[iu] >= .95).sum()), "중앙VIF": np.median(vif), "최대VIF": vif.max(),
                     "VIF10초과_열수": int((vif > 10).sum())})
    pd.DataFrame(rows).to_csv(OUT / "stats_feature_sets.csv", index=False, encoding="utf-8-sig")
    # 전처리별: 원본 23열만 비교 → 파생 열 추가로 평균이 희석되는 효과를 배제
    cols, rows, crow = list(X.columns), [], []
    for p, (desc, fb, imp, o) in PREP.items():
        t = Pipeline(build_pipeline("Dummy", p).steps[:3]).fit(X, y).transform(X)[cols]
        pre = Pipeline(build_pipeline("Dummy", p).steps[:2]).fit(X, y).transform(X)[cols]  # 이상치 처리 전
        for c in cols:
            ob = X[c].dropna()
            a = t[c].dropna()
            r = dict(전처리=p, 컬럼=c, 원본결측률=X[c].isna().mean() * 100, 잔여결측률=t[c].isna().mean() * 100,
                     평균=a.mean(), 중앙값=a.median(), 표준편차=a.std(), 분산=a.var(), 왜도=a.skew(),
                     이상치율=dist(t[[c]])["평균이상치율"], 표준편차비=pre[c].std() / ob.std(),
                     IQR비=(pre[c].quantile(.75) - pre[c].quantile(.25)) / (ob.quantile(.75) - ob.quantile(.25)),
                     KS_대체후대원본=ks_2samp(ob, pre[c].dropna()).statistic)
            crow.append(r)
        s = pd.DataFrame(crow[-len(cols):])
        rows.append({"전처리": p, "설명": desc, **dist(t), "중앙_표준편차비": s.표준편차비.median(), "평균_IQR비": s.IQR비.mean(),
                     "평균_KS": s.KS_대체후대원본.mean(), "최대_KS": s.KS_대체후대원본.max()})
    pd.DataFrame(rows).to_csv(OUT / "stats_preprocess.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(crow).to_csv(OUT / "stats_preprocess_columns.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(rows).round(3).to_string())


if __name__ == "__main__":
    step = sys.argv[1]
    if step == "feature":
        run([dict(model=m, groups=g) for g in COMBOS for m in MODELS] + [dict(model="Dummy")], "exp1_feature")
    elif step == "preprocess":
        run([dict(model=m, prep=p, groups=g) for g in ("", "AC") for p in PREP for m in MODELS
             if p != "PP11_T1_native" or m == "XGBoost"], "exp2_preprocess")
    elif step == "imbalance":     # 예: imbalance PP01_median "" 1  (전처리, 파생 그룹, 반복 seed 수, [모델 쉼표 목록])
        p, g, n = sys.argv[2], sys.argv[3], int(sys.argv[4])
        ms = sys.argv[5].split(",") if len(sys.argv) > 5 else list(MODELS)
        meth = [("none", None)] + [(m, r) for m in ("class_weight", "under", "smote") for r in RATIOS]
        run([dict(model=m, prep=p, groups=g, method=a, ratio=r) for a, r in meth for m in ms],
            f"exp3_imbalance_{p}_{combo_name(g)}_{'-'.join(ms)}", tune=True, seeds=SEEDS[:n])
    elif step == "stats":
        stats()
