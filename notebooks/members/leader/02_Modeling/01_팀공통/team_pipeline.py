"""[리더 · 2027-01-01 · v1.0 제안] 팀 공통 파이프라인: 기준선 → 불균형 → 튜닝 → 임계값 → 최종 평가

노트북 : 2027-01-01_팀공통_실행.ipynb 에서 이름과 단계만 고르고 실행
터미널 : python team_pipeline.py 참여자3 불균형        (단계: 점검 baseline 불균형 튜닝 임계값 / 비교는 python team_pipeline.py 비교 불균형)

지키는 규칙
- 분할은 다시 하지 않는다. 저장소의 공식 분할(중복 제거 → 80:20, 시드 42, 층화)을 읽고 파일이 바뀌지 않았는지 확인한다.
- 점수는 Train 안의 층화 5폴드로만 낸다. 시드 42가 공식 점수이고, 시드 1·2는 차이가 우연인지 볼 때만 더한다.
- 채우는 값, 순위 기준, 가중치, 샘플링은 학습 폴드 안에서만 계산한다. 검증 폴드의 부도 비율(약 10%)은 바꾸지 않는다.
- Test는 final()에서만 연다. 확정 모델이 정해져야 열리고, 결과 파일이 있으면 다시 실행되지 않는다.
- Risk: 0 정상, 1 부도(찾으려는 쪽).
"""
import hashlib, json, os, platform, sys, time, warnings
from datetime import datetime
from importlib import reload
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn import FunctionSampler
from imblearn.over_sampling import SMOTE, SMOTENC
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from joblib import Parallel, delayed
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import ParameterGrid, ParameterSampler, StratifiedKFold
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

import team_config as cfg

warnings.filterwarnings("ignore", category=UserWarning)
TARGET, SEEDS = "Risk", (42, 1, 2)                       # 42 = 공식 점수
N_JOBS = int(os.environ.get("TEAM_JOBS", max(1, (os.cpu_count() or 2) * 3 // 4)))
RATIOS = {"1:3": 1 / 3, "1:2": 1 / 2, "1:1": 1.0}       # 부도:정상
STEPS = {"baseline": "02_Baseline", "불균형": "03_Imbalanced", "튜닝": "04_Tuning_and_Eval", "임계값": "04_Tuning_and_Eval", "최종": "04_Tuning_and_Eval"}
METHOD_KO = {"none": "처리 없음", "class_weight": "가중치", "under": "언더샘플링", "smote": "SMOTE"}
SHORT = {"Dummy": "DUM", "LogisticRegression": "LR", "DecisionTree": "DT", "RandomForest": "RF", "XGBoost": "XGB"}


# ================================================================ 1. 데이터
def find_shared():
    """저장소 폴더를 찾는다. 코드가 저장소 안에 있으면 자동으로 찾고, 밖이면 환경 변수 PROJECT_ROOT를 쓴다."""
    here = [Path(os.environ["PROJECT_ROOT"])] if os.environ.get("PROJECT_ROOT") else []
    for p in [*here, *Path(__file__).resolve().parents, Path.cwd(), *Path.cwd().parents]:
        if (p / "data" / "processed" / "split_manifest.json").exists():
            return p
    raise FileNotFoundError("저장소를 찾지 못했습니다. 먼저 make_official_split.py로 분할 파일을 만드세요.")


def _read(part):
    folder = find_shared() / "data" / "processed"
    want = json.loads((folder / "split_manifest.json").read_text(encoding="utf-8"))["files_sha256"]
    for f in (f"X_{part}.csv", f"y_{part}.csv"):
        if hashlib.sha256((folder / f).read_bytes()).hexdigest() != want[f]:
            raise ValueError(f"{f}이 공식 분할과 다릅니다. make_official_split.py로 다시 만드세요.")
    return pd.read_csv(folder / f"X_{part}.csv").astype(float), pd.read_csv(folder / f"y_{part}.csv")[TARGET].astype(int)


def load_train():
    """공식 Train만 읽는다."""
    return _read("train")


def folds(y, seed=42):
    """층화 5폴드: 모든 폴드의 부도 비율을 전체와 같게 맞춘다."""
    return list(StratifiedKFold(5, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))


# ================================================================ 2. 전처리
FLOOR = np.log(0.1) + 1e-4                               # 로그 금액의 바닥값(0.1). 실제 금액이 아니라서 역산에 쓰지 않는다
CORE12 = ["RTA", "CPTI", "DER", "TOLTNW", "TTLTNW", "CURRENT", "CTCL", "INVCA", "DSCR", "CRP", "SLSNFA", "LNTA"]
PREPS = {
    "P1": ("중앙값", dict()),
    "P2": ("빈칸 표시 + 중앙값", dict(flag=True)),
    "P3": ("역산 + 빈칸 표시 + 중앙값", dict(back=True, flag=True)),
    "P4": ("빈칸 표시 + 중앙값 + 순위 변환", dict(flag=True, rank=True)),
    "P5": ("역산 + 빈칸 표시 + 중앙값 + 순위 변환", dict(back=True, flag=True, rank=True)),
    "P6": ("P5와 같고 변수 12개만 사용", dict(back=True, flag=True, rank=True, cols=CORE12)),
}


def _nz(s):
    return s.where(s.abs() > 1e-6)                       # 0에 가까운 분모는 쓰지 않는다


def fix_logic(d):
    """정의상 나올 수 없는 값만 빈칸으로 바꾼다. 행은 지우지 않는다."""
    o = d.copy()
    for c in ("CTCL", "SLSNFA", "TTLTNW"):
        o[c] = d[c].where(~(d[c] < 0))
    o.loc[d.QUICK > d.CURRENT, ["QUICK", "CURRENT"]] = np.nan
    return o


def back_fill(d):
    """제한 역산: 같은 행의 다른 비율로 빈칸을 계산한다. 자본 비율이 5~100%이고 결과가 가능한 범위일 때만 채운다."""
    o, lo = d.copy(), lambda c: d[c].where(d[c] > FLOOR)
    ta, ti = np.exp(lo("LNTA")), np.exp(lo("LNTI"))

    def put(c, v):
        o[c] = o[c].fillna(v.replace([np.inf, -np.inf], np.nan))
    put("PATTA", d.PATCE * d.RTA / _nz(d.ROCE)); put("PATTA", d.PATNW * d.RTA / _nz(d.RNW)); put("PATCE", d.PATNW * d.ROCE / _nz(d.RNW))
    put("PATTA", d.RTA / 100); put("PATCE", d.ROCE / 100); put("PATNW", d.RNW / 100)
    inv, cash = 1 - d.QUICK / _nz(d.CURRENT), d.CTCL / _nz(d.CURRENT)
    put("INVCA", inv.where(inv.between(0, 1))); put("CASHCA", cash.where(cash.between(0, 1))); put("PATTA", d.PATTI * ti / ta)
    k = (np.exp(d.LNTC) + d.CRP) / ta
    k = k.where(k.between(.05, 1))
    put("TOLTNW", 1 / k - 1); put("PATNW", o.PATTA / k); put("RNW", d.RTA / k)
    return o


class Prep(TransformerMixin, BaseEstimator):
    """논리 오류 정리 → 역산 → 빈칸 표시 → 중앙값 → 순위 변환. 기준값은 fit에 준 데이터에서만 배운다."""
    def __init__(self, back=False, flag=False, rank=False, cols=None):
        self.back, self.flag, self.rank, self.cols = back, flag, rank, cols

    def _rows(self, X):
        d = fix_logic(X)
        d = back_fill(d) if self.back else d
        d = d[self.cols] if self.cols else d
        return pd.concat([d, X[self.flags_].isna().astype(float).add_suffix("_빈칸")], axis=1)

    def fit(self, X, y=None):
        na = X[self.cols or list(X.columns)].isna()
        keep = [c for c in na if na[c].mean() > .02] if self.flag else []
        self.flags_ = list(na[keep].T.drop_duplicates().index) if keep else []      # 완전히 같은 빈칸 표시는 하나만 쓴다
        d = self._rows(X)
        self.num_ = [c for c in d if not c.endswith("_빈칸")]
        self.median_ = d.median()
        if self.rank:
            n = min(1000, len(d))
            self.rank_ = QuantileTransformer(n_quantiles=n, random_state=0).fit(d[self.num_].fillna(self.median_))
        return self

    def transform(self, X):
        d = self._rows(X).fillna(self.median_)
        if self.rank:
            d[self.num_] = self.rank_.transform(d[self.num_])
        return d


# ================================================================ 3. 모델
MODELS = {
    "Dummy": DummyClassifier(strategy="prior"),
    "LogisticRegression": LogisticRegression(max_iter=2000, random_state=42),
    "DecisionTree": DecisionTreeClassifier(random_state=42),
    "RandomForest": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=1),
    "XGBoost": XGBClassifier(random_state=42, eval_metric="logloss", n_jobs=1),
}


def _smote(X, y, ratio):
    """0/1로 된 빈칸 표시 열이 있으면 SMOTENC로 0/1을 유지한다."""
    cat = [i for i, c in enumerate(X.columns) if c.endswith("_빈칸")]
    s = SMOTENC(cat, sampling_strategy=ratio, random_state=42) if cat else SMOTE(sampling_strategy=ratio, random_state=42)
    return s.fit_resample(X, y)


def fit_model(e, X, y):
    """실험 설정 e대로 학습한다. 전처리 → (표준화) → 샘플링(학습 때만) → 모델."""
    steps = [("prep", Prep(**PREPS[e["prep"]][1]))]
    if e["model"] == "LogisticRegression" or e["imbalance"] == "smote":             # 거리와 계수 크기를 쓰는 경우에만 단위를 맞춘다
        steps.append(("scale", StandardScaler().set_output(transform="pandas")))
    model, q = clone(MODELS[e["model"]]), dict(e.get("params") or {})
    if "C" in q and "alpha" in model.get_params():                                  # scikit-learn 1.10부터 C 대신 alpha = 1/C를 쓴다. 결과는 같다
        q["alpha"] = 1 / q.pop("C")
    model.set_params(**q)
    if e["imbalance"] == "under":
        steps.append(("under", RandomUnderSampler(sampling_strategy=RATIOS[e["ratio"]], random_state=42)))
    elif e["imbalance"] == "smote":
        steps.append(("smote", FunctionSampler(func=_smote, kw_args={"ratio": RATIOS[e["ratio"]]}, validate=False)))
    elif e["imbalance"] == "class_weight":
        w = RATIOS[e["ratio"]] * (y == 0).sum() / (y == 1).sum()                     # 가중치를 주면 부도:정상이 정한 비율처럼 계산된다
        model.set_params(**({"scale_pos_weight": w} if e["model"] == "XGBoost" else {"class_weight": {0: 1, 1: w}}))
    return Pipeline([*steps, ("model", model)]).fit(X, y)


# ================================================================ 4. 점수
def rules():
    """임계값을 고르는 규칙. 이름: 사람이 읽는 설명"""
    return {"Precision": f"Precision {cfg.TARGET_PRECISION + cfg.PRECISION_MARGIN:.2f} 이상에서 Recall 최대", "Recall": f"Recall {cfg.TARGET_RECALL:.2f} 이상에서 Precision 최대",
            "F1": "F1 최대", "비용": f"비용 최소 (놓친 부도 1곳 = 헛걸음 {cfg.COST_FN}번)"}


def pick_threshold(y, p, rule):
    pr, rc, t = precision_recall_curve(y, p)
    pr, rc = pr[:-1], rc[:-1]
    if rule == "Precision":
        ok = pr >= cfg.TARGET_PRECISION + cfg.PRECISION_MARGIN
        return float(t[ok].min()) if ok.any() else float(t.max())
    if rule == "Recall":
        ok = rc >= cfg.TARGET_RECALL
        return float(t[ok][pr[ok].argmax()])
    if rule == "F1":
        return float(t[(2 * pr * rc / np.maximum(pr + rc, 1e-12)).argmax()])
    tp = rc * y.sum()                                                                # 비용 = 놓친 부도 x COST_FN + 헛걸음
    return float(t[(cfg.COST_FN * (y.sum() - tp) + tp / np.maximum(pr, 1e-12) - tp).argmin()])


def counts(y, hit):
    """혼동행렬과 지표. FN = 놓친 부도, FP = 헛걸음(정상 기업을 경보)"""
    tp, fp, fn, tn = (int(v.sum()) for v in (hit & (y == 1), hit & (y == 0), ~hit & (y == 1), ~hit & (y == 0)))
    return dict(accuracy=(tp + tn) / len(y), precision=tp / (tp + fp) if tp + fp else 0., recall=tp / (tp + fn), f1=2 * tp / (2 * tp + fp + fn), fn=fn, fp=fp, tp=tp, tn=tn, alert_rate=(tp + fp) / len(y))


def score(y, p, rule):
    """시드 42의 5폴드 예측으로 점수를 낸다. 임계값은 나머지 네 폴드의 예측에서 고르고 남은 한 폴드에 적용한다."""
    hit, ts = np.zeros(len(y), bool), []
    F = folds(y, 42)
    for _, va in F:
        rest = np.setdiff1d(np.arange(len(y)), va)
        t = .5 if rule == "0.5" else pick_threshold(y[rest], p[rest], rule)
        hit[va] = p[va] >= t
        ts.append(t)
    return dict(rule=rule, threshold=np.mean(ts), pr_auc=np.mean([average_precision_score(y[v], p[v]) for _, v in F]),
                roc_auc=np.mean([roc_auc_score(y[v], p[v]) for _, v in F]), **counts(y, hit))


# ================================================================ 5. 맡은 실험 만들기
def _exp(pre, model, prep, method="none", ratio="-", params=None, tag=None):
    m = method if method == "none" else f"{method}-{ratio}"
    return dict(exp_id="-".join(x for x in (pre, SHORT[model], m, tag) if x), model=model, prep=prep, imbalance=method, ratio=ratio, params=params or {})


def my_experiments(name, step):
    """이름과 단계를 받아 실행할 실험 목록을 만든다."""
    real = [m for m in MODELS if m != "Dummy"]
    if step == "baseline":                               # 해 볼 사람은 모두 같은 실험을 한다. 같은 값이 나오면 재현 확인
        return [_exp("BASE", "Dummy", "P1", tag="P1")] + [_exp("BASE", m, p, tag=p) for p in PREPS for m in real]
    out = []
    if step == "불균형":                                   # 처리 없음은 모두가 함께 실행해 기준으로 쓴다
        for method in dict.fromkeys(["none", *cfg.PLAN[name][step]]):
            out += [_exp("IMB", m, cfg.BASE_PREP, method, r) for m in real for r in (["-"] if method == "none" else RATIOS)]
    if step == "튜닝":                                    # 00번은 기본 설정. 같은 모델을 맡은 사람 모두가 기준으로 실행한다
        for m, part, total in cfg.PLAN[name][step]:
            n = min(cfg.N_TUNE[m], len(ParameterGrid(cfg.SPACE[m])))
            grid = list(enumerate(ParameterSampler(cfg.SPACE[m], n, random_state=0), 1))
            for i, q in [(0, {}), *grid[part - 1::total]]:
                out.append(_exp("TUN", m, cfg.BASE_PREP, *cfg.TUNE_WITH[m], q, f"{i:02d}"))
    return out


# ================================================================ 6. 실행
def _prob(e, tr, va, X, y):
    return fit_model(e, X.iloc[tr], y.iloc[tr]).predict_proba(X.iloc[va])[:, 1]


def predict_cv(exps, X, y, seeds=SEEDS, label=""):
    """실험마다 '그 기업을 학습하지 않은 모델'의 예측 확률을 모은다. 모양: (실험, 시드, 기업)"""
    jobs = [(i, s, tr, va) for s, seed in enumerate(seeds) for tr, va in folds(y, seed) for i in range(len(exps))]
    P, t0, n = np.zeros((len(exps), len(seeds), len(y))), time.time(), len(jobs)
    it = Parallel(n_jobs=N_JOBS, return_as="generator")(delayed(_prob)(exps[i], tr, va, X, y) for i, _, tr, va in jobs)
    for j, ((i, s, _, va), p) in enumerate(zip(jobs, it), 1):
        P[i, s, va] = p
        if j % max(1, n // 10) == 0 or j == n:
            print(f"  {label} {j}/{n} ({time.time() - t0:.0f}초)", flush=True)
    return P


def _folder(step, who):
    d = find_shared() / "results" / STEPS[step] / who
    d.mkdir(parents=True, exist_ok=True)
    return d


def _save(df, step, who, kind):
    f = _folder(step, who) / f"{datetime.now():%Y-%m-%d}_{step}_{kind}_{who}.csv"
    df.to_csv(f, index=False, encoding="utf-8-sig")
    print("  저장:", f.relative_to(find_shared()))


def check():
    """실행 전 점검: 데이터, 폴드, 패키지, 저장 위치"""
    X, y = load_train()
    print(f"저장소: {find_shared()}")
    print(f"Train {len(X):,}행 · 변수 {X.shape[1]}개 · 부도 {y.sum()}곳({y.mean():.1%}) · 공식 분할과 일치")
    print("폴드별 부도 수:", [int(y.iloc[v].sum()) for _, v in folds(y)], "→ 층화했기 때문에 고르게 나뉨")
    print("패키지:", _env(), f"· 동시에 실행하는 작업 {N_JOBS}개")
    print("기준 전처리:", cfg.BASE_PREP, PREPS[cfg.BASE_PREP][0], "· 확정 모델:", cfg.FINAL or "아직 없음")


def _env():
    return " ".join([f"python {platform.python_version()}", *(f"{k} {version(k)}" for k in ("scikit-learn", "xgboost", "imbalanced-learn", "pandas"))])


def run(name, step, quick=False):
    """이름과 단계만 넣으면 맡은 실험을 모두 실행하고 저장한다. quick=True는 몇 개만 돌려 보는 연습이며 저장하지 않는다."""
    reload(cfg)
    if name not in cfg.PLAN or step not in STEPS:
        raise ValueError(f"이름은 {list(cfg.PLAN)}, 단계는 {[s for s in STEPS if s != '최종']} 중에서 고르세요.")
    if step == "최종":
        raise ValueError("최종 평가는 final()로 실행합니다.")
    if step == "임계값":
        return _run_threshold(name, quick)
    X, y = load_train()
    exps = my_experiments(name, step)
    exps, seeds = (exps[:4], (42,)) if quick else (exps, SEEDS)
    print(f"[{name} · {step}] 실험 {len(exps)}개 x 5폴드 x 시드 {len(seeds)}개")
    P, yy = predict_cv(exps, X, y, seeds, step), y.to_numpy()
    info = dict(member=name, step=step, split="train_cv5_seed42", run_at=f"{datetime.now():%Y-%m-%d %H:%M:%S}", env=_env())
    text = lambda e: {**e, "params": json.dumps(e["params"], ensure_ascii=False)}
    table = pd.DataFrame([{**text(e), **score(yy, P[i, 0], r), **info} for i, e in enumerate(exps) for r in ("0.5", "Precision") if r == "0.5" or e["model"] != "Dummy"])
    if quick:
        print("  연습 실행이라 저장하지 않았습니다.")
        return view(table)
    fold = pd.DataFrame([dict(exp_id=e["exp_id"], member=name, seed=s, fold=k, pr_auc=average_precision_score(yy[va], P[i, j, va]), run_at=info["run_at"])
                         for i, e in enumerate(exps) for j, s in enumerate(seeds) for k, (_, va) in enumerate(folds(y, s))])
    _save(table, step, name, "지표")
    _save(fold, step, name, "폴드점수")
    np.savez_compressed(_folder(step, name) / f"{datetime.now():%Y-%m-%d}_{step}_예측확률_{name}.npz", exp_id=np.array([e["exp_id"] for e in exps]), prob=P.astype("float32"))
    return view(table)


def view(t):
    """화면에서 보기 좋은 표"""
    t = t.assign(기준값=t.rule.map(lambda r: "0.5 그대로" if r == "0.5" else rules()[r]), 전처리=t.prep, 불균형=t.imbalance.map(METHOD_KO) + np.where(t.ratio == "-", "", " " + t.ratio))
    return t[["exp_id", "member", "model", "전처리", "불균형", "기준값", "pr_auc", "recall", "precision", "f1", "fn", "fp", "alert_rate"]].rename(
        columns=dict(exp_id="실험", member="담당", model="모델", pr_auc="PR-AUC", recall="Recall", precision="Precision", f1="F1", fn="놓친 부도", fp="헛걸음", alert_rate="경보 비율")).round(3)


# ================================================================ 7. 모아서 비교
def _gather(step, kind):
    """팀원 폴더의 결과를 모두 읽는다. 같은 사람이 여러 번 실행했으면 마지막 것만 남긴다."""
    root = find_shared() / "results" / STEPS[step]
    D = [pd.read_csv(f) for n in cfg.PLAN for f in sorted((root / n).glob(f"*_{step}_{kind}_{n}.csv"))]
    if not D:
        raise FileNotFoundError(f"'{step}' 단계의 결과가 아직 없습니다. 먼저 run(이름, '{step}')을 실행하세요.")
    d = pd.concat(D, ignore_index=True)
    last = d.groupby(["member", "exp_id"]).run_at.transform("max")
    return d[d.run_at == last].reset_index(drop=True)


def status():
    """누가 어느 단계까지 저장했는지 보여 준다."""
    root = find_shared() / "results"
    last = lambda n, s: max((f.name[:10] for f in (root / STEPS[s] / n).glob(f"*_{s}_지표_{n}.csv")), default="-")
    return pd.DataFrame({s: {n: last(n, s) for n in cfg.PLAN} for s in ("baseline", "불균형", "튜닝", "임계값")})


def paired(fold, ref):
    """같은 폴드끼리 뺀 차이. ref(실험) = 기준 실험. p값은 반복 교차검증 보정 t검정(Nadeau-Bengio) + Holm 보정"""
    W, rows = fold.pivot_table(index=["seed", "fold"], columns="exp_id", values="pr_auc"), []
    for e in W:
        b = ref(e)
        if b == e or b not in W:
            continue
        d = W[e] - W[b]
        n, sd = len(d), d.std(ddof=1)
        t = d.mean() / (sd * np.sqrt(1 / n + .25)) if sd > 0 else 0.
        rows.append(dict(실험=e, 기준=b, PR_AUC차이=d.mean(), 오른폴드=f"{int((d > 0).sum())}/{n}", p=2 * stats.t.sf(abs(t), n - 1)))
    r = pd.DataFrame(rows)
    if len(r):
        o = r.p.sort_values().index
        r.loc[o, "p_보정"] = np.minimum(np.maximum.accumulate(r.p[o] * np.arange(len(o), 0, -1)), 1)
        up = r.PR_AUC차이 > 0                               # 비교가 많아 보정하면 기준을 못 넘지만 보정 전에는 넘는 경우는 '경향'으로만 적는다
        r["판단"] = np.select([(r.p_보정 < .05) & up, (r.p_보정 < .05) & ~up, (r.p < .05) & up, (r.p < .05) & ~up], ["올랐다", "떨어졌다", "오르는 경향", "떨어지는 경향"], "차이 확인 안 됨")
    return r


def _tuned_honest(fold):
    """네 폴드로 가장 좋은 조합을 고르고 남은 한 폴드에서 점수를 잰다. 많이 시도해서 우연히 높아진 몫을 덜어 낸다."""
    rows = []
    for m, g in fold.groupby(fold.exp_id.str.rsplit("-", n=1).str[0]):
        W, new, base, pick = g.pivot_table(index=["seed", "fold"], columns="exp_id", values="pr_auc"), [], [], []
        for s, k in W.index:
            S = W.loc[s]
            best = S.drop(index=k).mean().idxmax()
            pick.append(best); new.append(S.loc[k, best]); base.append(S.loc[k, f"{m}-00"])
        d = np.array(new) - np.array(base)
        rows.append({"모델": m, "기본 설정": np.mean(base), "가장 높은 조합": W.mean().max(), "우연을 덜어 낸 점수": np.mean(new), "기본 대비 차이": d.mean(), "오른폴드": f"{(d > 0).sum()}/{len(d)}",
                     "자주 뽑힌 조합": pd.Series(pick).mode()[0]})
    return pd.DataFrame(rows)


def compare(step, show=True):
    """팀원 결과를 모아 표와 그래프를 만들고 '비교' 폴더에 저장한다."""
    reload(cfg)
    t = _gather(step, "지표")
    first = t.drop_duplicates(["exp_id", "rule"] if step != "임계값" else ["exp_id", "rule", "member"])
    print(f"[{step}] 결과를 낸 사람: {', '.join(t.member.unique())} · 서로 다른 실험 {first.exp_id.nunique()}개")
    if step != "baseline" and t.prep.nunique() > 1:
        print("  주의: 전처리가 서로 다른 결과가 섞여 있습니다.", t.groupby("member").prep.unique().to_dict())
    g = t[t.rule == "0.5"].groupby("exp_id").pr_auc
    same = (g.max() - g.min())[g.size() > 1]
    if len(same):
        print(f"  같은 실험을 여러 명이 돌린 {len(same)}개: PR-AUC 차이 최대 {same.max():.4f} →", "재현됨" if same.max() < .002 else "차이가 있음. 패키지 버전(env 열)을 확인하세요.")
    out = {"표": view(first).sort_values(["모델", "실험"]).reset_index(drop=True)}
    if step != "임계값":
        fold = _gather(step, "폴드점수").drop_duplicates(["exp_id", "seed", "fold"])
        ref = {"baseline": lambda e: e[:-2] + "P1", "불균형": lambda e: "-".join(e.split("-")[:2] + ["none"]), "튜닝": lambda e: e[:-2] + "00"}[step]
        out["차이"] = paired(fold, ref)
        if step == "baseline":                            # 역산만 뺀 짝과 비교해 역산의 몫을 따로 본다
            only = {"P3": "P2", "P5": "P4"}
            r = paired(fold, lambda e: e[:-2] + only.get(e[-2:], e[-2:]))
            out["역산의 몫"] = r
        if step == "튜닝":
            out["고르기 보정"] = _tuned_honest(fold)
    _plot(step, first, fold if step != "임계값" else None, show)
    for k, v in out.items():
        _save(v, step, "비교", k.replace(" ", ""))
    if step != "임계값":
        cols = ["exp_id", "model", "imbalance", "ratio", "split", "accuracy", "precision", "recall", "f1", "pr_auc", "roc_auc", "fn", "fp", "threshold"]
        _save(first[cols].round(4), step, "비교", "대시보드용")         # GitHub results/metrics_summary.csv와 같은 열
    return out


INK, GRID = "#191919", "#e6e6e6"
COLOR = {"none": "#8a8a8a", "class_weight": "#257de0", "under": "#f47230", "smote": "#00b894"}


def _style():
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    have = {f.name for f in fm.fontManager.ttflist}
    plt.rcParams.update({"font.family": next((f for f in ("Malgun Gothic", "AppleGothic", "NanumGothic") if f in have), "DejaVu Sans"), "axes.unicode_minus": False, "axes.grid": True, "grid.color": GRID,
                         "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11, "font.size": 9.5, "text.color": INK, "axes.labelcolor": INK, "figure.dpi": 110})
    return plt


def _plot(step, t, fold, show):
    plt = _style()
    half, names = t[t.rule == "0.5"], [m for m in MODELS if m in set(t.model) and m != "Dummy"]
    if step == "baseline":
        fig, ax = plt.subplots(1, len(names), figsize=(3.3 * len(names), 3.6), sharex=True, sharey=True)
        for a, m in zip(np.atleast_1d(ax), names):
            for i, p in enumerate(PREPS):
                v = fold[fold.exp_id == f"BASE-{SHORT[m]}-none-{p}"].pr_auc
                a.plot(v, np.full(len(v), i), "o", ms=4, color="#257de0", alpha=.25)
                a.plot(v.mean(), i, "o", ms=9, color="#257de0", mec="white"); a.annotate(f"{v.mean():.3f}", (v.mean(), i), xytext=(0, 8), textcoords="offset points", ha="center")
            a.axvline(.1, color="#8a8a8a", ls="--", lw=1); a.set_title(m); a.set_xlabel("PR-AUC"); a.set_yticks(range(len(PREPS)), [f"{k} {v[0]}" for k, v in PREPS.items()]); a.set_ylim(len(PREPS) - .4, -.7)
        fig.suptitle("기준선: 전처리별 PR-AUC (큰 점 = 평균, 작은 점 = 폴드 15개, 점선 = 무작위 0.10)", y=1.02)
    elif step == "불균형":
        rows = [("PR-AUC", half, "pr_auc"), ("Recall · 기준값 0.5", half, "recall"), ("Recall · 기준값 조정 후", t[t.rule == "Precision"], "recall")]
        fig, ax = plt.subplots(3, len(names), figsize=(3.1 * len(names), 7.6), sharex=True, sharey="row", squeeze=False)
        for i, (lab, d, c) in enumerate(rows):
            for j, m in enumerate(names):
                a, g = ax[i][j], d[d.model == m].set_index(["imbalance", "ratio"])[c]
                if ("none", "-") in g.index:
                    a.axhline(g["none", "-"], color=COLOR["none"], ls="--", lw=1.5, label="처리 없음")
                for k in ("class_weight", "under", "smote"):
                    if k in g.index.get_level_values(0):
                        a.plot(list(RATIOS), g[k].reindex(list(RATIOS)), "o-", lw=2, ms=6, color=COLOR[k], label=METHOD_KO[k])
                a.set_title(m if i == 0 else ""); a.set_ylabel(lab if j == 0 else ""); a.set_xlabel("부도:정상" if i == 2 else "")
        h = {l: k for a in ax.flat for k, l in zip(*a.get_legend_handles_labels())}
        fig.legend(h.values(), h.keys(), loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(.5, .955))
        fig.suptitle(f"불균형 처리 비교 (시드 42, 조정 = {rules()['Precision']})", y=.985); fig.tight_layout(rect=(0, 0, 1, .93))
    elif step == "튜닝":
        H = _tuned_honest(fold); fig, a = plt.subplots(figsize=(7.5, .9 * len(H) + 1.6))
        for i, r in H.iterrows():
            v = fold[fold.exp_id.str.startswith(r.모델 + "-")].groupby("exp_id").pr_auc.mean()
            a.plot(v, np.full(len(v), i), "o", ms=5, color="#257de0", alpha=.3, label="시험한 조합" if i == 0 else None)
            a.plot(r["기본 설정"], i, "D", ms=8, color="#8a8a8a", mec="white", label="기본 설정" if i == 0 else None); a.plot(r["우연을 덜어 낸 점수"], i, "o", ms=10, color="#f47230", mec="white", label="고른 조합(우연을 덜어 낸 점수)" if i == 0 else None)
        a.set_yticks(range(len(H)), H.모델); a.set_ylim(len(H) - .5, -.5); a.set_xlabel("PR-AUC (15폴드 평균)"); a.set_title("튜닝 효과"); a.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.55 / (.9 * len(H) + .7)), ncol=3)
    else:
        ids = list(dict.fromkeys(t.exp_id)); fig, ax = plt.subplots(1, len(ids), figsize=(3.9 * len(ids), 3.9), sharex=True, sharey=True, squeeze=False)
        y = load_train()[1].to_numpy(); P = _probs()
        for a, e in zip(ax[0], ids):
            pr, rc, _ = precision_recall_curve(y, P[e][0]); a.plot(rc, pr, color="#8a8a8a", lw=1.5)
            a.fill_between([cfg.TARGET_RECALL, 1], cfg.TARGET_PRECISION, 1, color="#00b894", alpha=.12, lw=0)
            for k, mk, co in zip(rules(), "osD^", ("#257de0", "#f47230", "#6a4ce2", "#f2a600")):
                for _, q in t[(t.exp_id == e) & (t.rule == k)].head(1).iterrows():
                    a.plot(q.recall, q.precision, mk, ms=10, color=co, mec="white", label=rules()[k])
            a.set_title(e, fontsize=10); a.set_xlabel("Recall"); a.set_ylabel("Precision" if a is ax[0][0] else "")
        h = {l: k for a in ax[0] for k, l in zip(*a.get_legend_handles_labels())}
        fig.legend(h.values(), h.keys(), loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(.5, -.01))
        fig.suptitle(f"임계값 규칙별 위치 (초록 = 목표 Recall {cfg.TARGET_RECALL:.2f}, Precision {cfg.TARGET_PRECISION:.2f} 이상)", y=1.02)
    f = _folder(step, "비교") / f"{datetime.now():%Y-%m-%d}_{step}_그래프_비교.png"
    fig.savefig(f, dpi=150, bbox_inches="tight"); print("  저장:", f.relative_to(find_shared()))
    plt.show() if show else None
    plt.close(fig)


# ================================================================ 8. 임계값
def _probs():
    """불균형·튜닝 단계에서 저장한 예측 확률을 모두 읽는다."""
    P = {}
    for step in ("불균형", "튜닝"):
        for n in cfg.PLAN:
            for f in sorted((find_shared() / "results" / STEPS[step] / n).glob(f"*_{step}_예측확률_{n}.npz")):
                z = np.load(f)
                P.update(zip(z["exp_id"].tolist(), z["prob"].astype(float)))
    return P


def _candidates():
    d = pd.concat([_gather(s, "지표") for s in ("불균형", "튜닝") if any((find_shared() / "results" / STEPS[s]).glob(f"*/*_{s}_지표_*.csv"))] or [_gather("불균형", "지표")])
    d = d[d.rule == "0.5"].drop_duplicates("exp_id").set_index("exp_id")
    if not cfg.CANDIDATES:
        print("  team_config.CANDIDATES가 비어 있어 모델마다 PR-AUC가 가장 높은 1개를 임시로 썼습니다. 회의에서 후보를 정하면 적어 주세요.")
        return d.loc[d.groupby("model").pr_auc.idxmax()]
    miss = set(cfg.CANDIDATES) - set(d.index)
    if miss:
        raise ValueError(f"결과가 없는 실험 번호입니다: {sorted(miss)}")
    return d.loc[cfg.CANDIDATES]


def _run_threshold(name, quick):
    """다시 학습하지 않고 저장된 예측 확률에 맡은 규칙을 적용한다."""
    y, P, C = load_train()[1].to_numpy(), _probs(), _candidates()
    print(f"[{name} · 임계값] 후보 {len(C)}개 · 규칙: {[rules()[r] for r in cfg.PLAN[name]['임계값']]}")
    info = dict(member=name, step="임계값", split="train_cv5_seed42", run_at=f"{datetime.now():%Y-%m-%d %H:%M:%S}", env=_env())
    t = pd.DataFrame([{"exp_id": e, **r[["model", "prep", "imbalance", "ratio", "params"]], **score(y, P[e][0], k), **info} for e, r in C.iterrows() for k in cfg.PLAN[name]["임계값"]])
    if not quick:
        _save(t, "임계값", name, "지표")
    return view(t).assign(임계값=t.threshold.round(3).to_numpy())


# ================================================================ 9. Test 1회 평가
def final(name, confirm=""):
    """확정 모델을 Train 전체로 학습하고 Test를 한 번만 평가한다. 결과 파일이 있으면 다시 실행되지 않는다."""
    reload(cfg)
    if name not in cfg.PLAN:
        raise ValueError(f"이름은 {list(cfg.PLAN)} 중에서 고르세요.")
    old = list((find_shared() / "results" / STEPS["최종"] / "최종").glob("*_최종_*"))
    if old:
        raise RuntimeError(f"Test는 이미 평가했습니다: {old[0].name}. 모델을 바꿔 다시 평가하지 않습니다.")
    if not cfg.FINAL:
        raise RuntimeError("확정 모델이 없습니다. 회의에서 정한 뒤 team_config.FINAL에 적으세요.")
    if confirm != "확정 모델로 Test 1회 평가":
        raise RuntimeError("실행하려면 confirm='확정 모델로 Test 1회 평가'를 넣으세요. 한 번만 실행할 수 있습니다.")
    import joblib
    X, y = load_train()
    e = {**cfg.FINAL, "prep": cfg.BASE_PREP, "exp_id": "FINAL"}
    P = predict_cv([e], X, y, SEEDS, "임계값 계산(Train)")[0]
    t = float(np.mean([pick_threshold(y.to_numpy(), p, e["rule"]) for p in P]))        # 임계값은 Train 예측으로만 정한다
    model = fit_model(e, X, y)
    Xs, ys = _read("test")
    p, yy = model.predict_proba(Xs)[:, 1], ys.to_numpy()
    rng, B = np.random.default_rng(42), []
    for _ in range(2000):
        i = rng.integers(0, len(yy), len(yy)); c = counts(yy[i], p[i] >= t); B.append((c["recall"], c["precision"], c["f1"], average_precision_score(yy[i], p[i])))
    lo, hi = np.percentile(B, [2.5, 97.5], axis=0)
    c, cv = counts(yy, p >= t), score(y.to_numpy(), P[0], e["rule"])
    val = [c["recall"], c["precision"], c["f1"], average_precision_score(yy, p)]
    res = pd.DataFrame({"지표": ["Recall", "Precision", "F1", "PR-AUC"], "교차검증(Train)": [cv["recall"], cv["precision"], cv["f1"], cv["pr_auc"]], "Test": val, "Test 95% 하한": lo, "Test 95% 상한": hi})
    res = res.assign(임계값=t, 놓친부도=c["fn"], 헛걸음=c["fp"], 맞힌부도=c["tp"], 맞힌정상=c["tn"], 모델=json.dumps(cfg.FINAL, ensure_ascii=False), 전처리=cfg.BASE_PREP, 실행=name, 실행시각=f"{datetime.now():%Y-%m-%d %H:%M:%S}", env=_env())
    _save(res, "최종", "최종", "Test평가")
    pd.DataFrame({"행": range(len(yy)), "실제": yy, "부도확률": p, "경보": (p >= t).astype(int)}).to_csv(_folder("최종", "최종") / f"{datetime.now():%Y-%m-%d}_최종_기업별예측.csv", index=False, encoding="utf-8-sig")
    joblib.dump({"model": model, "threshold": t, "config": e}, _folder("최종", "최종") / f"{datetime.now():%Y-%m-%d}_최종_모델.joblib")
    return res


if __name__ == "__main__":
    a = sys.argv[1:]
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_rows", 200)
    if a in ([], ["점검"]):
        check(); print(status())
    elif a[0] == "비교":
        for k, v in compare(a[1], show=False).items():
            print(f"\n{k}\n{v.round(4).to_string(index=False)}")
    else:
        print(run(*a[:2], quick="연습" in a).to_string(index=False))
