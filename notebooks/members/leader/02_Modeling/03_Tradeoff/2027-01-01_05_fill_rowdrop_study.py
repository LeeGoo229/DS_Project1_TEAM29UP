"""
[리더 · 2027-01-01 · v1.0] 역산 채우기 · 파생 조합 · 행 제거 · 열 제거 · 불균형 trade-off (WBS 3.1 / 3.2 / 3.11 / 4.1)

python <이 파일> S1        역산 채우기 16 x 파생 조합 16 x 플래그 2 (중앙값) + 잔여 대체 평균·최빈값 비교
python <이 파일> S2        학습 행 제거 30/50/70% (평가는 전체 행, 참고로 남은 행만의 점수도 기록)
python <이 파일> S3        열 제거와 이상치 처리 확인 실험 (25폴드, 공식 모델 설정)
python <이 파일> S4        불균형 처리 10종 x 임계값 규칙
2026-12-31_04 파일의 함수(파생식, 모델 설정, 데이터 해시 확인)를 재사용한다. Test는 열지 않는다.
"""
import importlib.util, os, sys, time
from itertools import product
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
try:
    from joblib.externals import cloudpickle
except ImportError:            # 최신 joblib은 별도 패키지를 쓴다
    import cloudpickle
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import QuantileTransformer, StandardScaler

_p = Path(__file__).with_name("2026-12-31_04_tradeoff_pipeline.py")
_s = importlib.util.spec_from_file_location("tradeoff04", _p)
t4 = importlib.util.module_from_spec(_s); sys.modules["tradeoff04"] = t4; _s.loader.exec_module(t4)
cloudpickle.register_pickle_by_value(t4)
OUT = t4.OUT.parent / "05_fill_rowdrop_results"
JOBS = int(os.environ.get("TRADEOFF_JOBS", 20))
FLOOR = np.log(0.1) + 1e-4            # LNTA·LNTI·LNTC 바닥값(0.1). 실제 금액이 아니므로 역산에서 제외
FEATS = t4.COMBOS                      # 파생 열 조합 16개
A_MODES = ["-", "A", "A위험", "A무제한"]
FILLS = ["".join(x) or "-" for x in product(["", "A", "A위험", "A무제한"], ["", "C"], ["", "D"])]
LEV = ["DER", "TOLTNW", "TTLTNW"]


def fill(X, how):
    """역산으로 빈칸만 채운다. 관측값은 바꾸지 않는다. 같은 행의 값만 쓴다.
    A     : 유형순자산 TNW=exp(LNTC)+CRP. TNW/총자산 >= 5%인 기업만 (음수·0 근처 분모 금지)
    A위험 : A + 자본잠식 기업의 부채비율 3종을 학습 폴드 99% 값으로 (Prep에서 처리)
    A무제한: 부호 제한 없이 역산. 함정의 영향을 보여 주는 대조군이며 채택 대상이 아니다
    C     : INVCA=1-QUICK/CURRENT(0~1), CASHCA=CTCL/CURRENT(0~1), PATTA=PATTI*TI/TA
    D     : 교차비율 항등식 + RTA/100, ROCE/100, RNW/100 (0 인코딩 복원 포함)
    B     : 세전·세후·현금이익이 같은 행에서 함께 비어 있어 채울 수 있는 셀이 없다"""
    d = X.copy()
    lo = lambda c: X[c].where(X[c] > FLOOR)
    ta, ti = np.exp(lo("LNTA")), np.exp(lo("LNTI"))
    def put(c, v):
        d.loc[:, c] = d[c].fillna(v.replace([np.inf, -np.inf], np.nan))
    if "D" in how:
        e = 1e-6
        put("PATTA", X.PATCE * X.RTA / t4.nz(X.ROCE, e)); put("PATTA", X.PATNW * X.RTA / t4.nz(X.RNW, e))
        put("PATCE", X.PATNW * X.ROCE / t4.nz(X.RNW, e))
        put("PATTA", X.RTA / 100); put("PATCE", X.ROCE / 100); put("PATNW", X.RNW / 100)
    if "C" in how:
        q, c = 1 - X.QUICK / t4.nz(X.CURRENT), X.CTCL / t4.nz(X.CURRENT)
        put("INVCA", q.where(q.between(0, 1))); put("CASHCA", c.where(c.between(0, 1)))
        put("PATTA", X.PATTI * ti / ta)
    if "A" in how:
        k = (np.exp(X.LNTC) + X.CRP) / ta
        k = t4.nz(k, 1e-6) if "무제한" in how else k.where(k.between(.05, 1))
        put("TOLTNW", 1 / k - 1); put("PATNW", d.PATTA / k); put("RNW", X.RTA / k)
    return d


class Prep:
    """채우기 → 파생 열 → 플래그 → 잔여 대체 → 순위 변환(함정 문서 제안) → 열 선택. 통계는 fit에서만 계산."""
    def __init__(s, fill="-", feats="", flag=True, imp="median", out="rank", cols=None):
        s.a = fill, feats, flag, imp, out, cols

    def _rows(s, X):
        f, g, flag, *_ = s.a
        d = fill(X, f)
        if "위험" in f:
            ins = (np.exp(X.LNTC) + X.CRP) <= 0
            for c in LEV: d.loc[d[c].isna() & ins, c] = s.q99_[c]
        d = pd.concat([d, t4.derive(d, g)], axis=1).replace([np.inf, -np.inf], np.nan)
        for c in s.flags_: d[c + "_isna"] = X[c].isna().astype(float)
        cols = s.a[5]
        if cols is not None: d = d[[c for c in d if c.replace("_isna", "") in cols]]
        return d

    def fit(s, X):
        na = X.isna(); keep = [c for c in X if na[c].mean() > .02] if s.a[2] else []
        s.flags_ = list(na[keep].T.drop_duplicates().index) if keep else []
        s.q99_ = X[LEV].quantile(.99)
        d = s._rows(X); s.imp_ = t4.Imputer(s.a[3]).fit(d); d = s.imp_.transform(d)
        s.num_ = [c for c in d if not t4.is_flag(c)]
        if s.a[4] == "rank":
            s.o_ = QuantileTransformer(n_quantiles=1000, random_state=0).fit(d[s.num_])
        else:
            s.o_ = t4.Outlier(s.a[4]).fit(d)
        return s

    def transform(s, X):
        d = s.imp_.transform(s._rows(X))
        if s.a[4] != "rank": return s.o_.transform(d)
        d = d.copy(); d[s.num_] = s.o_.transform(d[s.num_]); return d


def curve(y, p):
    if y.sum() == 0 or len(y) == 0: return np.nan, np.nan
    pr, rc, _ = precision_recall_curve(y, p)
    return pr[rc >= .80].max(), rc[pr >= .30].max()


def fast_models():      # S1·S2 탐색용: 랜덤포레스트만 100그루로 줄인다
    m = {k: v for k, v in t4.MODELS.items() if k != "DecisionTree"}
    return {**m, "RandomForest": RandomForestClassifier(100, random_state=42, n_jobs=1)}


def job(c, seed, k, tr, va, X, y, models):
    c = dict(c); drop = c.pop("drop", None)
    Xa, ya, Xb, yb = X.iloc[tr], y.iloc[tr], X.iloc[va], y.iloc[va].to_numpy()
    if drop: m = Xa.isna().mean(axis=1) <= drop; Xa, ya = Xa[m], ya[m]
    P = Prep(**{k_: v for k_, v in c.items() if k_ != "tag"}).fit(Xa); A, B = P.transform(Xa), P.transform(Xb)
    r = Xb.isna().mean(axis=1).to_numpy(); out = []
    for name, est in models.items():
        a, b = A, B
        if name == "LogisticRegression": s = StandardScaler().fit(A); a, b = s.transform(A), s.transform(B)
        p = clone(est).fit(a, ya).predict_proba(b)[:, 1]; p80, r30 = curve(yb, p)
        row = {**c, "drop": drop or 0, "seed": seed, "fold": k, "model": name, "n_cols": A.shape[1], "train_n": len(ya), "train_pos": int(ya.sum()),
               "pr_auc": average_precision_score(yb, p), "roc_auc": roc_auc_score(yb, p), "P_at_R80": p80, "R_at_P30": r30}
        for t in (.3, .5, .7):                      # (나) 참고: 결측이 적은 행만 평가했을 때
            m = r <= t; row.update({f"sub{t}_pr": average_precision_score(yb[m], p[m]), f"sub{t}_n": m.sum(), f"sub{t}_pos": yb[m].sum(),
                                    f"sub{t}_P80": curve(yb[m], p[m])[0]})
        out.append(row)
    return out


def run(conds, name, seeds, models):
    X, y = t4.load(); t0 = time.time(); OUT.mkdir(exist_ok=True)
    J = [(c, s, k, tr, va) for s in seeds for k, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=s).split(X, y)) for c in conds]
    R = Parallel(n_jobs=JOBS, batch_size=1)(delayed(job)(*j, X, y, models) for j in J)
    df = pd.DataFrame([r for x in R for r in x]); df.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")
    print(name, len(conds), "조건", f"{time.time()-t0:.0f}s"); return df


def S1():
    C = [dict(fill=f, feats=g, flag=fl) for f in FILLS for g in FEATS for fl in (False, True)]
    C += [dict(fill=f, feats=g, flag=fl, imp=i) for f in FILLS for g in ("", "AC") for fl in (False, True) for i in ("mean", "mode")]
    run([{"imp": "median", **c} for c in C], "S1_fill_feature_impute", [42], fast_models())


def S2():
    run([dict(fill=f, feats=g, flag=fl, imp="median", drop=t) for f in FILLS for g in ("", "AC") for fl in (False, True) for t in (.3, .5, .7)],
        "S2_rowdrop", [42], fast_models())


ALL = ["PATTI", "PBTTI", "CPTI", "PATNW", "ROCE", "PATCE", "RTA", "PATTA", "RNW", "CURRENT", "QUICK", "DER", "DSCR", "CTCL",
       "TOLTNW", "TTLTNW", "SLSNFA", "CASHCA", "CRP", "INVCA", "LNTA", "LNTI", "LNTC"]
minus = lambda *x: [c for c in ALL if c not in x]
COLSETS = {
    "K0_전체23": ALL,
    "K1_중복제거20": minus("ROCE", "PBTTI", "PATNW"),                       # 순위상관 0.93 이상인 짝에서 하나씩
    "K2_경보해석12": ["RTA", "CPTI", "DER", "TOLTNW", "TTLTNW", "CURRENT", "CTCL", "INVCA", "DSCR", "CRP", "SLSNFA", "LNTA"],
    "K3_그룹대표6": ["RTA", "TOLTNW", "CURRENT", "CRP", "SLSNFA", "LNTA"],    # 함정 문서 6개 그룹에서 하나씩
    "K4_규모제외20": minus("LNTA", "LNTI", "LNTC"),                          # 큰 기업이라서 울리는 경보인지 확인
}


def S3():
    """BEST 설정에서 이상치 처리, 열 세트, 열 하나씩 빼기를 25폴드·공식 설정(RF 300그루)으로 확인."""
    b = dict(fill=BEST[0], feats="", flag=True, imp="median")
    C = [dict(b, out=o, tag="이상치_" + o) for o in ("none", "iqr", "winsor", "asinh", "rank")]
    C += [dict(b, cols=v, tag=k) for k, v in COLSETS.items()] + [dict(b, cols=v, flag=False, tag=k + "_플래그없음") for k, v in COLSETS.items()]
    C += [dict(b, fill=f, feats=g, tag=f"확인_{f}_{g or '없음'}") for f, g in CONFIRM]
    run(C, "S3_columns_outlier", t4.SEEDS, t4.MODELS)


def S3b():
    b = dict(fill=BEST[0], feats="", flag=True, imp="median")
    run([dict(b, cols=ALL, tag="없음")] + [dict(b, cols=minus(c), tag=c) for c in ALL], "S3b_leave_one_out", t4.SEEDS[:3], fast_models())


BEST = ("ACD", "")                       # S1 결과: 함정 제한을 둔 최대 채우기. 성능 손해가 없었다
CONFIRM = [("-", ""), ("C", ""), ("C", "C"), ("ACD", "C"), ("ACD", "AC"), ("ACD", "ABCD"), ("A위험CD", "AC"), ("A무제한CD", "")]
IMB = {
    "M0_기준(중앙값만)": dict(fill="-", feats="", flag=False, out="none"),
    "M1_ACD채우기+플래그": dict(fill="ACD", feats="", flag=True),
    "M2_M1+C파생열": dict(fill="ACD", feats="C", flag=True),
    "M3_M1+경보해석12열": dict(fill="ACD", feats="", flag=True, cols=COLSETS["K2_경보해석12"]),
}

RULES = ("0.5", "F1최대", "Recall80", "Precision30", "규모별R80")


def pick(y, p, rule):
    pr, rc, th = precision_recall_curve(y, p); pr, rc = pr[:-1], rc[:-1]
    if rule == "F1최대": return th[(2 * pr * rc / np.maximum(pr + rc, 1e-12)).argmax()]
    if rule == "Recall80": return th[rc >= .80].max()
    ok = pr >= .30                                   # Precision 0.30 이상을 지키는 가장 낮은 임계값
    return th[ok].min() if ok.any() else .5


def imb_job(tag, c, method, ratio, name, seed, k, tr, va, X, y):
    est = fast_models()[name]
    size = X.LNTA.fillna(X.LNTA.median()).to_numpy()
    def fp(a, b):
        P = Prep(**c).fit(X.iloc[a]); A, B, ya = P.transform(X.iloc[a]), P.transform(X.iloc[b]), y.iloc[a]; m = clone(est)
        if name == "LogisticRegression":
            s = StandardScaler().set_output(transform="pandas").fit(A); A, B = s.transform(A), s.transform(B)
        if method == "under": A, ya = t4.RandomUnderSampler(sampling_strategy=t4.RATIOS[ratio], random_state=42).fit_resample(A, ya)
        elif method == "smote": A, ya = t4.smote_mixed(A, ya, t4.RATIOS[ratio])
        elif method == "class_weight":
            w = t4.RATIOS[ratio] * (ya == 0).sum() / (ya == 1).sum()
            m.set_params(**({"scale_pos_weight": w} if name == "XGBoost" else {"class_weight": {0: 1, 1: w}}))
        return m.fit(A, ya).predict_proba(B)[:, 1]
    p, yb, ya = fp(tr, va), y.iloc[va].to_numpy(), y.iloc[tr].to_numpy()
    inner = np.zeros(len(tr))
    for a, b in StratifiedKFold(3, shuffle=True, random_state=42).split(tr, ya): inner[b] = fp(tr[a], tr[b])
    cut = np.median(size[tr]); big_a, big_b = size[tr] >= cut, size[va] >= cut
    out = []
    for r in RULES:
        t = np.full(len(va), .5 if r == "0.5" else 0.)
        if r == "규모별R80": t[big_b], t[~big_b] = pick(ya[big_a], inner[big_a], "Recall80"), pick(ya[~big_a], inner[~big_a], "Recall80")
        elif r != "0.5": t[:] = pick(ya, inner, r)
        h = p >= t; tp, fpn, fn = (h & (yb == 1)).sum(), (h & (yb == 0)).sum(), (~h & (yb == 1)).sum(); rec, pre = tp / (tp + fn), tp / max(tp + fpn, 1)
        out.append(dict(tag=tag, method=method, ratio=ratio, model=name, seed=seed, fold=k, rule=r, pr_auc=average_precision_score(yb, p), roc_auc=roc_auc_score(yb, p),
                        brier=brier_score_loss(yb, p), recall=rec, precision=pre, f1=2 * rec * pre / max(rec + pre, 1e-12), alerts=h.mean(), TP=tp, FP=fpn, FN=fn,
                        recall_big=h[big_b & (yb == 1)].mean(), recall_small=h[~big_b & (yb == 1)].mean(), prec_big=yb[big_b & h].mean() if (big_b & h).any() else np.nan,
                        prec_small=yb[~big_b & h].mean() if (~big_b & h).any() else np.nan))
    return out


def S4():
    X, y = t4.load(); t0 = time.time()
    M = [("none", "-")] + [(m, r) for m in ("class_weight", "under", "smote") for r in t4.RATIOS]
    J = [(n, c, m, r, e, s, k, tr, va) for s in t4.SEEDS[:3] for k, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=s).split(X, y))
         for n, c in IMB.items() for m, r in M for e in ("RandomForest", "XGBoost", "LogisticRegression")]
    R = Parallel(n_jobs=JOBS, batch_size=1)(delayed(imb_job)(*j, X, y) for j in J)
    pd.DataFrame([r for x in R for r in x]).to_csv(OUT / "S4_imbalance.csv", index=False, encoding="utf-8-sig"); print("S4", len(J), f"{time.time()-t0:.0f}s")


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
