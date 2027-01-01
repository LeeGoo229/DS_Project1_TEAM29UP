"""
[리더 · 2027-01-01 · v1.0] 01/04 회의 결정용 추가 관점 (WBS 3.11 / 4.1 / 4.2)

python <이 파일> oof <데이터 이름 쉼표 목록>   후보별 검증 확률 저장 (5시드 x 5폴드 + 학습 폴드 안 3분할 확률)
python <이 파일> limit | group | tune | explain | flag_effect  역산 제한값 / 비슷한 행 묶기 / 튜닝 여력 / 설명력
python <이 파일> views | kpi_alt | baseline     저장한 확률로 비용·업무량·KPI 통과 확률·규모·안정성 계산 / KPI 안 비교 / Baseline
모든 값은 공식 Train(6,623행)의 교차검증 결과다. Test는 열지 않는다.
"""
import importlib.util, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve
from sklearn.model_selection import ParameterSampler, StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

_s = importlib.util.spec_from_file_location("study05", Path(__file__).with_name("2027-01-01_05_fill_rowdrop_study.py"))
t5 = importlib.util.module_from_spec(_s); sys.modules["study05"] = t5; _s.loader.exec_module(t5)
t5.cloudpickle.register_pickle_by_value(t5)
t4, JOBS = t5.t4, t5.JOBS
OUT = t5.OUT.parent / "06_decision_results"
K2 = t5.COLSETS["K2_경보해석12"]
DATA = {
    "D0_중앙값만": dict(fill="-", flag=False, out="none"),
    "D1_플래그23열": dict(fill="-", flag=True),
    "D2_역산+플래그23열": dict(fill="ACD", flag=True),
    "D3_플래그12열": dict(fill="-", flag=True, cols=K2),
    "D4_역산+플래그12열": dict(fill="ACD", flag=True, cols=K2),
}
CAND = {"RF_처리없음": ("RandomForest", "none", "-"), "RF_가중치1:3": ("RandomForest", "class_weight", "1:3"), "RF_SMOTE1:2": ("RandomForest", "smote", "1:2"),
        "XGB_처리없음": ("XGBoost", "none", "-"), "XGB_언더1:3": ("XGBoost", "under", "1:3"),
        "LR_처리없음": ("LogisticRegression", "none", "-"), "LR_가중치1:3": ("LogisticRegression", "class_weight", "1:3")}


# tune 단계(중첩 CV)에서 바깥 폴드 10개 중 4개가 고른 설정. 1:3 가중치를 준 경우도 함께 본다
XGB7 = dict(n_estimators=600, learning_rate=.02, max_depth=5, min_child_weight=3, subsample=.6, colsample_bytree=1, reg_lambda=5)
TUNED = {"XGB튜닝_처리없음": ("XGBoost", "none", "-"), "XGB튜닝_가중치1:3": ("XGBoost", "class_weight", "1:3")}


def fit_predict(prep, cand, X, y, a, b, params=None):
    name, method, ratio = {**CAND, **TUNED}[cand]
    if cand in TUNED: params = XGB7
    P = t5.Prep(**prep).fit(X.iloc[a]); A, B, ya = P.transform(X.iloc[a]), P.transform(X.iloc[b]), y.iloc[a]
    m = clone(t4.MODELS[name]).set_params(**(params or {}))
    if "n_jobs" in m.get_params(): m.set_params(n_jobs=1)
    if name == "LogisticRegression":
        s = StandardScaler().set_output(transform="pandas").fit(A); A, B = s.transform(A), s.transform(B)
    if method == "under": A, ya = t4.RandomUnderSampler(sampling_strategy=t4.RATIOS[ratio], random_state=42).fit_resample(A, ya)
    elif method == "smote": A, ya = t4.smote_mixed(A, ya, t4.RATIOS[ratio])
    elif method == "class_weight":
        w = t4.RATIOS[ratio] * (ya == 0).sum() / (ya == 1).sum()
        m.set_params(**({"scale_pos_weight": w} if name == "XGBoost" else {"class_weight": {0: 1, 1: w}}))
    return m.fit(A, ya).predict_proba(B)[:, 1]


def folds(y, s): return list(StratifiedKFold(5, shuffle=True, random_state=s).split(np.zeros(len(y)), y))
def inner(y, tr): return list(StratifiedKFold(3, shuffle=True, random_state=42).split(tr, y.iloc[tr]))


def oof(names, tuned=""):
    """tuned="T"이면 튜닝한 XGBoost 2종만 계산해 oof_<데이터>T.npz로 저장."""
    cands = TUNED if tuned else CAND
    X, y = t4.load(); OUT.mkdir(exist_ok=True)
    for d in names.split(","):
        d = next(k for k in DATA if k.startswith(d)); t0 = time.time(); J = []
        for c in cands:
            for s in t4.SEEDS:
                for k, (tr, va) in enumerate(folds(y, s)):
                    J.append(((c, s, k, -1), tr, va))
                    J += [((c, s, k, i), tr[a], tr[b]) for i, (a, b) in enumerate(inner(y, tr))]
        R = Parallel(n_jobs=JOBS, batch_size=1)(delayed(fit_predict)(DATA[d], j[0][0], X, y, j[1], j[2]) for j in J)
        o = {c: np.full((5, 6623), np.nan) for c in cands}; n = {c: np.full((5, 5, 6623), np.nan) for c in cands}
        for ((c, s, k, i), _, b), p in zip(J, R):
            (o[c][t4.SEEDS.index(s)] if i < 0 else n[c][t4.SEEDS.index(s), k])[b] = p
        np.savez_compressed(OUT / f"oof_{d[:2]}{tuned}.npz", **{f"o|{c}": v for c, v in o.items()}, **{f"n|{c}": v for c, v in n.items()})
        print(d, len(J), f"{time.time()-t0:.0f}s", flush=True)


def fill_limit(X, lim):
    """역산 A의 제한값(유형순자산/총자산 하한)만 바꾼 ACD 채우기."""
    d = t5.fill(X, "CD"); lo = X.LNTA.where(X.LNTA > t5.FLOOR)
    k = (np.exp(X.LNTC) + X.CRP) / np.exp(lo); k = k.where(k.between(lim, 1))
    for c, v in (("TOLTNW", 1 / k - 1), ("PATNW", d.PATTA / k), ("RNW", X.RTA / k)):
        d.loc[:, c] = d[c].fillna(v.replace([np.inf, -np.inf], np.nan))
    return d


def limit():
    X, y = t4.load(); J, rows = [], []
    L = {f"{l:.0%}": fill_limit(X, l) for l in (.01, .05, .10, .20)}        # 같은 행 값만 쓰므로 미리 채워도 누수가 없다
    assert L["5%"].equals(t5.fill(X, "ACD"))
    for l, d in L.items():
        new = d.notna() & X.isna()
        rows.append(dict(제한=l, 채운셀=int(new.sum().sum()), TOLTNW최대=d.TOLTNW[new.TOLTNW].max(), TOLTNW99=d.TOLTNW[new.TOLTNW].quantile(.99), RNW최소=d.RNW[new.RNW].min()))
    fl = X.isna()
    def one(l, c, s, k, tr, va):
        d = L[l].copy(); keep = [q for q in X if fl.iloc[tr][q].mean() > .02]
        for q in fl.iloc[tr][keep].T.drop_duplicates().index: d[q + "_isna"] = fl[q].astype(float)
        p = fit_predict(dict(fill="-", flag=False), c, d, y, tr, va)
        return dict(제한=l, 모델=c, seed=s, fold=k, pr_auc=average_precision_score(y.iloc[va], p))
    R = Parallel(n_jobs=JOBS, batch_size=1)(delayed(one)(l, c, s, k, tr, va) for l in L for c in ("LR_처리없음", "RF_처리없음", "XGB_처리없음")
                                            for s in t4.SEEDS for k, (tr, va) in enumerate(folds(y, s)))
    pd.DataFrame(rows).merge(pd.DataFrame(R), on="제한").to_csv(OUT / "limit.csv", index=False, encoding="utf-8-sig")


def group():
    """자본 규모(LNTC)와 누적이익 비율(CRP)이 모두 같은 행을 같은 폴드로 묶었을 때의 점수."""
    X, y = t4.load(); g = X.groupby(["LNTC", "CRP"], dropna=False).ngroup()
    print("묶인 행", int(g.duplicated(keep=False).sum()), "묶음", int(g[g.duplicated(keep=False)].nunique()))
    def one(kind, c, s, k, tr, va):
        p = fit_predict(DATA["D4_역산+플래그12열"], c, X, y, tr, va)
        return dict(방식=kind, 모델=c, seed=s, fold=k, pr_auc=average_precision_score(y.iloc[va], p))
    J = [(kind, c, s, k, tr, va) for c in ("RF_처리없음", "RF_가중치1:3", "XGB_처리없음", "LR_가중치1:3") for s in t4.SEEDS for kind, sp in
         (("일반", folds(y, s)), ("묶음", list(StratifiedGroupKFold(5, shuffle=True, random_state=s).split(X, y, g)))) for k, (tr, va) in enumerate(sp)]
    pd.DataFrame(Parallel(n_jobs=JOBS, batch_size=1)(delayed(one)(*j) for j in J)).to_csv(OUT / "group.csv", index=False, encoding="utf-8-sig")


SPACE = {"RF_가중치1:3": dict(max_depth=[None, 8, 12, 16, 24], min_samples_leaf=[1, 2, 4, 8, 16], max_features=["sqrt", .3, .5, .8], max_samples=[None, .6, .8]),
         "XGB_처리없음": dict(n_estimators=[150, 300, 600], learning_rate=[.02, .04, .08, .15], max_depth=[3, 4, 5, 6, 8], min_child_weight=[1, 3, 8, 15],
                           subsample=[.6, .8, 1], colsample_bytree=[.4, .6, .8, 1], reg_lambda=[1, 5, 15])}


def tune():
    """중첩 CV: 학습 폴드 안 3분할로 24개 설정 중 하나를 고르고 바깥 폴드에서 기본값과 비교 (시드 42, 1)."""
    X, y = t4.load(); t0 = time.time(); prep = DATA["D4_역산+플래그12열"]
    P = {c: [{}] + list(ParameterSampler(sp, 24, random_state=0)) for c, sp in SPACE.items()}
    F = [(s, k, tr, va) for s in (42, 1) for k, (tr, va) in enumerate(folds(y, s))]
    J = [(c, i, s, k, j, tr[a], tr[b]) for c in P for s, k, tr, va in F for j, (a, b) in enumerate(inner(y, tr)) for i in range(25)]
    J += [(c, i, s, k, -1, tr, va) for c in P for s, k, tr, va in F for i in range(25)]
    f = lambda c, i, s, k, j, a, b: dict(모델=c, 설정=i, seed=s, fold=k, inner=j, pr_auc=average_precision_score(y.iloc[b], fit_predict(prep, c, X, y, a, b, P[c][i])), 값=str(P[c][i]))
    pd.DataFrame(Parallel(n_jobs=JOBS, batch_size=1)(delayed(f)(*q) for q in J)).to_csv(OUT / "tune.csv", index=False, encoding="utf-8-sig")
    print("tune", len(J), f"{time.time()-t0:.0f}s")


def explain():
    """열(결측 표시 포함)을 함께 섞었을 때 검증 PR-AUC 감소량과, 값이 하위 25% → 상위 25%일 때의 예측 변화 (튜닝한 XGBoost)."""
    X, y = t4.load()
    def one(s, k, tr, va):
        P = t5.Prep(**DATA["D4_역산+플래그12열"]).fit(X.iloc[tr]); A, B, yb = P.transform(X.iloc[tr]), P.transform(X.iloc[va]), y.iloc[va]
        m = clone(t4.MODELS["XGBoost"]).set_params(n_jobs=1, **XGB7).fit(A, y.iloc[tr]); base = average_precision_score(yb, m.predict_proba(B)[:, 1]); out = []
        for c in K2:
            cs = [q for q in B if q.replace("_isna", "") == c]; d = []
            for r in range(5):
                Z = B.copy(); Z[cs] = B[cs].to_numpy()[np.random.default_rng(r).permutation(len(B))]; d.append(base - average_precision_score(yb, m.predict_proba(Z)[:, 1]))
            lo, hi = B.copy(), B.copy(); lo[c], hi[c] = .25, .75
            out.append(dict(변수=c, seed=s, fold=k, 감소=np.mean(d), 방향=(m.predict_proba(hi)[:, 1] - m.predict_proba(lo)[:, 1]).mean()))
        return out
    R = Parallel(n_jobs=JOBS, batch_size=1)(delayed(one)(s, k, tr, va) for s in t4.SEEDS[:3] for k, (tr, va) in enumerate(folds(y, s)))
    pd.DataFrame([r for q in R for r in q]).to_csv(OUT / "explain.csv", index=False, encoding="utf-8-sig")


def load_all():
    """저장한 확률 + 확률 평균 앙상블 2종. 반환: {(데이터, 후보): (바깥 5x6623, 안쪽 5x5x6623)}"""
    A = {}
    for d in DATA:
        z = np.load(OUT / f"oof_{d[:2]}.npz")
        for c in CAND: A[d, c] = z[f"o|{c}"], z[f"n|{c}"]
        for n, m in (("평균_RF+XGB", ("RF", "XGB")), ("평균_RF+XGB+LR", ("RF", "XGB", "LR"))):
            A[d, n] = tuple(np.mean([z[f"{q}|{x}_처리없음"] for x in m], axis=0) for q in "on")
        if (OUT / f"oof_{d[:2]}T.npz").exists():
            zt = np.load(OUT / f"oof_{d[:2]}T.npz")
            for c in TUNED: A[d, c] = zt[f"o|{c}"], zt[f"n|{c}"]
            A[d, "평균_RF+XGB튜닝"] = tuple((z[f"{q}|RF_처리없음"] + zt[f"{q}|XGB튜닝_처리없음"]) / 2 for q in "on")
    return A


def kpi(y, h):
    tp, fp, fn = (h & (y == 1)).sum(), (h & (y == 0)).sum(), (~h & (y == 1)).sum(); r, p = tp / (tp + fn), tp / max(tp + fp, 1)
    return dict(recall=r, precision=p, f1=2 * tp / (2 * tp + fp + fn), alerts=h.mean(), FN=int(fn), FP=int(fp))


def views():
    X, y = t4.load(); y = y.to_numpy(); A = load_all(); rng = np.random.default_rng(0)
    S = range(5); F = {s: folds(pd.Series(y), t4.SEEDS[s]) for s in S}; big = X.LNTA.fillna(X.LNTA.median()).to_numpy()
    def th(rule, yy, p):
        pr, rc, t = precision_recall_curve(yy, p); pr, rc = pr[:-1], rc[:-1]; kind, v = rule
        if kind == "F1": return t[(2 * pr * rc / np.maximum(pr + rc, 1e-12)).argmax()]
        if kind == "R": return t[rc >= v].max()
        if kind == "P": return t[pr >= v].min() if (pr >= v).any() else .5
        n1 = yy.sum(); tp = rc * n1; fp = tp / np.maximum(pr, 1e-12) - tp          # 비용: v*FN + FP 최소
        return t[(v * (n1 - tp) + fp).argmin()]
    RULES = [("P", v) for v in (.30, .31, .32, .33, .34, .36)] + [("R", v) for v in (.80, .82, .84, .86)] + [("F1", 0)] + [("비용", v) for v in (1, 3, 5, 7, 10, 15, 20, 30, 50)]
    def one(d, c):
        o, n = A[d, c]; rk, rc_, cap, cal = [], [], [], []
        ap = [[average_precision_score(y[va], o[s][va]) for _, va in F[s]] for s in S]
        for rule in RULES:
            H = np.zeros((5, len(y)), bool); sim = []; rg = np.random.default_rng(0)
            for s in S:
                for k, (tr, va) in enumerate(F[s]):
                    t = th(rule, y[tr], n[s, k][tr]); H[s][va] = o[s][va] >= t
                    a = o[s] >= t; tp = rg.binomial(166, a[y == 1].mean(), 400); fp = rg.binomial(1490, a[y == 0].mean(), 400)   # Test 크기(1,656행·부도 166) 모의
                    sim.append(np.c_[tp / 166, tp / np.maximum(tp + fp, 1)])
            sim = np.vstack(sim); K = pd.DataFrame([kpi(y, H[s]) for s in S]).mean(); fl = H.sum(0)
            rk.append(dict(데이터=d, 후보=c, 규칙=rule[0], 값=rule[1], pr_auc=np.mean(ap), **K, 둘다통과확률=((sim[:, 0] >= .8) & (sim[:, 1] >= .3)).mean(),
                           R통과확률=(sim[:, 0] >= .8).mean(), P통과확률=(sim[:, 1] >= .3).mean(), R하한=np.quantile(sim[:, 0], .05), P하한=np.quantile(sim[:, 1], .05),
                           판정바뀜=((fl > 0) & (fl < 5)).mean(), 규모큰recall=np.mean([H[s][(y == 1) & (big >= np.median(big))].mean() for s in S]),
                           규모작은recall=np.mean([H[s][(y == 1) & (big < np.median(big))].mean() for s in S])))
        for q in (.05, .10, .15, .20, .25, .30, .35, .40):
            v = []
            for s in S:
                for _, va in F[s]:
                    i = va[np.argsort(-o[s][va], kind="stable")[:round(q * len(va))]]; v.append((y[i].sum() / y[va].sum(), y[i].mean()))
            cap.append(dict(데이터=d, 후보=c, 점검비율=q, 포착률=np.mean([a for a, _ in v]), 적중률=np.mean([b for _, b in v])))
        for lo, hi in ((0, .05), (.05, .1), (.1, .2), (.2, .3), (.3, .5), (.5, 1.01)):
            m = (o >= lo) & (o < hi); cal.append(dict(데이터=d, 후보=c, 구간=f"{lo:.0%}~{min(hi,1):.0%}", 기업수=m.sum() / 5, 평균예측=o[m].mean() if m.any() else np.nan,
                                                   실제부도율=np.broadcast_to(y, o.shape)[m].mean() if m.any() else np.nan, brier=np.mean([brier_score_loss(y, o[s]) for s in S])))
        return rk, cap, cal, [dict(데이터=d, 후보=c, seed=s, fold=k, pr_auc=ap[s][k]) for s in S for k in range(5)]
    R = Parallel(n_jobs=min(JOBS, 15), max_nbytes="1M")(delayed(one)(*q) for q in A)
    for i, f in enumerate(("v_rules", "v_capacity", "v_calibration", "v_prauc")):
        pd.DataFrame([r for q in R for r in q[i]]).to_csv(OUT / f"{f}.csv", index=False, encoding="utf-8-sig")
    # 규모별 임계값: 큰 기업 규칙 x 작은 기업 규칙
    out = []
    for d in ("D2_역산+플래그23열", "D4_역산+플래그12열"):
        for c in ("RF_처리없음", "RF_가중치1:3", "XGB_처리없음", "XGB튜닝_처리없음"):
            o, n = A[d, c]
            for nb, ns in [(("P", .30), None)] + [(b, sm) for b in (("P", .30), ("R", .80), ("R", .85)) for sm in (("R", .50), ("R", .60), ("R", .70), ("R", .80), ("P", .15), ("P", .20))]:
                v = []
                for s in S:
                    h = np.zeros(len(y), bool); B = np.zeros(len(y), bool)
                    for k, (tr, va) in enumerate(F[s]):
                        cut = np.median(big[tr]); ba, bb = big[tr] >= cut, big[va] >= cut; p, q = n[s, k][tr], o[s][va]
                        if ns is None: t = np.full(len(va), th(nb, y[tr], p))
                        else: t = np.where(bb, th(nb, y[tr][ba], p[ba]), th(ns, y[tr][~ba], p[~ba]))
                        h[va] = q >= t; B[va] = bb
                    a, b = kpi(y[B], h[B]), kpi(y[~B], h[~B]); v.append({**kpi(y, h), **{f"큰_{i}": j for i, j in a.items()}, **{f"작은_{i}": j for i, j in b.items()}})
                out.append(dict(데이터=d, 후보=c, 큰규칙=f"{nb[0]}{nb[1]}", 작은규칙="공통" if ns is None else f"{ns[0]}{ns[1]}", **pd.DataFrame(v).mean()))
    pd.DataFrame(out).to_csv(OUT / "v_size.csv", index=False, encoding="utf-8-sig")


def kpi_alt():
    """KPI 안(Recall, Precision)마다 Test 한 번에서 둘 다 통과할 확률. 내부 Precision 목표를 바꿔 가장 높은 값을 적는다."""
    X, y = t4.load(); y = y.to_numpy(); A = load_all(); rows = []
    K = [(.80, .30), (.75, .30), (.70, .30), (.80, .25), (.75, .25), (.70, .35), (.85, .25)]
    for d, c in [("D4_역산+플래그12열", "RF_가중치1:3"), ("D4_역산+플래그12열", "평균_RF+XGB+LR"), ("D4_역산+플래그12열", "XGB_처리없음"), ("D0_중앙값만", "XGB_처리없음"),
                 ("D4_역산+플래그12열", "XGB튜닝_처리없음"), ("D4_역산+플래그12열", "XGB튜닝_가중치1:3"), ("D2_역산+플래그23열", "XGB튜닝_처리없음")]:
        o, n = A[d, c]
        for v in np.arange(.24, .43, .01):
            rg = np.random.default_rng(0); sim = []
            for s in range(5):
                for k, (tr, va) in enumerate(folds(pd.Series(y), t4.SEEDS[s])):
                    pr, _, t = precision_recall_curve(y[tr], n[s, k][tr]); a = o[s] >= t[pr[:-1] >= v].min()
                    tp, fp = rg.binomial(166, a[y == 1].mean(), 2000), rg.binomial(1490, a[y == 0].mean(), 2000); sim.append(np.c_[tp / 166, tp / (tp + fp)])
            sim = np.vstack(sim)
            rows += [dict(데이터=d, 후보=c, 내부목표=round(v, 2), KPI_R=r, KPI_P=p, 통과확률=((sim[:, 0] >= r) & (sim[:, 1] >= p)).mean(), R=sim[:, 0].mean(), P=sim[:, 1].mean(),
                          R05=np.quantile(sim[:, 0], .05), R95=np.quantile(sim[:, 0], .95), P05=np.quantile(sim[:, 1], .05), P95=np.quantile(sim[:, 1], .95)) for r, p in K]
    pd.DataFrame(rows).to_csv(OUT / "kpi_alt.csv", index=False, encoding="utf-8-sig")


def baseline():
    """공식 분할·시드 42·임계값 0.5에서 Baseline 4종과 Dummy. 불균형 처리 없음."""
    X, y = t4.load(); CAND["DT_처리없음"] = ("DecisionTree", "none", "-"); rows = []
    def one(d, c, tr, va): return fit_predict(DATA[d], c, X, y, tr, va)
    J = [(d, c, tr, va) for d in DATA for c in ("LR_처리없음", "DT_처리없음", "RF_처리없음", "XGB_처리없음") for tr, va in folds(y, 42)]
    R = Parallel(n_jobs=JOBS, batch_size=1)(delayed(one)(*j) for j in J); yy = y.to_numpy()
    for i in range(0, len(J), 5):
        p = np.zeros(len(y)); ap = []
        for (_, _, _, va), q in zip(J[i:i + 5], R[i:i + 5]): p[va] = q; ap.append(average_precision_score(yy[va], q))
        rows.append(dict(데이터=J[i][0], 모델=J[i][1][:-5], pr_auc=np.mean(ap), **kpi(yy, p >= .5)))
    rows.append(dict(데이터="공통", 모델="Dummy", pr_auc=yy.mean(), **kpi(yy, np.zeros(len(y), bool))))
    pd.DataFrame(rows).to_csv(OUT / "baseline.csv", index=False, encoding="utf-8-sig"); print(pd.DataFrame(rows).round(4).to_string())


def flag_effect():
    """순위 변환을 똑같이 적용하고 결측 표시 유무만 바꾼 비교(25폴드)."""
    X, y = t4.load(); C = {"표시없음": dict(fill="-", flag=False), "표시있음": dict(fill="-", flag=True)}
    def one(t, c, s, k, tr, va): return dict(조건=t, 모델=c, seed=s, fold=k, pr_auc=average_precision_score(y.iloc[va], fit_predict(C[t], c, X, y, tr, va)))
    J = [(t, c, s, k, tr, va) for t in C for c in ("LR_처리없음", "RF_처리없음", "XGB튜닝_처리없음") for s in t4.SEEDS for k, (tr, va) in enumerate(folds(y, s))]
    pd.DataFrame(Parallel(n_jobs=JOBS, batch_size=1)(delayed(one)(*j) for j in J)).to_csv(OUT / "flag_effect.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True); globals()[sys.argv[1]](*sys.argv[2:])
