"""[리더 · 2027-01-01 · v1.0] 역산의 점수 차이가 작은 이유 점검 (WBS 3.1)

질문 1. 역산으로 채운 칸은 어디이고, 어떤 값으로 채워지나?        -> 채운칸.csv
질문 2. 역산의 재료가 되는 변수가 모델에 이미 있어서 차이가 작은가? -> 점수차이.csv
        같은 폴드에서 역산만 넣고 뺀다. 변수 23개(재료 있음) / 12개(QUICK, PATTA 등 재료 일부 없음) / 12개에서 빈칸 표시도 뺌
질문 3. 전체 평균에 묻힌 것인가? 역산으로 채운 기업만 따로 점수를 낸다.

공식 Train만 사용. 층화 5폴드 x 시드 5개 = 25번. 전처리와 모델은 ../01_팀공통/team_pipeline.py를 그대로 쓴다.
실행: python <이 파일>   (약 1분)
"""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "01_팀공통"))
import numpy as np, pandas as pd
import team_pipeline as tp
from joblib import Parallel, delayed
from scipy import stats
from sklearn.base import clone
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

OUT = HERE / "07_역산효과_results"
SETS = {"변수 23개 + 빈칸 표시": dict(flag=True), "변수 12개 + 빈칸 표시": dict(flag=True, cols=tp.CORE12), "변수 12개, 표시 없음": dict(cols=tp.CORE12)}
SEEDS, NAMES = (42, 1, 2, 3, 4), ("LogisticRegression", "RandomForest", "XGBoost")


def one(kw, back, name, tr, va, X, y):
    P = tp.Prep(back=back, rank=True, **kw).fit(X.iloc[tr]); A, B = P.transform(X.iloc[tr]), P.transform(X.iloc[va])
    if name == "LogisticRegression": s = StandardScaler().fit(A); A, B = s.transform(A), s.transform(B)
    return clone(tp.MODELS[name]).fit(A, y.iloc[tr]).predict_proba(B)[:, 1]


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True); X, y = tp.load_train(); yy = y.to_numpy(); F = tp.fix_logic(X); B = tp.back_fill(F); new = B.notna() & F.isna()
    rows = []
    for c in X:
        if new[c].any():
            rest = F[c].isna() & ~new[c]
            rows.append(dict(변수=c, 빈칸=int(F[c].isna().sum()), 역산으로_채움=int(new[c].sum()), 그중_0=int((B[c][new[c]] == 0).sum()), 채운칸_부도율=yy[new[c]].mean(), 남은빈칸_부도율=yy[rest].mean(), 전체중앙값=F[c].median()))
    T = pd.DataFrame(rows).sort_values("역산으로_채움", ascending=False); T.to_csv(OUT / "채운칸.csv", index=False, encoding="utf-8-sig")
    print(f"전체 빈칸 {int(F.isna().sum().sum()):,} 중 {int(new.sum().sum()):,}칸({new.sum().sum() / F.isna().sum().sum():.1%}) 채움, 기업 {int(new.any(axis=1).sum()):,}곳"); print(T.round(3).to_string(index=False))
    jobs = [(s, b, m, k, tr, va) for s in SETS for m in NAMES for b in (False, True) for k, (tr, va) in ((f"{q}-{i}", f) for q in SEEDS for i, f in enumerate(tp.folds(y, q)))]
    R = dict(zip([j[:4] for j in jobs], Parallel(n_jobs=tp.N_JOBS)(delayed(one)(SETS[s], b, m, tr, va, X, y) for s, b, m, _, tr, va in jobs)))
    V = {j[3]: j[5] for j in jobs}; who = {"전체 기업": np.ones(len(y), bool), "역산으로 채운 기업": new[tp.CORE12].any(axis=1).to_numpy()}
    out = []
    for s in SETS:
        w = {**who, "역산으로 채운 기업": (new if "23" in s else new[tp.CORE12]).any(axis=1).to_numpy()}
        for m in NAMES:
            for g, mask in w.items():
                a = np.array([[average_precision_score(yy[v][mask[v]], R[s, b, m, k][mask[v]]) for b in (False, True)] for k, v in V.items()]); d = a[:, 1] - a[:, 0]
                p = 2 * stats.t.sf(abs(d.mean() / (d.std(ddof=1) * np.sqrt(1 / len(d) + .25))), len(d) - 1)
                out.append(dict(조건=s, 모델=m, 평가대상=g, 기업수=int(mask.sum()), 부도수=int(yy[mask].sum()), 역산없음=a[:, 0].mean(), 역산=a[:, 1].mean(), 차이=d.mean(), 오른폴드=f"{(d > 0).sum()}/{len(d)}", p=p))
    D = pd.DataFrame(out); o = D.p.sort_values().index; D.loc[o, "p_보정"] = np.minimum(np.maximum.accumulate(D.p[o] * np.arange(len(o), 0, -1)), 1)
    D.to_csv(OUT / "점수차이.csv", index=False, encoding="utf-8-sig"); print(D.round(4).to_string(index=False))
