"""[리더 · 2027-01-01 · v1.0 제안] 결과 통합·분석: 기준선 → 전처리 → 불균형 → 튜닝 → Test를 한 번에 본다

team_pipeline.py가 저장한 결과만 읽는다. 아직 결과가 없는 단계는 건너뛴다. Test는 final()이 저장한 결과 파일만 읽고 새로 평가하지 않는다.
저장 위치: results/05_Charts/통합분석/
"""
import json
from datetime import datetime

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.metrics import average_precision_score, precision_recall_curve

import team_pipeline as tp

cfg = tp.cfg
REAL = [m for m in tp.MODELS if m != "Dummy"]
STAGES = ["중앙값만", "전처리", "불균형", "튜닝"]


def _out():
    d = tp.find_shared() / "results" / "05_Charts" / "통합분석"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _keep(obj, name):
    """표는 CSV, 그래프는 PNG로 저장한다."""
    f = _out() / f"{datetime.now():%Y-%m-%d}_{name}"
    if isinstance(obj, pd.DataFrame):
        obj.to_csv(f"{f}.csv", index=False, encoding="utf-8-sig")
    else:
        obj.savefig(f"{f}.png", dpi=150, bbox_inches="tight")


def load():
    """단계별 지표와 폴드 점수를 읽는다. 결과가 없는 단계는 빠진다."""
    R = {}
    for s in ("baseline", "불균형", "튜닝"):
        try:
            R[s] = tp._gather(s, "지표").drop_duplicates(["exp_id", "rule"]), tp._gather(s, "폴드점수").drop_duplicates(["exp_id", "seed", "fold"])
        except FileNotFoundError:
            print(f"  '{s}' 단계는 아직 결과가 없어 건너뜁니다.")
    if "baseline" not in R:
        raise FileNotFoundError("기준선 결과가 없습니다. 실행 노트북에서 STEP = 'baseline'을 먼저 실행하세요.")
    return R


def chosen(R):
    """모델마다 단계별로 어떤 실험을 대표로 볼지 정한다. 회의에서 정한 값(team_config)을 따르고, 없으면 '임시'로 표시한다."""
    rows, honest = [], tp._tuned_honest(R["튜닝"][1]).set_index("모델") if "튜닝" in R else None
    for m in REAL:
        k = tp.SHORT[m]
        rows += [(m, "중앙값만", "baseline", f"BASE-{k}-none-P1", ""), (m, "전처리", "baseline", f"BASE-{k}-none-{cfg.BASE_PREP}", "")]
        how, ratio = cfg.TUNE_WITH[m]
        tag = how if how == "none" else f"{how}-{ratio}"
        if "불균형" in R:
            rows.append((m, "불균형", "불균형", f"IMB-{k}-{tag}", ""))
        if honest is not None and f"TUN-{k}-{tag}" in honest.index:
            fixed = [e for e in cfg.CANDIDATES if e.startswith(f"TUN-{k}-")]
            rows.append((m, "튜닝", "튜닝", fixed[0] if fixed else honest.loc[f"TUN-{k}-{tag}", "자주 뽑힌 조합"], "" if fixed else "임시"))
    c = pd.DataFrame(rows, columns=["모델", "단계", "원본", "실험", "비고"])
    return c[[e in set(R[s][0].exp_id) for s, e in zip(c.원본, c.실험)]].reset_index(drop=True)


def journey(R, c):
    """단계가 바뀔 때마다 점수가 어떻게 움직였는지. 바로 앞 단계와 같은 폴드끼리 비교한다."""
    rows = []
    for m, g in c.groupby("모델", sort=False):
        prev = None
        for _, r in g.iterrows():
            t, f = R[r.원본]
            v = f[f.exp_id == r.실험].set_index(["seed", "fold"]).pr_auc.sort_index()
            a = t[t.exp_id == r.실험].set_index("rule")
            tried = f[f.exp_id.str.contains(f"-{tp.SHORT[m]}-")].groupby("exp_id").pr_auc.mean()
            q = a.loc["Precision"] if "Precision" in a.index else a.iloc[0]
            row = dict(모델=m, 단계=r.단계, 실험=r.실험, 비고=r.비고, PR_AUC=v.mean(), 시험한_최저=tried.min(), 시험한_최고=tried.max(), Recall_기준값05=a.loc["0.5", "recall"],
                       Recall_조정후=q.recall, Precision_조정후=q.precision, 놓친부도_조정후=int(q.fn), 헛걸음_조정후=int(q.fp))
            if prev is not None:
                d = v - prev
                n, sd = len(d), d.std(ddof=1)
                p = 2 * stats.t.sf(abs(d.mean() / (sd * np.sqrt(1 / n + .25))), n - 1) if sd > 1e-12 else 1.
                row.update(앞단계_대비=d.mean(), 오른폴드=f"{int((d > 1e-12).sum())}/{n}", p=p)
            rows.append(row)
            prev = v
    j = pd.DataFrame(rows)
    i = j.index[j.p.notna()]                                       # 비교를 여러 번 하므로 Holm 보정
    o = j.loc[i, "p"].sort_values().index
    j.loc[o, "p_보정"] = np.minimum(np.maximum.accumulate(j.p[o] * np.arange(len(o), 0, -1)), 1)
    up = j.앞단계_대비 > 0
    j["판단"] = np.select([j.p.isna(), j.앞단계_대비.abs() < 1e-9, (j.p_보정 < .05) & up, (j.p_보정 < .05) & ~up, (j.p < .05) & up, (j.p < .05) & ~up],
                        ["출발점", "앞 단계와 같음", "올랐다", "떨어졌다", "오르는 경향", "떨어지는 경향"], "차이 확인 안 됨")
    _keep(j, "통합_단계별변화")
    return j


def plot_journey(j):
    plt = tp._style()
    fig, ax = plt.subplots(2, len(REAL), figsize=(3.2 * len(REAL), 6), sharex=True, sharey="row", squeeze=False)
    have = [s for s in STAGES if s in set(j.단계)]
    for k, m in enumerate(REAL):
        g = j[j.모델 == m]
        x = [have.index(s) for s in g.단계]
        a, b = ax[0][k], ax[1][k]
        a.vlines(x, g.시험한_최저, g.시험한_최고, color="#c9c9c9", lw=7, label="그 단계에서 시험한 범위")
        a.plot(x, g.PR_AUC, "o-", color="#257de0", lw=2, ms=8, mec="white", label="대표 실험")
        for xi, v in zip(x, g.PR_AUC):
            a.annotate(f"{v:.3f}", (xi, v), xytext=(0, 9), textcoords="offset points", ha="center")
        a.set_title(m); a.margins(y=.2)
        b.axhline(cfg.TARGET_RECALL, color="#8a8a8a", ls="--", lw=1, label=f"목표 Recall {cfg.TARGET_RECALL:.2f}")
        b.plot(x, g.Recall_기준값05, "s-", color="#f2a600", lw=2, ms=7, mec="white", label="기준값 0.5")
        b.plot(x, g.Recall_조정후, "o-", color="#257de0", lw=2, ms=8, mec="white", label="기준값 조정 후")
        b.set_xticks(range(len(have)), have); b.set_xlim(-.45, len(have) - .55); b.set_ylim(0, 1)
    ax[0][0].set_ylabel("PR-AUC (15폴드 평균)"); ax[1][0].set_ylabel("Recall (시드 42)")
    for r, y in ((0, .945), (1, .03)):
        h, l = ax[r][0].get_legend_handles_labels()
        fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(.5, y))
    fig.suptitle("단계별로 점수가 어떻게 바뀌었나", y=.99); fig.tight_layout(rect=(0, .03, 1, .91))
    _keep(fig, "통합_단계별변화")
    return fig


def last(c):
    """모델마다 가장 마지막 단계의 대표 실험"""
    return c.groupby("모델", sort=False).tail(1)


def _matrix(a, tn, fp, fn, tp_, title):
    """행 = 실제, 열 = 예측. 색은 행 안에서의 비율, 글자는 기업 수와 비율"""
    M = np.array([[tn, fp], [fn, tp_]], float)
    P = M / M.sum(axis=1, keepdims=True)
    a.imshow(P, cmap="Blues", vmin=0, vmax=1.15); a.grid(False)
    for i, name in enumerate((("맞힌 정상", "헛걸음(FP)"), ("놓친 부도(FN)", "맞힌 부도"))):
        for k in (0, 1):
            a.text(k, i, f"{name[k]}\n{int(M[i, k]):,}곳\n{P[i, k]:.0%}", ha="center", va="center", color="white" if P[i, k] > .6 else tp.INK)
    a.set_xticks([0, 1], ["예측 정상", "예측 부도"]); a.set_yticks([0, 1], ["실제 정상", "실제 부도"]); a.set_title(title, fontsize=10)


def plot_confusion(R, c):
    """혼동행렬(0 정상, 1 부도). 위: 기준값 0.5, 아래: 기준값 조정 후"""
    plt = tp._style()
    L = last(c)
    fig, ax = plt.subplots(2, len(L), figsize=(3.3 * len(L), 6.4), squeeze=False)
    for k, (_, r) in enumerate(L.iterrows()):
        t = R[r.원본][0].query("exp_id == @r.실험").set_index("rule")
        for i, rule in enumerate(("0.5", "Precision")):
            q = t.loc[rule]
            _matrix(ax[i][k], q.tn, q.fp, q.fn, q.tp, f"{r.실험}\n기준값 {'0.5' if i == 0 else f'{q.threshold:.3f}'} · Recall {q.recall:.2f} · Precision {q.precision:.2f}")
    fig.suptitle(f"혼동행렬 (교차검증 시드 42). 위: 기준값 0.5, 아래: {tp.rules()['Precision']}", y=1.0); fig.tight_layout()
    _keep(fig, "통합_혼동행렬")
    return fig


def _drop(e, tr, va, X, y):
    """변수 하나(빈칸 표시 포함)를 섞었을 때 검증 폴드의 PR-AUC가 얼마나 떨어지나"""
    m = tp.fit_model(e, X.iloc[tr], y.iloc[tr])
    Z = m.named_steps["prep"].transform(X.iloc[va])
    yb, rest = y.iloc[va], [s for n, s in m.steps if n == "scale"]

    def ap(d):
        for s in rest:
            d = s.transform(d)
        return average_precision_score(yb, m.named_steps["model"].predict_proba(d)[:, 1])
    base, out = ap(Z), {}
    for v in dict.fromkeys(q.removesuffix("_빈칸") for q in Z):
        cols = [q for q in Z if q.removesuffix("_빈칸") == v]
        s = []
        for r in range(5):
            W = Z.copy(); W[cols] = Z[cols].to_numpy()[np.random.default_rng(r).permutation(len(Z))]; s.append(base - ap(W))
        out[v] = np.mean(s)
    return out


def importance(R, c):
    """변수 중요도. 모델끼리 같은 방법으로 비교하려고 '섞어 보기' 방식을 쓴다. Train 교차검증(시드 42)만 사용"""
    X, y = tp.load_train()
    L, jobs = last(c), []
    for _, r in L.iterrows():
        q = R[r.원본][0].query("exp_id == @r.실험").iloc[0]
        e = dict(model=q.model, prep=q.prep, imbalance=q.imbalance, ratio=q.ratio, params=json.loads(q.params))
        jobs += [(r.모델, r.실험, k, e, tr, va) for k, (tr, va) in enumerate(tp.folds(y))]
    D = Parallel(n_jobs=tp.N_JOBS)(delayed(_drop)(e, tr, va, X, y) for *_, e, tr, va in jobs)
    d = pd.DataFrame([dict(모델=m, 실험=x, 폴드=k, 변수=v, 감소=g) for (m, x, k, *_), o in zip(jobs, D) for v, g in o.items()])
    _keep(d, "통합_변수중요도")
    return d


def plot_importance(d, top=10):
    plt = tp._style()
    names = list(dict.fromkeys(d.모델))
    fig, ax = plt.subplots(1, len(names), figsize=(3.3 * len(names), 4), squeeze=False)
    for a, m in zip(ax[0], names):
        g = d[d.모델 == m]
        o = g.groupby("변수").감소.mean().sort_values(ascending=False).index[:top]
        a.barh(range(len(o)), [g[g.변수 == v].감소.mean() for v in o], height=.62, color="#257de0")
        for i, v in enumerate(o):
            a.plot(g[g.변수 == v].감소, [i] * g.폴드.nunique(), "o", ms=3.5, color=tp.INK, alpha=.45)
        a.axvline(0, color="#8a8a8a", lw=1); a.set_yticks(range(len(o)), o); a.invert_yaxis(); a.set_title(f"{m}\n{g.실험.iloc[0]}", fontsize=10); a.set_xlabel("섞었을 때 PR-AUC 감소")
    fig.suptitle("변수 중요도 (막대 = 평균, 점 = 폴드 5개)", y=1.0); fig.tight_layout()
    _keep(fig, "통합_변수중요도")
    return fig


def test_result():
    """final()이 저장한 Test 결과를 읽는다. 없으면 None"""
    d = tp.find_shared() / "results" / tp.STEPS["최종"] / "최종"
    f, g = sorted(d.glob("*_최종_Test평가_*.csv")), sorted(d.glob("*_최종_기업별예측.csv"))
    return (pd.read_csv(f[-1]), pd.read_csv(g[-1])) if f and g else None


def plot_test(T):
    """Test 1회 평가: 교차검증과의 차이, 혼동행렬, PR 곡선"""
    plt = tp._style()
    t, p = T
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(13.5, 4))
    x = np.arange(len(t))
    a.errorbar(x + .1, t["Test"], yerr=[t["Test"] - t["Test 95% 하한"], t["Test 95% 상한"] - t["Test"]], fmt="o", ms=9, color="#257de0", capsize=4, label="Test (95% 범위)")
    a.plot(x - .1, t["교차검증(Train)"], "D", ms=8, color="#8a8a8a", label="교차검증")
    a.set_xticks(x, t.지표); a.set_ylim(0, 1); a.set_title("교차검증과 Test 비교"); a.legend(frameon=False)
    q = t.iloc[0]
    _matrix(b, q.맞힌정상, q.헛걸음, q.놓친부도, q.맞힌부도, f"Test 혼동행렬 (기준값 {q.임계값:.3f})")
    pr, rc, _ = precision_recall_curve(p.실제, p.부도확률)
    c.plot(rc, pr, color="#8a8a8a", lw=1.5); c.fill_between([cfg.TARGET_RECALL, 1], cfg.TARGET_PRECISION, 1, color="#00b894", alpha=.12, lw=0)
    v = t.set_index("지표")["Test"]; c.plot(v.Recall, v.Precision, "o", ms=10, color="#257de0", mec="white")
    c.set_xlabel("Recall"); c.set_ylabel("Precision"); c.set_title("Test PR 곡선 (초록 = 목표)"); fig.tight_layout()
    _keep(fig, "통합_Test결과")
    return fig


def draft(j, d=None, T=None):
    """숫자에서 바로 말할 수 있는 내용만 적은 분석 초안. 해석과 결론은 사람이 고쳐 쓴다."""
    out = ["### 분석 초안 (자동 작성, 사람이 확인하고 고칩니다)"]
    for s, title in (("전처리", "전처리"), ("불균형", "불균형 처리"), ("튜닝", "튜닝")):
        g = j[j.단계 == s]
        if len(g):
            out.append(f"\n**{title}** (바로 앞 단계 대비 PR-AUC)")
            for r in g.itertuples():
                out.append(f"- {r.모델}: {r.판단}" if r.판단 == "앞 단계와 같음" else f"- {r.모델}: {r.앞단계_대비:+.3f}, 오른 폴드 {r.오른폴드} → {r.판단}" + (" (임시 후보)" if r.비고 else ""))
    e = j.groupby("모델", sort=False).tail(1)
    ok = e[(e.Recall_조정후 >= cfg.TARGET_RECALL) & (e.Precision_조정후 >= cfg.TARGET_PRECISION)]
    out.append(f"\n**목표** (Recall {cfg.TARGET_RECALL:.2f}, Precision {cfg.TARGET_PRECISION:.2f}, 교차검증 시드 42)")
    out += [f"- {r.모델}: Recall {r.Recall_기준값05:.2f} → 기준값 조정 후 {r.Recall_조정후:.2f}, Precision {r.Precision_조정후:.2f}. 놓친 부도 {r.놓친부도_조정후}곳, 헛걸음 {r.헛걸음_조정후:,}곳" for r in e.itertuples()]
    out.append(f"- 둘 다 넘은 모델: {', '.join(ok.모델) if len(ok) else '없음'}")
    if d is not None:
        r = d.groupby(["모델", "변수"]).감소.mean().groupby("모델").rank(ascending=False).unstack("모델")
        both = r.index[(r <= 5).sum(axis=1) >= max(2, r.shape[1] - 1)]
        out.append(f"\n**변수**\n- 대부분의 모델에서 상위 5위 안에 든 변수: {', '.join(both) if len(both) else '없음'}\n- 중요도는 모델이 많이 쓴 정도이며, 부도의 원인이라는 뜻은 아닙니다. 서로 비슷한 변수끼리는 중요도가 나뉘어 낮게 나올 수 있습니다.")
    if T:
        t = T[0]
        out.append("\n**Test 1회 평가**")
        out += [f"- {r['지표']}: {r['Test']:.3f} (95% 범위 {r['Test 95% 하한']:.3f}~{r['Test 95% 상한']:.3f}), 교차검증 {r['교차검증(Train)']:.3f}" + ("" if r["Test 95% 하한"] <= r["교차검증(Train)"] <= r["Test 95% 상한"] else " → 교차검증 점수가 범위 밖. 원인 확인 필요") for _, r in t.iterrows()]
    out.append("\n**한계**\n- Train의 부도 기업이 663곳이라 작은 점수 차이는 우연과 구별하기 어렵습니다.\n- '차이 확인 안 됨'은 효과가 없다는 뜻이 아닙니다.\n- 여러 조합 중에서 고른 점수는 조금 높게 나올 수 있습니다." + ("" if T else "\n- 아직 Test로 확인하지 않은 교차검증 결과입니다."))
    return "\n".join(out)
