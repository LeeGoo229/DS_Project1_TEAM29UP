# DS_Project1_TEAM29UP · 기업 부도 위험 예측

**1팀('희구업')** — ML 분류 모델링 w.불균형 데이터 (`Topic 3: Corporate Default Financial Dataset`)

- **Google 공유 드라이브 (`Team_Shared/`)**: 데이터 · 공유 문서 · 실험 비교표 · 제출 패키지 · 발표 PPT 보관
- **GitHub 저장소**: `https://github.com/LeeGoo229/DS_Project1_TEAM29UP.git`

---

## 1. 프로젝트 개요
- **문제 정의**: 부도 기업이 소수인 클래스 불균형 환경에서, 단순 Accuracy가 아닌 **부도 기업을 놓치지 않는 분류 성능(Recall 등)**과 **Precision·Recall Trade-off**를 중심으로 모델을 비교·선정합니다.
- **활용 대상**: 금융기관 여신 심사 및 리스크 관리 담당자
- **데이터셋**: `Corporate Default Financial Dataset` (Mendeley Data, CC BY 4.0) — *원본 데이터는 GitHub가 아닌 Google Drive `Team_Shared/01_Data/raw/`에 보관합니다.*
- **실행 환경**: Jupyter Notebook (`.ipynb`) 통일 · 공통 `RANDOM_STATE = 42`
- **AI 도구 기준**: 생성형 AI 도구 활용 가능, **가상 수치 생성 및 제출 엄격 금지**

---

## 2. 팀 구성 및 주 담당 역할
> 발제 원칙: 전원 공통 분석·모델링을 직접 수행하고, 아래 역할은 비교·정리·통합의 주 책임 영역입니다.

| 구분 | 주 담당 역할 | 운영 역할 (서기 · 취합) |
| :---: | :--- | :--- |
| 리더 | ① 프로젝트 리드 · ② 문제 정의 | 최종 취합 총괄 · GitHub 관리 |
| 참여자 1 | ③ 데이터 분석·전처리 · ⑦ 문서화·발표 | 산출물 취합 (코드·문서·PPT) |
| 참여자 2 | ④ 모델링·불균형 처리 | 실험 결과 취합 (지표표·차트) |
| 참여자 3 | ⑤ 모델링·튜닝 · ⑥ 평가·결과 분석 | 회의 서기 (Notion 회의록·결정) |

---

## 3. 저장소 폴더 구조

```text
DS_Project1_TEAM29UP/
├── README.md                         # 문제 정의 · 실행 방법 · 모델 비교 · 팀원 역할 (필수)
├── requirements.txt                  # 실행 패키지 버전 (sklearn, imbalanced-learn, xgboost, streamlit 등)
├── .gitignore                        # data/, *.csv, *.xlsx, .env, .ipynb_checkpoints/ 제외
├── notebooks/
│   ├── 00_common_utils.ipynb         # 공용 함수(UDF) 단일 정의 (품질점검 · 분할 · 평가)
│   ├── 01_eda_and_preprocess.ipynb   # 중복 제거(분할 전) · 결측/이상치 · Train/Test 층화 분할
│   ├── 02_baseline.ipynb             # 불균형 처리 전 Baseline 4종
│   ├── 03_imbalanced_exp.ipynb       # Class Weight · Under Sampling · SMOTE (1:3 · 1:2 · 1:1)
│   ├── 04_tuning_and_eval.ipynb      # CV · 하이퍼파라미터 튜닝 · Confusion Matrix · Trade-off
│   └── members/                      # 전원 공통 수행 개인 작업본 (YYYYMMDD_이름_단계_v1.ipynb)
├── src/
│   └── common_utils.py               # (선택) 공용 함수 .py 추출 시 사용
├── app/
│   └── app.py                        # Streamlit 대시보드 (실측 결과 JSON/CSV 로드 방식)
├── results/
│   ├── metrics_summary.csv           # 대시보드 연동용 실측 성능 요약표 (가상 수치 금지)
│   └── figures/                      # README·대시보드용 핵심 차트 PNG
└── data/{raw, processed}/            # 폴더만 공유 (데이터 파일은 Google Drive에서 다운로드)
```

---

## 4. 핵심 규칙 (데이터 누수 · 중복 방지)
1. **중복 데이터는 반드시 Train/Test 분리 전**에 확인·제거합니다.
2. **Sampling(Under Sampling, SMOTE)은 Train 데이터에만** 적용하고, Test 데이터는 원본 분포를 유지하며 최종 평가 1회만 사용합니다.
3. **데이터프레임 네이밍**: `df_raw`(수정 금지) · `df_clean` · `df_eda` · `X_train`/`y_train` · `X_tr_sm_1to3` · `res_*`
4. **공유 전 점검**: `Kernel → Restart & Run All` 통과, 임시 변수·중복 함수 정리

---

## 5. 실행 방법 (추후 확정)

```bash
# 1. 가상환경 생성 및 패키지 설치
pip install -r requirements.txt

# 2. Google Drive Team_Shared/01_Data/raw/ 에서 데이터 다운로드 후 data/raw/ 에 배치

# 3. Streamlit 대시보드 실행 (구현 후)
streamlit run app/app.py
```

---

## 6. 모델 성능 비교 요약 (실측치 기입 예정)

| 실험 ID | 모델 | 불균형 처리 | Accuracy | Precision (부도) | Recall (부도) | F1 (부도) | FN / FP |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `BASE-01` | Logistic Regression | 없음 (Baseline) | — | — | — | — | — |
| `FINAL` | *(선정 후 기입)* | *(선정 후 기입)* | — | — | — | — | — |
