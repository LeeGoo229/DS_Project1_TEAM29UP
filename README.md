# 기업 부도 위험 예측

재무 비율로 부도 위험이 큰 기업을 찾는 이진 분류 프로젝트입니다. 부도 기업이 약 10%뿐인 불균형 데이터에서 여러 모델과 불균형 처리 방법을 같은 조건으로 비교합니다.

| 항목 | 내용 |
| :--- | :--- |
| 팀 | 1팀 희구업 |
| 기간 | 2026-12-30 ~ 2027-01-06 |
| 데이터 | Corporate Default Financial Dataset (CC BY 4.0) |
| 현재 단계 | 공용 함수 통합 완료. 팀 공식 모델 결과는 아직 없습니다. 개인 작업본의 중간 결과는 [리더 작업본](notebooks/members/leader/README.md)과 [Releases](https://github.com/LeeGoo229/DS_Project1_TEAM29UP/releases)에 있습니다. |

## 1. 문제 정의

은행의 기존 대출 관리팀이 부도 위험이 큰 기업을 놓치지 않고 먼저 점검하도록 돕는 조기경보 모델을 만듭니다. 경고가 나온 기업은 담당자가 추가로 조사합니다. 모델 결과만으로 대출을 회수하지 않습니다.

> 이 문제 정의는 초안입니다. 불균형 처리 전 기본 모델의 결과를 확인한 뒤 확정합니다.

모두 정상이라고 답해도 정확도는 약 90%가 나옵니다. 그래서 정확도만으로 모델을 고르지 않습니다.

| 오류 | 뜻 | 생기는 손해 |
| :--- | :--- | :--- |
| False Negative | 부도 기업을 정상으로 봄 | 빌려준 돈을 돌려받지 못함 |
| False Positive | 정상 기업을 부도 위험으로 봄 | 불필요한 점검, 우량 고객 이탈 |

부도 기업을 놓치는 손해가 더 크므로 부도 클래스의 Recall을 가장 중요하게 보고, Precision, F1, PR-AUC, Confusion Matrix를 함께 봅니다. 목표값은 확정한 뒤 적습니다.

## 2. 데이터

한 행은 기업의 재무 자료 1건입니다. 입력 변수 23개와 정답 `Risk`(1 부도, 0 정상)가 있습니다.

| 단계 | 전체 | 정상 | 부도 | 부도 비율 |
| :--- | ---: | ---: | ---: | ---: |
| 받은 데이터 | 92,048 | 82,929 | 9,119 | 9.91% |
| 완전히 같은 행을 없앤 뒤 | 8,279 | 7,450 | 829 | 10.01% |

- 완전히 같은 행이 83,769개(91.01%)입니다. 같은 행이 Train과 Test에 함께 들어가지 않도록 나누기 전에 없앱니다.
- 입력 변수 23개 모두에 빈 값이 있습니다. 채우는 방법은 정하는 중입니다.
- 기업 번호와 날짜가 없어 같은 기업의 여러 해 자료인지 확인할 수 없습니다.

## 3. 진행 방법

1. 데이터를 점검하고 중복을 없앱니다.
2. 부도 비율을 유지하며 Train과 Test로 나눕니다. 현재 기본값은 80:20, 시드 42입니다.
3. 불균형 처리 없는 기본 모델 4종(Logistic Regression, Decision Tree, Random Forest, XGBoost)을 교차검증으로 평가합니다.
4. Class Weight, Under Sampling, SMOTE를 부도:정상 1:3, 1:2, 1:1 비율로 비교합니다.
5. 고른 조건에서 하이퍼파라미터를 튜닝하고 최종 모델을 정합니다.
6. Test로 한 번만 평가하고 대시보드에 결과를 보여 줍니다.

빈 값 채우기, 표준화, 샘플링은 Train에서만 기준을 계산합니다. Test는 원래 비율을 유지합니다.

## 4. 폴더 구조

```text
DS_Project1_TEAM29UP/
├── README.md
├── requirements.txt                  # 필요한 패키지
├── notebooks/
│   ├── 00_common_utils.ipynb         # 공용 설정과 함수
│   ├── 01_eda_and_preprocess.ipynb   # 탐색, 중복 제거, 분할
│   ├── 02_baseline.ipynb             # 불균형 처리 전 기본 모델
│   ├── 03_imbalanced_exp.ipynb       # 불균형 처리 비교
│   ├── 04_tuning_and_eval.ipynb      # 튜닝, 최종 평가
│   └── members/                      # 개인 작업본
├── src/common_utils.py               # 대시보드에서 함께 쓸 함수 (필요할 때만)
├── app/app.py                        # Streamlit 대시보드
├── results/
│   ├── metrics_summary.csv           # 모델별 지표
│   └── figures/                      # 차트
└── data/{raw, processed}/            # 폴더만 있음. 데이터 파일은 올리지 않음
```

### 공용 함수

`notebooks/00_common_utils.ipynb`에 한 번만 정의하고, 다른 노트북은 `%run 00_common_utils.ipynb`로 불러옵니다.

| 함수 | 하는 일 | 상태 |
| :--- | :--- | :--- |
| `check_data_quality()` | 크기, 빈 값, 중복, 클래스 분포 점검 | v0.3 |
| `split_stratified_data()` | 중복 제거 뒤 Train/Test 분할 | v0.3 |
| `prepare_eda_data()` | 중복 제거, 분할, 품질표를 한 번에 준비 | v0.3 |
| `make_train_folds()` | 층화 5폴드의 소속과 건수 확인 | v0.3 |
| `build_preprocessor()` | 결측 대체, 이상치 제한, 표준화 선택 | v0.3 |
| `evaluate_binary_model()` | 지표와 FN, FP 계산 | v0.3 |
| `run_imbalance_exp()` | 불균형 처리 방법과 비율 비교 | v0.3 |
| `run_tuning()` | 교차검증으로 하이퍼파라미터 튜닝 | v0.3 |

## 5. 실행 방법

```bash
git clone https://github.com/LeeGoo229/DS_Project1_TEAM29UP.git
cd DS_Project1_TEAM29UP
pip install -r requirements.txt
```

1. [Mendeley Data](https://data.mendeley.com/datasets/rv93tnjnr8/1)에서 `Company Data.csv`를 받아 `data/raw/`에 넣습니다.
2. `notebooks/`에서 Jupyter를 열고 아래 코드로 데이터를 나눕니다.

```python
%run 00_common_utils.ipynb

df_raw = pd.read_csv(RAW_DIR / "Company Data.csv")
X_train, X_test, y_train, y_test = split_stratified_data(df_raw)
```

01~04 노트북과 대시보드는 작성 중이며, 완성되면 실행 순서를 이곳에 추가합니다.

## 6. 모델 비교 결과

아직 팀 공식 결과가 없습니다. 실험이 끝나면 `results/metrics_summary.csv`의 값으로 채웁니다.

| 모델 | 불균형 처리 | Accuracy | Precision | Recall | F1 | PR-AUC | FN | FP |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| (작성 예정) | | | | | | | | |

## 7. 팀 역할

탐색, 기본 모델, 불균형 처리, 튜닝, 결과 분석은 네 사람이 각자 수행한 뒤 비교합니다. 아래는 따로 맡은 일입니다.

| 구분 | 맡은 일 |
| :--- | :--- |
| 리더 | 프로젝트 관리, 문서, 결과 통합, 평가·불균형·튜닝 함수 초안, README |
| 참여자 1 | 문제 정의, 평가 기준, 회의록, 모델 비교 결과, 발표 자료 |
| 참여자 2 | 문제 정의, 평가 기준, 재실행 검증 |
| 참여자 3 | 데이터 점검·분할·전처리 함수, 함수 검토, 대시보드 |

## 데이터 출처

Corporate Default Financial Dataset, Mendeley Data 버전 1, DOI [10.17632/rv93tnjnr8.1](https://doi.org/10.17632/rv93tnjnr8.1), CC BY 4.0
