"""[리더 · 2027-01-01 · v1.0 제안] 팀 공통 설정

회의에서 정한 값은 이 파일에만 적는다. team_pipeline.py와 노트북은 고치지 않는다.
아래 값은 모두 제안이며 01/04 M05 회의에서 확정한다.
"""

# 1. 기준선을 보고 정하는 값 ------------------------------------------------------
BASE_PREP = "P5"            # 불균형·튜닝·최종에서 모두가 쓸 전처리 (P1~P6, 뜻은 team_pipeline.PREPS)
TARGET_RECALL = 0.80        # 목표 Recall
TARGET_PRECISION = 0.30     # 목표 Precision
PRECISION_MARGIN = 0.02     # 기준값(임계값)을 고를 때 Precision을 이만큼 여유 있게 잡는다

# 2. 분담 -----------------------------------------------------------------------
# 불균형: none(처리 없음) / class_weight(가중치) / under(언더샘플링) / smote. 비율 1:3, 1:2, 1:1은 자동으로 모두 실행
# 튜닝  : (모델, 내 몫, 전체 몫). 예) ("XGBoost", 1, 2)는 XGBoost 조합을 둘로 나눈 것 중 첫 번째
# 임계값: Precision / Recall / F1 / 비용
PLAN = {
    "리더": {"불균형": ["none"],         "튜닝": [("XGBoost", 1, 2)],      "임계값": ["Precision"]},
    "참여자3": {"불균형": ["class_weight"], "튜닝": [("XGBoost", 2, 2)],      "임계값": ["Recall"]},
    "참여자2": {"불균형": ["under"],        "튜닝": [("RandomForest", 1, 1)], "임계값": ["F1"]},
    "참여자1": {"불균형": ["smote"],        "튜닝": [("LogisticRegression", 1, 1), ("DecisionTree", 1, 1)], "임계값": ["비용"]},
}

# 3. 불균형 비교를 보고 정하는 값 ---------------------------------------------------
TUNE_WITH = {               # 모델마다 튜닝할 때 함께 쓸 불균형 처리 (방법, 비율)
    "LogisticRegression": ("none", "-"),
    "DecisionTree": ("none", "-"),
    "RandomForest": ("none", "-"),
    "XGBoost": ("none", "-"),
}
N_TUNE = {"LogisticRegression": 9, "DecisionTree": 24, "RandomForest": 12, "XGBoost": 24}      # 모델마다 시험할 조합 수. RandomForest는 학습이 느려 절반만
SPACE = {                   # 시험할 값의 범위
    "LogisticRegression": {"C": [.001, .003, .01, .03, .1, .3, 1, 3, 10]},
    "DecisionTree": {"max_depth": [3, 4, 5, 6, 8, 12], "min_samples_leaf": [5, 10, 20, 40, 80], "criterion": ["gini", "entropy"]},
    "RandomForest": {"max_depth": [None, 8, 12, 16, 24], "min_samples_leaf": [1, 2, 4, 8, 16], "max_features": ["sqrt", .2, .35], "max_samples": [None, .6, .8]},
    "XGBoost": {"n_estimators": [150, 300, 600], "learning_rate": [.02, .04, .08, .15], "max_depth": [3, 4, 5, 6, 8], "min_child_weight": [1, 3, 8, 15],
                "subsample": [.6, .8, 1.], "colsample_bytree": [.4, .6, .8, 1.], "reg_lambda": [1, 5, 15]},
}

# 4. 튜닝 비교를 보고 정하는 값 -----------------------------------------------------
CANDIDATES = []             # 임계값을 비교할 실험 번호. 예) ["TUN-XGB-none-07", "IMB-RF-class_weight-1:3"]. 비우면 모델마다 1개를 임시로 고른다
COST_FN = 10                # 비용 기준: 부도 1곳을 놓친 손실 = 헛걸음 몇 번

# 5. 확정 모델. 회의에서 확정하기 전에는 None으로 둔다 ------------------------------------
FINAL = None
# 예) FINAL = {"model": "XGBoost", "imbalance": "none", "ratio": "-", "params": {"max_depth": 4, "learning_rate": .04}, "rule": "Precision", "결정": "M05 D-00"}
