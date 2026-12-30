"""기업 부도 위험 예측 대시보드. 실행: streamlit run app/app.py"""
from pathlib import Path

import pandas as pd
import streamlit as st

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

SECTIONS = [
    ("클래스 분포", "class_distribution.csv", "01_eda_and_preprocess.ipynb"),
    ("모델 성능과 불균형 처리 전후 비교", "metrics_summary.csv", "04_tuning_and_eval.ipynb"),
    ("Confusion Matrix", "confusion.csv", "04_tuning_and_eval.ipynb"),
]

st.set_page_config(page_title="기업 부도 위험 예측", layout="wide")
st.title("기업 부도 위험 예측")

for title, filename, notebook in SECTIONS:
    st.header(title)
    path = RESULTS_DIR / filename
    df = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if not df.empty:
        st.dataframe(df)
    else:
        st.info(f"아직 결과가 없습니다. {notebook}을 실행해 results/{filename}을 만드세요.")
