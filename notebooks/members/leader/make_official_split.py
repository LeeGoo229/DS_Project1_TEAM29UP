"""공식 분할 다시 만들기: data/raw/Company Data.csv -> data/processed/

완전히 같은 행을 없앤 뒤 80:20으로 나눈다(시드 42, 부도 비율 유지). 결측은 그대로 둔다.
만든 파일이 팀 공식 분할과 같은지 해시로 확인하고, 다르면 멈춘다.
실행: python make_official_split.py   (저장소 어디에서 실행해도 된다)
"""
import hashlib, json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "requirements.txt").exists())
RAW, OUT = ROOT / "data" / "raw" / "Company Data.csv", ROOT / "data" / "processed"
SHA = {
    "Company Data.csv": "c1e7ce805760f0e91c23cd2e04f1cff9429d7e669a647e06f85247d499b1c249",
    "X_train.csv": "31c77b4ccc25b0777d29823ae32bd4d7735f51e37d6d46ca3cdd2f56f3245db7",
    "X_test.csv": "e47b8a6f41cbe1fdeb7ec8aa904b70bc7fc54bbd475de6556ab10721ddce4887",
    "y_train.csv": "40f558175f54887de1c1d8d3690996b382e8ce3d587f3df2c6d3d00ac62a71d6",
    "y_test.csv": "33006007dc809eba45b6c39d3249cd77bdad5f19a1c8fbc69c5bb889fc9749ee",
}


def check(name, data):
    if hashlib.sha256(data).hexdigest() != SHA[name]:
        raise SystemExit(f"{name}이 팀 공식 파일과 다릅니다. 원본 파일과 패키지 버전을 확인하세요.")


check(RAW.name, RAW.read_bytes())
raw = pd.read_csv(RAW); df = raw.drop_duplicates()
parts = train_test_split(df.drop(columns="Risk"), df["Risk"], test_size=.2, stratify=df["Risk"], random_state=42)
files = {n: p.to_csv(index=False, lineterminator="\n").encode("utf-8") for n, p in zip(("X_train.csv", "X_test.csv", "y_train.csv", "y_test.csv"), parts)}
for n, b in files.items():
    check(n, b)
OUT.mkdir(parents=True, exist_ok=True)
for n, b in files.items():
    (OUT / n).write_bytes(b)
(OUT / "split_manifest.json").write_text(json.dumps({"raw_rows": len(raw), "unique_rows": len(df), "files_sha256": {n: SHA[n] for n in files}}, indent=2), encoding="utf-8")
print("공식 분할과 같은 파일을 만들었습니다:", *(f"{n} {len(p):,}행" for n, p in zip(files, parts)))
