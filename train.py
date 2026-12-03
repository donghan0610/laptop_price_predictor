"""
train.py - 노트북 가격 예측 모델 생성 코드

데이터: Laptop Price 데이터셋 (Kaggle 공개 데이터, 노트북 1,303대의 사양과 유로 가격)
        data/laptop_price.csv

하는 일
  1) 데이터 불러오기
  2) 전처리: 문자열로 된 사양(화면, CPU, 저장장치 등)에서 숫자/범주 특성 뽑기
  3) EDA용 요약표 저장 (figures/eda_*.csv -> 구글 시트 그래프에 사용)
  4) 회귀 알고리즘 4개 비교
  5) GridSearchCV로 하이퍼파라미터 튜닝
  6) 최종 모델을 joblib으로 저장 (laptop_model.joblib)

실행: python train.py
"""

import json
import os
import re

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor

DATA_PATH = "data/laptop_price.csv"
MODEL_PATH = "laptop_model.joblib"
OUT_DIR = "figures"
RANDOM_STATE = 42
EUR_TO_KRW = 1700  # 데이터의 가격 단위는 유로. 1유로를 1,700원으로 잡고 환산 (2026년 12월 환율 약 1,700~1,770원)

CAT_FEATURES = ["brand", "type", "cpu", "gpu", "os"]
NUM_FEATURES = ["ram", "ssd", "hdd", "inches", "ppi", "touch", "ips", "ghz", "weight"]
FEATURES = CAT_FEATURES + NUM_FEATURES


# 1. 데이터 불러오기
def load_data(path=DATA_PATH):
    df = pd.read_csv(path, encoding="latin-1")  # 제품명에 특수문자가 있어 latin-1로 읽는다
    return df.drop(columns=["laptop_ID", "Product"])  # 번호와 제품명은 사용하지 않음


# 2. 전처리
def cpu_grade(text):
    """'Intel Core i5 7200U 2.5GHz' 같은 문자열을 CPU 등급으로 묶는다."""
    if "Core i7" in text or "Xeon" in text:
        return "i7"
    if "Core i5" in text:
        return "i5"
    if "Core i3" in text:
        return "i3"
    if text.startswith("AMD"):
        return "amd"
    return "intel_low"  # Celeron, Pentium, Atom, Core M 등 보급형


def storage_gb(text, kinds):
    """'128GB SSD +  1TB HDD' 에서 kinds에 해당하는 저장장치 용량(GB) 합계를 구한다."""
    total = 0.0
    for part in text.split("+"):
        m = re.search(r"([\d.]+)\s*(GB|TB)", part)
        if m and any(k in part for k in kinds):
            total += float(m.group(1)) * (1000 if m.group(2) == "TB" else 1)
    return total


def os_group(text):
    if text.startswith("Windows"):
        return "windows"
    if text.lower().startswith("mac"):
        return "mac"
    if text == "Linux":
        return "linux"
    if text == "No OS":
        return "none"
    return "other"  # Chrome OS, Android


def preprocess(df):
    n0 = len(df)
    df = df.drop_duplicates().copy()
    print(f"[전처리] 중복 행 제거: {n0} -> {len(df)}")

    out = pd.DataFrame(index=df.index)

    # 브랜드: 10대 미만인 브랜드는 'Other'로 묶는다
    counts = df["Company"].value_counts()
    out["brand"] = df["Company"].where(df["Company"].map(counts) >= 10, "Other")
    out["type"] = df["TypeName"]

    # '8GB' -> 8, '1.37kg' -> 1.37
    out["ram"] = df["Ram"].str.replace("GB", "").astype(int)
    out["weight"] = pd.to_numeric(df["Weight"].str.replace("kg", ""), errors="coerce")

    # 화면: 해상도와 크기로 PPI(인치당 픽셀 수) 계산, 터치/IPS 여부
    res = df["ScreenResolution"].str.extract(r"(\d+)x(\d+)").astype(int)
    out["inches"] = df["Inches"]
    out["ppi"] = (np.sqrt(res[0] ** 2 + res[1] ** 2) / df["Inches"]).round(1)
    out["touch"] = df["ScreenResolution"].str.contains("Touchscreen").astype(int)
    out["ips"] = df["ScreenResolution"].str.contains("IPS").astype(int)

    # CPU: 등급과 클럭(GHz)
    out["cpu"] = df["Cpu"].apply(cpu_grade)
    out["ghz"] = df["Cpu"].str.extract(r"([\d.]+)GHz").astype(float)

    # 저장장치: SSD(플래시 포함)와 HDD(하이브리드 포함) 용량
    out["ssd"] = df["Memory"].apply(storage_gb, kinds=("SSD", "Flash"))
    out["hdd"] = df["Memory"].apply(storage_gb, kinds=("HDD", "Hybrid"))

    out["gpu"] = df["Gpu"].str.split().str[0]  # Intel / Nvidia / AMD
    out["os"] = df["OpSys"].apply(os_group)
    out["price"] = df["Price_euros"]

    # 이상치/결측 처리
    n1 = len(out)
    out = out[out["gpu"].isin(["Intel", "Nvidia", "AMD"])]  # ARM 그래픽 1대
    out = out[out["inches"] >= 10]                          # 화면 크기가 잘못 기록된 행
    out = out.dropna()
    print(f"[전처리] 이상치·결측 행 제거: {n1} -> {len(out)}")
    return out.reset_index(drop=True)


# 3. EDA 요약표 (구글 시트에서 그래프를 그릴 때 사용)
def eda(df):
    os.makedirs(OUT_DIR, exist_ok=True)
    won = df["price"] * EUR_TO_KRW / 10000  # 만원 단위
    print("\n[EDA] 가격 기초 통계 (만원)")
    print(won.describe().round(1))

    def table(col, name):
        t = won.groupby(df[col]).agg(["count", "mean"]).round(1)
        t.columns = ["대수", "평균가격(만원)"]
        t.to_csv(f"{OUT_DIR}/eda_{name}.csv", encoding="utf-8-sig")
        print(f"\n[EDA] {col}별 평균 가격\n{t}")

    table("ram", "ram")
    table("cpu", "cpu")
    table("type", "type")
    table("brand", "brand")

    # 가격 분포 (20만원 구간)
    bins = list(range(0, 321, 20)) + [10000]
    labels = [f"{b}~{b + 20}" for b in bins[:-2]] + ["320 이상"]
    hist = pd.cut(won, bins=bins, labels=labels, right=False).value_counts().sort_index()
    hist.rename_axis("가격대(만원)").rename("대수").to_csv(f"{OUT_DIR}/eda_price_hist.csv", encoding="utf-8-sig")

    # 숫자 특성과 가격(로그)의 상관계수
    corr = df[NUM_FEATURES].corrwith(np.log(df["price"])).round(3).sort_values(ascending=False)
    corr.rename_axis("특성").rename("상관계수").to_csv(f"{OUT_DIR}/eda_corr.csv", encoding="utf-8-sig")
    print(f"\n[EDA] log(가격)과의 상관계수\n{corr}")


# 4. 모델 구성: 범주형은 원-핫 인코딩, 숫자형은 그대로 사용
def make_pipeline(model):
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
        ("num", "passthrough", NUM_FEATURES),
    ])
    return Pipeline([("pre", pre), ("model", model)])


def evaluate(pipe, X_test, y_test):
    """y는 log(가격). 로그 기준 R2와, 실제 가격으로 되돌린 뒤의 R2/MAE를 함께 구한다."""
    pred = pipe.predict(X_test)
    price, price_pred = np.exp(y_test), np.exp(pred)
    return {
        "R2_log": r2_score(y_test, pred),
        "R2_price": r2_score(price, price_pred),
        "MAE_won": mean_absolute_error(price, price_pred) * EUR_TO_KRW,
    }


def compare_models(X_train, X_test, y_train, y_test):
    models = {
        "LinearRegression": LinearRegression(),
        "DecisionTree": DecisionTreeRegressor(random_state=RANDOM_STATE),
        "RandomForest": RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1),
        "GradientBoosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
    }
    results = {}
    print("\n[모델 비교] 기본 설정, 테스트셋")
    print(f"{'모델':<18}{'R2(log)':>9}{'R2(가격)':>10}{'MAE(만원)':>11}")
    for name, model in models.items():
        pipe = make_pipeline(model).fit(X_train, y_train)
        r = evaluate(pipe, X_test, y_test)
        results[name] = r
        print(f"{name:<18}{r['R2_log']:>9.4f}{r['R2_price']:>10.4f}{r['MAE_won'] / 10000:>11.1f}")
    return results


# 5. 하이퍼파라미터 튜닝
def tune(X_train, y_train):
    candidates = {
        "RandomForest": (
            RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
            {"model__n_estimators": [200, 400],
             "model__max_features": [0.3, 0.5, 1.0],
             "model__min_samples_leaf": [1, 2]},
        ),
        "GradientBoosting": (
            GradientBoostingRegressor(random_state=RANDOM_STATE),
            {"model__n_estimators": [300, 600],
             "model__max_depth": [3, 4],
             "model__learning_rate": [0.05, 0.1],
             "model__subsample": [0.8, 1.0]},
        ),
    }
    best_name, best = None, None
    tuning = {}
    print("\n[튜닝] GridSearchCV (5-fold, 평가지표 R2)")
    for name, (model, grid) in candidates.items():
        search = GridSearchCV(make_pipeline(model), grid, cv=5, scoring="r2", n_jobs=-1)
        search.fit(X_train, y_train)
        params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
        tuning[name] = {"params": params, "cv_r2": search.best_score_}
        print(f"  {name:<18} {params}  CV R2={search.best_score_:.4f}")
        if best is None or search.best_score_ > best.best_score_:
            best_name, best = name, search
    return best_name, best, tuning


def main():
    df = preprocess(load_data())
    eda(df)

    X = df[FEATURES]
    y = np.log(df["price"])  # 가격은 오른쪽으로 치우친 분포라 로그를 취해 학습
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE)
    print(f"\n[분할] 학습 {len(X_train)} / 테스트 {len(X_test)}")

    baseline = compare_models(X_train, X_test, y_train, y_test)
    best_name, search, tuning = tune(X_train, y_train)
    pipe = search.best_estimator_
    final = evaluate(pipe, X_test, y_test)
    print(f"\n[최종] {best_name} (튜닝 후) R2(log)={final['R2_log']:.4f}, "
          f"R2(가격)={final['R2_price']:.4f}, MAE={final['MAE_won'] / 10000:.1f}만원")

    # 특성 중요도: 원-핫으로 나뉜 열을 원래 특성 단위로 합친다
    names = pipe.named_steps["pre"].get_feature_names_out()
    imp = pd.Series(pipe.named_steps["model"].feature_importances_, index=names)
    imp = imp.groupby(lambda n: n.split("__")[1].split("_")[0]).sum().sort_values(ascending=False)
    print(f"\n[특성 중요도]\n{imp.round(3)}")

    # 보고서용 결과표
    pd.DataFrame(baseline).T.assign(**{"MAE(만원)": lambda d: (d["MAE_won"] / 10000).round(1)}) \
        .drop(columns="MAE_won").round(4).to_csv(f"{OUT_DIR}/model_compare.csv", encoding="utf-8-sig")
    imp.round(4).rename_axis("특성").rename("중요도").to_csv(f"{OUT_DIR}/feature_importance.csv", encoding="utf-8-sig")
    pred_won = np.exp(pipe.predict(X_test)) * EUR_TO_KRW / 10000
    pd.DataFrame({"실제가격(만원)": (np.exp(y_test) * EUR_TO_KRW / 10000).round(1).values,
                  "예측가격(만원)": pred_won.round(1)}).to_csv(f"{OUT_DIR}/actual_vs_pred.csv", index=False, encoding="utf-8-sig")

    # 앱에서 입력 범위와 선택지를 보여줄 때 쓸 정보도 함께 저장
    choices = {c: sorted(df[c].unique().tolist()) for c in CAT_FEATURES}
    ranges = {c: [float(df[c].min()), float(df[c].max())] for c in NUM_FEATURES}
    joblib.dump({
        "model": pipe,                 # 전처리(원-핫) + 회귀 모델이 합쳐진 파이프라인
        "features": FEATURES,
        "model_name": best_name,
        "scores": final,
        "choices": choices,
        "ranges": ranges,
        "eur_to_krw": EUR_TO_KRW,
    }, MODEL_PATH, compress=3)
    print(f"\n[저장] {MODEL_PATH} ({os.path.getsize(MODEL_PATH) / 1e6:.2f} MB)")

    with open(f"{OUT_DIR}/results.json", "w", encoding="utf-8") as f:
        json.dump({"rows": len(df), "train": len(X_train), "test": len(X_test),
                   "baseline": baseline, "tuning": tuning, "best": best_name,
                   "final": final, "importance": imp.to_dict()}, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
