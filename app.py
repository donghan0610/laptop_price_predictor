"""
app.py - 노트북 적정가 예측 프로그램 (CLI)

train.py에서 저장한 laptop_model.joblib을 불러와서 사용한다.
노트북 사양을 입력하면 적정 가격을 예측해 준다.

실행: python app.py
"""

import math
import os
import sys
import unicodedata

import joblib
import pandas as pd

MODEL_PATH = "laptop_model.joblib"

# 화면에 보여줄 한글 이름
CPU_NAMES = {"intel_low": "인텔 보급형(셀러론/펜티엄 등)", "i3": "인텔 Core i3", "i5": "인텔 Core i5",
             "i7": "인텔 Core i7", "amd": "AMD"}
OS_NAMES = {"windows": "윈도우", "mac": "macOS", "linux": "리눅스", "none": "OS 미포함", "other": "기타(크롬OS 등)"}
TYPE_NAMES = {"Notebook": "일반 노트북", "Ultrabook": "울트라북(얇고 가벼움)", "Gaming": "게이밍",
              "2 in 1 Convertible": "2in1(태블릿 겸용)", "Workstation": "워크스테이션", "Netbook": "넷북(소형)"}
RESOLUTIONS = [("HD (1366x768)", 1366, 768), ("FHD (1920x1080)", 1920, 1080),
               ("QHD (2560x1440)", 2560, 1440), ("4K (3840x2160)", 3840, 2160)]


# 모델 불러오기
def load_model():
    if not os.path.exists(MODEL_PATH):
        print(f"{MODEL_PATH} 파일이 없습니다. 먼저 python train.py 를 실행하세요.")
        sys.exit(1)
    try:
        return joblib.load(MODEL_PATH)
    except Exception as e:
        print(f"모델을 불러오지 못했습니다: {e}")
        print("scikit-learn 버전이 다르면 생길 수 있습니다. python train.py 로 모델을 다시 만들어 주세요.")
        sys.exit(1)


# 입력 함수 (잘못 입력하면 다시 물어본다)
def ask_number(msg, default, low, high, cast=float):
    while True:
        text = input(f"{msg} [{default}]: ").strip()
        if text == "":
            return cast(default)
        try:
            value = cast(text)
        except ValueError:
            print("  숫자로 입력해 주세요.")
            continue
        if low <= value <= high:
            return value
        print(f"  {low}~{high} 사이로 입력해 주세요.")


def ask_choice(msg, options, default, names=None):
    """번호로 고르는 입력. options는 모델에 들어갈 값, names는 화면에 보여줄 이름."""
    names = names or {}
    print(msg)
    for i, opt in enumerate(options, 1):
        print(f"  {i}) {names.get(opt, opt)}")
    d = options.index(default) + 1
    n = ask_number("  번호", d, 1, len(options), int)
    return options[n - 1]


def ask_yes_no(msg):
    return 1 if input(f"{msg} (y/n) [n]: ").strip().lower() in ("y", "yes", "ㅛ") else 0


def ask_spec(bundle):
    """노트북 사양을 입력받아 모델 입력 형식(dict)으로 돌려준다."""
    ch, rg = bundle["choices"], bundle["ranges"]
    spec = {}
    spec["brand"] = ask_choice("브랜드", ch["brand"], "Lenovo")
    spec["type"] = ask_choice("종류", ch["type"], "Notebook", TYPE_NAMES)
    spec["cpu"] = ask_choice("CPU", ["intel_low", "i3", "i5", "i7", "amd"], "i5", CPU_NAMES)
    spec["ghz"] = ask_number("CPU 클럭 (GHz)", 2.5, rg["ghz"][0], rg["ghz"][1])
    spec["ram"] = ask_number("RAM (GB)", 8, 2, 64, int)
    spec["ssd"] = ask_number("SSD 용량 (GB, 없으면 0)", 256, 0, 1024)
    spec["hdd"] = ask_number("HDD 용량 (GB, 없으면 0)", 0, 0, 2000)
    spec["gpu"] = ask_choice("그래픽", ch["gpu"], "Intel")
    spec["inches"] = ask_number("화면 크기 (인치)", 15.6, rg["inches"][0], rg["inches"][1])
    res = ask_choice("해상도", [r[0] for r in RESOLUTIONS], RESOLUTIONS[1][0])
    _, w, h = next(r for r in RESOLUTIONS if r[0] == res)
    spec["ppi"] = round(math.sqrt(w ** 2 + h ** 2) / spec["inches"], 1)  # 인치당 픽셀 수
    spec["touch"] = ask_yes_no("터치스크린인가요?")
    spec["ips"] = ask_yes_no("IPS 패널인가요?")
    spec["weight"] = ask_number("무게 (kg)", 1.8, rg["weight"][0], rg["weight"][1])
    spec["os"] = ask_choice("운영체제", ["windows", "mac", "linux", "none", "other"], "windows", OS_NAMES)
    return spec


# 예측과 출력
def predict_won(bundle, specs):
    """사양 목록을 받아 예측 가격(원) 목록을 돌려준다. 모델은 log(유로)를 예측하므로 되돌린 뒤 원화로 바꾼다."""
    X = pd.DataFrame(specs)[bundle["features"]]
    log_price = bundle["model"].predict(X)
    return [math.exp(p) * bundle["eur_to_krw"] for p in log_price]


def man(won):
    """원 -> '123.4만원'"""
    return f"{won / 10000:,.1f}만원"


def pad(text, width):
    """한글은 두 칸을 차지하므로 표시 폭 기준으로 공백을 채운다."""
    w = sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text)
    return text + " " * max(0, width - w)


def summary(spec):
    storage = " + ".join(s for s in [f"SSD {spec['ssd']:g}GB" if spec["ssd"] else "",
                                     f"HDD {spec['hdd']:g}GB" if spec["hdd"] else ""] if s) or "저장장치 없음"
    return f"{spec['brand']} / {CPU_NAMES[spec['cpu']]} / RAM {spec['ram']}GB / {storage} / {spec['inches']:g}인치"


# 기능 A: 사양으로 적정 가격 예측
def feature_a(bundle):
    print("\n[1] 적정 가격 예측")
    print("사양을 입력하면 이 정도 사양의 노트북이 보통 얼마인지 알려줍니다. (Enter = 기본값)\n")
    spec = ask_spec(bundle)
    price = predict_won(bundle, [spec])[0]
    mae = bundle["scores"]["MAE_won"]

    print("\n" + "=" * 56)
    print(f" {summary(spec)}")
    print(f" 예상 가격: 약 {man(price)}")
    print(f" (모델의 평균 오차가 {man(mae)} 정도라서 {man(max(price - mae, 0))} ~ {man(price + mae)} 사이로 보면 됩니다)")
    print("=" * 56)


# 기능 B: 판매가가 싼지 비싼지 판정
def feature_b(bundle):
    print("\n[2] 가성비 판정")
    print("사려는 노트북의 사양과 판매 가격을 입력하면, 예측 가격과 비교해서 싼 편인지 알려줍니다.\n")
    spec = ask_spec(bundle)
    listed = ask_number("판매 가격 (만원)", 100, 10, 1000) * 10000
    price = predict_won(bundle, [spec])[0]
    diff = (listed - price) / price * 100  # 예측가 대비 몇 % 비싼지

    if diff <= -10:
        verdict = "싼 편입니다. 같은 사양의 평균보다 저렴합니다."
    elif diff < 10:
        verdict = "적당한 가격입니다."
    elif diff < 25:
        verdict = "조금 비싼 편입니다. 다른 판매처도 비교해 보세요."
    else:
        verdict = "비쌉니다. 같은 돈이면 더 좋은 사양을 살 수 있습니다."

    print("\n" + "=" * 56)
    print(f" {summary(spec)}")
    print(f" 판매 가격: {man(listed)}")
    print(f" 예측 가격: {man(price)}")
    print(f" 차이: {man(abs(listed - price))} ({diff:+.0f}%)")
    print(f" 판정: {verdict}")
    print("=" * 56)


# 기능 C: 사양을 하나씩 올렸을 때 가격 변화 비교
def upgrades(spec):
    """기준 사양에서 한 가지씩만 바꾼 사양 목록을 만든다."""
    options = []
    if spec["ram"] < 64:
        options.append((f"RAM {spec['ram']}GB -> {spec['ram'] * 2}GB", {"ram": spec["ram"] * 2}))
    if spec["ssd"] < 1024:
        new = 256 if spec["ssd"] < 128 else min(spec["ssd"] * 2, 1024)
        options.append((f"SSD {spec['ssd']:g}GB -> {new:g}GB", {"ssd": new}))
    order = ["intel_low", "i3", "i5", "i7"]
    if spec["cpu"] in order[:-1]:
        nxt = order[order.index(spec["cpu"]) + 1]
        options.append((f"CPU -> {CPU_NAMES[nxt]}", {"cpu": nxt}))
    fhd_ppi = round(math.sqrt(1920 ** 2 + 1080 ** 2) / spec["inches"], 1)
    if spec["ppi"] < fhd_ppi:
        options.append(("해상도 HD -> FHD", {"ppi": fhd_ppi}))
    if not spec["ips"]:
        options.append(("일반 패널 -> IPS 패널", {"ips": 1}))
    return options


def feature_c(bundle):
    print("\n[3] 업그레이드 비용 비교")
    print("기준 사양에서 부품을 하나씩만 올리면 가격이 얼마나 달라지는지 비교합니다.\n")
    spec = ask_spec(bundle)
    options = upgrades(spec)
    if not options:
        print("\n이미 최고 사양이라 비교할 업그레이드가 없습니다.")
        return
    prices = predict_won(bundle, [spec] + [{**spec, **change} for _, change in options])
    base = prices[0]

    print("\n" + "=" * 60)
    print(f" 기준: {summary(spec)}")
    print(f" 기준 예측 가격: {man(base)}")
    print("-" * 60)
    for (name, _), p in zip(options, prices[1:]):
        print(f" {pad(name, 28)} {man(p):>10}  ({(p - base) / 10000:+,.1f}만원)")
    print("-" * 60)
    best = max(range(len(options)), key=lambda i: prices[i + 1])
    cheap = min(range(len(options)), key=lambda i: prices[i + 1])
    print(f" 가격이 가장 많이 오르는 업그레이드: {options[best][0]}")
    if cheap != best:
        print(f" 가격 차이가 가장 작은 업그레이드: {options[cheap][0]}")
    print("=" * 60)


# 메뉴
def main():
    bundle = load_model()
    s = bundle["scores"]
    print("=" * 56)
    print("  노트북 적정가 예측 프로그램")
    print(f"  모델: {bundle['model_name']} (테스트 R2 = {s['R2_log']:.3f})")
    print("=" * 56)

    menu = {
        "1": ("적정 가격 예측", feature_a),
        "2": ("가성비 판정", feature_b),
        "3": ("업그레이드 비용 비교", feature_c),
    }
    while True:
        print("\n메뉴")
        for key, (name, _) in menu.items():
            print(f"  {key}. {name}")
        print("  0. 종료")
        choice = input("> ").strip()
        if choice == "0":
            print("종료합니다.")
            break
        if choice in menu:
            menu[choice][1](bundle)
        else:
            print("메뉴 번호를 다시 입력해 주세요.")


if __name__ == "__main__":
    main()
