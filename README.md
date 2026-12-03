# 노트북 적정가 예측 프로그램

데이터과학과인공지능 과제 (데이터 기반 예측 모델 및 서비스 개발하기)

노트북 사양(CPU, RAM, SSD, 화면 등)을 입력하면 그 사양의 노트북이 보통 얼마 정도인지 예측해 주는 CLI 프로그램입니다.
노트북 1,303대의 사양·가격 데이터로 회귀 모델을 학습했고, 테스트셋에서 R² 0.91(로그 가격 기준), 0.83(실제 가격 기준)이 나왔습니다.

## 실행 방법

```bash
pip install -r requirements.txt
python train.py   # 모델 학습 후 laptop_model.joblib 저장 (1분 정도)
```


## 파일

- `train.py` : 전처리, 모델 비교, 튜닝, 모델 저장
- `laptop_model.joblib` : 학습된 모델
- `data/laptop_price.csv` : 원본 데이터
- `figures/` : 보고서 그래프에 쓴 요약표(csv)

## 참고

- 원본 데이터의 가격은 유로라서 1유로 = 1,700원으로 환산해서 보여줍니다. 데이터가 2017~2018년쯤 모델이라 요즘 시세와는 차이가 있습니다.
- 데이터: Kaggle "Laptop Price" 데이터셋 (Muhammet Varlı). CSV 파일은 https://github.com/trizkynoviandy/laptop-price-prediction 의 dataset/laptop_price.csv 를 받았습니다.
- 강의 예제 코드: https://github.com/cgsong0730/ds_and_ai
