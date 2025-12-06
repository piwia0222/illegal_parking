# 시공간 모듈 기반 불법주정차 탐지

### 1. 선행 연구 조사
- Batch Normalization: Accelerating Deep Network Training b y Reducing Internal Covariate Shift  (ICML 2015)  
- H. Zheng, F. Lin, X. Feng and Y. Chen. A Hybrid Deep Learning Model with Attention based Conv-LSTM Networks for Short-Term Traffic Flow Prediction. IEEE Transactions on Intelligent Transportation Systems, Preprint, 2020.
  
⇒ https://github.com/suprobe/AT-Conv-LSTM : 시간축 +공간축 동시 검토 후 교통량 예측시계열 + 공간 패턴을 ConvLSTM로 처리  
⇒ https://github.com/dzhv/Spatio-Temporal-mobile-traffic-forecasting : ConvLstm기반 시간 x 공간 격자 구조  

#   

### 2. 방법론  
**2-1. 데이터셋 구축 및 융합 (Multi-Source Data Fusion)**  
본 연구는 단일 데이터(단속 건수)만 사용했던 기존 서울시 모델의 한계를 극복하고, 해운대구의 지역적 특성을 정밀하게 반영하기 위해 이종(Heterogeneous) 데이터를 3채널 텐서로 결합  
- **입력 데이터 구성 (3 Channels Input):**  
    - Channel 1 (Dynamic): 주정차 단속 현황 (시계열 데이터). 폴더 내 분산된 4개의 단속 로그 파일을 병합하여 시간대별 패턴을 추출.  
    - Channel 2 (Static): 고정형 CCTV 설치 위치. 단속 사각지대 및 집중 단속 구역의 공간적 특징(Spatial Feature) 반영.  
    - Channel 3 (Static): POI(관심 지점) 밀도. 상업 지구, 주거 지구 등 불법주정차 유발 요인을 공간적으로 반영.  
- **공간 그리드 매핑 (Spatial Grid Mapping):**  
    - 해운대구의 위/경도 좌표계를  50×50 격자(Grid)로 분할.  
    - 서울시 모델과 동일한 그리드 차원((50,50))을 유지하되, 해운대구의 좁은 면적 특성상 Grid 1칸당 해상도(Resolution)가 서울 대비 향상(Zoom-in 효과)되어 더욱 정밀한 예측 수행.  
- **데이터증강(가우시안 노이즈 주입 방법):**  
    - 원본 데이터에 정규분포를 따르는 무작위 노이즈를 더하여 데이터를 변형시킴.  
    - 이는 모델이 작은 변화에 민감하게 반응하지 않고, 더 강건하게 학습되도록 돕는다.  
⇒ 출처: Wen, Qingsong, et al. "Time series data augmentation for deep learning: A survey." arXiv preprint arXiv:2002.12478 (2020).  https://arxiv.org/abs/2002.12478 <br /><br /> 
  
**2-2. 데이터 전처리 (Preprocessing Pipeline)**  
시공간 데이터의 희소성(Sparsity)과 불균형을 해소하고, 모델의 학습 안정성을 확보하기 위해 다음과 같은 전처리 파이프라인을 적용  
- 로그 변환 (Log Transformation): `Log(1+x)` 변환을 적용하여, 특정 핫스팟에만 값이 집중되는 왜도(Skewness) 문제를 완화하고 데이터 분포를 정규화.  
- 관심 영역 크로핑 (ROI Cropping): 50×50 그리드 중 데이터가 존재하지 않는(산지 등) 상단 30개 행(Row)을 제거하여 연산 효율성 증대 및 노이즈 감소.  
- 정규화 (MinMax Scaling): 3개 채널의 값 범위를 0~1 사이로 스케일링하여 채널 간 가중치 불균형 방지.  
- 슬라이딩 윈도우 (Sliding Window): 과거 14시간(Sequence)의 데이터를 입력받아 향후 1시간의 불법주정차 패턴을 예측하도록 데이터셋 구성. <br /><br /> 
  
**2-3. 모델 아키텍처 (Model Architecture)**  
시계열 데이터의 시간적 특성과 지도 데이터의 공간적 특성을 동시에 학습하기 위해 ConvLSTM(Convolutional LSTM) 기반의 딥러닝 모델을 설계  
- **핵심 구조: 3-Layer ConvLSTM**  
    - Input: (Batch, Time=14, Channel=3, Height, Width)  
    - Hidden Dimension: 128 (충분한 특징 추출을 위한 고차원 매핑)  
    - Kernel Size: 3×3 (인접 그리드 간의 공간적 상관관계 학습)  
- **성능 최적화 기법:**  
    - Batch Normalization: 각 ConvLSTM Cell 출력단에 배치 정규화를 적용하여 `Internal Covariate Shift` 문제를 해결하고 학습 속도 및 수렴 안정성 향상.  
⇒ AMP (Automatic Mixed Precision) 사용이유 : RTX 4090 GPU 환경에서 FP16과 FP32를 혼합 사용하여 메모리 사용량을 줄이고 학습 속도를 가속화. <br /><br />

**2-4. 전이 학습 전략 (Transfer Learning Strategy)**  
데이터가 풍부한 서울시 모델의 지식을 데이터가 상대적으로 적은 부산 해운대구 모델로 이식하기 위해 부분적 전이 학습(Partial Transfer Learning) 기법을 제안함  
- 문제 정의 (Domain Shift): Source(서울, 1채널)와 Target(부산, 3채널) 간의 입력 차원 불일치 문제 발생.  
- 미세 조정 (Fine-tuning): 전이된 가중치가 급격히 손실되는 것을 방지하기 위해, 학습률(Learning Rate)을 기존 `1e-4`에서 `1e-5`로 낮춰 안정적인 미세 조정 수행.  
# 

### 3. 비교 실험 및 성능 검증 (Comparative Evaluation)  
본 연구에서 제안하는 '다채널 전이학습 기반 ConvLSTM' 모델의 유효성을 검증하기 위해, 기존의 시계열 예측 모델들과 비교 실험을 수행함 <br /><br /> 
  
**[1단계] 서울시 데이터 기반 최적 모델 구조 탐색 (Model Selection)**  
첫 번째 단계에서는 데이터가 풍부한 서울시 데이터를 활용하여, 시공간 예측에 가장 적합한 **딥러닝 아키텍처**를 선정하는 비교 실험을 수행함.  
- **비교 대상 (Candidates):**  
    1. LSTM: 시계열 데이터 처리에 특화되었으나 공간 정보가 소실되는 1차원 모델.  
    2. ConvLSTM: 시공간 정보를 동시에 학습할 수 있는 3차원 모델.  
    3. ConvLSTM + BatchNorm: ConvLSTM에 배치 정규화를 적용하여 학습 안정성을 강화한 모델.  
- **실험 목적:**  
    - 단순 시계열 모델(LSTM) 대비 시공간 모델(ConvLSTM)의 우수성 입증.  
    - Batch Normalization 적용 유무에 따른 수렴 속도 및 예측 정확도 비교.  
- **예상 결과 및 결론:**  
    - LSTM은 전체적인 단속 건수 추이는 따라가지만, 국소적인 핫스팟 예측에 실패.  
    - ConvLSTM + BatchNorm 모델이 가장 낮은 오차율(MSE)과 높은 설명력(R²)을 기록하여, 이를 전이 학습을 위한 'Pre-trained Teacher Model'로 선정. <br /><br />
    
**[2단계] 부산 해운대구 전이 학습 효과 검증 (Methodology Validation)**  
두 번째 단계에서는 1단계에서 선정된 최적 모델(ConvLSTM+BN)을 부산 해운대구에 적용하되, 전이 학습(Transfer Learning) 기법의 실효성*을 검증하는 실험을 수행예정.  
- **비교 대상 (Scenarios):**  
    1. Baseline A (LSTM - Busan): 부산 데이터로 학습한 단순 시계열 모델. (공간 정보 부재의 한계 확인)  
    2. Baseline B (ConvLSTM+BN - Scratch): 서울 모델의 가중치 없이, 부산 데이터만으로 처음부터(Random Init) 학습한 모델  
    3. Proposed (ConvLSTM+BN - Transfer): 서울 모델의 가중치를 초기값으로 사용하고, 부산 데이터로 미세 조정(Fine-tuning)한 모델.  
- **실험 목적:**  
    - 데이터가 상대적으로 부족한 해운대구 환경에서 전이 학습이 아무것도 없는 환경에서 학습 하는 것보다 얼마나 효율적인지 증명.  
    - 초기 학습 곡선(Learning Curve) 비교를 통해 빠른 수렴(Convergence) 확인.  
- **평가 지표:** MSE, MAE, R² Score (테스트 셋 기준) <br /><br />  

**[3단계] 성능 평가 지표 (Evaluation Metrics)**  
모델의 예측 성능은 회귀 분석의 대표적인 지표 3가지를 사용하여 정량적으로 평가함.  
- MSE (Mean Squared Error): 예측값과 실제값 차이의 제곱 평균. 큰 오차(이상치)에 민감하게 반응하여 모델의 안정성을 평가.  
- MAE (Mean Absolute Error): 예측값과 실제값 차이의 절대값 평균. 실제 불법주정차 발생 건수와 얼마나 차이가 나는지 직관적으로 파악.  
- R² Score (Coefficient of Determination): 모델이 데이터의 분산을 얼마나 잘 설명하는지 나타내는 지표. 시공간 패턴의 설명력을 검증하는 핵심 지표. <br /><br />
   
연구 방법 요약  
<img width="1024" height="559" alt="Image" src="https://github.com/user-attachments/assets/8e54f57c-9d7e-4076-ba4f-8a0f6488b67c" />  <br /><br /> 

제안모델 (convlstm+BN (Batch Norm, 배치정규화) + POI (관심구역))
<img width="1024" height="559" alt="Image" src="https://github.com/user-attachments/assets/ef82d4d3-8de5-464c-bda6-2a98e96b822a" /> <br /><br /> 
# 

### 4. 실험결과(현재 1단계 서울시 불법주정차 예측 실험)  
**4-1. 증강데이터 검증(t-test)**
- 귀무가설 (H0): "원본 데이터와 증강 데이터의 평균은 같다.(우리가 원하는 상황)
- 대립가설 (H1): "원본 데이터와 증강 데이터의 평균은 다르다. (우리가 원하지 않는 상황)

```명령줄  
Data Augmentation Verification] (p-value Test)
  - Original Mean: 0.104293
  - Augmented Mean: 0.104293
  - T-test p-value: 0.996644 > 0.05
```  

⇒ 결론 : 데이터 증강본은 원본과 차이가 없다는 것을 증명함 <br /><br /> 

**4-2. baseline model: LSTM**
- 학습 그래프  
<img width="863" height="547" alt="Image" src="https://github.com/user-attachments/assets/503d3302-28de-46d0-8ca4-12cf956816c8" />  
- 시각화  
<img width="1183" height="1190" alt="Image" src="https://github.com/user-attachments/assets/a6504b4b-7f2a-4641-9741-8bab55313214" />  
- [LSTM 결과] R2=0.8861, MSE=0.008926, MAE=0.030424  <br /><br />
 
**4-3.convlstm + batch Normalization**  
- 학습 그래프  
<img width="855" height="547" alt="Image" src="https://github.com/user-attachments/assets/71772cd8-9b4b-4b7d-9da6-353e6677b086" />  
- 시각화  
<img width="1183" height="1190" alt="Image" src="https://github.com/user-attachments/assets/35a1f779-a71c-4963-a9af-18dfd1b74bee" />  
- [convlstm+Batch Norm 결과]: R2=0.8909, MSE=0.008551, MAE=0.034485 <br /><br />

**4-4. convLSTM**  
- 학습 그래프  
<img width="835" height="528" alt="Image" src="https://github.com/user-attachments/assets/c57ebaf3-8b22-4953-96e7-032fa1288ab3" />  
- 시각화  
<img width="1183" height="1190" alt="Image" src="https://github.com/user-attachments/assets/5af2e97a-50c1-4933-8001-b32b0cf4c85e" />
- [ConvLSTM 결과]  R2=0.8953, MSE=0.008202, MAE=0.032564 <br /><br />
  
- 행(row) : 테스트 데이터 중 무작위로 뽑은 3가지 시간대(샘플)를 의미하며, 각 열(Column)은 다음을 나타냄  
- **왼쪽 (Actual): 정답지 (실제 데이터)**  
    - 실제 해당 시간에 불법 주정차가 어디서 얼마나 발생했는지를 나타냄  
    - 밝은 노란색/흰색일수록 불법 주정차가 많이 발생한 '핫스팟(Hotspot)' 지역  
    - 검은색/붉은색은 발생 빈도가 낮은 지역  
- **가운데 (Predicted - LSTM): 답안지 (모델의 예측)**  
    - 학습된 ConvLSTM 모델이 "이 시간대에는 여기에 불법 주정차가 생길 거야"라고 예측한 결과  
    - 왼쪽의 'Actual'과 모양이 비슷할수록 모델이 예측을 잘한 것  
- **오른쪽 (Diff): 오답 노트 (차이)**  
    - `|실제값 - 예측값|`의 차이를 보여줌  
    - 파란색: 차이가 거의 없음 (예측 성공)  
    - 붉은색: 차이가 큼 (예측 실패)  
    - 이 부분이 전체적으로 파란색에 가까울수록 성능이 좋은 것 <br /><br />

**4-5. 성능 비교**  
<img width="923" height="391" alt="Image" src="https://github.com/user-attachments/assets/b0427587-537d-498b-b8a8-d986faf3e364" />  
