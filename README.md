# Deep_learning_project

*1. 선행 연구 조사*   
- Batch Normalization: Accelerating Deep Network Training b y Reducing Internal Covariate Shift  (ICML 2015)  
- H. Zheng, F. Lin, X. Feng and Y. Chen. A Hybrid Deep Learning Model with Attention based Conv-LSTM Networks for Short-Term Traffic Flow Prediction. IEEE Transactions on Intelligent Transportation Systems, Preprint, 2020. <br />

⇒ https://github.com/suprobe/AT-Conv-LSTM : 시간축 +공간축 동시 검토 후 교통량 예측시계열 + 공간 패턴을 ConvLSTM로 처리  
⇒ https://github.com/dzhv/Spatio-Temporal-mobile-traffic-forecasting : ConvLstm기반 시간 x 공간 격자 구조  
#  

*2. 방법론* <br /> 
2-1. 데이터셋 구축 및 융합 (Multi-Source Data Fusion)  
본 연구는 단일 데이터(단속 건수)만 사용했던 기존 서울시 모델의 한계를 극복하고, 해운대구의 지역적 특성을 정밀하게 반영하기 위해 이종(Heterogeneous) 데이터를 3채널 텐서로 결합  
- 입력 데이터 구성 (3 Channels Input):  
    - Channel 1 (Dynamic): 주정차 단속 현황 (시계열 데이터). 폴더 내 분산된 4개의 단속 로그 파일을 병합하여 시간대별 패턴을 추출.  
    - Channel 2 (Static): 고정형 CCTV 설치 위치. 단속 사각지대 및 집중 단속 구역의 공간적 특징(Spatial Feature) 반영.  
    - Channel 3 (Static): POI(관심 지점) 밀도. 상업 지구, 주거 지구 등 불법주정차 유발 요인을 공간적으로 반영.  
- 공간 그리드 매핑 (Spatial Grid Mapping):  
    - 해운대구의 위/경도 좌표계를  50×50 격자(Grid)로 분할.  
    - 서울시 모델과 동일한 그리드 차원((50,50))을 유지하되, 해운대구의 좁은 면적 특성상 Grid 1칸당 해상도(Resolution)가 서울 대비 향상(Zoom-in 효과)되어 더욱 정밀한 예측 수행.  
- 데이터증강(가우시안 노이즈 주입 방법)  
    - 원본 데이터에 정규분포를 따르는 무작위 노이즈를 더하여 데이터를 변형시킴.  
    - 이는 모델이 작은 변화에 민감하게 반응하지 않고, 더 강건하게 학습되도록 돕는다.  
출처: Wen, Qingsong, et al. "Time series data augmentation for deep learning: A survey." arXiv preprint arXiv:2002.12478 (2020).
https://arxiv.org/abs/2002.12478
#  

