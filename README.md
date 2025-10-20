## AI Top 100 - Rally (Quest 4)

전투 로그(JSON)로부터 특징을 만들고, 분석(Q1~Q5) 및 테스트 전투(Q6) 승자 예측 파일을 생성하는 파이프라인이 `quest4folder/`에 구현되어 있습니다.

### 폴더 개요
- `quest4folder/`
  - `train_battles.json`, `test_battles.json`
  - `requirements.txt`
  - `run_all.py` (일괄 실행)
  - `src/`
    - `io_utils.py`: JSON 로드/정규화(`at: "x,y"` 좌표 지원)
    - `geometry.py`: 중심/전방/분산/거리, 단일 유닛 NaN 가드
    - `matching.py`: 1:1 매칭
    - `features.py`: 팀/매치업/배틀 피처
    - `modeling.py`: LightGBM 학습/예측
    - `analysis_q1toq5.py`: Q1~Q5 산출(로지스틱/상관)
    - `predict_q6.py`: Q6 제출 파일 생성
  - `outputs/` (산출물 저장)

### 빠른 시작
```bash
cd quest4folder
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 분석(Q1~Q5)
```bash
python -m src.analysis_q1toq5 --train train_battles.json --out outputs
```
생성물: `q1_onevone.csv`, `q2_frontback.csv`, `q3_formation.json`, `q4_relations.csv`, `q5_validation.json`

### 예측(Q6)
```bash
python -m src.predict_q6 --train train_battles.json --test test_battles.json --out outputs/predictions.json
```
형식: `[{"id": "test_001", "winner": "red"}, ...]`

### 일괄 실행
```bash
python run_all.py --train train_battles.json --test test_battles.json --outdir outputs
```

### 참고
- 단일 유닛 팀의 분산/공분산 처리로 NaN이 발생하지 않도록 가드되어 있습니다.
- 전방/후방 효과(Q2), 진형 우세(Q3), 진술 검증(Q5)은 로지스틱/상관 등 통계 근거를 함께 산출합니다.
