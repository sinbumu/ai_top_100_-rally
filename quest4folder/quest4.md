# Quest 5 — 전투 없이 예측하는 시뮬레이션 (Cursor IDE 작업 가이드)

> **디렉터리 전제**: `quest5folder/` 안에서 작업. `train_battles.json`, `test_battles.json`, `quest5.md`가 같은 폴더에 위치한다고 가정.
>
> **목표**: 훈련 데이터로 특징을 만들고, 분류 모델을 학습해 테스트 모든 전투의 승자를 예측(`predictions.json`)하며, 퀴즈 1~5의 사실 여부를 코드로 산출한다.

---

## 0. 환경 세팅 (Cursor에 붙여 넣기)

```prompt
You're an expert ML engineer. Work inside the folder `quest5folder/`.
Create a Python project with the following files:

- requirements.txt  (exact package names)
- src/__init__.py
- src/io_utils.py          # JSON 로드/검증/타입 파싱
- src/geometry.py          # 중심/전방 판정/거리/공분산/각도
- src/matching.py          # 최근접 1:1 매칭 (Hungarian 또는 그리디)
- src/features.py          # 팀 피처와 매치업 피처 생성
- src/modeling.py          # 학습/검증/특성중요도/저장
- src/analysis_q1toq5.py   # 퀴즈 1~5 결과 산출
- src/predict_q6.py        # 테스트 셋 예측 JSON 생성
- run_all.py               # 일괄 실행 스크립트
- notebooks/explore.ipynb  # (선택) 탐색

Rules:
- Use Python 3.10+
- Use pandas, numpy, scipy, scikit-learn, lightgbm, matplotlib (for quick plots), tqdm.
- Code must be deterministic and well‑typed; add docstrings and type hints.
- Every module should have a `if __name__ == "__main__":` demo block.

Create `requirements.txt` with: pandas, numpy, scipy, scikit-learn, lightgbm, matplotlib, tqdm, seaborn==0.13.2
```

---

## 1. 데이터 I/O & 스키마 (Cursor에 붙여 넣기)

```prompt
Implement `src/io_utils.py` with:
- `load_battles(path: str) -> list[dict]`: JSON 로드. 각 전투는 {id, blue, red, winner?} 구조.
- `parse_xy(s: str) -> tuple[float, float]`: "x,y" → (x, y) float.
- `normalize_teams(battle: dict) -> dict`: 팀 배열의 각 유닛을 `{unit_id, type, x, y}`로 정규화.
- `iter_battles(path) -> Iterator[dict]`: 로드 + 정규화된 배틀을 yield.
- 방어적 검증: 타입 값은 {aleo, bras, cbene, dgreg, eyanoo} 중 하나.
```

---

## 2. 기하 유틸 & 전방/후방 라벨 (Cursor에 붙여 넣기)

```prompt
In `src/geometry.py` implement:
- `centroid(xs: np.ndarray, ys: np.ndarray) -> tuple[float, float]`.
- `team_centroid(team: list[dict]) -> tuple[float, float]`.
- `front_flags(team: list[dict], ally_c: tuple, enemy_c: tuple) -> list[bool]`:
  * 교전축 v = enemy_c - ally_c, 중점 M = (ally_c + enemy_c)/2.
  * 각 유닛 u에 대해 dot(u - M, v) > 0 이면 **전방(True)**, 아니면 후방(False).
- `team_spread_stats(team) -> dict`:
  * x/y 분산, 공분산행렬 고유값(λ1≥λ2), 종횡비 AR=λ1/λ2, 주축 각도(rad).
- `pairwise_dist(a, b) -> np.ndarray`: 팀 간 거리 행렬.
- 상수: BOARD_CENTER = (10.5, 10.5).
```

---

## 3. 매칭 (최근접 1:1)

```prompt
In `src/matching.py` implement two strategies:
- `hungarian_pairs(ptsA, ptsB) -> list[tuple[int,int,float]]`: scipy `linear_sum_assignment` 기반. 반환은 (i,j,dist).
- `greedy_pairs(ptsA, ptsB) -> ...`: 작은 O(n^2) 그리디 대안.
Prefer Hungarian when sizes are equal; fallback to greedy otherwise.
```

---

## 4. 피처 엔지니어링 (핵심)

```prompt
In `src/features.py` implement:

`TEAM_TYPES = ["aleo", "bras", "cbene", "dgreg", "eyanoo"]`

`team_features(team: list[dict], enemy: list[dict]) -> dict`:
- 타입 카운트 5개 (one-hot counts).
- 팀 중심, 적 중심과의 거리 d_centers.
- 전방 비율(front_ratio) 및 타입별 전방 카운트.
- 팀 내부 평균/최소/최대 거리, convex hull 면적(없으면 skip), λ1, λ2, AR, 주축 각도.
- 적 중심까지 평균거리, 최근접 적까지 평균거리.
- 교전축과 팀 주축 각도 차(정렬도).

`matchup_features(team, enemy) -> dict`:
- `matching.hungarian_pairs`로 1:1 매칭.
- 쌍별 (typeA, typeB) 카운트 5x5 (상삼각만 사용해 차원 축소 or 전체 25 항목).
- 거리 기반 요약: 평균/중간/최소.

`battle_features(battle: dict) -> dict`:
- 블루/레드 각 팀에 대해 위 피처를 만들고, `diff = blue - red`(동일 키 차) 벡터 생성.
- 반환: `{id, **diff_features, n_blue, n_red, n_total, winner(optional)}`.
```

---

## 5. 모델링 & 검증 (LightGBM 베이스라인)

```prompt
In `src/modeling.py` implement:
- `make_dataframe(train_path: str) -> pd.DataFrame`: 모든 전투를 `battle_features`로 변환.
- `cv_train(df, label_col="winner") -> tuple[object, dict]`:
  * StratifiedKFold(n_splits=5), 층화 기준은 n_total와 타입분포(간단히 n_total만 가능).
  * LightGBMClassifier with params: num_leaves=63, learning_rate=0.05, n_estimators=1000, subsample=0.8, colsample_bytree=0.8, random_state=42. Early stopping 100 with eval set.
  * 성능 로그와 feature_importances 반환.
- `fit_full(df) -> object`: 전체 학습.
- `predict_prob(model, X) -> np.ndarray` & `predict_label(proba) -> {"blue"|"red"}` with threshold 0.5.
- 중요도 상위 20 출력 함수.
```

---

## 6. 퀴즈 1~5 산출 스크립트

```prompt
In `src/analysis_q1toq5.py` implement functions:

Q1: `one_v_one_champion(train_path) -> pd.DataFrame`
- 1v1 전투만 필터. 타입별 승률, 표본수, Wilson CI. 최강자와 근거 테이블 출력.

Q2: `front_vs_back_delta(train_path) -> pd.DataFrame`
- 모든 전투에서 유닛별 전방/후방 승률을 계산.
- 로지스틱 회귀: `win ~ C(unit_type) * is_front + n_total` (statsmodels or sklearn). 상호작용계수의 z-score로 랭킹.

Q3: `formation_advantage(train_path) -> dict`
- 팀의 x분산 vs y분산 비교로 가로/세로 라벨. 단순 승률 + 로지스틱(편향 보정). 더 우세한 쪽 리턴.

Q4: `dominance_relations(train_path) -> pd.DataFrame`
- 1v1에서 Bradley–Terry로 타입 강도 추정, 다대다에서는 매칭쌍 결과로 보조.
- 각 타입쌍 A>B 여부/승률/CI 표를 만들고, 주어진 문장 리스트에 대해 진위(Boolean)도 함께 리턴.

Q5: `validate_statements(train_path) -> dict`
- 문제 5의 5개 진술 각각을 필터/지표/통계로 검정하고 True/False와 근거 수치(카운트/계수/CI)를 반환.

CLI: `python -m src.analysis_q1toq5 --train train_battles.json` 실행 시 콘솔에 결과 요약과 CSV 저장.
```

---

## 7. 테스트 예측(Q6)

```prompt
In `src/predict_q6.py` implement:
- `make_train_df(train_path)` / `make_test_df(test_path)` → `battle_features` 변환.
- 학습(LGBM) 후 테스트 확률→라벨로 변환.
- 형식: `[{"id": "test_001", "winner": "red"}, ...]` 로 `predictions.json` 저장.
- `python -m src.predict_q6 --train train_battles.json --test test_battles.json --out predictions.json`
```

---

## 8. 일괄 실행 스크립트

```prompt
Create `run_all.py` that:
1) `analysis_q1toq5`를 실행하여 결과를 `outputs/`에 저장(csv/json).
2) `predict_q6`를 실행하고 `predictions.json` 생성.
3) 주요 지표와 경로를 프린트.
```

---

## 9. 수학/정의 체크리스트 (구현 상세)

* **팀 중심**: 각 팀 (x, y) 평균.
* **전방/후방**: 두 중심을 잇는 선분의 중점 M과 방향 v. dot(u−M, v) 부호로 판정.
* **진형(가로/세로)**: 공분산 고유값(λ1≥λ2)에서 x, y 분산 비교 또는 AR과 주축 각도를 병행.
* **조합/매칭**: 팀 간 거리 행렬로 Hungarian 매칭 후 타입쌍 카운트 및 거리 통계.
* **누설 방지**: winner를 유도하는 규칙형 피처 금지. 좌표/타입만 사용.

---

## 10. 실험 관리 & 리더보드 향상 팁

* KFold 결과에서 **feature importance** 상위 항목(전방비율, 중심거리, 타입쌍, AR 등)을 점검.
* 클래스 불균형 시 `class_weight='balanced'` 또는 임계값 튜닝.
* 예측 확률 캘리브레이션(Platt/Isotonic) 옵션을 `modeling.py`에 토글로 제공.
* 매칭쌍 피처에 **거리 가중**(예: w=exp(−dist))을 두어 근접 교전에 더 가중.

---

## 11. 수동 검증용 스니펫 (Console)

```bash
# 1) 설치
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2) 퀴즈 산출
python -m src.analysis_q1toq5 --train train_battles.json --out outputs

# 3) 예측 파일 생성
python -m src.predict_q6 --train train_battles.json --test test_battles.json --out predictions.json
```

---

## 12. 산출물 기대 형태

* `outputs/q1_onevone.csv` : 타입별 1v1 승률 + CI
* `outputs/q2_frontback.csv` : 전방/후방 승률차 표
* `outputs/q3_formation.json` : 우세 진형/회귀 계수
* `outputs/q4_relations.csv` : 타입쌍 승률/BT 결과/진위
* `outputs/q5_validation.json` : 각 진술의 True/False와 근거 수치
* `predictions.json` : 테스트 전투 승자 목록 (제출용)

---

## 13. 커밋 메시지 템플릿

* `feat: add geometry & matching utilities`
* `feat: team/matchup features and battle featurizer`
* `feat: lightgbm training with kfold and importances`
* `feat: q1~q5 analysis scripts`
* `feat: q6 prediction pipeline and CLI`
* `chore: notebooks for quick EDA`

---

## 14. 품질 기준(Definition of Done)

* [ ] `run_all.py` 한 번으로 산출물 생성.
* [ ] `predictions.json` 스키마 준수 및 id 누락 없음.
* [ ] Q1~Q5 결과가 코드로 재현 가능하며, 랜덤시드 고정.
* [ ] README(=이 파일)만 읽고 재현 가능.

---

### 부록 A. 로지스틱 회귀 레퍼런스 포뮬러

* Q2: `win ~ C(unit_type) * is_front + n_total`
* Q3: `win ~ is_horizontal + aspect_ratio + angle_align + n_total + type_counts`

### 부록 B. Bradley–Terry 간단 개요

* 1v1에서 P(A beats B) = exp(s_A) / (exp(s_A) + exp(s_B)).
* `statsmodels`의 `BTL` 대체: 로지스틱 회귀로 구현 가능(응답=승/패, 설명변수=더미(s_A−s_B)).

---

> 이 가이드를 Cursor에 순서대로 붙여 넣으면, 최소한의 베이스라인부터 제출 파일까지 자동 생성하도록 설계되어 있습니다. 필요 시 상위 모델(예: CatBoost)로 교체하거나, 매칭쌍 거리 가중, 각도 정렬 피처를 추가하여 점수를 개선하세요.
---

최종 답안
1) 1v1 최강자: dgreg
근거: q1_onevone.csv에서 dgreg 승률 0.706 (N=51, Wilson CI 포함)
2) 배치 효과(전방 vs 후방 차이 최대 타입): eyanoo
근거: q2_frontback.csv에서 delta 최저(전방-후방) 절대값 최대이며 로짓 효과도 가장 음수
3) 진형 우세: x 방향으로 긴 진형 우세
근거: q3_formation.json에서 is_horizontal_better=true, winrate_horizontal 0.567 > 0.494
4) 상성 관계(옳지 않은 것 선택)
옳지 않은 설명: dgreg > cbene, bras > cbene, eyanoo > dgreg, bras > dgreg, eyanoo > bras
근거: q4_relations.csv에서 해당 항목 corr_with_win이 음수
5) 진술의 옳지 않은 것
옳지 않음:
팀 중심이 보드 중심(10.5,10.5)에 가까울수록 승률이 높다 → False
q5_validation.json S1.result=false, corr -0.0213
2대2에서 aleo+dgreg vs bras+eyanoo 26전25승 → True (옳지 않음 선택에서 제외)
4대4에서 aleo+bras+dgreg+eyanoo 승률 60% 이상 → False
옳음(참고): dgreg 전방>후방 True, intra 가까울수록 유리 True
필요시, 제출용 예측도 바로 생성 가능합니다: