# 정확도 99.9%의 ECG 모델, 처음 보는 환자에게도 통할까?

**사물인터넷 Project 2 · 오전반 10조 · 수행 수준: 구동**
이가영(팀장) · 박소윤 · 르하그바 문에르덴

CLINet의 공개 코드를 분석하고 Google Colab에서 직접 구동하여, **데이터 분할 방식(환자 내 vs 환자 간)이 성능에 주는 영향**을 확인한 저장소입니다.

---

## 1. 주제와 선정 논문

| 구분 | 내용 |
|---|---|
| 주제 | 심전도(ECG) 부정맥 분류 |
| 서베이 논문 | C. Ding, T. Yao, C. Wu, J. Ni, “Advances in deep learning for personalized ECG diagnostics: A systematic review addressing inter-patient variability and generalization constraints,” *Biosensors and Bioelectronics*, vol. 271, 117073, 2025. [doi:10.1016/j.bios.2024.117073](https://doi.org/10.1016/j.bios.2024.117073) |
| 구현체 논문 | A. Mantravadi et al., “CLINet: A novel deep learning network for ECG signal classification,” *Journal of Electrocardiology*, 2024. [doi:10.1016/j.jelectrocard.2024.01.004](https://doi.org/10.1016/j.jelectrocard.2024.01.004) |
| 원본 저장소 | https://github.com/CandleLabAI/CLINet-ECG-Classification-2024 (MIT License) |

**핵심 질문:** 논문이 보고한 높은 정확도(MIT-BIH 99.94%)가 학습에 없던 새로운 환자에게도 유지되는가?

---

## 2. 저장소 구성

```
iot-project2-clinet-10/
├── README.md
├── notebooks/
│   └── CLINet_코드검증_10조.ipynb     # 전체 실험 노트북 (Colab에서 "모두 실행")
├── results/                          # 우리가 실행해서 얻은 결과
│   ├── results.json                  # 실험 1·2의 모든 수치와 혼동행렬
│   ├── exp2_table.csv                # 실험 2 요약 표
│   ├── exp1_nearest.png              # 실험 1 그림
│   └── exp2_compare.png              # 실험 2 그림
└── THIRD_PARTY_LICENSE_CLINet.txt    # 원본 CLINet 코드의 MIT 라이선스
```

---

## 3. 실행 방법

### 환경
- **권장:** Google Colab, 런타임 유형 **T4 GPU**
- Python 3.10 이상, TensorFlow 2.16 이상(Keras 3), `wfdb`, `scikit-learn`, `pandas`, `matplotlib`
- Colab에는 TensorFlow가 이미 설치되어 있고, `wfdb`는 노트북 첫 셀에서 자동으로 설치합니다.

### 데이터
- **MIT-BIH Arrhythmia Database** (PhysioNet, 약 100 MB)
- 노트북 3번 셀이 `wfdb.dl_database("mitdb", "mitdb")`로 자동으로 내려받습니다.
- PhysioNet 다운로드가 느릴 때(20분 이상)는 3번 셀을 멈추고 아래 명령으로 ZIP을 받은 뒤 3번 셀부터 다시 실행합니다.

```bash
wget -q --show-progress -O mitdb.zip https://physionet.org/static/published-projects/mitdb/mit-bih-arrhythmia-database-1.0.0.zip
unzip -q -o mitdb.zip && rm -rf mitdb && mv mit-bih-arrhythmia-database-1.0.0 mitdb
```

### 명령어
**Colab**
1. `notebooks/CLINet_코드검증_10조.ipynb`를 Colab에서 엽니다 (파일 → 노트 업로드, 또는 GitHub 탭에서 이 저장소 주소 입력).
2. 런타임 → 런타임 유형 변경 → **T4 GPU**
3. 런타임 → **모두 실행**. 마지막 셀이 `clinet_check_10조.zip`(결과 표·그림)을 내려받습니다.

**로컬 (GPU 권장)**
```bash
pip install tensorflow wfdb scikit-learn pandas matplotlib jupyter
jupyter nbconvert --to notebook --execute notebooks/CLINet_코드검증_10조.ipynb --output executed.ipynb
```

### 소요 시간 (Colab T4 기준, 우리가 실행한 값)
| 단계 | 시간 |
|---|---|
| MIT-BIH 다운로드 + 박동 추출 | 약 3~10분 |
| 실험 1 | 약 1분 |
| 실험 2-① 무작위 분할 학습 (5 epoch, 1 epoch ≈ 7분) | 34.3분 |
| 실험 2-② 환자 단위 분할 학습 (5 epoch) | 23.6분 |

> 노트북 1번 셀의 `EPOCHS`(기본 5), `BATCH`(32), `SEED`(10)로 설정을 바꿀 수 있습니다. 두 실험은 항상 같은 값을 사용합니다.

---

## 4. 수행 내역 (직접 구동 · 수정한 부분)

### 4.1 공개 코드 분석
| 대상 | 원본 코드에서 확인한 내용 |
|---|---|
| ICCAD 분할 | 대회 제공 분할(`data/iccad/data-indices`)은 학습 60명·시험 16명으로 환자가 겹치지 않음(직접 확인). 그러나 `src/main.py`는 이를 쓰지 않고 `os.listdir` 순서대로 클래스별 80:20을 새로 나눔 → 같은 환자가 양쪽에 섞일 수 있음 |
| MIT-BIH 분할 | `train_test_split(trainData, test_size=0.20)` — 박동 단위 무작위 분할, 환자 ID 미사용 |
| 검증 데이터 | `validation_data`로 시험 데이터를 사용하고 `ModelCheckpoint(monitor='val_accuracy')`로 최고 시점 저장 → 시험 데이터로 epoch 선택 |
| MIT-BIH 로더 | `range(1, len(records))`로 첫 레코드(100) 제외, 입력 정규화 없음 |

### 4.2 직접 구동하며 수정한 부분
- 원본 `network.py` · `involution.py`의 **구조를 그대로** 노트북에 옮기고, import만 Keras 3(`from tensorflow import keras`)에 맞게 정리했습니다. 파라미터 수 **296,560개**로 논문의 297K와 일치합니다.
- 원본은 Kaggle CSV 형식의 MIT-BIH를 읽지만, 여기서는 PhysioNet 원본을 `wfdb`로 읽고 **같은 규칙**(첫 채널 원시값, R파 ±625 샘플, AAMI 5클래스, 정규화 없음)으로 박동을 추출했습니다.
- 시험 데이터로 최적 epoch를 고르지 않도록 체크포인트 선택을 빼고, **마지막 epoch**로 평가했습니다.
- 실행 시간 때문에 원본의 50 epoch 대신 **5 epoch**로 학습했습니다(두 조건 동일).

### 4.3 추가한 실험
- **실험 1 — 데이터 중복 확인:** 원본 방식(레코드 100 제외, 47개 레코드, 박동 단위 80:20)으로 나눈 뒤, 학습·시험에 동시에 들어간 레코드 수와 “가장 비슷한 학습 박동이 같은 레코드인 비율”을 계산
- **실험 2 — 분할 방식 비교:** DS1·DS2의 같은 44개 레코드에서 ① 박동 단위 무작위 80:20, ② 환자 단위 DS1→DS2(de Chazal 등, 2004)로 같은 CLINet을 학습해 정확도·Macro-F1·클래스별 재현율 비교

---

## 5. 결과

### 실험 1 — 원본 방식이면 같은 환자가 섞인다
| 항목 | 값 |
|---|---|
| 학습·시험에 모두 들어간 레코드 | **47 / 47** |
| 같은 레코드의 박동이 학습에도 있는 시험 박동 | **100%** (21,404개) |
| 가장 비슷한 학습 박동이 같은 레코드인 비율 | **84.2%** (우연이면 2.1%) |

![실험 1](results/exp1_nearest.png)

### 실험 2 — 처음 보는 환자에게는?
| 지표 | ① 무작위 분할 (원본 방식) | ② 환자 단위 DS1→DS2 |
|---|---|---|
| 학습 / 시험 박동 | 80,435 / 20,109 | 50,926 / 49,618 |
| 정확도 | 98.64% | 93.76% |
| Macro-F1 (N·S·V·F) | 88.68% | **46.83%** |
| 재현율 S | 84.01% | **3.48%** |
| 재현율 V | 93.59% | 74.41% |
| 재현율 F | 62.34% | **0.00%** |

DS2 시험 박동을 모두 N이라고 예측해도 정확도는 **89.02%**입니다. ②에서 S 박동 1,837개 중 1,770개(96%)를 N으로 판정했습니다.

![실험 2](results/exp2_compare.png)

**결론:** 높은 정확도는 새로운 환자에서의 신뢰성을 뜻하지 않습니다. 환자 단위 평가와 클래스별 지표 보고가 필요하며, 가벼운 모델에 개인화(미세조정·도메인 적응)를 결합하는 방향을 제안합니다.

### 한계
- 5 epoch(원본 50), 시드 1개(10)로 한 번씩 실행
- ICCAD 데이터는 실행하지 않고 코드 분석만 수행
- DS1/DS2에서도 레코드 201·202는 같은 사람의 기록

---

## 6. 참고 및 라이선스
- 모델 구조 코드는 CandleLabAI의 [CLINet-ECG-Classification-2024](https://github.com/CandleLabAI/CLINet-ECG-Classification-2024)(MIT License, © 2024 CandleLabAI)를 바탕으로 했습니다. 원본 라이선스 전문은 `THIRD_PARTY_LICENSE_CLINet.txt`에 있습니다.
- MIT-BIH Arrhythmia Database: G. B. Moody and R. G. Mark, IEEE EMB Magazine 20(3), 2001 / PhysioNet (Goldberger et al., Circulation 2000).
- P. de Chazal, M. O’Dwyer, R. B. Reilly, IEEE TBME 51(7), 2004 (DS1/DS2 분할).
