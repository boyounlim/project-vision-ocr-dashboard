# 멀티모달 OCR 분석 및 데이터 정제 대시보드 실습 프로젝트 🚀

본 프로젝트는 제공된 원본 이미지(영수증 120장, 수기 설문지 120장)와 정형 기준 데이터(`ground_truth_multimodal_240.csv`)를 활용하여 **OCR 데이터 추출, 전처리, 품질 분석, 결측치 보간 및 정규화, 그리고 Streamlit 임원 보고용 대시보드 시각화**까지 일련의 전 과정을 실습해 볼 수 있는 실무 중심 프로젝트형 교육 과정입니다.

수강생 분들은 코드를 직접 작성하거나 복잡하게 수정할 필요 없이, 인공지능 에이전트 Antigravity에 단계별 프롬프트를 차례로 요청하는 것만으로 전체 분석 및 대시보드 파이프라인을 완성할 수 있습니다.

---

## 📂 1. 프로젝트 폴더 구조

준비된 실습 폴더의 최종 트리 구조는 다음과 같습니다. 

```text
project2_vision_ocr_dashboard/
├─ data/
│  ├─ source_structured/                     # 정답 기준 데이터 및 스키마
│  │  ├─ ground_truth_multimodal_240.csv     # 1:1 매칭 정답 기준 데이터 (CSV)
│  │  ├─ ground_truth_multimodal_240.xlsx    # 정답 기준 데이터 (Excel)
│  │  ├─ ground_truth_multimodal_240.jsonl   # 정답 기준 데이터 (JSONL)
│  │  ├─ ground_truth_schema.json            # 정밀 필드 스키마 정의
│  │  └─ image_contact_sheet_preview.jpg     # 전체 이미지 미리보기 밀착인화 이미지
│  ├─ input_images/                          # OCR 처리할 입력 원본 이미지 폴더 (240장)
│  │  ├─ receipts/                           # 영수증 이미지 (120장, 'R-xxxx' 매칭)
│  │  └─ surveys/                            # 수기 설문지 이미지 (120장, 'S-xxxx' 매칭)
│  ├─ ocr/                                   # [실습] OCR 처리 결과 및 이미지 전처리 파일 저장소
│  │  └─ preprocessed_images/                # [실습] 전처리 강화된 이미지들이 저장될 위치
│  └─ processed/                             # [실습] 정제 및 결측치 보완이 완료된 엑셀 데이터 저장소
├─ app/                                      # [실습] Streamlit 대시보드 파일 위치
├─ reports/                                  # [실습] 품질 평가 및 검증 리포트 저장소
├─ final_output/                             # [실습] 최종 산출물 취합 및 압축 저장소
├─ prompts/                                  # 가이드용 프롬프트 및 오류 대응 팁 제공 폴더
├─ requirements.txt                          # 프로젝트 실습 필수 파이썬 라이브러리 목록
└─ README.md                                 # 본 프로젝트 실습 가이드 (현재 파일)
```

---

## 🛣️ 2. 실습 프롬프트 시퀀스 로드맵

수강생 분들은 다음 **10단계 프롬프트 시퀀스**를 복사하여 Antigravity에 순서대로 전달하며 학습을 진행하게 됩니다.

| 단계 | 프롬프트 구분 | 주요 작업 내용 | 생성 결과물 및 저장 경로 |
| :---: | :--- | :--- | :--- |
| **1** | **폴더 구조 확인** | 실습 기본 환경 및 폴더 생성 | `data/ocr`, `data/processed`, `reports`, `app` 등 생성 |
| **2** | **데이터-이미지 매칭 검증** | CSV 정답 데이터와 실제 이미지 1:1 매칭 상태 검사 | `reports/data_image_validation_report.txt` |
| **3** | **OCR 추출기 생성** | 영수증 & 설문지 OCR 스크립트 작성 및 시뮬레이션 모드 지원 | `data/ocr/ocr_extracted_raw.csv` |
| **4** | **이미지 전처리 추가** | OpenCV 기반 그레이스케일, 이진화, 대비 향상, 노이즈 제거 | `data/ocr/preprocessed_images/`, `preprocessing_used` 컬럼 |
| **5** | **OCR 품질 분석** | 정답 데이터와 OCR 추출 값 정밀 비교 및 정확도 산출 | `reports/ocr_quality_report.xlsx`, `ocr_quality_summary.txt` |
| **6** | **결측치 정제 및 정규화** | 문서 조건별 날짜/금액/설문점수 보간 및 수기의견 처리 | `data/processed/ocr_cleaned_dataset.xlsx` |
| **7** | **Streamlit 대시보드** | OCR 성공률, 카테고리별 매출, 만족도 및 결측치 보완 차트 구축 | `app/vision_dashboard.py` |
| **8** | **임원 보고용 디자인 개선** | 네이비 & 화이트 & 민트 계열 테마, 가로형 KPI, 필터 추가 | 대시보드 UI 고도화 |
| **9** | **화면 검증 및 자동 수정** | Antigravity 내장 브라우저 구동 및 시각적 레이아웃 보정 | `reports/dashboard_visual_check.txt` |
| **10**| **최종 산출물 압축** | 최종 엑셀 데이터, 리포트, 대시보드를 final_output에 정리 및 ZIP 압축 | `final_output/`, `final_output.zip` |

---

## 🛠️ 3. 시작하기 전 로컬 환경 준비 사항

실습을 원활히 시작하기 위해 로컬 PC 환경에 필요한 패키지를 먼저 설치해 주셔야 합니다.

1.  **가상환경 생성 및 활성화 (선택 사항)**:
    ```bash
    python -m venv venv
    # Windows
    .\venv\Scripts\activate
    # macOS/Linux
    source venv/bin/activate
    ```

2.  **의존성 패키지 설치**:
    제공된 `requirements.txt` 파일을 이용하여 필요한 라이브러리를 일괄 설치합니다.
    ```bash
    pip install -r requirements.txt
    ```

---

## 💡 4. 실습 중 발생할 수 있는 주요 예외 사항 대응 (Troubleshooting)

실습 진행 중 발생하는 오류나 원하는 분석 결과가 나오지 않을 경우, `prompts/troubleshooting_prompts_project2_with_source_data.txt`에 수록된 대처 방안 프롬프트를 사용하여 에이전트에게 간편하게 보정 요청을 할 수 있습니다.
*   **이미지 미매칭 오류**: 경로 대소문자나 구분자(`\` vs `/`) 문제 자동 감지 및 변환 요청
*   **한글 OCR 판독 실패**: OpenCV 기반 전처리 보정 강화
*   **금액 숫자 오탐지**: 정규 표현식을 사용한 쉼표, 원화 기호 제거 후 숫자만 추출
*   **설문 점수 결측**: 평균 점수 보간 또는 라디오 버튼 이미지 영역 좌표 매핑 검출 보완
*   **Streamlit 실행 차단**: 포트 충돌 대처(포트 번호 변경 실행) 등

---

자, 이제 모든 준비가 완료되었습니다! **[프롬프트 2]** 단계(`데이터-이미지 매칭 검증`)를 복사하여 에이전트 Antigravity에게 전달하여 다음 단계 실습을 바로 이어 가세요! 🚀
