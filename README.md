# 스마트팩토리 YOLOv8 + 온톨로지 웹서비스

이전 Streamlit 사이트의 프레임별 Temporary 그래프, 누적 그래프, LLM Prompt를 유지하면서 Roboflow 학습 모델 `models/best.pt`를 연결한 버전입니다.

## v4 변경 사항 (한 화면 버전)
- 영상 분석 · 레이블링 확인 · 지식그래프 · LLM 질의응답을 탭 없이 한 화면에 표시 (LLM은 맨 오른쪽)
- 사이드바의 '최대 분석 시점 수' 삭제: 선택한 간격으로 영상 끝까지 분석 (서버 보호용 내부 상한 1200개 시점)
- 관계 추론 개선 (`factory_core.infer_relations`)
  - 워터마크·자막(logo, text)은 그래프에서 제외
  - 같은 물체를 HMI/control box로 중복 탐지하거나 같은 클래스 박스가 겹치면 하나만 유지
  - transports는 제품이 실제로 컨베이어 위(on)에 있을 때만, handles는 로봇/그리퍼가 제품과 맞닿을 때만 생성
  - 버튼·그리퍼는 contains 대신 part_of, 랙/제어함 contains는 제품·상자에만 적용
  - 관계마다 구분(위치 관측 / 규칙 후보)과 근거 문장을 저장
- 지식그래프: 물리 엔진을 끄고 고정 배치, 글씨 크게, 누적 그래프는 같은 관계를 하나로 합쳐 횟수로 표시

## 실행
```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## 한계
- 객체 추적은 위치 기반 간단 추적기이며 장면이 바뀌면 같은 물체도 새 ID를 받을 수 있습니다.
- controls·transports·handles는 온톨로지 규칙 후보이며 실제 제어를 관측한 것이 아닙니다.
- 탐지 정확도는 best.pt(라벨 이미지 55장) 성능에 따릅니다.
