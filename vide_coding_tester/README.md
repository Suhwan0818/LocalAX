# 미니 프로젝트: 바이브 코딩 2종

## 진행 방식
- 로컬 환경 · VS Code에서 각 프로젝트 폴더를 root로 열고 Claude Code 확장 실행
- 구현에 필요한 개념·수식·파라미터는 오늘 배운 내용을 바탕으로 사람이 직접 정리해 Claude Code에 전달
- 아래 한 줄 설명만 그대로 붙여 넣으면 동작하지 않음 · 사람이 내용을 채워야 완성됨

## 폴더 구조
```
.
├── README.md
├── vram/
│   └── data/
│       └── {모델명}/
│           └── config.json
└── sampling/
```

## 프로젝트
1. vram/ → vram_calc.html: 모델 정보를 넣으면 이 GPU에 올라가는지 알려주는 계산기 (무엇을 더해야 하는지는 직접 정리 · 모델 정보는 Hugging Face 모델 페이지의 config.json 참고)
   - 먼저 수행: data/ 안 폴더의 config.json을 읽어 계산하는 것부터 시작 · 화면 입력은 그 다음
2. sampling/ → sampling_playground.html: 다음 토큰 확률 분포가 설정값에 따라 어떻게 바뀌는지 보여주는 놀이터 (어떤 설정값이 있고 어떤 순서로 적용되는지는 직접 정리)

## 실행 순서
1. VS Code → File → Open Folder → vram 또는 sampling
2. Claude Code 확장 실행 · 정리한 개념·수식을 전달하며 구현
3. 완료 후 html 열어 확인 · 다음 프로젝트 진행
