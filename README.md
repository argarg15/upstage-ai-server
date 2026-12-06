# Upstage AI Server

발표 음성을 분석하는 FastAPI 서버입니다. GCS에 저장된 대본과 음성을 받아 전사하고, 말하기 속도·불필요한 표현·대본 대비 발음 결과를 계산합니다. Spring 백엔드의 분석 요청을 처리하는 별도 서비스입니다.

## 주요 기능

- `faster-whisper`를 이용한 한국어 음성 전사
- 전사 결과를 바탕으로 말하기 속도와 불필요한 표현 분석
- 대본과 전사 결과를 비교한 발음 분석
- 분석 지표 계산 및 선택적 LLM 피드백 생성
- 전사 결과와 생성된 피드백을 GCS에 저장

현재 파이프라인은 요청에 여러 음성 URI가 들어와도 **첫 번째 파일만 분석**합니다. `async_mode`를 사용할 수 있지만 작업 상태는 서버 메모리에 저장되므로 재시작하면 사라집니다.

## 기술 구성

- Python 3.11, FastAPI, Uvicorn
- faster-whisper, PyTorch
- Google Cloud Storage, Vertex AI 또는 Ollama 연동
- Docker 실행 설정 포함

## 실행 준비

1. Python 3.11 환경에서 의존성을 설치합니다.
2. `PROJECT`, `GCS_BUCKET`을 사용할 GCP 환경에 맞게 설정하고, GCS 접근 권한을 가진 Google 인증 정보를 준비합니다. 로컬에서는 `GOOGLE_APPLICATION_CREDENTIALS`를 사용할 수 있습니다.
3. CPU에서 실행한다면 `ASR_DEVICE=cpu`, `ASR_COMPUTE=int8`로 설정합니다. 기본값은 CUDA GPU용입니다.
4. 필요하면 `BASELINE_MODEL_PATH=app/baseline/baseline_model.json`을 설정합니다. 기본 경로는 컨테이너 내부의 `/app/baseline/baseline_model.json`입니다.
5. 불필요한 표현 분석은 기본적으로 Vertex AI를 사용합니다. 로컬 Ollama를 쓰려면 `FILLER_BACKEND=ollama`와 `FILLER_OLLAMA_HOST`를 설정합니다. 자연어 피드백은 `FEEDBACK_ENABLE=1`일 때만 생성합니다.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8080
```

실행 후 `http://localhost:8080/docs`에서 API 형식을 확인할 수 있습니다. 실제 분석에는 GCS의 대본·음성 파일과 모델 실행 환경이 필요합니다.

## API 개요

| 경로 | 내용 |
| --- | --- |
| `GET /api/healthz` | 서버 상태 확인 |
| `POST /api/predict` | 대본·음성 URI를 받아 분석 실행 |
| `GET /api/jobs/{job_id}` | 비동기 작업 상태 조회 |
| `GET /api/gpu-check` | 간단한 상태 응답 |

`POST /api/predict`에는 `session_id`, `script_gcs_uri`, `segment_gcs_uris`가 필요합니다. 동기 요청은 분석 결과를 응답에 포함하고, 비동기 요청은 `job_id`를 반환합니다. 자세한 필드는 `/docs`에서 확인할 수 있습니다.

## 현재 범위

자연어 피드백은 기본 설정에서 꺼져 있습니다. 이 경우 피드백 파일의 GCS URI는 반환되지 않을 수 있습니다. `gpu-check`는 실제 GPU 장치를 검사하지 않습니다. 이 저장소에는 자동화 테스트가 없으며, GCS·모델·Vertex AI 또는 Ollama를 포함한 전체 실행 검증은 별도로 필요합니다.
