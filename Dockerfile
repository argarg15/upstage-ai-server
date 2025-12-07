# 베이스 이미지: 너무 최신(3.13) 말고, 안정적인 3.11 슬림 버전 사용
FROM python:3.11-slim

# Python 버퍼링 끄기 / pyc 파일 생성 방지
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# 작업 디렉터리
WORKDIR /app

# (옵션) 빌드에 필요한 기본 패키지 설치
# - 나중에 faster-whisper, numpy, torch 같은 거 들어가면 컴파일 용도로 필요할 수 있음
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
 && rm -rf /var/lib/apt/lists/*

# 의존성 먼저 복사 → 레이어 캐시 활용
COPY requirements.txt .

# Python 패키지 설치
RUN pip install --no-cache-dir -r requirements.txt

# 애플리케이션 코드 복사 (app/, adapters/, 기타 파일들)
COPY . .

# Cloud Run에서 기본으로 쓰는 포트 (정보용)
EXPOSE 8080

# Cloud Run 이 PORT 환경변수 넣어주니까 그걸 그대로 사용
# 로컬에서 docker run 할 땐 PORT가 없을 수 있어서 기본값 8080으로 처리
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8080}"]
