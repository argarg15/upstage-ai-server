# app/main.py
# ============================================================
# UpStage AI Server의 메인 엔트리포인트.
# FastAPI가 /predict, /healthz, /jobs/{job_id} 를 제공함.
# 이 파일은 스프링·프런트와 통신하는 공식 API "계약서" 역할을 한다.
# ============================================================

from fastapi import FastAPI, HTTPException, BackgroundTasks
from typing import Dict, Any
from uuid import uuid4
from datetime import datetime, timezone

from .settings import settings        # 환경변수(Project, Bucket 등)
from . import store, pipeline         # GCS I/O 유틸 + 분석 파이프라인 스텁

# Pydantic 스키마 (요청/응답/메타/에러/잡 상태)
from .schemas import (
    PredictRequest, PredictSyncOut, PredictAsyncOut,
    Meta, JobStatus, ErrorResponse
)

# FastAPI 앱 생성
app = FastAPI(
    title="UpStage AI Server",
    version="0.2.0",
    description="UpStage 분석용 AI 오케스트레이터 API (요청/응답 계약서 고정 버전)"
)

@app.get("/api/gpu-check", summary="GPU 사용 가능 여부 체크")
def gpu_check():
    return {
        "status": "ok",
        "note": "Cloud Run GPU(L4) 컨테이너. torch 기반 체크는 제거됨."
    }


# -------------------------------------------------------------------
# (임시) 인메모리 잡 저장소
# Cloud Tasks / Pub/Sub 도입 전까지 메모리 기반으로 상태를 보관한다.
# 실제 운영에서는 Redis·Cloud Tasks·Firestore 같은 외부 저장소로 교체 가능.
# -------------------------------------------------------------------
JOBS: Dict[str, Dict[str, Any]] = {}



# -------------------------------------------------------------------
# [GET] /healthz — 서버 상태 점검용
# Spring Boot 또는 Cloud Run 헬스체크에서 호출됨
# -------------------------------------------------------------------
@app.get("/api/healthz", summary="헬스체크(라이브)")
def healthz():
    return {
        "status": "ok",
        "project": settings.PROJECT,
        "bucket": settings.GCS_BUCKET
    }



# -------------------------------------------------------------------
# [GET] /jobs/{job_id}
# 비동기 모드(/predict async_mode=true) 로 제출된 잡의 상태를 조회
# -> QUEUED / RUNNING / DONE / FAILED 등 상태 반환
# -------------------------------------------------------------------
@app.get(
    "/api/jobs/{job_id}",
    response_model=JobStatus,
    summary="비동기 잡 상태 조회",
    responses={404: {"model": ErrorResponse}}
)
def get_job(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        # FastAPI에서 status 변경을 tuple로 반환하는 패턴
        return {
            "error": {
                "code": "NOT_FOUND",
                "message": "job not found",
                "job_id": job_id
            }
        }, 404
    return job



# -------------------------------------------------------------------
# [POST] /predict — 메인 엔드포인트
# 세그먼트 기반 분석 요청을 받는 곳.
# 입력: PredictRequest (session_id, script_gcs_uri, segment_gcs_uris 등)
# 출력: Sync 또는 Async 응답(PredictSyncOut / PredictAsyncOut)
# -------------------------------------------------------------------
@app.post(
    "/api/predict",
    summary="세그먼트 기반 분석 요청",
    responses={
        200: {"description": "동기/비동기 둘 중 하나의 응답 모델", "model": PredictSyncOut},
        400: {"model": ErrorResponse},
        424: {"model": ErrorResponse},  # GCS read 실패 등 외부 의존성 실패
        500: {"model": ErrorResponse},
    }
)
def predict(payload: PredictRequest, bg: BackgroundTasks):
    # -------------------------------------------------------------------
    # 메타 정보 생성 (요청 ID, 요청 시각)
    # 모든 응답에 공통적으로 들어가므로 PredictSyncOut / PredictAsyncOut 에 포함됨
    # -------------------------------------------------------------------
    req_id = str(uuid4())
    now = datetime.now(timezone.utc)
    meta = Meta(request_id=req_id, received_at=now)

    # -------------------------------------------------------------------
    # (1) payload 추가 검증 (비즈니스 검증)
    # Pydantic이 타입 검증을 해주지만,
    # pipeline.validate는 우리가 정의한 "추가 규칙"을 검사한다.
    # -------------------------------------------------------------------
    try:
        pipeline.validate(payload.model_dump())
    except Exception as e:
        return {
            "error": {
                "code": "INVALID_ARGUMENT",
                "message": str(e),        # 어떤 필드가 잘못됐는지 반환
                "request_id": req_id
            }
        }, 400

    # -------------------------------------------------------------------
    # (2) GCS에서 대본 텍스트 읽기 테스트
    # 실제 파이프라인은 여기서 스크립트를 파싱하고
    # 후속 모델(전사/속도/발음)에 전달한다.
    # -------------------------------------------------------------------
    try:
        _ = store.read_text(payload.script_gcs_uri)
    except Exception as e:
        # 424: 외부 시스템(Google Cloud Storage) 접근 실패를 의미
        return {
            "error": {
                "code": "GCS_READ_FAILED",
                "message": f"Failed to read script: {e}",
                "resource": payload.script_gcs_uri,
                "request_id": req_id
            }
        }, 424



    # -------------------------------------------------------------------
    # (3) 비동기 모드 처리
    # 클라이언트는 job_id만 받고, 나중에 /jobs/{job_id} 로 상태를 확인한다.
    # Cloud Tasks / Pub/Sub 로 쉽게 확장 가능.
    # -------------------------------------------------------------------
    if payload.async_mode:

        # job_id 생성 (request_id 기반)
        job_id = f"job_{now.strftime('%Y%m%d_%H%M%S')}_{req_id[:6]}"

        # 초기 상태 저장
        JOBS[job_id] = {
            "job_id": job_id,
            "status": "QUEUED",
            "progress": 0.0,
            "started_at": None,
            "updated_at": now
        }

        # 백그라운드 실행 작업 정의
        def _bg():
            # 실행 시작 상태로 업데이트
            JOBS[job_id].update({
                "status": "RUNNING",
                "started_at": datetime.now(timezone.utc),
                "progress": 10.0
            })

            # 실제 분석 파이프라인은 아직 스텁
            out = pipeline.run_stub(
                payload.session_id,
                store.read_text(payload.script_gcs_uri),
                payload.segment_gcs_uris,
                category=payload.category,
            )

            # 분석 완료 처리
            JOBS[job_id].update({
                "status": "DONE",
                "progress": 100.0,
                "updated_at": datetime.now(timezone.utc),
                "result_gcs_uri": None  # 실제 결과 JSON을 GCS에 저장하면 이 값 교체
            })

            # (옵션) callback_url 있으면 여기에 POST 호출 넣기 가능

        # FastAPI BackgroundTasks에 등록 → 호출 즉시 return
        bg.add_task(_bg)

        # 즉시 응답: job_id를 가진 ACK
        return PredictAsyncOut(
            meta=meta,
            accepted=True,
            mode="async",
            session_id=payload.session_id,
            submitted_segments=len(payload.segment_gcs_uris),
            job_id=job_id
        )



    # -------------------------------------------------------------------
    # (4) 동기 모드 처리
    # 요청을 기다렸다가 바로 분석 후 결과 반환
    # 실제 운영에서는 sync로 모든 작업을 다 하면 타임아웃 위험 → async 권장
    # -------------------------------------------------------------------
    out = pipeline.run_stub(
        payload.session_id,
        store.read_text(payload.script_gcs_uri),
        payload.segment_gcs_uris,
        category=payload.category,
    )
    
    # ✅ pipeline 이 돌려준 result_gcs_uri (없으면 artifacts에서라도 꺼내기)
    artifacts = out.get("artifacts") or {}
    fallback_feedback_uri = artifacts.get("feedback_gcs_uri")
    result_gcs_uri = out.get("result_gcs_uri") or fallback_feedback_uri

    return PredictSyncOut(
        meta=meta,
        accepted=out.get("accepted", True),
        mode="sync",
        session_id=payload.session_id,
        submitted_segments=len(payload.segment_gcs_uris),
        result_gcs_uri=result_gcs_uri,   # 나중에 GCS에 결과 저장하면 실제 URI 넣기
        detail=out             # 스텁 결과 (pipeline.run_stub 반환값)
    )
