# app/schemas.py  ← 새 파일로 분리 추천 (가독성/재사용)
from __future__ import annotations
from pydantic import BaseModel, Field, HttpUrl, field_validator, ConfigDict
from typing import List, Optional, Dict, Any, Literal
from datetime import datetime

def _is_gs_uri(v: str) -> str:
    if not (isinstance(v, str) and v.startswith("gs://")):
        raise ValueError("must start with 'gs://'")
    return v

# ---------- 요청 ----------
class PredictRequest(BaseModel):
    """스프링 → AI 서버로 보내는 예측 요청 (세그먼트 기반)"""
    session_id: int = Field(..., description="백엔드 세션 ID")
    script_gcs_uri: str = Field(..., description="대본 TXT의 GCS URI (gs://...)")
    segment_gcs_uris: List[str] = Field(
        ..., min_length=1,
        description="분석 대상 세그먼트 오디오들의 GCS URI 리스트"
    )
    language_code: Optional[str] = Field(
        default="ko-KR", description="(옵션) 언어 코드. 기본 ko-KR"
    )
    
    # 🔹 새로 추가: 발표 카테고리
    category: Optional[str] = Field(
        default=None,
        description="(옵션) 발표 카테고리 (예: '발표', '연설', '면접')"
    )
    
    async_mode: bool = Field(default=False, description="비동기 처리 여부")
    callback_url: Optional[HttpUrl] = Field(
        default=None,
        description="(옵션) async_mode=true일 때 완료 콜백을 보낼 URL"
    )

    # 간단한 유효성 (gs:// 체크)
    @field_validator("script_gcs_uri")
    @classmethod
    def _v_script_uri(cls, v): return _is_gs_uri(v)

    @field_validator("segment_gcs_uris")
    @classmethod
    def _v_seg_uris(cls, v):
        for u in v: _is_gs_uri(u)
        return v

    # OpenAPI 예제
    model_config = ConfigDict(json_schema_extra={
        "examples": [{
            "session_id": 42,
            "script_gcs_uri": "gs://upstage-storage-bucket/sessions/42/script/script_v1.txt",
            "segment_gcs_uris": [
                "gs://upstage-storage-bucket/sessions/42/segments/sha8/seg_000_0-60000.wav",
                "gs://upstage-storage-bucket/sessions/42/segments/sha8/seg_001_60000-120000.wav"
            ],
            "language_code": "ko-KR",
            "category": "발표",
            "async_mode": False
        }, {
            "session_id": 42,
            "script_gcs_uri": "gs://upstage-storage-bucket/sessions/42/script/script_v1.txt",
            "segment_gcs_uris": [
                "gs://upstage-storage-bucket/sessions/42/segments/sha8/seg_000_0-60000.wav"
            ],
            "language_code": "ko-KR",
            "category": "면접",
            "async_mode": True,
            "callback_url": "https://backend.example.com/api/ai-callback"
        }]
    })

# ---------- 응답(공통 메타) ----------
class Meta(BaseModel):
    request_id: str = Field(..., description="요청 상관관계 ID")
    received_at: datetime = Field(..., description="서버가 요청 수신한 시각(UTC ISO-8601)")

# ---------- /predict 동기/비동기 응답 ----------
class PredictSyncOut(BaseModel):
    meta: Meta
    accepted: bool = True
    mode: Literal["sync"] = "sync"
    session_id: int
    submitted_segments: int = Field(..., ge=1)
    result_gcs_uri: Optional[str] = Field(
        default=None,
        description="최종 결과 JSON의 GCS 경로(동기 처리 시)"
    )
    detail: Optional[Dict[str, Any]] = Field(
        default=None, description="추가 정보(디버그/요약)"
    )

    model_config = ConfigDict(json_schema_extra={
        "examples": [{
            "meta": {
                "request_id": "7b9a9c01-9c7f-4c63-8c2e-8b65a4e20a1e",
                "received_at": "2025-11-13T07:35:12.345Z"
            },
            "accepted": True,
            "mode": "sync",
            "session_id": 42,
            "submitted_segments": 2,
            "result_gcs_uri": "gs://upstage-storage-bucket/sessions/42/analysis/result_v1.json",
            "detail": {
                "note": "stub-only; plug real pipeline later",
                "duration_ms": 1234
            }
        }]
    })

class PredictAsyncOut(BaseModel):
    meta: Meta
    accepted: bool = True
    mode: Literal["async"] = "async"
    session_id: int
    submitted_segments: int = Field(..., ge=1)
    job_id: str = Field(..., description="비동기 잡 ID")

    model_config = ConfigDict(json_schema_extra={
        "examples": [{
            "meta": {
                "request_id": "07b6f9b4-6d65-4b1c-8d6a-7d2de0a76a1b",
                "received_at": "2025-11-13T07:35:12.345Z"
            },
            "accepted": True,
            "mode": "async",
            "session_id": 42,
            "submitted_segments": 2,
            "job_id": "job_20251113_073512_abcdef"
        }]
    })

# ---------- 잡 상태 조회 ----------
class JobStatus(BaseModel):
    job_id: str
    status: Literal["QUEUED", "RUNNING", "DONE", "FAILED"]
    progress: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    started_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None
    result_gcs_uri: Optional[str] = None
    error: Optional[Dict[str, Any]] = None

    model_config = ConfigDict(json_schema_extra={
        "examples": [{
            "job_id": "job_20251113_073512_abcdef",
            "status": "RUNNING",
            "progress": 60.0,
            "started_at": "2025-11-13T07:35:12.345Z",
            "updated_at": "2025-11-13T07:40:12.345Z"
        }, {
            "job_id": "job_20251113_073512_abcdef",
            "status": "DONE",
            "result_gcs_uri": "gs://upstage-storage-bucket/sessions/42/analysis/result_v1.json",
            "started_at": "2025-11-13T07:35:12.345Z",
            "updated_at": "2025-11-13T07:41:00.001Z"
        }]
    })

# ---------- 에러 공통 ----------
class ErrorResponse(BaseModel):
    error: Dict[str, Any]

    model_config = ConfigDict(json_schema_extra={
        "examples": [{
            "error": {
                "code": "GCS_READ_FAILED",
                "message": "Failed to read script",
                "resource": "gs://upstage-storage-bucket/sessions/42/script/script_v1.txt",
                "request_id": "7b9a9c01-9c7f-4c63-8c2e-8b65a4e20a1e"
            }
        }]
    })
