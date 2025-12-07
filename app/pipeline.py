# app/pipeline.py
# -------------------------------------------------------------------
# 목적:
#   FastAPI 서버가 받은 요청을 실제 AI 분석 파이프라인에 연결하는 핵심 모듈.
#   - validate(...) : /predict 입력에 대한 추가 비즈니스 검증
#   - run_stub(...) : "스텁"이란 이름이지만 이제 실제 파이프라인을 호출
#
# 현재 플로우 (전체 음성 1개 기준):
#   1) GCS에서 오디오 파일(bytes) 다운로드 (segment_gcs_uris[0])
#   2) faster-whisper로 전체 음성 전사 → ASR JSON
#   3) ASR JSON 기반 속도 분석(speed_analyze.analyze_speed_dict)
#   4) ASR JSON 기반 잉여표현 분석(detect_filler.run_detect_filler)
#      → clean_text(필러 제거 텍스트) 생성
#   5) script TXT vs clean TXT로 발음 분석(pronounce_fw.analyze_pronunciation)
#   6) 위 결과들을 합쳐 LLM 피드백 입력용 feedback_data 구성
#   7) (옵션) Vertex/OLLAMA LLM으로 자연어 피드백 생성
#   8) ASR / 최종 피드백을 GCS에 JSON/TXT로 저장
# -------------------------------------------------------------------

from __future__ import annotations

from typing import Dict, Any, List, Optional
import os
import json

from .settings import settings
from . import store

# adapters
from .adapters.transcribe_n import load_asr, transcribe_audio_bytes
from .adapters.speed_analyze import analyze_speed_dict
from .adapters.detect_filler import run_detect_filler
from .adapters.pronounce_fw import analyze_pronunciation

# -------------------------------------------------------------------
# baseline model load
# -------------------------------------------------------------------
import json
import os

BASELINE_PATH = os.getenv("BASELINE_MODEL_PATH", "/app/baseline/baseline_model.json")

def load_baseline_model():
    try:
        with open(BASELINE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print("[BASELINE] load failed:", e)
        return None

BASELINE_MODEL = load_baseline_model()

# LLM 피드백 (옵션)
try:
    from .adapters.generate_feedback_final import generate_feedback_text, build_all_metrics
    _HAS_FEEDBACK_LLM = True
except Exception:
    _HAS_FEEDBACK_LLM = False


# -------------------------------------------------------------------
# 환경변수 기반 설정 (없으면 기본값)
# -------------------------------------------------------------------
ASR_MODEL_NAME = os.getenv("ASR_MODEL_NAME", "large-v3")
ASR_DEVICE = os.getenv("ASR_DEVICE", "cuda")          # Cloud Run GPU: "cuda" 권장
ASR_COMPUTE = os.getenv("ASR_COMPUTE", "float16")     # L4 에서 float16 권장

FILLER_BACKEND = os.getenv("FILLER_BACKEND", "vertex")     # "vertex" | "ollama"
FILLER_MODEL   = os.getenv("FILLER_MODEL", "qwen2.5:3b-instruct")
FILLER_OLLAMA_HOST = os.getenv("FILLER_OLLAMA_HOST", "http://localhost:11434")

FEEDBACK_ENABLE  = os.getenv("FEEDBACK_ENABLE", "0")       # "1" 이면 LLM 피드백 호출
FEEDBACK_BACKEND = os.getenv("FEEDBACK_BACKEND", "vertex") # "vertex" | "ollama"
FEEDBACK_STYLE   = os.getenv("FEEDBACK_STYLE", "standard") # "standard"|"detailed"|"bullet"
FEEDBACK_LANG    = os.getenv("FEEDBACK_LANG", "ko")        # "ko"|"en"


# -------------------------------------------------------------------
# ✅ 요청 데이터 유효성 검증
# -------------------------------------------------------------------
def validate(payload: Dict[str, Any]) -> None:
    """
    /predict 요청에서 받은 JSON payload의 기본 필드를 검사.
    - Pydantic이 1차 타입/형식을 검증하지만,
      여기서 비즈니스 규칙(세그먼트 개수 제한 등)을 추가로 체크한다.

    기대 payload 예:
    {
        "session_id": 5,
        "script_gcs_uri": "gs://.../sessions/5/script/script_v1.txt",
        "segment_gcs_uris": [
            "gs://.../sessions/5/original.m4a"
        ],
        "language_code": "ko-KR",
        "async_mode": false
    }
    """
    sid = payload.get("session_id")
    if not isinstance(sid, int) or sid <= 0:
        raise ValueError("session_id 는 양의 정수여야 합니다.")

    script_uri = payload.get("script_gcs_uri")
    if not (isinstance(script_uri, str) and script_uri.startswith("gs://")):
        raise ValueError("script_gcs_uri 는 'gs://...' 형식의 문자열이어야 합니다.")

    segs = payload.get("segment_gcs_uris")
    if not isinstance(segs, list) or not segs:
        raise ValueError("segment_gcs_uris 는 최소 1개 이상의 'gs://...' URI 리스트여야 합니다.")
    if len(segs) > 32:
        # 안전장치: 실수로 수백 개 보내는 상황 방지
        raise ValueError("segment_gcs_uris 개수가 너무 많습니다. (최대 32개까지 허용)")

    for u in segs:
        if not (isinstance(u, str) and u.startswith("gs://")):
            raise ValueError("segment_gcs_uris 안의 모든 값은 'gs://...' 형식의 문자열이어야 합니다.")


# -------------------------------------------------------------------
# 내부 유틸: feedback_data 구성 (LLM prompt용 집계 JSON)
# -------------------------------------------------------------------
def _build_feedback_payload(
    session_id: int,
    speed_result: Dict[str, Any],
    filler_result: Optional[Dict[str, Any]],
    pron_result: Optional[Dict[str, Any]],
    category: Optional[str] = None,
    baseline_group: Optional[Dict[str, Any]] = None,  # 👈 추가
) -> Dict[str, Any]:

    """
    generate_feedback_final.build_prompt 가 기대하는 형태에 맞춰
    baseline / speed / filler / pronounce 섹션을 간단하게 구성한다.
    (정확한 baseline 모델 대신, 관측 속도 기반의 '임시 baseline' 사용)
    """
    speed_summary = (speed_result or {}).get("summary", {}) or {}
    duration_sec = float(speed_summary.get("duration") or 0.0)
    wpm = speed_summary.get("WPM")
    
    # 🔹 카테고리: 없으면 기본 "발표"
    cat = category or "발표"

    # ---- baseline (모델 기반 or 임시) ----
    if baseline_group:
        # _pick_group_from_model 이 "mu" 를 넣어줬을 수도 있고,
        # baseline_model.json 구조 그대로 "mu_hat"만 있을 수도 있으니까 둘 다 케어
        mu_raw = baseline_group.get("mu")
        if mu_raw is None:
            mu_raw = baseline_group.get("mu_hat")

        mu = float(mu_raw) if mu_raw is not None else None
        ok_thr = float(baseline_group.get("ok_threshold_pct", 20.0))
        warn_thr = float(baseline_group.get("warn_threshold_pct", 40.0))
        source_model = BASELINE_MODEL.get("model_type") if isinstance(BASELINE_MODEL, dict) else "baseline_model"
        sd = baseline_group.get("sd")  # 있으면 같이 기록, 없으면 None
    else:
        # baseline_group 이 없으면 예전처럼 "임시 baseline = 관측 user WPM"
        mu = float(wpm) if wpm is not None else None
        ok_thr = 20.0
        warn_thr = 40.0
        source_model = None
        sd = None

    baseline = dict(
        category=cat,
        mu=mu,
        sd=sd,
        ok_threshold_pct=ok_thr,
        warn_threshold_pct=warn_thr,
        source_model=source_model,
    )


    # ---- speed ----
    speed = dict(
        overall_wpm=wpm,
        duration_sec=duration_sec,
        delta_pct_p90=None,
        delta_pct_p50=None,
        mean_delta_pct_vs_baseline=0.0,
        delta_pct_p90_vs_thresholds=dict(
            value=0.0,
            ok_pct=ok_thr,
            warn_pct=warn_thr,
            status="OK",
        ),
    )

    # ---- filler ----
    filler_summary = (filler_result or {}).get("summary", {}) or {}
    fil_cnt = int(filler_summary.get("filler_count") or 0)
    fil_dur = float(filler_summary.get("filler_duration_sec") or 0.0)
    fil_per_min = filler_summary.get("fillers_per_minute")
    if fil_per_min is None and duration_sec > 0:
        fil_per_min = fil_cnt / (duration_sec / 60.0)
    dur_pct = None
    if duration_sec > 0:
        dur_pct = (fil_dur / duration_sec) * 100.0

    filler = dict(
        count=fil_cnt,
        duration_sec=fil_dur,
        filler_per_min=fil_per_min,
        filler_duration_pct=dur_pct,
        raw_filler_json=None,
        raw_filler_timeline_csv=None,
    )

    # ---- pronounce ----
    pron_summary = pron_result or {}
    # pronounce_fw 요약 키를 LLM용 키로 매핑
    pronounce = {
    "wer": pron_summary.get("wer"),
    "coverage": pron_summary.get("coverage"),
    "sub": pron_summary.get("subs"),
    "ins": pron_summary.get("ins"),
    "del": pron_summary.get("dels"),   # 이제 OK!
    "wer_numaware": None,
    "wer_strict": None,
    "raw_pron_summary": None,
    }

    # meta 정도만 간단히
    meta = dict(
        inputs=dict(
            session_id=session_id,
        ),
        options=dict(
            category=cat,
        ),
    )

    return {
        "baseline": baseline,
        "speed": speed,
        "filler": filler,
        "pronounce": pronounce,
        "meta": meta,
    }


# -------------------------------------------------------------------
# ✅ 실제 파이프라인 (이름은 run_stub 유지)
# -------------------------------------------------------------------
def run_stub(
    session_id: int, 
    script_txt: str, 
    segment_uris: List[str],
    category: Optional[str] = None,
    ) -> Dict[str, Any]:
    """
    현재는 '전체 음성 1개'를 기준으로 동작한다.
    - segment_uris[0] 을 전체 오디오 파일로 간주하고 GCS에서 다운로드한다.
    - 나머지 URI가 있더라도, 현재 구현에서는 사용하지 않는다.

    인자:
        session_id  : 백엔드 세션 ID
        script_txt  : GCS에서 읽어온 발표 대본 내용 (텍스트)
        segment_uris: GCS 오디오 파일 경로 리스트 (최소 1개, 첫 번째를 전체 음성으로 사용)

    반환:
        dict (FastAPI 응답 detail에 그대로 들어가는 JSON)
    """
    if not segment_uris:
        raise ValueError("segment_uris 가 비어 있습니다. 최소 1개의 오디오 GCS URI가 필요합니다.")

    audio_gs_uri = segment_uris[0]  # 전체 음성 파일로 사용
    # -------------------------------------------------------------------
    # 1) GCS에서 오디오 bytes 다운로드
    # -------------------------------------------------------------------
    audio_bytes = store.read_bytes(audio_gs_uri)

    # -------------------------------------------------------------------
    # 2) faster-whisper 로 전체 음성 전사
    # -------------------------------------------------------------------
    model = load_asr(
        model_name=ASR_MODEL_NAME,
        device=ASR_DEVICE,
        compute_type=ASR_COMPUTE,
    )
    asr_json = transcribe_audio_bytes(
        model,
        audio_bytes,
        language="ko",
    )
    # asr_json 구조: {"audio_path":..., "language":..., "duration":..., "model":..., "segments":[...]}
    duration = float(asr_json.get("duration") or 0.0)
    
    # -------------------- DEBUG: ASR 원문 확인 --------------------
    try:
        first_seg = (asr_json.get("segments") or [{}])[0]
        debug_asr_text = first_seg.get("text", "")
        print(
            "[DEBUG-ASR] session_id=", session_id,
            "| first_seg_text=", repr(debug_asr_text[:100]),
            flush=True,
        )
    except Exception as e:
        print("[DEBUG-ASR] logging failed:", repr(e), flush=True)
    # --------------------------------------------------------------

    # -------------------------------------------------------------------
    # 3) 속도 분석 (WPM, timeline 등)
    # -------------------------------------------------------------------
    speed_result = analyze_speed_dict(
        asr_json,
        include_timeline=True,
        window=10.0,
        hop=1.0,
    )

    # 3.5) baseline 기반 속도 편차/변동성 계산
    speed_summary = speed_result.get("summary") or {}
    timeline = speed_result.get("timeline") or []

    # 🔹 baseline 선택
    baseline_group = None
    if BASELINE_MODEL:
        # 필요할 때만 import (순환 참조 방지용)
        from .adapters.feedback_aggregate_final import _pick_group_from_model
        baseline_group = _pick_group_from_model(BASELINE_MODEL, category)
    if not baseline_group:
        # baseline 모델이 없으면, 관측 WPM 기준 임시 baseline
        baseline_group = {
            "mu": speed_summary.get("WPM"),
            "ok_threshold_pct": 20.0,
            "warn_threshold_pct": 40.0,
        }

    mu = baseline_group.get("mu")
    user_wpm = speed_summary.get("WPM")

    # 🔹 평균 속도 편차(%)
    mean_delta = None
    if isinstance(mu, (int, float)) and mu > 0 and isinstance(user_wpm, (int, float)):
        mean_delta = (user_wpm - mu) / mu * 100.0

    # 🔹 타임라인 변동성 (P90 / P50)
    deltas: list[float] = []
    if isinstance(mu, (int, float)) and mu > 0:
        for row in timeline:
            wpm_t = row.get("WPM")
            if isinstance(wpm_t, (int, float)) and wpm_t > 0:
                deltas.append(abs(wpm_t - mu) / mu * 100.0)

    delta_p90 = None
    delta_p50 = None
    if deltas:
        deltas_sorted = sorted(deltas)
        n = len(deltas_sorted)
        # 0~(n-1) 인덱스 기준 근사 P90/P50
        delta_p90 = deltas_sorted[int(0.9 * (n - 1))]
        delta_p50 = deltas_sorted[int(0.5 * (n - 1))]

    # 🔹 summary에 기록 (build_all_metrics 에서 사용)
    speed_summary["mean_delta_pct_vs_baseline"] = mean_delta
    speed_summary["delta_pct_p90"] = delta_p90
    speed_summary["delta_pct_p50"] = delta_p50
    
        # ✅ 응답 JSON 용량 줄이기: speed.timeline 제거
    if isinstance(speed_result, dict):
        speed_result.pop("timeline", None)

    # -------------------------------------------------------------------
    # 4) 잉여표현 감지 + clean_text 생성
    # -------------------------------------------------------------------
    filler_result = None
    clean_text = None
    filler_error = None
    try:
        filler_result, clean_text = run_detect_filler(
            asr_json,
            backend=FILLER_BACKEND,
            model=FILLER_MODEL,
            host=FILLER_OLLAMA_HOST,
            bin_sec=10.0,
            include_hedge=False,
        )
    except Exception as e:
        # 실패해도 전체 파이프라인이 터지지 않도록 폴백
        filler_error = str(e)
        # 그냥 전사된 텍스트를 전부 이어붙여 clean_text로 사용
        clean_text = " ".join(
            (seg.get("text") or "").strip()
            for seg in asr_json.get("segments", [])
        )
        filler_result = {
            "items": [],
            "summary": {
                "duration_sec": duration,
                "filler_count": 0,
                "filler_duration_sec": 0.0,
                "fillers_per_minute": 0.0,
                "filler_seconds_per_minute": 0.0,
                "candidate_count": 0,
                "model": None,
                "include_hedge": False,
            },
            "timeline": [],
            "meta": {
                "audio_path": asr_json.get("audio_path", ""),
                "error": filler_error,
            },
        }
        
    # ✅ 응답 JSON 용량 줄이기: filler.timeline 제거
    if isinstance(filler_result, dict):
        filler_result.pop("timeline", None)


    # -------------------------------------------------------------------
    # 5) 발음 분석 (script TXT vs clean TXT)
    # -------------------------------------------------------------------
    pron_result = None
    pron_error = None
    
    # -------------------- DEBUG: script / clean 텍스트 확인 --------------------
    try:
        print(
            "[DEBUG-TEXT] session_id=", session_id,
            "| script_txt=", repr((script_txt or "")[:100]),
            "| clean_text=", repr((clean_text or "")[:100]),
            flush=True,
        )
    except Exception as e:
        print("[DEBUG-TEXT] logging failed:", repr(e), flush=True)
    # -------------------------------------------------------------------------
    if script_txt:
        try:
            pron_result_full = analyze_pronunciation(
            script_text=script_txt,
            clean_text=clean_text or "",
            keep_digits=False,
            context_window=2,
        )
        
            if isinstance(pron_result_full, dict):
                # 1) alignment 제거
                pron_result_full.pop("alignment", None)

            if "summary" in pron_result_full:
                summary = pron_result_full["summary"] or {}
                if isinstance(summary, dict):
                    # 2) subs_examples_head / wrong_examples 제거
                    summary.pop("subs_examples_head", None)
                    summary.pop("wrong_examples", None)
                pron_result = summary
            else:
                pron_result = pron_result_full
        except Exception as e:
            pron_error = str(e)
            pron_result = {"error": pron_error}
    else:
        pron_result = None



    # -------------------------------------------------------------------
    # 6) LLM 피드백 입력용 feedback_data 구성
    # -------------------------------------------------------------------
    feedback_data = _build_feedback_payload(
        session_id=session_id,
        speed_result=speed_result,
        filler_result=filler_result,
        pron_result=pron_result or {},
        category=category,
        baseline_group=baseline_group,
    )

    # 내부에 에러가 있었으면 메타에 기록
    if filler_error or pron_error:
        feedback_data.setdefault("meta", {}).setdefault("errors", {})
        if filler_error:
            feedback_data["meta"]["errors"]["filler"] = filler_error
        if pron_error:
            feedback_data["meta"]["errors"]["pronounce"] = pron_error
    
     # -------------------------------------------------------------------
    # 6.5) [METRICS] 구조화 점수 JSON 생성
    # -------------------------------------------------------------------
    metrics = None
    if _HAS_FEEDBACK_LLM:
        try:
            # weights_for_score=None 이면 기본 [40,35,25] 사용
            metrics = build_all_metrics(feedback_data, weights_for_score=None)
        except Exception as e:
            print("[METRICS] build_all_metrics failed:", repr(e), flush=True)
            metrics = None

    # -------------------------------------------------------------------
    # 7) (옵션) LLM으로 자연어 피드백 생성
    # -------------------------------------------------------------------
    feedback_text: Optional[str] = None
    llm_error: Optional[str] = None

    if FEEDBACK_ENABLE == "1" and _HAS_FEEDBACK_LLM:
        try:
            feedback_text = generate_feedback_text(
                feedback_data,
                backend=FEEDBACK_BACKEND,
                style=FEEDBACK_STYLE,
                lang=FEEDBACK_LANG,
                # temperature / max_tokens 은 기본값 사용
            )
        except Exception as e:
            llm_error = str(e)
    elif FEEDBACK_ENABLE == "1" and not _HAS_FEEDBACK_LLM:
        llm_error = "generate_feedback_final 모듈 import 실패 (의존성 확인 필요)"

    # -------------------------------------------------------------------
    # 8) ASR / 피드백 JSON을 GCS에 저장
    #     - 전사 결과:  gs://<bucket>/sessions/{id}/asr/transcript_v1.json
    #     - 피드백 결과: gs://<bucket>/sessions/{id}/analysis/feedback_v1.json
    # -------------------------------------------------------------------
    bucket = settings.GCS_BUCKET
    base = f"sessions/{session_id}"

    asr_gcs_uri = f"gs://{bucket}/{base}/asr/transcript_v1.json"
    store.write_text(asr_gcs_uri, json.dumps(asr_json, ensure_ascii=False, indent=2))

    feedback_gcs_uri = None
    if feedback_text is not None:
        feedback_payload = {
            "session_id": session_id,
            "feedback_text": feedback_text,
            "feedback_data": feedback_data,
            "metrics": metrics,   # [METRICS][ADDED]
        }
        feedback_gcs_uri = f"gs://{bucket}/{base}/analysis/feedback_v1.json"
        store.write_text(feedback_gcs_uri, json.dumps(feedback_payload, ensure_ascii=False, indent=2))

    # -------------------------------------------------------------------
    # 최종 응답 (FastAPI에서 detail로 감싸서 나가는 구조)
    # -------------------------------------------------------------------
    return {
        "accepted": True,
        "session_id": session_id,
        "audio_gcs_uri": audio_gs_uri,
        "result_gcs_uri": feedback_gcs_uri,
        "segments_used": len(segment_uris),      # 실제 전사는 1개만 사용
        "artifacts": {
            "asr_gcs_uri": asr_gcs_uri,
            "feedback_gcs_uri": feedback_gcs_uri,
            "speed": speed_result,
            "filler": filler_result,
            "pronounce": pron_result,
        },
        "metrics": metrics,   # 🧮 [METRICS][ADDED] 점수 블럭
        "llm_feedback": feedback_text,
        "meta": {
            "duration_sec": duration,
            "filler_backend": FILLER_BACKEND,
            "feedback_backend": FEEDBACK_BACKEND if FEEDBACK_ENABLE == "1" else None,
            "llm_error": llm_error,
            "category": category,
        },
        "note": "full-audio pipeline (전체 음성 1개 기준) 실행 결과입니다.",
    }
