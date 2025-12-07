# transcribe_n.py
# -----------------------------------------------------------------------------
# 기존 스크립트의 출력/CLI 동작은 그대로 유지.
# 배포용(FastAPI/Vertex)에서 import 가능하도록 함수를 "추가"했다.  # [ADDED]
# - load_asr(...) : 모델 1회 로드(전역 캐시)                                   # [ADDED]
# - transcribe_audio_bytes(model, audio_bytes, language="ko", **opts) -> dict   # [ADDED]
# - transcribe_file(model, audio_path, language="ko", **opts) -> dict           # [ADDED]
# -----------------------------------------------------------------------------

import json
import argparse
from pathlib import Path
from faster_whisper import WhisperModel

# ========================= [ADDED] 전역 캐시 & 유틸 ============================
_ASR_MODEL = None  # WhisperModel 캐시                                              # [ADDED]
_ASR_CFG = {}      # 로드 설정 정보 캐시                                            # [ADDED]

def load_asr(model_name=None, device=None, compute_type=None):                    # [ADDED]
    """
    Faster-Whisper 모델을 1회만 로드하여 재사용한다.                         # [ADDED]
    환경변수/인자 우선순위는 이 함수 바깥에서 조정해도 무방.                   # [ADDED]
    """                                                                          # [ADDED]
    global _ASR_MODEL, _ASR_CFG                                                  # [ADDED]
    if _ASR_MODEL is not None:                                                  # [ADDED]
        return _ASR_MODEL                                                        # [ADDED]
    name = model_name or "medium"                                              # [ADDED]
    dev = device or "auto"       # "cuda" | "cpu" | "auto"                       # [ADDED]
    ctype = compute_type or "auto" # "float16" | "int8_float16" | "auto"         # [ADDED]
    _ASR_MODEL = WhisperModel(name, device=dev, compute_type=ctype)              # [ADDED]
    _ASR_CFG = {"model_name": name, "device": dev, "compute_type": ctype}        # [ADDED]
    return _ASR_MODEL                                                            # [ADDED]

def _segments_to_json(segments, info, language, model_name) -> dict:             # [ADDED]
    """기존 출력 포맷(JSON)을 생성하는 공용 헬퍼."""                               # [ADDED]
    out = {                                                                       # [ADDED]
        "audio_path": None,          # bytes 입력인 경우 None 유지                 # [ADDED]
        "language": language or "ko",
        "duration": round(getattr(info, "duration", 0.0) or 0.0, 2),
        "model": model_name,
        "segments": []
    }
    for seg in segments:
        words = []
        if getattr(seg, "words", None):
            for w in seg.words:
                words.append({
                    "word": (w.word or "").strip(),
                    "start": round(w.start, 2) if w.start is not None else None,
                    "end": round(w.end, 2) if w.end is not None else None,
                })
        out["segments"].append({
            "start": round(seg.start, 2) if seg.start is not None else None,
            "end": round(seg.end, 2) if seg.end is not None else None,
            "text": (seg.text or "").strip(),
            "words": words
        })
    return out                                                                     # [ADDED]

def transcribe_audio_bytes(                                                        # [ADDED]
    model: WhisperModel,
    audio_bytes: bytes,
    *,
    language: str = "ko",
    beam: int = 5,
    best_of: int = 5,
    temperatures = (0.0,),
    no_vad: bool = False,
    vad_min_silence: int = 200,
    no_speech_th: float = 0.6,
    condition_prev: int = 1
) -> dict:
    """
    메모리(bytes) 입력을 받아 기존과 동일 포맷의 JSON dict를 반환.             # [ADDED]
    """                                                                          # [ADDED]
    import tempfile                                                               # [ADDED]
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:          # [ADDED]
        tmp.write(audio_bytes)                                                    # [ADDED]
        tmp.flush()                                                               # [ADDED]
        return transcribe_file(                                                   # [ADDED]
            model, tmp.name, language=language, beam=beam, best_of=best_of,      # [ADDED]
            temperatures=temperatures, no_vad=no_vad,                             # [ADDED]
            vad_min_silence=vad_min_silence, no_speech_th=no_speech_th,          # [ADDED]
            condition_prev=condition_prev                                         # [ADDED]
        )                                                                         # [ADDED]

def transcribe_file(                                                               # [ADDED]
    model: WhisperModel,
    audio_path: str,
    *,
    language: str = "ko",
    beam: int = 5,
    best_of: int = 5,
    temperatures = (0.0,),
    no_vad: bool = False,
    vad_min_silence: int = 200,
    no_speech_th: float = 0.6,
    condition_prev: int = 1
) -> dict:
    """
    파일 경로 입력을 받아 기존과 동일 포맷의 JSON dict를 반환.                 # [ADDED]
    """                                                                          # [ADDED]
    vad_filter = not no_vad                                                       # [ADDED]
    temp0 = float(temperatures[0]) if isinstance(temperatures, (list, tuple)) and len(temperatures) > 0 else 0.0  # [ADDED]
    segments, info = model.transcribe(                                            # [ADDED]
        audio_path,
        language=language,
        beam_size=beam,
        best_of=best_of,
        temperature=temp0,
        vad_filter=vad_filter,
        vad_parameters={"min_silence_duration_ms": vad_min_silence},
        no_speech_threshold=no_speech_th,
        condition_on_previous_text=bool(condition_prev),
        word_timestamps=True
    )
    out = _segments_to_json(segments, info, language, getattr(model, "model_path", None) or _ASR_CFG.get("model_name") or "medium")  # [ADDED]
    out["audio_path"] = str(audio_path)                                           # [ADDED]
    return out                                                                    # [ADDED]
# ==============================================================================


def _parse_temperatures(s: str):
    if not s:
        return [0.0]
    try:
        return [float(x.strip()) for x in s.split(",") if x.strip() != ""]
    except Exception:
        return [0.0]

def main():
    ap = argparse.ArgumentParser(description="Audio -> JSON transcript (CPU, ko fixed)")
    ap.add_argument("--audio", required=True, help="오디오 경로 (wav/mp3/m4a 등)")
    # ---------------------- 기존 인자(동작 동일) ----------------------
    ap.add_argument("--out", required=True, help="전사 결과 JSON 저장 경로")
    ap.add_argument("--model", default="medium", help="Whisper 모델 (기본: large-v3)")
    ap.add_argument("--beam", type=int, default=5)
    ap.add_argument("--best_of", type=int, default=5)
    ap.add_argument("--temperatures", type=str, default="0.0", help="쉼표 구분(예: '0.0,0.2')")
    ap.add_argument("--no-vad", action="store_true", default=False)
    ap.add_argument("--vad_min_silence", type=int, default=200)
    ap.add_argument("--no_speech_th", type=float, default=0.6)
    ap.add_argument("--condition_prev", type=int, default=1, help="이전 문맥 조건 사용(1/0)")

    args = ap.parse_args()
    temperatures = _parse_temperatures(args.temperatures)

    # ====== 모델 로드 (기존: WhisperModel 직접 생성) → 전역 캐시 사용 ======     # [ADDED]
    try:
        model = load_asr(args.model, device="auto", compute_type="auto")          # [ADDED]
    except Exception as e:                                                         # [ADDED]
        # 호환성을 위해 실패 시 기존 방식으로 생성 시도                           # [ADDED]
        model = WhisperModel(args.model, device="auto", compute_type="auto")      # [ADDED]

    # ====== 추론 실행 (기존 옵션과 동일하게 매핑) ======
    try:
        segments, info = model.transcribe(
            str(args.audio),
            language="ko",
            beam_size=args.beam,
            best_of=args.best_of,
            temperature=float(temperatures[0]) if len(temperatures) > 0 else 0.0,
            vad_filter=(not args.no_vad),
            vad_parameters={"min_silence_duration_ms": args.vad_min_silence},
            no_speech_threshold=args.no_speech_th,
            condition_on_previous_text=bool(args.condition_prev),
            word_timestamps=True
        )
    except Exception as e:
        # 일부 포맷에서 오류 시 재시도(옵션 단순화)
        try:
            segments, info = model.transcribe(
                str(args.audio),
                language="ko",
                beam_size=args.beam,
                best_of=args.best_of,
                temperature=float(temperatures[0]) if len(temperatures) > 0 else 0.0,
                word_timestamps=True
            )
        except Exception:
            raise

    # ====== 출력 JSON 형식: 기존과 동일 유지 ======
    out = {
        "audio_path": str(args.audio),
        "language": "ko",
        "duration": round(info.duration, 2),
        "model": args.model,
        "segments": []
    }

    for seg in segments:
        words = []
        if seg.words:
            for w in seg.words:
                words.append({
                    "word": (w.word or "").strip(),
                    "start": round(w.start, 2),
                    "end": round(w.end, 2),
                })
        out["segments"].append({
            "start": round(seg.start, 2),
            "end": round(seg.end, 2),
            "text": (seg.text or "").strip(),
            "words": words
        })

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(
        f"[OK] Saved transcript JSON -> {args.out} "
        f"(dur={out['duration']:.2f}s, model={args.model}, "
        f"beam={args.beam}, best_of={args.best_of}, temp={temperatures}, "
        f"vad={'off' if args.no_vad else 'on'}, vad_min_silence={args.vad_min_silence}, "
        f"no_speech_th={args.no_speech_th}, cond_prev={bool(args.condition_prev)})"
    )

if __name__ == "__main__":
    main()
