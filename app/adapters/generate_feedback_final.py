# /app/adapters/generate_feedback_final.py 
# -*- coding: utf-8 -*-

"""
generate_feedback.py
- feedback_aggregate_all.py가 만든 집계 JSON을 입력으로 받아
    (카테고리별 속도 기준: mu/OK/WARN 임계%) + 발음 + 잉여표현을 종합 반영한
    자연어 피드백을 생성한다.
- 기본은 Ollama 로컬 서버를 사용한다. (http://localhost:11434)
- [VERTEX] 선택적으로 Vertex AI LLM(gemini-2.x 등)을 사용할 수 있다.
- [METRICS] 동시에 서버용 structured metrics(JSON)도 생성할 수 있다.

사용 예시)
# Ollama 사용
python generate_feedback.py \
    --feedback-json out/feedback.json \
    --backend ollama \
    --model qwen2.5:7b-instruct \
    --style standard \
    --out out/feedback.txt \
    --metrics-json out/feedback_metrics.json

# Vertex 사용
python generate_feedback.py \
    --feedback-json out/feedback.json \
    --backend vertex \
    --style standard \
    --out out/feedback.txt \
    --metrics-json out/feedback_metrics.json
"""

from __future__ import annotations
import argparse
import io
import json
import os
import sys
import time
from typing import Any, Dict, Optional, List

# -----------------------------
# Optional deps
# -----------------------------

# requests (Ollama용)
try:
    import requests  # type: ignore
except Exception:  # pragma: no cover
    requests = None
    import urllib.request
    import urllib.error
    import urllib.parse

# [VERTEX] vertexai (Vertex LLM용)
try:  # [VERTEX]
    import vertexai  # type: ignore  # [VERTEX]
    from vertexai.generative_models import (  # type: ignore  # [VERTEX]
        GenerativeModel,
        GenerationConfig,
    )
except Exception:  # [VERTEX]
    vertexai = None  # type: ignore  # [VERTEX]
    GenerativeModel = None  # type: ignore  # [VERTEX]
    GenerationConfig = None  # type: ignore  # [VERTEX]


# -----------------------------
# IO helpers
# -----------------------------

def _read_json(path: str) -> Dict[str, Any]:
    with io.open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def _write_text(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with io.open(path, "w", encoding="utf-8") as f:
        f.write(text)

def _write_json(path: str, obj: Dict[str, Any]) -> None:  # [METRICS][ADDED]
    """JSON 저장 헬퍼 (metrics JSON용)."""  # [METRICS][ADDED]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)  # [METRICS][ADDED]
    with io.open(path, "w", encoding="utf-8") as f:  # [METRICS][ADDED]
        json.dump(obj, f, ensure_ascii=False, indent=2)  # [METRICS][ADDED]


# -----------------------------
# Text helpers
# -----------------------------

FORBIDDEN_PHRASES = [
    "As an AI language model",
    "as an AI language model",
    "AI 언어 모델로서",
    "언어 모델로서",
]

def sanitize_output(s: str, append_end: bool) -> str:
    """가벼운 정리: 금지 문구 제거, 공백 정리, [END] 처리."""
    for p in FORBIDDEN_PHRASES:
        s = s.replace(p, "")

    s = s.strip()

    if append_end and not s.endswith("[END]"):
        s = s.rstrip() + "\n[END]\n"

    return s


# -----------------------------
# Prompt builder
# -----------------------------

def _fmt_pct(x: Optional[float], digits: int = 1) -> str:
    if x is None:
        return "N/A"
    return f"{x:.{digits}f}%"

def _fmt_num(x: Optional[float], digits: int = 2) -> str:
    if x is None:
        return "N/A"
    return f"{x:.{digits}f}"

def build_prompt(data: Dict[str, Any],
                style: str = "standard",
                lang: str = "ko",
                weights: Optional[List[int]] = None) -> str:
    """
    data: feedback_aggregate_all.py 출력 JSON
    style: 'standard'|'detailed'|'bullet'
    lang : 'ko'|'en'
    weights: [speed, pronounce, filler] 비중 합계 100 (선택)
    """
    baseline = data.get("baseline", {}) or {}
    speed    = data.get("speed", {}) or {}
    pron     = data.get("pronounce", {}) or {}
    filler   = data.get("filler", {}) or {}

    cat   = baseline.get("category", "GLOBAL")
    mu    = baseline.get("mu")
    okpct = baseline.get("ok_threshold_pct")
    warnpct= baseline.get("warn_threshold_pct")

    wpm         = speed.get("overall_wpm")
    dur         = speed.get("duration_sec")
    delta_p90   = speed.get("delta_pct_p90")
    delta_p50   = speed.get("delta_pct_p50")
    mean_delta  = speed.get("mean_delta_pct_vs_baseline")
    stab_obj    = (speed.get("delta_pct_p90_vs_thresholds") or {})
    stab_status = (stab_obj.get("status") or "").upper()

    wer         = pron.get("wer")
    cov         = pron.get("coverage")
    sub_        = pron.get("sub"); ins_ = pron.get("ins"); del_ = pron.get("del")
    wer_num     = pron.get("wer_numaware"); wer_strict = pron.get("wer_strict")

    fil_cnt     = filler.get("count")
    fil_dur     = filler.get("duration_sec")
    fil_rate    = filler.get("filler_per_min")
    fil_dur_pct = filler.get("filler_duration_pct")

    # 비중
    if weights and len(weights) == 3 and sum(weights) > 0:
        sp_w, pr_w, fi_w = weights
        total = float(sum(weights))
        sp_w = int(round(sp_w / total * 100))
        pr_w = int(round(pr_w / total * 100))
        fi_w = 100 - sp_w - pr_w
        weight_line = f"Speed {sp_w}%, Pronunciation {pr_w}%, Filler {fi_w}%."
    else:
        weight_line = "Weight equally unless specified."

    if lang == "en":
        header = f"""You are a presentation feedback coach.
Use the following analysis (speed with category-specific baselines, pronunciation, and filler) to generate actionable feedback.

[Category baseline]
- category: {cat}
- target mean WPM (μ): { _fmt_num(mu) }
- stability thresholds (abs-deviation P90, %): OK {_fmt_pct(okpct)} / WARN {_fmt_pct(warnpct)}

[Observed speech]
- mean WPM: { _fmt_num(wpm) } (vs μ: { _fmt_pct(mean_delta) })
- variability P90: { _fmt_pct(delta_p90) } | P50: { _fmt_pct(delta_p50) }  ⇒ status: {stab_status}

[Pronunciation]
- WER: { _fmt_pct( None if wer is None else wer*100 ) }, coverage: { _fmt_pct( None if cov is None else cov*100 ) }
- S/I/D: { _fmt_pct(None if sub_ is None else sub_*100) } / { _fmt_pct(None if ins_ is None else ins_*100) } / { _fmt_pct(None if del_ is None else del_*100) }
- (optional) WER(num-aware): { _fmt_pct(None if wer_num is None else wer_num*100) }, WER(strict): { _fmt_pct(None if wer_strict is None else wer_strict*100) }

[Filler]
- count: {fil_cnt}, total duration: { _fmt_num(fil_dur,1) } s
- per minute: { _fmt_num(fil_rate,2) }, duration ratio: { _fmt_pct(fil_dur_pct) }

Guidelines:
- {weight_line}
- Evaluate speed **against the category baseline (μ and thresholds)**, then give specific, practical advice to improve rate and stability.
- For pronunciation and filler, give concise, measurable tips (what to try, how to practice, concrete targets).
- End with a 3-line executive summary.
"""
    else:
        header = f"""당신은 발표 피드백 코치입니다.
아래 분석(카테고리별 속도 기준, 발음, 잉여표현)을 바탕으로 **실행 가능한 피드백**을 작성하세요.

[속도 기준(카테고리)]
- 카테고리: {cat}
- 목표 평균 WPM(μ): { _fmt_num(mu) }
- 안정성 임계값(절대편차 P90, %): OK {_fmt_pct(okpct)} / WARN {_fmt_pct(warnpct)}

[발화 결과]
- 평균 WPM: { _fmt_num(wpm) } (목표 대비 { _fmt_pct(mean_delta) })
- 변동성 P90: { _fmt_pct(delta_p90) } | P50: { _fmt_pct(delta_p50) }  ⇒ 판정: {stab_status}

[발음]
- WER: { _fmt_pct(None if wer is None else wer*100) }, coverage: { _fmt_pct(None if cov is None else cov*100) }
- S/I/D: { _fmt_pct(None if sub_ is None else sub_*100) } / { _fmt_pct(None if ins_ is None else ins_*100) } / { _fmt_pct(None if del_ is None else del_*100) }
- (선택) 숫자 민감 WER: { _fmt_pct(None if wer_num is None else wer_num*100) }, 엄격 WER: { _fmt_pct(None if wer_strict is None else wer_strict*100) }

[잉여표현]
- 개수: {fil_cnt}, 총 지속시간: { _fmt_num(fil_dur,1) } s
- 분당 빈도: { _fmt_num(fil_rate,2) }, 시간 비율: { _fmt_pct(fil_dur_pct) }

작성 지침:
- {weight_line}
- **속도는 카테고리 기준(μ/임계%) 관점**에서 진단하고, 속도·안정성 향상 팁을 구체적으로 제시하세요.
- 발음/잉여표현은 수치 기반으로 간결하고 측정 가능한 액션을 써주세요(무엇을, 어떻게, 목표치).
- 마지막에 3줄 종합 요약을 작성하세요.
"""

    style_map = {
        "standard": "문단형으로 간결하게, 최대 12줄 이내.",
        "detailed": "세부 항목별로 2~3개의 구체 팁과 간단 예시를 포함. 최대 18줄.",
        "bullet":   "불릿 포인트 위주로 간결하게. 섹션당 3~4개 포인트.",
    }
    style_line = style_map.get(style, style_map["standard"])

    prompt = header + ("\n\n형식: " if lang == "ko" else "\n\nFormat: ") + style_line
    return prompt


# -----------------------------
# [METRICS] Metrics helpers & scorer
# -----------------------------

def _clamp(x: Optional[float], lo: float, hi: float) -> Optional[float]:  # [METRICS][ADDED]
    if x is None:  # [METRICS][ADDED]
        return None  # [METRICS][ADDED]
    if x < lo:  # [METRICS][ADDED]
        return lo  # [METRICS][ADDED]
    if x > hi:  # [METRICS][ADDED]
        return hi  # [METRICS][ADDED]
    return x  # [METRICS][ADDED]


def _score_deviation(  # [METRICS][ADDED]
    value_pct: Optional[float],
    ok_thr: Optional[float],
    warn_thr: Optional[float],
) -> Optional[float]:
    """
    기준 대비 '편차(%)'가 클수록 감점.
    - |value| ≤ ok_thr  → 100점
    - ok_thr < |value| ≤ warn_thr → 100 → 70 선형
    - |value| > warn_thr → warn_thr보다 얼마나 더 벗어났는지에 따라 70 → 40 선형 (두 배 벗어나면 40 근처)
    """
    if value_pct is None or ok_thr is None or warn_thr is None:
        return None
    if ok_thr <= 0 or warn_thr <= ok_thr:
        return None

    v = abs(value_pct)
    if v <= ok_thr:
        return 100.0
    if v <= warn_thr:
        t = (v - ok_thr) / (warn_thr - ok_thr)
        return 100.0 - t * (100.0 - 70.0)

    extra = v - warn_thr
    max_extra = max(warn_thr, 1e-6)
    t2 = min(1.0, extra / max_extra)
    return 70.0 - t2 * (70.0 - 40.0)


def _compute_speed_score(baseline: Dict[str, Any], speed: Dict[str, Any]) -> Dict[str, Any]:  # [METRICS][ADDED]
    mu = baseline.get("mu")
    ok_thr = baseline.get("ok_threshold_pct")
    warn_thr = baseline.get("warn_threshold_pct")

    mean_delta = speed.get("mean_delta_pct_vs_baseline")
    var_p90 = speed.get("delta_pct_p90")

    s_mean = _score_deviation(mean_delta, ok_thr, warn_thr)
    s_var  = _score_deviation(var_p90, ok_thr, warn_thr)

    score = None
    if s_mean is not None and s_var is not None:
        score = 0.6 * s_mean + 0.4 * s_var
    elif s_mean is not None:
        score = s_mean
    elif s_var is not None:
        score = s_var

    if score is not None:
        score = _clamp(score, 0.0, 100.0)

    return {
        "score": score,
        "score_mean_component": s_mean,
        "score_stability_component": s_var,
    }


def _compute_pron_metrics_and_score(  # [METRICS][ADDED]
    pron: Dict[str, Any],
    raw_pron_summary_path: Optional[str],
    max_examples: int = 5,
) -> Dict[str, Any]:
    """
    발음 관련 지표 + 점수 + 문제 예시 일부 추출.
    """
    wer = pron.get("wer")
    cov = pron.get("coverage")

    accuracy_pct = None
    wer_pct = None
    if cov is not None:
        accuracy_pct = float(cov) * 100.0
    if wer is not None:
        wer_pct = float(wer) * 100.0
        if accuracy_pct is None:
            accuracy_pct = max(0.0, 100.0 - wer_pct)

    pron_score = None
    if accuracy_pct is not None:
        pron_score = float(_clamp(accuracy_pct, 0.0, 100.0))

    wrong_examples: List[Dict[str, Any]] = []
    if raw_pron_summary_path and os.path.exists(raw_pron_summary_path):
        try:
            summary = _read_json(raw_pron_summary_path)
            all_examples = summary.get("wrong_examples") or []
            for ex in all_examples[:max_examples]:
                wrong_examples.append({
                    "op": ex.get("op"),
                    "target": ex.get("target"),
                    "asr": ex.get("asr"),
                    "prev2": ex.get("prev2"),
                    "next2": ex.get("next2"),
                })
        except Exception:
            pass

    return {
        "pron_accuracy_pct": accuracy_pct,
        "pron_wer_pct": wer_pct,
        "pron_score": pron_score,
        "pron_wrong_examples": wrong_examples,
    }


def _extract_filler_top_segments(  # [METRICS][ADDED]
    raw_filler_json_path: Optional[str],
    top_n: int = 3,
) -> List[Dict[str, Any]]:
    """
    detect_filler.py 출력 JSON의 'timeline'에서 filler_duration_sec 기준 상위 N개 구간 추출.
    """
    if not raw_filler_json_path or not os.path.exists(raw_filler_json_path):
        return []
    try:
        data = _read_json(raw_filler_json_path)
    except Exception:
        return []

    timeline = data.get("timeline") or []
    rows: List[Dict[str, Any]] = []
    for b in timeline:
        try:
            dur = float(b.get("filler_duration_sec", 0.0))
        except Exception:
            continue
        if dur <= 0:
            continue
        rows.append({
            "bin_start": b.get("bin_start"),
            "bin_end": b.get("bin_end"),
            "filler_duration_sec": dur,
            "filler_count": b.get("filler_count"),
        })

    rows.sort(key=lambda r: r["filler_duration_sec"], reverse=True)
    return rows[:top_n]


def _compute_filler_score(filler: Dict[str, Any]) -> Dict[str, Any]:  # [METRICS][ADDED]
    """
    잉여표현(필러) 점수 계산.
    - 기준: 분당 필러 개수(filler_per_min) + 시간 비율(filler_duration_pct)
    """
    fpm = filler.get("filler_per_min")
    dur_pct = filler.get("filler_duration_pct")

    base = None
    if fpm is not None:
        try:
            fpm = float(fpm)
        except Exception:
            fpm = None
    if isinstance(fpm, (int, float)):
        target_fpm = 1.0   # 이상적인 분당 필러 수 (거의 없음)
        max_fpm = 8.0      # 이 이상이면 매우 많다고 가정
        if fpm <= target_fpm:
            base = 100.0
        elif fpm >= max_fpm:
            base = 40.0
        else:
            t = (fpm - target_fpm) / (max_fpm - target_fpm)
            base = 100.0 - t * (100.0 - 40.0)

    if base is None:
        return {"filler_score": None}

    if dur_pct is not None:
        try:
            dur_pct = float(dur_pct)
        except Exception:
            dur_pct = None

    if isinstance(dur_pct, (int, float)):
        if dur_pct <= 5.0:
            bonus = (5.0 - dur_pct) / 5.0 * 5.0  # 최대 +5
            base += bonus
        elif dur_pct > 15.0:
            penalty = min(1.0, (dur_pct - 15.0) / 15.0) * 10.0  # 최대 -10
            base -= penalty

    base = float(_clamp(base, 0.0, 100.0))
    return {"filler_score": base}


def build_all_metrics(  # [METRICS][ADDED]
    data: Dict[str, Any],
    weights_for_score: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """
    speed + filler + pronunciation + 최종 점수까지 포함한 metrics JSON 생성.
    """
    baseline = data.get("baseline", {}) or {}
    speed    = data.get("speed", {}) or {}
    filler   = data.get("filler", {}) or {}
    pron     = data.get("pronounce", {}) or {}

    metrics: Dict[str, Any] = {}

    # ---- speed 기본 메트릭 ----
    metrics["category"] = baseline.get("category")
    metrics["baseline_wpm"] = baseline.get("mu")
    metrics["user_wpm"] = speed.get("overall_wpm")
    metrics["baseline_speed_var_ok_pct"] = baseline.get("ok_threshold_pct")
    metrics["baseline_speed_var_warn_pct"] = baseline.get("warn_threshold_pct")
    metrics["user_speed_var_p90_pct"] = speed.get("delta_pct_p90")
    metrics["user_speed_var_p50_pct"] = speed.get("delta_pct_p50")
    metrics["user_mean_delta_pct_vs_baseline"] = speed.get("mean_delta_pct_vs_baseline")

    # ---- filler 메트릭 ----
    metrics["filler_total_count"] = filler.get("count")
    metrics["filler_total_duration_sec"] = filler.get("duration_sec")
    metrics["filler_per_min"] = filler.get("filler_per_min")
    metrics["filler_duration_pct"] = filler.get("filler_duration_pct")

    raw_filler_json_path = filler.get("raw_filler_json")
    metrics["filler_top_segments"] = _extract_filler_top_segments(raw_filler_json_path)

    # ---- 발음 메트릭 & 점수 ----
    raw_pron_summary_path = pron.get("raw_pron_summary")
    pron_metrics = _compute_pron_metrics_and_score(pron, raw_pron_summary_path, max_examples=5)
    metrics.update(pron_metrics)

    # ---- 속도 점수 ----
    speed_score_info = _compute_speed_score(baseline, speed)
    metrics["speed_score"] = speed_score_info.get("score")
    metrics["speed_score_mean_component"] = speed_score_info.get("score_mean_component")
    metrics["speed_score_stability_component"] = speed_score_info.get("score_stability_component")

    # ---- 잉여표현 점수 ----
    filler_score_info = _compute_filler_score(filler)
    metrics["filler_score"] = filler_score_info.get("filler_score")

    # ---- 최종 점수 ----
    s_speed = metrics.get("speed_score")
    s_pron  = metrics.get("pron_score")
    s_fill  = metrics.get("filler_score")

    # 기본 weight: [속도, 발음, 잉여표현]
    if not weights_for_score or len(weights_for_score) != 3 or sum(weights_for_score) <= 0:
        weights_for_score = [40, 35, 25]
    ws, wp, wf = [float(w) for w in weights_for_score]
    total_w = ws + wp + wf

    # 결측치가 있을 경우 해당 영역 weight는 제외하고 나머지를 재정규화
    comps = []
    if isinstance(s_speed, (int, float)):
        comps.append(("speed", s_speed, ws))
    if isinstance(s_pron, (int, float)):
        comps.append(("pron", s_pron, wp))
    if isinstance(s_fill, (int, float)):
        comps.append(("filler", s_fill, wf))

    final_score = None
    if comps:
        sum_w_eff = sum(w for _, _, w in comps)
        if sum_w_eff > 0:
            acc = 0.0
            for _, sc, w in comps:
                acc += sc * (w / sum_w_eff)
            final_score = float(_clamp(acc, 0.0, 100.0))

    metrics["final_score"] = final_score

    # weight 비율도 기록(참고용)
    if total_w > 0:
        metrics["score_weights"] = {
            "speed": round(ws / total_w * 100.0, 1),
            "pron": round(wp / total_w * 100.0, 1),
            "filler": round(wf / total_w * 100.0, 1),
        }
    else:
        metrics["score_weights"] = None

    return metrics


# -----------------------------
# LLM caller (Ollama)
# -----------------------------

def _ollama_generate(host: str, model: str, prompt: str, stop: Optional[List[str]],
                     temperature: float, max_tokens: int) -> str:
    """
    Ollama /api/generate 호출 (스트리밍 합치기).
    """
    url = host.rstrip("/") + "/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": True,
        "options": {
            "temperature": float(temperature),
        }
    }
    payload["options"]["num_predict"] = int(max_tokens) if max_tokens > 0 else -1
    if stop:
        payload["stop"] = stop

    def _request_stream():
        if requests:
            with requests.post(url, json=payload, stream=True, timeout=600) as r:
                r.raise_for_status()
                for line in r.iter_lines(decode_unicode=True):
                    if not line:
                        continue
                    yield line
        else:
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=600) as r:
                for raw in r:
                    yield raw.decode("utf-8", errors="ignore")

    out_chunks: List[str] = []
    try:
        for line in _request_stream():
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if obj.get("done"):
                break
            token = obj.get("response", "")
            if token:
                out_chunks.append(token)
    except Exception as e:
        out_chunks.append(f"\n[오류] 모델 응답 중단: {e}\n")

    return "".join(out_chunks)


# -----------------------------
# [VERTEX] LLM caller (Vertex AI)
# -----------------------------

# Vertex 기본 설정 (환경변수로 override 가능)
VERTEX_PROJECT = os.getenv("VERTEX_PROJECT", "capstone2-project-474209")  # [VERTEX]
VERTEX_LOCATION = os.getenv("VERTEX_LOCATION", "us-central1")             # [VERTEX]
VERTEX_MODEL = os.getenv("VERTEX_LLM_MODEL", "gemini-2.0-flash")          # [VERTEX]

_vertex_model_singleton: Any = None  # [VERTEX]

def _vertex_generate(prompt: str, temperature: float, max_tokens: int) -> str:  # [VERTEX]
    """Vertex AI Gemini 2.x 기반 LLM 호출."""  # [VERTEX]
    global _vertex_model_singleton  # [VERTEX]

    if vertexai is None or GenerativeModel is None:  # [VERTEX]
        raise RuntimeError("vertexai 패키지가 설치되어 있지 않습니다. `pip install google-cloud-aiplatform` 필요")  # [VERTEX]

    if _vertex_model_singleton is None:  # [VERTEX]
        vertexai.init(project=VERTEX_PROJECT, location=VERTEX_LOCATION)   # [VERTEX]
        _vertex_model_singleton = GenerativeModel(VERTEX_MODEL)          # [VERTEX]

    gen_cfg = GenerationConfig(   # [VERTEX]
        temperature=float(temperature),
        max_output_tokens=int(max_tokens),
    )

    resp = _vertex_model_singleton.generate_content(  # [VERTEX]
        prompt,
        generation_config=gen_cfg,
    )
    return resp.text if hasattr(resp, "text") else str(resp)  # [VERTEX]


# -----------------------------
# 🔹 in-memory 래퍼 (서버/배포에서 사용)
# -----------------------------

def generate_feedback_text(
    feedback_data: Dict[str, Any],
    *,
    backend: str = "vertex",                      # 기본을 vertex로
    model: str = "qwen2.5:7b-instruct",
    host: str = "http://localhost:11434",
    style: str = "standard",
    lang: str = "ko",
    temperature: float = 0.4,
    max_tokens: int = 512,
    append_end_token: bool = False,
    weights: Optional[List[int]] = None,
) -> str:
    """
    서버(FastAPI/Cloud Run 등)에서 직접 호출할 때 사용하는 헬퍼.
    - 입력: feedback_aggregate_all.py 결과 dict
    - 출력: LLM이 생성한 자연어 피드백(str)
    backend:
      - "vertex": Vertex AI Gemini 2.x (기본)
      - "ollama": 로컬 Ollama 서버
    """
    prompt = build_prompt(
        feedback_data, style=style, lang=lang,
        weights=weights
    )
    stop_tokens = ["[END]"]

    if backend == "vertex":
        raw = _vertex_generate(
            prompt=prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )
    elif backend == "ollama":
        raw = _ollama_generate(
            host=host,
            model=model,
            prompt=prompt,
            stop=stop_tokens,
            temperature=temperature,
            max_tokens=max_tokens,
        )
    else:
        raise ValueError(f"알 수 없는 backend 값: {backend} (vertex|ollama 중 하나)")

    return sanitize_output(raw, append_end_token)


def generate_feedback_from_json_path(
    feedback_json_path: str,
    **kwargs: Any
) -> str:
    """
    파일 경로를 받아서 곧장 피드백 텍스트를 돌려주는 헬퍼.
    내부적으로 _read_json + generate_feedback_text 를 호출한다.
    """
    data = _read_json(feedback_json_path)
    return generate_feedback_text(data, **kwargs)


# -----------------------------
# CLI
# -----------------------------

def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Generate natural-language feedback from aggregated JSON (baseline-aware)."
    )
    ap.add_argument("--feedback-json", type=str, required=True, help="feedback_aggregate_all.py 출력 JSON 경로")
    ap.add_argument("--out", type=str, required=True, help="피드백 텍스트 저장 경로")

    # [VERTEX] 어떤 백엔드를 쓸지 선택
    ap.add_argument(
        "--backend",
        type=str,
        choices=["vertex", "ollama"],
        default="vertex",
        help="LLM 백엔드 선택 (vertex: Vertex AI, ollama: 로컬 Ollama)",
    )

    # Ollama 전용 옵션(backend=ollama일 때만 사용)
    ap.add_argument("--model", type=str, default="qwen2.5:7b-instruct", help="Ollama 모델 이름")
    ap.add_argument("--host", type=str, default="http://localhost:11434", help="Ollama 서버 호스트")

    ap.add_argument("--style", type=str, choices=["standard", "detailed", "bullet"],
                    default="standard", help="피드백 스타일")
    ap.add_argument("--lang", type=str, choices=["ko", "en"], default="ko", help="출력 언어")
    ap.add_argument("--temperature", type=float, default=0.4, help="샘플링 온도")
    ap.add_argument("--max-tokens", type=int, default=512, help="최대 토큰(예측 길이)")
    ap.add_argument("--append-end-token", action="store_true", help="출력 끝에 [END]를 덧붙임")
    ap.add_argument("--weights", type=str, default=None,
                    help="speed,pronounce,filler 비중 합계 100 (예: 40,35,25)")

    # [METRICS] metrics JSON 추가 출력 옵션
    ap.add_argument(
        "--metrics-json",
        type=str,
        default=None,
        help="추가로 저장할 metrics JSON 경로 (옵션)",  # [METRICS][ADDED]
    )

    return ap

def parse_weights(s: Optional[str]) -> Optional[List[int]]:
    if not s:
        return None
    try:
        parts = [int(p.strip()) for p in s.split(",")]
        if len(parts) != 3:
            return None
        return parts
    except Exception:
        return None


def main():
    ap = build_argparser()
    args = ap.parse_args()

    data = _read_json(args.feedback_json)
    raw_weights = parse_weights(args.weights)

    # 점수 계산용 weight (기본: [40,35,25])  # [METRICS][ADDED]
    weights_for_score = raw_weights if (raw_weights and sum(raw_weights) > 0) else [40, 35, 25]  # [METRICS][ADDED]

    # (옵션) metrics JSON 별도 저장  # [METRICS][ADDED]
    if args.metrics_json:  # [METRICS][ADDED]
        metrics = build_all_metrics(data, weights_for_score=weights_for_score)  # [METRICS][ADDED]
        _write_json(args.metrics_json, metrics)  # [METRICS][ADDED]
        print(f"[OK] Wrote metrics -> {args.metrics_json}")  # [METRICS][ADDED]

    # CLI에서도 generate_feedback_text 재사용
    final_text = generate_feedback_text(
        data,
        backend=args.backend,
        model=args.model,
        host=args.host,
        style=args.style,
        lang=args.lang,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        append_end_token=args.append_end_token,
        weights=raw_weights,  # 프롬프트 안내용 raw weight
    )

    _write_text(args.out, final_text)
    print(f"[OK] Wrote feedback -> {args.out}")
    print(f"  - backend : {args.backend}")
    if args.backend == "vertex":
        print(f"  - vertex  : project={VERTEX_PROJECT}, location={VERTEX_LOCATION}, model={VERTEX_MODEL}")
    else:
        print(f"  - ollama  : host={args.host}, model={args.model}")


if __name__ == "__main__":
    main()
