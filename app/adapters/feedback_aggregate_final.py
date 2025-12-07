# /app/adapters/feedback_aggregate_final.py
# -*- coding: utf-8 -*-

"""
feedback_aggregate_all.py
- 발표 세션의 속도/발음/잉여표현 결과를 모아 하나의 JSON으로 집계
- learn_speed_baseline_grouped.py가 생성한 baseline_model.json(그룹 기준)을 사용해
    카테고리(면접/연설/발표 등)별 속도 목표(μ)와 안정성 임계치(OK/WARN, %)를 계산
- generate_feedback.py의 입력으로 사용

사용 예시)
python feedback_aggregate_all.py \
    --speed-baseline-model baseline_model.json \
    --category 발표 \
    --speech-summary out/speech_summary.csv \
    --speech-window-csv out/speech_timeline.csv \
    --filler-json out/filler.json --filler-timeline-csv out/filler.timeline.csv \
    --pron-summary out/pron.summary.json \
    --out-json out/feedback.json
"""

from __future__ import annotations
import argparse
import csv
import io
import json
import math
import os
import re
import statistics
from typing import Any, Dict, List, Optional, Tuple


# -----------------------------
# Utilities
# -----------------------------

def _read_json(path: Optional[str]) -> Optional[dict]:
    if not path:
        return None
    if not os.path.exists(path):
        return None
    with io.open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def _read_csv_rows(path: Optional[str]) -> List[Dict[str, str]]:
    if not path:
        return []
    if not os.path.exists(path):
        return []
    rows: List[Dict[str, str]] = []
    with io.open(path, "r", encoding="utf-8-sig", newline="") as f:
        rdr = csv.DictReader(f)
        for r in rdr:
            rows.append({k: v for k, v in r.items()})
    return rows

def _to_float(x: Any, default: Optional[float]=None) -> Optional[float]:
    try:
        if x is None:
            return default
        if isinstance(x, (int, float)):
            return float(x)
        s = str(x).strip().replace(",", "")
        if s == "":
            return default
        return float(s)
    except Exception:
        return default

def _p90(values: List[float]) -> Optional[float]:
    if not values:
        return None
    vs = sorted(values)
    # nearest-rank P90
    k = max(1, math.ceil(0.9 * len(vs)))
    return vs[k-1]

def _infer_category_from_filename(path: str, pattern: str) -> Optional[str]:
    """
    pattern 예: r'^(면접|연설|발표)_'
    파일명(확장자 제외)에 매치되는 첫 그룹을 카테고리로 사용
    """
    try:
        base = os.path.basename(path)
        stem = os.path.splitext(base)[0]
        m = re.search(pattern, stem)
        if m:
            return m.group(1)
    except Exception:
        pass
    return None


# -----------------------------
# Baseline model handling
# -----------------------------

def _pick_group_from_model(
    model: dict,
    category: Optional[str],
) -> Dict[str, float]:
    """
    model: learn_speed_baseline_grouped.py 출력(JSON)
        기대 키:
        - global: { mu_hat, pred_var, ... }
        - groups: { <cat>: { mu_hat, pred_var, ... }, ... }
    반환:
        { mu, sd, ok_thr_pct, warn_thr_pct }
    """
    def _get_mu_sd(d: dict) -> Tuple[Optional[float], Optional[float]]:
        mu_hat = _to_float(d.get("mu_hat"))
        # pred_var = tau2 + sigma2 형태라면 그 합을 그대로 사용
        pred_var = _to_float(d.get("pred_var"))
        if mu_hat is None or pred_var is None or pred_var < 0:
            return None, None
        return mu_hat, math.sqrt(pred_var)

    mu = sd = None

    # 우선 그룹에서 찾고, 없으면 글로벌 백오프
    if category:
        g = (model.get("groups") or {}).get(category)
        if g:
            mu, sd = _get_mu_sd(g)

    if mu is None or sd is None:
        gl = model.get("global") or {}
        mu, sd = _get_mu_sd(gl)

    # μ 또는 σ가 없으면 보수적 디폴트(평균 100WPM, σ=20WPM)
    if mu is None: mu = 100.0
    if sd is None: sd = 20.0

    # 절대편차 분위수 근사: |N(0,σ)|의 분위수
    # P80 ≈ 0.8416·σ, P90 ≈ 1.2816·σ
    abs_q80 = 0.8416 * sd
    abs_q90 = 1.2816 * sd

    # 퍼센트 임계(μ 기준)
    ok_thr_pct = (abs_q80 / mu) * 100.0 if mu > 0 else 0.0
    warn_thr_pct = (abs_q90 / mu) * 100.0 if mu > 0 else 0.0

    return dict(mu=mu, sd=sd, ok_thr_pct=ok_thr_pct, warn_thr_pct=warn_thr_pct)


# -----------------------------
# Speed aggregation
# -----------------------------

def _load_speed_summary(path: Optional[str]) -> Dict[str, Any]:
    """
    speed_analyze.py --out-summary-csv 가 만든 1행 CSV를 읽음
    기대 필드(유연하게 처리):
        overall_wpm, duration_sec, total_chars, total_syllables, total_words, ...
    """
    out: Dict[str, Any] = {}
    rows = _read_csv_rows(path)
    if rows:
        r0 = rows[0]
        out["overall_wpm"] = _to_float(r0.get("overall_wpm"))
        out["duration_sec"] = _to_float(r0.get("duration_sec"))
        out["total_chars"] = _to_float(r0.get("total_chars"))
        out["total_syllables"] = _to_float(r0.get("total_syllables"))
        out["total_words"] = _to_float(r0.get("total_words"))
    return out

def _calc_speed_window_stats(
    window_csv: Optional[str],
    mean_wpm: Optional[float],
    exclude_zero_wpm: bool = True,
) -> Dict[str, Any]:
    """
    타임라인 CSV에서 변동성(P90) 계산
    우선순위:
        1) delta_pct 컬럼이 있으면 그걸 사용
        2) 없으면 |wpm - mean|/mean * 100 계산
    """
    rows = _read_csv_rows(window_csv)
    wpm_series: List[float] = []
    delta_pct_series: List[float] = []

    for r in rows:
        wpm = _to_float(r.get("wpm"))
        if wpm is None:
            # 혹시 cps/words_per_minute 등의 다른 이름을 쓰는 경우 대응
            wpm = _to_float(r.get("words_per_minute"))
        if exclude_zero_wpm and (wpm is None or wpm <= 0):
            continue
        if wpm is not None:
            wpm_series.append(wpm)

        dp = _to_float(r.get("delta_pct"))
        if dp is not None:
            delta_pct_series.append(abs(dp))

    out: Dict[str, Any] = {}

    # delta_pct가 타임라인에 이미 있으면 그걸로 P90 계산
    if delta_pct_series:
        out["delta_pct_p90"] = _p90(delta_pct_series)
    else:
        # 직접 계산: |wpm - mean| / mean * 100
        if mean_wpm and mean_wpm > 0 and wpm_series:
            deltas = [abs(w - mean_wpm) / mean_wpm * 100.0 for w in wpm_series]
            out["delta_pct_p90"] = _p90(deltas)
        else:
            out["delta_pct_p90"] = None

    # 윈도우 기반 추가 지표(옵션): P50도 제공
    if delta_pct_series:
        # 중앙값
        out["delta_pct_p50"] = statistics.median(delta_pct_series)
    elif mean_wpm and mean_wpm > 0 and wpm_series:
        deltas = [abs(w - mean_wpm) / mean_wpm * 100.0 for w in wpm_series]
        out["delta_pct_p50"] = statistics.median(deltas)
    else:
        out["delta_pct_p50"] = None

    return out


# -----------------------------
# Filler aggregation
# -----------------------------

def _load_filler(filler_json_path: Optional[str]) -> Dict[str, Any]:
    """
    detect_filler.py --out filler.json 포맷(유연)
    기대 필드(유연 처리): items:[{start,end,token,is_hedge,...}], total_duration_sec, ...
    """
    data = _read_json(filler_json_path) or {}
    items = data.get("items") or []
    duration_sec = _to_float(data.get("total_duration_sec"))
    # count
    count = len(items)
    # duration 합(방어적으로 직접 합산도 수행)
    if duration_sec is None:
        acc = 0.0
        for it in items:
            st = _to_float(it.get("start"), 0.0)
            en = _to_float(it.get("end"), 0.0)
            if en is not None and st is not None and en > st:
                acc += (en - st)
        duration_sec = acc
    return dict(count=count, duration_sec=duration_sec or 0.0)

def _calc_filler_rates(filler: Dict[str, Any], speech_summary: Dict[str, Any]) -> Dict[str, Any]:
    """
    filler per minute 등 유도 지표 계산
    """
    duration = _to_float(speech_summary.get("duration_sec"), 0.0) or 0.0
    count = int(filler.get("count") or 0)
    dur = _to_float(filler.get("duration_sec"), 0.0) or 0.0
    per_min = None
    dur_pct = None
    if duration > 0:
        per_min = count / (duration / 60.0)
        dur_pct = (dur / duration) * 100.0
    return dict(
        filler_per_min=per_min,
        filler_duration_pct=dur_pct,
    )


# -----------------------------
# Pronunciation aggregation
# -----------------------------

def _load_pron_summary(pron_json_path: Optional[str]) -> Dict[str, Any]:
    """
    pronounce_fw.py --summary-path 출력 JSON(유연)
    기대 필드: wer, coverage, sub, ins, del, (wer_numaware, wer_strict) 등
    """
    d = _read_json(pron_json_path) or {}
    out = {}
    # 방어적 추출
    for k in ("wer", "coverage", "sub", "ins", "del", "wer_numaware", "wer_strict"):
        if k in d:
            out[k] = _to_float(d.get(k))
    return out


# -----------------------------
# Main aggregation
# -----------------------------

def aggregate(args: argparse.Namespace) -> Dict[str, Any]:
    # 1) 속도 요약 & 타임라인
    speech_sum = _load_speed_summary(args.speech_summary)
    mean_wpm = _to_float(speech_sum.get("overall_wpm"))
    win_stats = _calc_speed_window_stats(
        args.speech_window_csv,
        mean_wpm=mean_wpm,
        exclude_zero_wpm=args.speech_exclude_zero_wpm,
    )

    # 2) 필러
    filler = _load_filler(args.filler_json) if args.filler_json else {}
    filler_rates = _calc_filler_rates(filler, speech_sum) if filler else {}

    # 3) 발음
    pron = _load_pron_summary(args.pron_summary) if args.pron_summary else {}

    # 4) 그룹 기준 모델 로드 & 카테고리 확정
    baseline_model = _read_json(args.speed_baseline_model) if args.speed_baseline_model else None
    category = args.category

    if (not category) and args.infer_category_from and args.speech_summary:
        category = _infer_category_from_filename(args.speech_summary, args.infer_category_from)

    # 그룹 기준 선택
    if baseline_model:
        grp = _pick_group_from_model(baseline_model, category)
    else:
        # 모델 없으면 보수적 디폴트
        grp = dict(mu=100.0, sd=20.0, ok_thr_pct=0.8416*20/100*100, warn_thr_pct=1.2816*20/100*100)  # 의미만 유지
        # 위 줄은 μ=100, σ=20 => ok≈16.8%, warn≈25.6% 정도. 필요시 조정 가능.

    # 5) 속도 판정 계산(그룹 기준 대비)
    mean_delta_pct = None
    if mean_wpm and grp["mu"] > 0:
        mean_delta_pct = (mean_wpm - grp["mu"]) / grp["mu"] * 100.0

    delta_p90 = win_stats.get("delta_pct_p90")
    status = None
    if delta_p90 is not None:
        if delta_p90 <= grp["ok_thr_pct"]:
            status = "ok"
        elif delta_p90 <= grp["warn_thr_pct"]:
            status = "warn"
        else:
            status = "bad"

    # 6) 결과 JSON 구성
    out: Dict[str, Any] = {}

    out["baseline"] = dict(
        category=category or "GLOBAL",
        mu=grp["mu"],
        sd=grp["sd"],
        ok_threshold_pct=grp["ok_thr_pct"],
        warn_threshold_pct=grp["warn_thr_pct"],
        source_model=os.path.abspath(args.speed_baseline_model) if args.speed_baseline_model else None,
    )

    out["speed"] = dict(
        overall_wpm=mean_wpm,
        duration_sec=_to_float(speech_sum.get("duration_sec")),
        delta_pct_p90=delta_p90,
        delta_pct_p50=win_stats.get("delta_pct_p50"),
        mean_delta_pct_vs_baseline=mean_delta_pct,
        delta_pct_p90_vs_thresholds=dict(
            value=delta_p90,
            ok_pct=grp["ok_thr_pct"],
            warn_pct=grp["warn_thr_pct"],
            status=status,
        ) if delta_p90 is not None else None,
        raw_summary_path=os.path.abspath(args.speech_summary) if args.speech_summary else None,
        raw_window_csv=os.path.abspath(args.speech_window_csv) if args.speech_window_csv else None,
        exclude_zero_wpm=args.speech_exclude_zero_wpm,
    )

    if filler:
        out["filler"] = dict(
            count=int(filler.get("count", 0)),
            duration_sec=_to_float(filler.get("duration_sec"), 0.0),
            **filler_rates,
            raw_filler_json=os.path.abspath(args.filler_json) if args.filler_json else None,
            raw_filler_timeline_csv=os.path.abspath(args.filler_timeline_csv) if args.filler_timeline_csv else None,
        )

    if pron:
        out["pronounce"] = {
            **pron,
            "raw_pron_summary": os.path.abspath(args.pron_summary) if args.pron_summary else None,
        }

    # 메타/입력 경로
    out["meta"] = dict(
        inputs=dict(
            speech_summary=args.speech_summary,
            speech_window_csv=args.speech_window_csv,
            filler_json=args.filler_json,
            filler_timeline_csv=args.filler_timeline_csv,
            pron_summary=args.pron_summary,
        ),
        options=dict(
            category=category or None,
            infer_category_from=args.infer_category_from or None,
            baseline_exclude_zero_wpm=args.baseline_exclude_zero_wpm,
            speech_exclude_zero_wpm=args.speech_exclude_zero_wpm,
        ),
        notes="Generated by feedback_aggregate_all.py (group-baseline aware)",
    )

    return out


# -----------------------------
# CLI
# -----------------------------

def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Aggregate speed/filler/pronunciation into one JSON, using group-specific speed baselines."
    )
    # --- Baseline model (grouped) ---
    ap.add_argument("--speed-baseline-model", type=str, default=None,
                    help="learn_speed_baseline_grouped.py로 생성한 JSON 경로 (global/groups 포함)")

    ap.add_argument("--category", type=str, default=None,
                    help="세션 카테고리(예: 면접/연설/발표 등). 지정 시 해당 그룹 기준 사용")
    ap.add_argument("--infer-category-from", type=str, default=None,
                    help="정규식 패턴. speech_summary 파일명에서 그룹명을 추출(예: '^(면접|연설|발표)_')")

    # --- Zero-WPM handling toggles (BooleanOptionalAction allows --no-...) ---
    ap.add_argument("--baseline-exclude-zero-wpm",
                    action=argparse.BooleanOptionalAction, default=True,
                    help="(보존용) 이전 버전 호환 플래그. 현재 계산엔 사용 안 함")
    ap.add_argument("--speech-exclude-zero-wpm",
                    action=argparse.BooleanOptionalAction, default=True,
                    help="발표 타임라인에서 wpm<=0 윈도우 제외 여부 (기본: True)")

    # --- Inputs (speech) ---
    ap.add_argument("--speech-summary", type=str, required=False,
                    help="speed_analyze.py --out-summary-csv 결과 CSV")
    ap.add_argument("--speech-window-csv", type=str, required=False,
                    help="speed_analyze.py --out-csv 결과(윈도우 타임라인 CSV)")

    # --- Inputs (filler) ---
    ap.add_argument("--filler-json", type=str, required=False,
                    help="detect_filler.py --out JSON")
    ap.add_argument("--filler-timeline-csv", type=str, required=False,
                    help="detect_filler.py --out-timeline-csv CSV")

    # --- Inputs (pronunciation) ---
    ap.add_argument("--pron-summary", type=str, required=False,
                    help="pronounce_fw.py --summary-path JSON")

    # --- Output ---
    ap.add_argument("--out-json", type=str, required=True,
                    help="집계 결과 JSON 경로")

    return ap


def main():
    ap = build_argparser()
    args = ap.parse_args()

    out = aggregate(args)

    # 저장
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with io.open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"[OK] Wrote aggregated feedback JSON -> {args.out_json}")


if __name__ == "__main__":
    main()
