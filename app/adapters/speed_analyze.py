import json, argparse, csv
from pathlib import Path
import re

eumjeol = re.compile(r"[가-힣0-9]")


def count_ej(text : str) -> int : 
    return len(eumjeol.findall(text))


def load_transcript(p) :
    with open(p, 'r', encoding = "utf-8") as f:
        return json.load(f)
    

def collect_tokens(data) : 
    tokens = []     # [start, end, word, ejcount]
    for seg in data.get("segments", []):
        if seg.get("words"):
            for w in seg["words"]:
                word = (w.get("word") or "").strip()
                if not word:
                    continue
                s = float(w["start"]) if w.get("start") is not None else float(seg.get("start"))
                e = float(w["end"]) if w.get("end") is not None else float(seg.get("end"))
                ej = count_ej(word)
                tokens.append((s, e, word, ej))

        else :
            text = (seg.get("text") or "").strip()
            if not text:
                continue
            words = text.split()
            n = max(1, len(words))
            seg_s, seg_e = float(seg["start"]), float(seg["end"])
            dur = max(1e-6, seg_e - seg_s)
            step = dur / n      # 일단 토큰 당 평균 시간으로 처리하자.

            for i, w in enumerate(words):
                s = seg_s + i * step
                e = seg_s + (i + 1) * step
                ej = count_ej(w)
                tokens.append((s, e, w, ej))
    tokens.sort(key = lambda x : (x[0], x[1]))

    return tokens

def summarize(tokens, duration) :   # duration을 초단위로.
    total_words = len(tokens)
    total_secs = max(1e-6, duration)
    total_ej = sum(t[3] for t in tokens)
    wps = total_words / total_secs
    wpm = wps * 60
    sps = total_ej / total_secs
    return {
        "duration": total_secs,
        "words": total_words,
        "syllables": total_ej,
        "WPM": wpm,
        "WPS": wps,
        "SPS": sps,
    }

def make_timeline(tokens, duration, window = 10.0, hop = 1.0) :
    t = 0.0
    rows = []
    starts = [tok[0] for tok in tokens] # 토큰 시작시간 리스트
    n = len(tokens)
    lo = 0
    while t <= duration + 1e-6 :
        window_s, window_e = t, min(duration, t + window)   # window 시작과 끝 시각
        while lo < n and starts[lo] < window_s :    # 이번 window 범위에 토큰 시작시간이 들어가는 최소 값 lo
            lo += 1
        hi = lo
        while hi < n and starts[hi] < window_e :    # 이번 window 범위에 토큰 시작시간이 들어가는 최대 값 hi
            hi += 1
        toks = tokens[lo:hi]
        secs = max(1e-6, window_e - window_s)
        words = len(toks)
        ej = sum(tok[3] for tok in toks)
        w_wps = words / secs
        w_wpm = w_wps * 60
        w_sps = ej / secs
        rows.append({
            "t" : round(t, 2),
            "start" : round(window_s, 2),
            "end" : round(window_e, 2),
            "words" : words,
            "syllables" : ej,
            "WPM" : round(w_wpm, 2),
            "WPS" : round(w_wps, 2),
            "SPS" : round(w_sps, 2),
        })
        t += hop
    return rows

def main() :
    ap = argparse.ArgumentParser(description="Speed analysis from transcript")
    ap.add_argument("--in", required = True, dest = "inp")
    ap.add_argument("--window", type = float, default = 10.0)
    ap.add_argument("--hop", type = float, default = 1.0)
    ap.add_argument("--out-csv", default = None)
    ap.add_argument("--out-summary-csv", default = None)
    args = ap.parse_args()

    data = load_transcript(args.inp)
    duration = float(data.get("duration") or 0.0)
    tokens = collect_tokens(data)
    summary = summarize(tokens, duration)

    print("=== Summary ===")
    for k in ["duration", "words", "syllables", "WPM", "WPS", "SPS"]:
        print(f"{k} : {summary[k]:.2f}" if isinstance(summary[k], float) else f"{k} : {summary[k]}")
    
    if args.out_summary_csv:
        Path(args.out_summary_csv).parent.mkdir(parents=True, exist_ok=True)
        cols = ["duration", "words", "syllables", "WPM", "WPS", "SPS"]
        row = {k : round(summary[k], 2) if isinstance(summary[k], float) else summary[k] for k in cols}
        with open(args.out_summary_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=cols)
            writer.writeheader()
            writer.writerow(row)
        print(f"[OK] saved summary CSV -> {args.out_summary_csv}")
    
    rows = make_timeline(tokens, duration, window = args.window, hop = args.hop)
    print(f"\nTimeline rows : {len(rows)}  (window = {args.window}s, hop = {args.hop}s)")
    if args.out_csv:
        Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"[OK] saved timeline CSV -> {args.out_csv}")

if __name__ == "__main__":
    main()

# =============================== [ADDED] 시작 =================================
# FastAPI/Vertex에서 import하여 바로 사용할 수 있는 메모리(dict) 반환 어댑터입니다.
# 기존 계산 로직(collect_tokens, summarize, make_timeline)을 그대로 재사용하며,
# CLI/CSV 출력은 기존 그대로 보존됩니다.

from typing import Any, Dict  # [ADDED]

def analyze_speed_dict(  # [ADDED]
    transcript: Dict[str, Any],        # transcribe_n.py 결과 dict 그대로 입력  # [ADDED]
    *,                                  # [ADDED]
    window: float = 10.0,               # CLI 기본값과 동일                     # [ADDED]
    hop: float = 1.0,                   # CLI 기본값과 동일                     # [ADDED]
    include_timeline: bool = True       # 타임라인 포함 여부                    # [ADDED]
) -> Dict[str, Any]:                    # [ADDED]
    """                                                                       # [ADDED]
    서버/배포 환경에서 직접 호출하는 진입점.                                   # [ADDED]
    - 입력: 전사 결과 dict                                                     # [ADDED]
    - 출력: CLI가 콘솔/CSV로 제공하던 내용을 메모리(dict)로 반환                # [ADDED]
    """                                                                       # [ADDED]
    duration = float(transcript.get("duration") or 0.0)                        # [ADDED]
    tokens = collect_tokens(transcript)                                        # [ADDED]
    summary = summarize(tokens, duration)                                      # [ADDED]
    result: Dict[str, Any] = {                                                 # [ADDED]
        "summary": {                                                           # [ADDED]
            "duration": summary["duration"],                                   # [ADDED]
            "words": summary["words"],                                         # [ADDED]
            "syllables": summary["syllables"],                                 # [ADDED]
            "WPM": summary["WPM"],                                             # [ADDED]
            "WPS": summary["WPS"],                                             # [ADDED]
            "SPS": summary["SPS"],                                             # [ADDED]
        }                                                                      # [ADDED]
    }                                                                          # [ADDED]
    if include_timeline:                                                       # [ADDED]
        rows = make_timeline(tokens, duration, window=window, hop=hop)         # [ADDED]
        result["timeline"] = rows                                              # [ADDED]
        result["timeline_meta"] = {"window": window, "hop": hop, "rows": len(rows)}  # [ADDED]
    return result                                                              # [ADDED]
# ================================ [ADDED] 끝 ==================================
