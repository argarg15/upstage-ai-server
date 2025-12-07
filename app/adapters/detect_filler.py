# detect_filler.py
# 사전 후보 + LLM 분류(FILLER/HEDGE/CONTENT) → 요약/타임라인/CSV/클린 스크립트 생성

import json, argparse, requests, re, csv, math
from pathlib import Path
import os  # [ADDED]

# ===== 사전(1차 후보) =====
CANDIDATES_BASE = {
    "음", "어", "그", "저", "네", "아니",
    "그니까", "그러니까", "뭔가",
    "조금", "약간", "좀",
}

# 핵심 단발성 필러(폴백용)
CORE_FILLERS = {"음", "어", "그", "저", "네", "아니"}

PUNCT_RE = re.compile(r"[^\w가-힣]+")

def normalize_token(tok: str) -> str:
    if not tok:
        return ""
    t = PUNCT_RE.sub("", tok.strip())
    # 철자 변형 보정
    if t in {"그니깐", "그니깡"}:
        t = "그니까"
    return t

# ===== Ollama 호출 =====
def ask_ollama(model, system_prompt, user_prompt, host="http://localhost:11434", timeout=600):
    payload = {
        "model": model,
        "prompt": f"<<SYS>>\n{system_prompt}\n<</SYS>>\n{user_prompt}",
        "stream": False,
        "options": {"temperature": 0}
    }
    r = requests.post(f"{host}/api/generate", json=payload, timeout=timeout)
    r.raise_for_status()
    return r.json().get("response", "")

# ===== [ADDED] Vertex AI 호출 =====
try:  # [ADDED]
    import vertexai  # type: ignore
    from vertexai.generative_models import (  # type: ignore
        GenerativeModel,
        GenerationConfig,
    )
except Exception:  # [ADDED]
    vertexai = None  # type: ignore
    GenerativeModel = None  # type: ignore
    GenerationConfig = None  # type: ignore

VERTEX_PROJECT = os.getenv("VERTEX_PROJECT", "capstone2-project-474209")  # [ADDED]
VERTEX_LOCATION = os.getenv("VERTEX_LOCATION", "us-central1")             # [ADDED]
VERTEX_MODEL = os.getenv("VERTEX_FILLER_MODEL", "gemini-2.0-flash")       # [ADDED]
_vertex_model_singleton = None  # [ADDED]

def ask_vertex_llm(system_prompt: str, user_prompt: str,
                   temperature: float = 0.0,
                   max_tokens: int = 1024) -> str:  # [ADDED]
    """Vertex AI Gemini로 분류 요청 (Ollama와 동일한 프롬프트 형식)."""
    global _vertex_model_singleton

    if vertexai is None or GenerativeModel is None:
        raise RuntimeError(
            "vertexai 패키지가 설치되어 있지 않습니다. "
            "`pip install google-cloud-aiplatform` 필요"
        )

    if _vertex_model_singleton is None:
        vertexai.init(project=VERTEX_PROJECT, location=VERTEX_LOCATION)
        _vertex_model_singleton = GenerativeModel(VERTEX_MODEL)

    gen_cfg = GenerationConfig(
        temperature=float(temperature),
        max_output_tokens=int(max_tokens),
    )

    prompt = f"<<SYS>>\n{system_prompt}\n<</SYS>>\n{user_prompt}"
    resp = _vertex_model_singleton.generate_content(
        prompt,
        generation_config=gen_cfg,
    )
    return resp.text if hasattr(resp, "text") else str(resp)

# ===== JSON 보정 유틸 =====
LABEL_RE = re.compile(r'("label"\s*:\s*)(FILLER|HEDGE|CONTENT)\b', re.IGNORECASE)
ACTION_RE = re.compile(r'("action"\s*:\s*)(REMOVE|REWRITE|KEEP)\b', re.IGNORECASE)

def fix_jsonish(txt: str) -> str:
    s = txt.strip()
    if not (s.startswith("{") or s.startswith("[")):
        a, b = s.find("{"), s.rfind("}")
        a2, b2 = s.find("["), s.rfind("]")
        if a != -1 and b != -1 and (a2 == -1 or (b - a) >= (b2 - a2)):
            s = s[a:b+1]
        elif a2 != -1 and b2 != -1:
            s = s[a2:b2+1]
    s = LABEL_RE.sub(r'\1"\2"', s)
    s = ACTION_RE.sub(r'\1"\2"', s)
    # rationale 등의 문자열 내부 따옴표 탈출(방어적)
    s = re.sub(r'("rationale"\s*:\s*")([^"]*?)(")([^"]*?")', r'\1\2\\\"\4', s)
    return s

def coerce_schema(raw_text: str) -> dict:
    try:
        obj = json.loads(raw_text)
    except Exception:
        fixed = fix_jsonish(raw_text)
        try:
            obj = json.loads(fixed)
        except Exception:
            return {"items": [], "raw": raw_text}
    if isinstance(obj, list):
        return {"items": obj}
    if isinstance(obj, dict):
        if "items" in obj and isinstance(obj["items"], list):
            return obj
        for k in ("predictions", "labels", "result"):
            if k in obj and isinstance(obj[k], list):
                obj["items"] = obj[k]
                return obj
        obj.setdefault("items", [])
        return obj
    return {"items": []}

def get_label(it: dict) -> str:
    for k in ("label", "class", "type"):
        v = it.get(k)
        if isinstance(v, str):
            return v.strip().upper()
    return ""

def get_action(it: dict) -> str:
    v = it.get("action")
    if isinstance(v, str):
        return v.strip().upper()
    return ""

# ===== 타임라인(지속시간) =====
def build_filler_timeline_duration(result_items, duration_sec: float, bin_sec: float):
    """bin마다 FILLER가 겹친 '시간(초)'을 합산. 개수는 참고용으로 같이 기록."""
    if bin_sec <= 0:
        bin_sec = 5.0
    n_bins = max(1, math.ceil(duration_sec / bin_sec)) if duration_sec > 0 else 1
    bins = [{
        "bin_start": i*bin_sec,
        "bin_end": min((i+1)*bin_sec, duration_sec),
        "filler_duration_sec": 0.0,
        "filler_count": 0
    } for i in range(n_bins)]

    eps = 1e-9
    for it in result_items:
        if it.get("label") != "FILLER":
            continue
        try:
            s = float(it.get("start", 0.0))
            e = float(it.get("end", s))
        except (TypeError, ValueError):
            continue
        if e < s:
            s, e = e, s
        # 녹음 범위로 클램프
        s = max(0.0, min(s, duration_sec))
        e = max(0.0, min(e, duration_sec))
        if e - s <= 0:
            continue

        start_idx = int(s // bin_sec)
        end_idx = int((e - eps) // bin_sec)
        start_idx = max(0, min(start_idx, n_bins-1))
        end_idx = max(0, min(end_idx, n_bins-1))

        for idx in range(start_idx, end_idx + 1):
            b_start = idx * bin_sec
            b_end = min((idx + 1) * bin_sec, duration_sec)
            overlap = max(0.0, min(b_end, e) - max(b_start, s))
            if overlap > 0:
                bins[idx]["filler_duration_sec"] += overlap
                bins[idx]["filler_count"] += 1  # 참고용

    # 반올림
    for b in bins:
        b["filler_duration_sec"] = round(b["filler_duration_sec"], 3)
    return bins


# ===== [ADDED] in-memory 핵심 로직 함수 =====
def run_detect_filler(
    data: dict,
    *,
    backend: str = "ollama",              # "ollama" | "vertex"
    model: str = "qwen2.5:3b-instruct",   # Ollama용
    host: str = "http://localhost:11434", # Ollama용
    bin_sec: float = 10.0,
    include_hedge: bool = False,
) -> tuple[dict, str]:
    """
    전사 JSON(dict)을 입력으로 받아 잉여표현 분석 결과와 클린 텍스트를 반환한다.
    - result: JSON으로 저장 가능한 dict (summary/timeline/meta 포함)
    - clean_text: 필러가 제거된 스크립트 문자열
    """
    duration = float(data.get("duration") or 0.0)
    minutes = duration / 60.0 if duration > 0 else 1.0
    full_text = " ".join((seg.get("text") or "") for seg in data.get("segments", []))

    # 1) 후보 추출
    items = []
    occ_counter = {}
    uid = 0
    for seg in data.get("segments", []):
        words = seg.get("words") or []
        for w in words:
            raw_word = (w.get("word") or "").strip()
            norm = normalize_token(raw_word)
            if norm and norm in CANDIDATES_BASE:
                occ_counter[norm] = occ_counter.get(norm, 0) + 1
                items.append({
                    "id": uid,
                    "word": norm,
                    "raw": raw_word,
                    "occ": occ_counter[norm],
                    "start": float(w.get("start", seg.get("start", 0.0))),
                    "end": float(w.get("end", seg.get("end", 0.0))),
                })
                uid += 1

    # 후보 없으면 빈 결과
    if not items:
        empty_tl = build_filler_timeline_duration([], duration, bin_sec)
        empty = {
            "items": [],
            "summary": {
                "duration_sec": duration,
                "filler_count": 0,
                "filler_duration_sec": 0.0,
                "fillers_per_minute": 0.0,
                "filler_seconds_per_minute": 0.0,
                "candidate_count": 0,
                "model": model,
                "include_hedge": bool(include_hedge),
            },
            "timeline": empty_tl,
            "meta": {
                "audio_path": data.get("audio_path", ""),
                "language": data.get("language", ""),
                "transcribe_model": data.get("model", ""),
            }
        }
        # ✅ 필러가 없으면 clean_text = 원래 전사 전체
        full_clean = " ".join(
            (seg.get("text") or "").strip()
            for seg in data.get("segments", [])
            if (seg.get("text") or "").strip()
        )

        return empty, full_clean

    # 2) LLM 판정
    system_prompt = (
        "너는 한국어 발표 코치다. '전사 전체 텍스트'와 '후보 목록'을 보고 각 후보를 "
        "FILLER/HEDGE/CONTENT로 반드시 분류하고, 액션 REMOVE/REWRITE/KEEP 중 하나를 반드시 지정하라. "
        "JSON으로만 답하라. 아래 스키마를 반드시 지켜라:\n"
        '{"id": int, "word": "...", "occ": int, "start": float, "end": float, "label": "FILLER|HEDGE|CONTENT", "action": "REMOVE|REWRITE|KEEP"}\n'
        "만약 start/end를 수정할 필요가 없으면 그대로 유지하라. 불가피하면 생략 가능하나 id/word/occ/label/action은 반드시 포함하라."
    )
    user_payload = {"transcript": full_text, "items": items}
    user_prompt = json.dumps(user_payload, ensure_ascii=False, indent=2)

    if backend == "ollama":
        raw = ask_ollama(model, system_prompt, user_prompt, host=host)
    elif backend == "vertex":
        raw = ask_vertex_llm(system_prompt, user_prompt, temperature=0.0, max_tokens=2048)
    else:
        raise ValueError(f"알 수 없는 backend: {backend} (ollama|vertex 중 하나)")

    result = coerce_schema(raw)

    # === 원본 맵으로 타임스탬프 복구 ===
    orig_map = {it["id"]: it for it in items}
    recovered_ts = 0
    for it in result.get("items", []):
        rid = it.get("id")
        if isinstance(rid, str) and rid.isdigit():
            rid = int(rid)
            it["id"] = rid
        if isinstance(rid, int) and rid in orig_map:
            src = orig_map[rid]
            if "start" not in it or "end" not in it:
                it.setdefault("start", src["start"])
                it.setdefault("end", src["end"])
                recovered_ts += 1
            it.setdefault("word", src["word"])
            it.setdefault("occ", src["occ"])
            it.setdefault("raw", src["raw"])
        else:
            w = normalize_token(it.get("word",""))
            occ = it.get("occ")
            if w and isinstance(occ, int):
                for src in items:
                    if src["word"] == w and src["occ"] == occ:
                        it.setdefault("start", src["start"])
                        it.setdefault("end", src["end"])
                        it.setdefault("raw", src["raw"])
                        it.setdefault("id", src["id"])
                        recovered_ts += 1
                        break

    if recovered_ts:
        print(f"[INFO] Recovered timestamps for {recovered_ts} items from originals.")

    # 3) 폴백/정규화
    for it in result.get("items", []):
        lbl = get_label(it)
        act = get_action(it)
        if not lbl:
            w = normalize_token(it.get("word",""))
            try:
                dur = float(it.get("end",0)) - float(it.get("start",0))
            except (TypeError, ValueError):
                dur = 0.0
            if w in CORE_FILLERS and 0 <= dur <= 1.5:
                it["label"] = "FILLER"; it.setdefault("action","REMOVE")
            else:
                it["label"] = "CONTENT"; it.setdefault("action","KEEP")
        else:
            it["label"] = lbl
            if not act:
                it["action"] = "REMOVE" if it["label"] == "FILLER" else "KEEP"
            else:
                it["action"] = act

    # 4) 요약/필터 기준
    labels_for_filler = {"FILLER", "HEDGE"} if include_hedge else {"FILLER"}

    filler_items = []
    for it in result.get("items", []):
        if it.get("label") not in labels_for_filler:
            continue
        try:
            s = float(it.get("start", 0.0)); e = float(it.get("end", s))
        except (TypeError, ValueError):
            continue
        if e < s: s, e = e, s
        s = max(0.0, min(s, duration)); e = max(0.0, min(e, duration))
        if e - s <= 0:
            continue
        it["start"], it["end"] = s, e
        filler_items.append(it)

    filler_count = len(filler_items)
    total_filler_sec = round(sum(max(0.0, float(it["end"]) - float(it["start"])) for it in filler_items), 3)

    summary = {
        "duration_sec": duration,
        "filler_count": int(filler_count),
        "filler_duration_sec": total_filler_sec,
        "fillers_per_minute": round((filler_count / minutes), 2) if minutes > 0 else 0.0,
        "filler_seconds_per_minute": round((total_filler_sec / minutes), 2) if minutes > 0 else 0.0,
        "candidate_count": len(items),
        "model": model if backend == "ollama" else VERTEX_MODEL,
        "include_hedge": bool(include_hedge),
        "backend": backend,
    }
    result["summary"] = summary
    result["meta"] = {
        "audio_path": data.get("audio_path", ""),
        "language": data.get("language", ""),
        "transcribe_model": data.get("model", ""),
    }

    # 5) 타임라인
    timeline = build_filler_timeline_duration(
        [{"label": "FILLER", "start": it["start"], "end": it["end"]} for it in filler_items],
        duration, bin_sec
    )
    result["timeline"] = timeline

    # 6) 클린 텍스트 생성
    to_remove = []
    dropped = 0
    for it in filler_items:
        try:
            s = float(it["start"]); e = float(it["end"])
        except (KeyError, TypeError, ValueError):
            dropped += 1
            continue
        if e < s: s, e = e, s
        to_remove.append((s, e))
    if dropped:
        print(f"[WARN] {dropped} items had no usable timestamps and were skipped in clean.")

    def keep_word(wstart, wend):
        for s, e in to_remove:
            if not (wend <= s or wstart >= e):
                return False
        return True

    clean_tokens = []
    for seg in data.get("segments", []):
        for w in (seg.get("words") or []):
            try:
                ws = float(w.get("start", 0.0))
                we = float(w.get("end", ws))
            except (TypeError, ValueError):
                continue
            if keep_word(ws, we):
                tok = (w.get("word") or "").strip()
                if tok:
                    clean_tokens.append(tok)

    clean_text = " ".join(clean_tokens)
    return result, clean_text


# ===== 메인 =====
def main():
    ap = argparse.ArgumentParser(description="잉여표현 감지 (사전+LLM) - 구간별 '지속시간' 집계")
    ap.add_argument("--in", required=True, dest="inp", help="전사 JSON 경로")
    ap.add_argument("--out", required=True, help="결과 JSON 경로(.json)")
    ap.add_argument("--model", default="qwen2.5:3b-instruct", help="Ollama 모델 태그")
    ap.add_argument("--bin-sec", type=float, default=10.0, help="타임라인 bin 크기(초)")
    ap.add_argument("--include-hedge", action="store_true",
                    help="HEDGE도 필러로 간주(집계/클린 제거 대상 포함)")
    # 출력 위치 커스텀
    ap.add_argument("--out-csv", default=None, help="라벨 목록 CSV 경로")
    ap.add_argument("--out-timeline-csv", default=None, help="타임라인 CSV 경로")
    ap.add_argument("--out-clean", default=None, help="클린 텍스트 경로")

    # [ADDED] backend 선택
    ap.add_argument(
        "--backend",
        choices=["ollama", "vertex"],
        default="ollama",
        help="LLM 백엔드 선택 (ollama: 로컬, vertex: Vertex AI Gemini)",
    )
    ap.add_argument("--host", default="http://localhost:11434", help="Ollama 서버 호스트 (backend=ollama일 때)")  # [ADDED]

    args = ap.parse_args()

    # 0) 입력 로드
    data = json.load(open(args.inp, "r", encoding="utf-8"))

    # in-memory 로직 호출
    result, clean_text = run_detect_filler(
        data,
        backend=args.backend,
        model=args.model,
        host=args.host,
        bin_sec=args.bin_sec,
        include_hedge=args.include_hedge,
    )

    duration = float(data.get("duration") or 0.0)
    # 출력 경로 준비 (기존과 동일)
    base = Path(args.out)
    out_json = base
    out_csv = Path(args.out_csv) if args.out_csv else base.with_suffix(".csv")
    out_timeline_csv = Path(args.out_timeline_csv) if args.out_timeline_csv else base.with_suffix(".timeline.csv")
    out_clean = Path(args.out_clean) if args.out_clean else base.with_suffix(".clean.txt")
    for p in [out_json, out_csv, out_timeline_csv, out_clean]:
        p.parent.mkdir(parents=True, exist_ok=True)

    # 5) 타임라인 CSV
    with open(out_timeline_csv, "w", newline="", encoding="utf-8") as f:
        wcsv = csv.writer(f); wcsv.writerow(["bin_start","bin_end","filler_duration_sec","filler_count"])
        for b in result.get("timeline", []):
            wcsv.writerow([
                round(float(b["bin_start"]),2),
                round(float(b["bin_end"]),2),
                b["filler_duration_sec"],
                b["filler_count"],
            ])

    # 6) 결과 JSON
    json.dump(result, open(out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    # 7) 라벨 목록 CSV
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        wcsv = csv.writer(f); wcsv.writerow(["id","word","raw","occ","start","end","label","action"])
        for it in result.get("items", []):
            wcsv.writerow([
                it.get("id",""),
                it.get("word",""), it.get("raw",""), it.get("occ",""),
                it.get("start",""), it.get("end",""),
                it.get("label",""), it.get("action","")
            ])

    # 8) 클린 텍스트
    out_clean.write_text(clean_text, encoding="utf-8")

    print("[OK] saved ->", out_json)
    print(result.get("summary", {}))
    # 피크 3 구간 표시
    top = sorted(result.get("timeline", []), key=lambda b: b["filler_duration_sec"], reverse=True)[:3]
    if top:
        print("[peaks(sec)]", "; ".join([f'{round(b["bin_start"],1)}–{round(b["bin_end"],1)}s: {b["filler_duration_sec"]}s' for b in top]))

if __name__ == "__main__":
    main()
