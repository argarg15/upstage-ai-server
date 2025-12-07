# pronounce_fw.py
# 목적: "발음 정확도" 전용. ASR JSON/CTC 없이
# - script TXT(대본) vs clean TXT(필러 제거된 실제 발화)를 텍스트 정렬로 비교
# - 지표: WER, coverage, S/I/D 카운트와 예시(+ 컨텍스트)
# - 산출물: summary JSON, alignment CSV (컨텍스트 포함)

import argparse, json, re, math
from pathlib import Path
import csv
from typing import List, Tuple, Optional, Dict, Any  # [ADDED: Any, Dict]

# ---------------- 정규화 ----------------
SPACE_RE = re.compile(r"\s+")
# 한글/영문/숫자/공백만 남기고 기호는 제거
PUNCT_DROP_RE = re.compile(r"[^\w가-힣\s]+")

FANCY_TO_SPACE = {
    "·":" ", "•":" ", "‧":" ", "⋅":" ", "ㆍ":" ",
    "—":" ", "–":" ", "―":" ", "…":" ",
}
FANCY_TO_EMPTY = {
    "“":"", "”":"", "‘":"", "’":"", "″":"", "′":"",
}

def normalize_text(raw: str) -> str:
    t = raw
    for k,v in FANCY_TO_SPACE.items():
        t = t.replace(k, v)
    for k,v in FANCY_TO_EMPTY.items():
        t = t.replace(k, v)
    t = t.replace("_", " ")
    t = PUNCT_DROP_RE.sub("", t)
    t = t.replace("\r", " ").replace("\n", " ")
    t = SPACE_RE.sub(" ", t).strip()
    return t

def tokenize_words(text: str) -> List[str]:
    if not text:
        return []
    return [w for w in text.split(" ") if w]

# ---------------- 레벤슈타인 정렬 ----------------
# op: 'E'qual, 'S'ub, 'I'ns, 'D'el
def align_words(ref: List[str], hyp: List[str]) -> List[Tuple[str, int, int, str, str]]:
    """
    반환: [(op, ref_idx, hyp_idx, ref_word_or_-, hyp_word_or_-)]
    ref_idx/hyp_idx는 해당 토큰의 인덱스(없으면 -1)
    """
    n, m = len(ref), len(hyp)
    dp = [[(0, -1, -1, '') for _ in range(m+1)] for _ in range(n+1)]
    for i in range(1, n+1):
        dp[i][0] = (i, i-1, 0, 'D')
    for j in range(1, m+1):
        dp[0][j] = (j, 0, j-1, 'I')

    for i in range(1, n+1):
        ri = ref[i-1]
        for j in range(1, m+1):
            hj = hyp[j-1]
            sub_cost = 0 if ri == hj else 1
            cand = [
                (dp[i-1][j][0] + 1, i-1, j,   'D'),
                (dp[i][j-1][0] + 1, i,   j-1, 'I'),
                (dp[i-1][j-1][0] + sub_cost, i-1, j-1, 'E' if sub_cost==0 else 'S')
            ]
            dp[i][j] = min(cand, key=lambda x: x[0])

    out = []
    i, j = n, m
    while i>0 or j>0:
        _, pi, pj, op = dp[i][j]
        if op == 'E':
            out.append(('E', i-1, j-1, ref[i-1], hyp[j-1]))
        elif op == 'S':
            out.append(('S', i-1, j-1, ref[i-1], hyp[j-1]))
        elif op == 'D':
            out.append(('D', i-1, -1,  ref[i-1], '-'))
        elif op == 'I':
            out.append(('I', -1,  j-1, '-',      hyp[j-1]))
        else:
            break
        i, j = pi, pj

    out.reverse()
    return out

# ---------------- 컨텍스트 유틸 ----------------
def make_context(tokens: List[str], center_idx: int, window: int = 2) -> str:
    if center_idx < 0 or not tokens:
        return ""
    s = max(0, center_idx - window)
    e = min(len(tokens), center_idx + window + 1)
    ctx = []
    for k in range(s, e):
        if k == center_idx:
            ctx.append(f"[{tokens[k]}]")
        else:
            ctx.append(tokens[k])
    return " ".join(ctx)

def prev_next_strings(tokens: List[str], center_idx: int, window: int = 2):
    if center_idx < 0 or not tokens:
        return "", ""
    s = max(0, center_idx - window)
    e = min(len(tokens), center_idx + window + 1)
    prev_part = tokens[s:center_idx]
    next_part = tokens[center_idx+1:e]
    return (" ".join(prev_part), " ".join(next_part))

def nearest_valid_index(alignment, k: int, which: str) -> Optional[int]:
    key_pos = 1 if which == 'ref' else 2
    for t in range(k, -1, -1):
        idx = alignment[t][key_pos]
        if idx >= 0:
            return idx
    for t in range(k, len(alignment)):
        idx = alignment[t][key_pos]
        if idx >= 0:
            return idx
    return None

# ---------------- 지표 계산 ----------------
def compute_metrics(alignment):
    S = I = D = E = 0
    subs_examples = []
    for op, ri, hj, rw, hw in alignment:
        if op == 'E':
            E += 1
        elif op == 'S':
            S += 1
            if len(subs_examples) < 10:
                subs_examples.append([rw, hw])
        elif op == 'I':
            I += 1
        elif op == 'D':
            D += 1
    ref_len = E + S + D
    hyp_len = E + S + I
    wer = ((S + I + D) / ref_len) if ref_len > 0 else 0.0
    coverage = (E / ref_len) if ref_len > 0 else 0.0
    return {
        "total_ref_words": ref_len,
        "total_hyp_words": hyp_len,
        "matched_words": E,
        "coverage": round(coverage, 3),
        "wer": round(wer, 3),
        "subs": S, "ins": I, "dels": D,
        "subs_examples_head": subs_examples
    }

# =============================== [ADDED] 시작 =================================
# 배포(FastAPI/Vertex)에서 바로 import해서 쓸 수 있는 함수형 엔트리포인트.
# 기존 계산 로직(정규화/토큰화/정렬/지표/컨텍스트)을 그대로 재사용하고,
# CLI 산출물과 동일 구조의 객체를 "메모리(dict/list)로" 반환합니다.
def analyze_pronunciation(  # [ADDED]
    script_text: str,       # GCS에서 읽은 대본 텍스트 (문자열)                 # [ADDED]
    clean_text: str,        # detect_filler 등으로 정리된 발화 텍스트 (문자열)   # [ADDED]
    *,                      # [ADDED]
    keep_digits: bool = False,         # 원본 CLI --keep-digits 의미 동일      # [ADDED]
    context_window: int = 2            # 원본 CLI --context-window 동일        # [ADDED]
) -> Dict[str, Any]:                   # {"summary": {...}, "alignment": [...]} # [ADDED]
    # 1) 로드 & 정규화 (원본 main과 동일)                                       # [ADDED]
    script_norm = normalize_text(script_text or "")                               # [ADDED]
    clean_norm  = normalize_text(clean_text or "")                                # [ADDED]
    if not keep_digits:                                                           # [ADDED]
        script_norm = re.sub(r"\d+", "", script_norm).strip()                     # [ADDED]
        clean_norm  = re.sub(r"\d+", "", clean_norm).strip()                      # [ADDED]
    ref_words = tokenize_words(script_norm)                                       # [ADDED]
    hyp_words = tokenize_words(clean_norm)                                        # [ADDED]
    if not ref_words:                                                             # [ADDED]
        raise ValueError("대본이 비어 있습니다(정규화 후).")                        # [ADDED]
    if not hyp_words:                                                             # [ADDED]
        raise ValueError("클린 전사가 비어 있습니다(정규화 후).")                    # [ADDED]

    # 2) 정렬 (원본과 동일)                                                     # [ADDED]
    alignment = align_words(ref_words, hyp_words)                                 # [ADDED]

    # 3) 지표 (원본과 동일)                                                     # [ADDED]
    metrics = compute_metrics(alignment)                                          # [ADDED]

    # 4) alignment CSV와 동일 구조의 row들 구성                                  # [ADDED]
    alignment_rows: List[Dict[str, Any]] = []                                     # [ADDED]
    for k, (op, ri, hj, rw, hw) in enumerate(alignment):                          # [ADDED]
        ref_anchor = ri if ri >= 0 else (nearest_valid_index(alignment, k, 'ref') or -1)  # [ADDED]
        hyp_anchor = hj if hj >= 0 else (nearest_valid_index(alignment, k, 'hyp') or -1)  # [ADDED]
        ref_ctx = make_context(ref_words, ref_anchor, window=context_window)      # [ADDED]
        hyp_ctx = make_context(hyp_words, hyp_anchor, window=context_window)      # [ADDED]
        alignment_rows.append({                                                   # [ADDED]
            "ref_idx": ri, "hyp_idx": hj,                                         # [ADDED]
            "ref_word": rw, "hyp_word": hw,                                       # [ADDED]
            "op": op,                                                             # [ADDED]
            "ref_context": ref_ctx, "hyp_context": hyp_ctx                        # [ADDED]
        })                                                                        # [ADDED]

    # 5) wrong_examples (원본과 동일 로직)                                       # [ADDED]
    wrong_examples = []                                                           # [ADDED]
    for k, (op, ri, hj, rw, hw) in enumerate(alignment):                          # [ADDED]
        if op == 'E':                                                              # [ADDED]
            continue                                                               # [ADDED]
        if op in ('S', 'D'):  # ref 기준                                          # [ADDED]
            anchor = ri if ri >= 0 else (nearest_valid_index(alignment, k, 'ref') or -1)  # [ADDED]
            prev2, next2 = prev_next_strings(ref_words, anchor, window=context_window)    # [ADDED]
        else:  # 'I' hyp 기준                                                     # [ADDED]
            anchor = hj if hj >= 0 else (nearest_valid_index(alignment, k, 'hyp') or -1)  # [ADDED]
            prev2, next2 = prev_next_strings(hyp_words, anchor, window=context_window)    # [ADDED]
        wrong_examples.append({                                                    # [ADDED]
            "op": op,                                                              # [ADDED]
            "target": rw if rw != '-' else None,                                   # [ADDED]
            "asr":    hw if hw != '-' else None,                                   # [ADDED]
            "prev2":  prev2,                                                       # [ADDED]
            "next2":  next2,                                                       # [ADDED]
            "ref_idx": ri,                                                         # [ADDED]
            "hyp_idx": hj                                                          # [ADDED]
        })                                                                         # [ADDED]

    # 6) summary JSON(키/구조 원본과 동일. 경로는 None로 세팅)                   # [ADDED]
    summary: Dict[str, Any] = {                                                   # [ADDED]
        "script_path": None,                                                       # [ADDED]
        "clean_path": None,                                                        # [ADDED]
        "normalize": {                                                             # [ADDED]
            "digits_kept": bool(keep_digits),                                      # [ADDED]
            "rule": "keep [가-힣a-zA-Z0-9 ] / drop punctuation, collapse spaces"   # [ADDED]
        },                                                                         # [ADDED]
        "total_words": metrics["total_ref_words"],                                 # [ADDED]
        "matched_words": metrics["matched_words"],                                 # [ADDED]
        "coverage": metrics["coverage"],                                           # [ADDED]
        "wer": metrics["wer"],                                                     # [ADDED]
        "subs": metrics["subs"],                                                   # [ADDED]
        "ins": metrics["ins"],                                                     # [ADDED]
        "dels": metrics["dels"],                                                   # [ADDED]
        "subs_examples_head": metrics["subs_examples_head"],                       # [ADDED]
        "wrong_examples": wrong_examples                                           # [ADDED]
    }                                                                              # [ADDED]

    return {                                                                       # [ADDED]
        "summary": summary,                                                        # [ADDED]
        "alignment": alignment_rows                                                # [ADDED]
    }                                                                              # [ADDED]
# ================================ [ADDED] 끝 ==================================


# ---------------- 메인 ----------------
def main():
    ap = argparse.ArgumentParser(description="Pronunciation accuracy (text-only): script TXT vs clean TXT, with context")
    ap.add_argument("--script", required=True, help="대본 TXT")
    ap.add_argument("--clean",  required=True, help="클린 전사 TXT (필러 제거/정리된 실제 발화)")
    ap.add_argument("--summary-path",  required=True, help="요약 지표 JSON 경로")
    ap.add_argument("--alignment-path", required=True, help="정렬 결과 CSV 경로(컨텍스트 포함)")
    ap.add_argument("--keep-digits", action="store_true", help="숫자(0-9) 유지(기본: 유지). 비활성 시 숫자 제거")
    ap.add_argument("--context-window", type=int, default=2, help="불일치 주변 컨텍스트 양쪽 단어 수 (기본 2)")
    # mismatch_exmaples 인자는 유지하지만, wrong_examples는 전체 수록(컷 없음)
    ap.add_argument("--mismatch-examples", type=int, default=20, help="(하위호환) 미리보기용 컷 수")
    args = ap.parse_args()

    # 1) 로드 & 정규화
    raw_script = Path(args.script).read_text(encoding="utf-8")
    raw_clean  = Path(args.clean).read_text(encoding="utf-8")

    script_norm = normalize_text(raw_script)
    clean_norm  = normalize_text(raw_clean)

    if not args.keep_digits:
        script_norm = re.sub(r"\d+", "", script_norm).strip()
        clean_norm  = re.sub(r"\d+", "", clean_norm).strip()

    ref_words = tokenize_words(script_norm)
    hyp_words = tokenize_words(clean_norm)

    if not ref_words:
        raise ValueError("대본이 비어 있습니다(정규화 후).")
    if not hyp_words:
        raise ValueError("클린 전사가 비어 있습니다(정규화 후).")

    # 2) 정렬
    alignment = align_words(ref_words, hyp_words)

    # 3) 지표
    metrics = compute_metrics(alignment)

    # 4) 컨텍스트 부착한 alignment CSV 작성
    Path(args.alignment_path).parent.mkdir(parents=True, exist_ok=True)
    with open(args.alignment_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ref_idx","hyp_idx","ref_word","hyp_word","op","ref_context","hyp_context"])
        for k, (op, ri, hj, rw, hw) in enumerate(alignment):
            ref_anchor = ri if ri >= 0 else (nearest_valid_index(alignment, k, 'ref') or -1)
            hyp_anchor = hj if hj >= 0 else (nearest_valid_index(alignment, k, 'hyp') or -1)
            ref_ctx = make_context(ref_words, ref_anchor, window=args.context_window)
            hyp_ctx = make_context(hyp_words, hyp_anchor, window=args.context_window)
            w.writerow([ri, hj, rw, hw, op, ref_ctx, hyp_ctx])

    # 5) wrong_examples: 전체(컷 없음), prev2/next2 포함
    wrong_examples = []
    for k, (op, ri, hj, rw, hw) in enumerate(alignment):
        if op == 'E':
            continue
        # 앵커: S/D는 ref 기준, I는 hyp 기준
        if op in ('S', 'D'):
            anchor = ri if ri >= 0 else (nearest_valid_index(alignment, k, 'ref') or -1)
            prev2, next2 = prev_next_strings(ref_words, anchor, window=args.context_window)
        else:  # 'I'
            anchor = hj if hj >= 0 else (nearest_valid_index(alignment, k, 'hyp') or -1)
            prev2, next2 = prev_next_strings(hyp_words, anchor, window=args.context_window)

        wrong_examples.append({
            "op": op,                       # 'S'/'I'/'D'
            "target": rw if rw != '-' else None,   # 대본 단어
            "asr":    hw if hw != '-' else None,   # 실제(클린) 단어
            "prev2":  prev2,                # 앞 두 단어(문맥)
            "next2":  next2,                # 뒤 두 단어(문맥)
            "ref_idx": ri,
            "hyp_idx": hj
        })

    # 6) 요약 JSON
    summary = {
        "script_path": str(Path(args.script).resolve()),
        "clean_path": str(Path(args.clean).resolve()),
        "normalize": {
            "digits_kept": bool(args.keep_digits),
            "rule": "keep [가-힣a-zA-Z0-9 ] / drop punctuation, collapse spaces"
        },
        "total_words": metrics["total_ref_words"],        # 총 대본 단어 수(명시)
        "matched_words": metrics["matched_words"],
        "coverage": metrics["coverage"],
        "wer": metrics["wer"],
        "subs": metrics["subs"],
        "ins": metrics["ins"],
        "dels": metrics["dels"],
        "subs_examples_head": metrics["subs_examples_head"],  # 하위호환
        "wrong_examples": wrong_examples                     # 전체 리스트
    }
    Path(args.summary_path).parent.mkdir(parents=True, exist_ok=True)
    with open(args.summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("[OK] alignment →", args.alignment_path)
    print("[OK] summary   →", args.summary_path)
    print(f"     WER={metrics['wer']:.3f}  coverage={metrics['coverage']:.3f}  "
        f"E={metrics['matched_words']} S={metrics['subs']} I={metrics['ins']} D={metrics['dels']}")

if __name__ == "__main__":
    main()
