# app/adapters/asr_job_main.py
# Vertex AI Custom Job 엔트리:
# - GCS에서 오디오 1개 다운로드
# - faster-whisper( transcribe_n.py )로 전사
# - 결과 JSON을 다시 GCS에 업로드

import argparse
import json
import os
from typing import Tuple

from google.cloud import storage

from app.adapters.transcribe_n import load_asr, transcribe_file  # 네 기존 코드 import


def parse_gcs_uri(gcs_uri: str) -> Tuple[str, str]:
    """
    "gs://bucket/path/to/obj" -> ("bucket", "path/to/obj")
    """
    if not gcs_uri.startswith("gs://"):
        raise ValueError(f"Invalid GCS URI: {gcs_uri}")
    without = gcs_uri[5:]
    parts = without.split("/", 1)
    if len(parts) != 2:
        raise ValueError(f"Invalid GCS URI (no object path): {gcs_uri}")
    return parts[0], parts[1]


def download_from_gcs(gcs_uri: str, local_path: str) -> None:
    bucket_name, object_name = parse_gcs_uri(gcs_uri)
    client = storage.Client()
    bucket = client.bucket(bucket_name)
    blob = bucket.blob(object_name)
    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    blob.download_to_filename(local_path)
    print(f"[ASR] Downloaded audio from {gcs_uri} -> {local_path}", flush=True)


def upload_json_to_gcs(data: dict, gcs_uri: str) -> None:
    bucket_name, object_name = parse_gcs_uri(gcs_uri)
    client = storage.Client()
    bucket = client.bucket(bucket_name)
    blob = bucket.blob(object_name)
    payload = json.dumps(data, ensure_ascii=False, indent=2)
    blob.upload_from_string(payload, content_type="application/json; charset=utf-8")
    print(f"[ASR] Uploaded transcript JSON -> {gcs_uri}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="ASR Custom Job (faster-whisper on Vertex AI GPU)")
    ap.add_argument("--audio-gcs-uri", required=True,
                    help="입력 오디오 GCS URI (예: gs://upstage-storage-bucket/sessions/42/original.wav)")
    ap.add_argument("--out-gcs-uri", required=True,
                    help="전사 결과 JSON을 저장할 GCS URI (예: gs://.../sessions/42/asr/transcript_v1.json)")
    ap.add_argument("--model-name", default="large-v3", help="Whisper 모델 이름 (기본: large-v3)")
    ap.add_argument("--language", default="ko", help="언어 코드 (기본: ko)")
    ap.add_argument("--beam", type=int, default=5)
    ap.add_argument("--best-of", type=int, default=5)
    args = ap.parse_args()

    print("[ASR] Job start", flush=True)
    print(f"[ASR] audio_gcs_uri = {args.audio_gcs_uri}", flush=True)
    print(f"[ASR] out_gcs_uri   = {args.out_gcs_uri}", flush=True)
    print(f"[ASR] model_name    = {args.model_name}", flush=True)

    # 1) GCS → 로컬 오디오 다운로드
    local_audio_path = "/tmp/input_audio.wav"
    download_from_gcs(args.audio_gcs_uri, local_audio_path)

    # 2) Whisper 모델 로드 (GPU 사용: device=\"cuda\")
    #    compute_type은 float16/auto 중 취향에 따라 조정
    print("[ASR] Loading model on GPU...", flush=True)
    model = load_asr(
        model_name=args.model_name,
        device="cuda",           # Vertex AI GPU 사용 포인트
        compute_type="float16",  # GPU-friendly
    )

    # 3) 전사 실행
    print("[ASR] Transcribing...", flush=True)
    transcript = transcribe_file(
        model,
        local_audio_path,
        language=args.language,
        beam=args.beam,
        best_of=args.best_of,
    )

    # 4) 결과 JSON을 GCS에 업로드
    upload_json_to_gcs(transcript, args.out_gcs_uri)

    print("[ASR] Done.", flush=True)


if __name__ == "__main__":
    main()
