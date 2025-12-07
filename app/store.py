# app/store.py
# -------------------------------------------------------------------
# 목적:
#   Google Cloud Storage(GCS)에 저장된 파일을 읽고/쓰는 간단한 헬퍼 유틸.
#   FastAPI의 모델 분석 파이프라인에서 대본(txt)이나 세그먼트 오디오를
#   직접 가져오거나 저장할 때 사용한다.
# -------------------------------------------------------------------

from google.cloud import storage              # ✅ GCS 클라이언트 라이브러리
from .settings import settings                # ✅ 환경변수(Project, Bucket 등)

# -------------------------------------------------------------------
# ✅ GCS Client 전역 캐시 (한 번만 생성해서 재사용)
# -------------------------------------------------------------------
# 전역 클라이언트 캐시 (이름 충돌 방지)
_gcs_client: storage.Client | None = None  # <-- 함수 이름과 다르게!

def _get_client() -> storage.Client:
    """
    GCS 클라이언트를 전역적으로 관리.
    이미 생성된 게 있으면 그대로 재사용하고,
    없으면 storage.Client(project=...) 로 새로 만듦.
    """
    global _gcs_client
    if _gcs_client is None:
        # settings.PROJECT 는 settings.py 에서 정의된 Google Cloud 프로젝트 ID
        _gcs_client = storage.Client(project=settings.PROJECT)
    return _gcs_client

# -------------------------------------------------------------------
# ✅ GCS URI 파싱 유틸리티
# -------------------------------------------------------------------
def _split(gs_uri: str):
    """
    'gs://bucket_name/path/to/file.txt' 형태의 URI를
    (bucket, blob_path) 로 분리해서 반환.
    예:
        gs://upstage-storage-bucket/sessions/1/script.txt
        → ("upstage-storage-bucket", "sessions/1/script.txt")
    """
    assert gs_uri.startswith("gs://"), f"invalid GCS URI: {gs_uri}"
    s = gs_uri[len("gs://"):]
    bucket, _, blob = s.partition("/")       # 첫 "/" 기준으로 나눔
    return bucket, blob

# -------------------------------------------------------------------
# ✅ 텍스트 파일 읽기
# -------------------------------------------------------------------
def read_text(gs_uri: str, encoding="utf-8") -> str:
    """
    GCS 상의 텍스트 파일을 다운로드해서 문자열로 반환.
    인자:
        gs_uri: 'gs://...' 형태의 GCS 경로
        encoding: 파일 인코딩 (기본 UTF-8)
    반환:
        str (파일 내용)
    """
    bkt, path = _split(gs_uri)
    blob = _get_client().bucket(bkt).blob(path)
    return blob.download_as_text(encoding=encoding)

# -------------------------------------------------------------------
# ✅ 바이너리 파일 읽기 (오디오, 이미지 등)
# -------------------------------------------------------------------
def read_bytes(gs_uri: str) -> bytes:
    """
    GCS 상의 바이너리 파일을 다운로드해서 bytes 객체로 반환.
    오디오(m4a, wav) 등 이진 데이터 읽을 때 사용.
    """
    bkt, path = _split(gs_uri)
    blob = _get_client().bucket(bkt).blob(path)
    return blob.download_as_bytes()

# -------------------------------------------------------------------
# ✅ 텍스트 파일 업로드
# -------------------------------------------------------------------
def write_text(gs_uri: str, text: str, encoding="utf-8"):
    """
    문자열 데이터를 GCS에 업로드 (새 파일로 저장)
    인자:
        gs_uri: 업로드할 GCS 경로 ('gs://...')
        text: 업로드할 문자열
    """
    bkt, path = _split(gs_uri)
    blob = _get_client().bucket(bkt).blob(path)
    # GCS는 blob.upload_from_string 으로 바로 업로드 가능
    blob.upload_from_string(text.encode(encoding), content_type="text/plain")

# -------------------------------------------------------------------
# ✅ 바이너리 파일 업로드
# -------------------------------------------------------------------
def write_bytes(gs_uri: str, data: bytes, content_type: str = "application/octet-stream"):
    """
    바이너리 데이터를 GCS에 업로드.
    인자:
        gs_uri: 업로드할 GCS 경로 ('gs://...')
        data: bytes 형태의 파일 데이터
        content_type: MIME 타입 (기본: 일반 이진 파일)
    """
    bkt, path = _split(gs_uri)
    blob = _get_client().bucket(bkt).blob(path)
    blob.upload_from_string(data, content_type=content_type)
