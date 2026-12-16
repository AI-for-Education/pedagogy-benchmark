"""Small GCS file helpers shared by translation and release preparation."""

from pathlib import Path

from google.cloud import storage


def parse_gcs_uri(uri: str) -> tuple[str, str]:
    if not uri.startswith("gs://"):
        raise ValueError(f"Not a GCS URI: {uri}")
    remainder = uri.removeprefix("gs://")
    bucket, separator, object_name = remainder.partition("/")
    if not bucket or not separator or not object_name:
        raise ValueError(f"GCS URI must include a bucket and object: {uri}")
    return bucket, object_name


def download_gcs(uri: str, destination: Path, *, required: bool = True) -> bool:
    bucket_name, object_name = parse_gcs_uri(uri)
    blob = storage.Client().bucket(bucket_name).blob(object_name)
    if not blob.exists():
        if required:
            raise FileNotFoundError(f"GCS object does not exist: {uri}")
        return False
    destination.parent.mkdir(parents=True, exist_ok=True)
    blob.download_to_filename(destination)
    return True


def upload_gcs(source: Path, uri: str) -> None:
    bucket_name, object_name = parse_gcs_uri(uri)
    storage.Client().bucket(bucket_name).blob(object_name).upload_from_filename(source)


def join_gcs(prefix: str, name: str) -> str:
    return f"{prefix.rstrip('/')}/{name}"
