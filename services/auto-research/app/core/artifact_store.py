"""MinIO / S3 artifact management.

Provides a thin wrapper around boto3 for storing and retrieving model
artifacts, factor definitions, and generated strategy code.  In local
development, files are written to the local filesystem as a fallback.

References:
    - MinIO Python SDK: https://min.io/docs/minio/linux/developers/python/API.html
    - boto3 S3 client documentation
"""

from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import Any

from app.config import settings

logger = logging.getLogger(__name__)


class ArtifactStore:
    """Artifact store for models, factors, strategies, and experiment logs.

    In production, this connects to MinIO or S3.  In development, it
    falls back to the local filesystem under ``/tmp/alphaforge_artifacts/``.
    """

    def __init__(self) -> None:
        self._s3_client: Any = None
        self._bucket = settings.s3_bucket
        self._local_fallback = Path("/tmp/alphaforge_artifacts")
        self._local_fallback.mkdir(parents=True, exist_ok=True)

    def _get_client(self) -> Any:
        """Lazy-load boto3 S3 client."""
        if self._s3_client is not None:
            return self._s3_client
        try:
            import boto3
            from botocore.client import Config

            self._s3_client = boto3.client(
                "s3",
                endpoint_url=settings.s3_endpoint,
                aws_access_key_id=settings.s3_access_key,
                aws_secret_access_key=settings.s3_secret_key,
                region_name=settings.s3_region,
                config=Config(signature_version="s3v4"),
            )
            logger.info("Connected to S3 endpoint: %s", settings.s3_endpoint)
        except Exception as exc:
            logger.warning(
                "Failed to initialize S3 client (%s). Using local filesystem fallback.",
                exc,
            )
            self._s3_client = None
        return self._s3_client

    def _local_path(self, key: str) -> Path:
        """Compute a local filesystem path for a given S3 key."""
        safe_key = key.replace("..", "").lstrip("/")
        path = self._local_fallback / safe_key
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def upload(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> str:
        """Upload *data* to the artifact store under *key*.

        Returns the URI of the stored artifact.
        """
        client = self._get_client()
        if client is not None:
            try:
                client.put_object(
                    Bucket=self._bucket,
                    Key=key,
                    Body=data,
                    ContentType=content_type,
                )
                uri = f"s3://{self._bucket}/{key}"
                logger.info("Uploaded artifact to %s", uri)
                return uri
            except Exception as exc:
                logger.warning("S3 upload failed (%s), falling back to local filesystem.", exc)

        local_path = self._local_path(key)
        local_path.write_bytes(data)
        uri = f"file://{local_path}"
        logger.info("Uploaded artifact (local) to %s", uri)
        return uri

    def download(self, key: str) -> bytes:
        """Download artifact data from *key*."""
        client = self._get_client()
        if client is not None:
            try:
                response = client.get_object(Bucket=self._bucket, Key=key)
                return response["Body"].read()
            except Exception as exc:
                logger.warning("S3 download failed (%s), trying local filesystem.", exc)

        local_path = self._local_path(key)
        if not local_path.exists():
            raise FileNotFoundError(f"Artifact not found: {key} (local path: {local_path})")
        return local_path.read_bytes()

    def upload_file(self, key: str, file_path: str | Path) -> str:
        """Upload a file from disk."""
        path = Path(file_path)
        return self.upload(key=key, data=path.read_bytes(), content_type="application/octet-stream")

    def download_file(self, key: str, dest_path: str | Path) -> Path:
        """Download an artifact to a local file path."""
        data = self.download(key)
        dest = Path(dest_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        return dest

    def generate_key(self, prefix: str, extension: str = "") -> str:
        """Generate a unique artifact key."""
        artifact_id = uuid.uuid4().hex
        ext = f".{extension.lstrip('.')}" if extension else ""
        return f"{prefix}/{artifact_id}{ext}"
