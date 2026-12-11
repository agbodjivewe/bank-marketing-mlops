"""Crée les buckets MinIO du projet. Peut être relancé sans risque."""
import os

from dotenv import load_dotenv
from minio import Minio

load_dotenv()

BUCKETS = [
    os.getenv("MINIO_BUCKET_DATASETS", "datasets"),
    os.getenv("MINIO_BUCKET_REPORTS", "reports"),
    os.getenv("MINIO_BUCKET_MODELS", "models"),
]


def get_client() -> Minio:
    return Minio(
        os.getenv("MINIO_ENDPOINT", "localhost:9000"),
        access_key=os.getenv("MINIO_ROOT_USER"),
        secret_key=os.getenv("MINIO_ROOT_PASSWORD"),
        secure=os.getenv("MINIO_SECURE", "false").lower() == "true",
    )


def main() -> None:
    client = get_client()
    for name in BUCKETS:
        if client.bucket_exists(name):
            print(f"[OK] Bucket déjà présent : {name}")
        else:
            client.make_bucket(name)
            print(f"[CRÉÉ] Bucket : {name}")


if __name__ == "__main__":
    main()