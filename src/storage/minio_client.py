import os
from pathlib import Path

from dotenv import load_dotenv
from minio import Minio
from minio.error import S3Error

# Charger les variables du fichier .env situé à la racine du projet
PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


def get_minio_client():
    """
    Crée et retourne un client connecté au serveur MinIO.
    Les identifiants sont lus depuis le fichier .env.
    """
    endpoint = os.getenv("MINIO_ENDPOINT")
    access_key = os.getenv("MINIO_ROOT_USER")
    secret_key = os.getenv("MINIO_ROOT_PASSWORD")
    secure = os.getenv("MINIO_SECURE", "false").lower() == "true"

    if not endpoint or not access_key or not secret_key:
        raise ValueError(
            "Configuration MinIO incomplète. Vérifiez le fichier .env."
        )

    return Minio(
        endpoint,
        access_key=access_key,
        secret_key=secret_key,
        secure=secure
    )



def upload_file(bucket_name, object_name, file_path, content_type="application/octet-stream"):
    """
    Envoie un fichier local vers un bucket MinIO.

    bucket_name : nom du bucket de destination
    object_name : nom du fichier dans MinIO
    file_path   : chemin du fichier local
    content_type: type MIME du fichier
    """
    client = get_minio_client()

    file_path = Path(file_path)

    if not file_path.is_file():
        raise FileNotFoundError(f"Fichier introuvable : {file_path}")

    if not client.bucket_exists(bucket_name):
        raise ValueError(f"Le bucket '{bucket_name}' n'existe pas.")

    try:
        result = client.fput_object(
            bucket_name,
            object_name,
            str(file_path),
            content_type=content_type
        )

        print(
            f"[OK] Fichier envoyé : "
            f"{result.object_name} dans {result.bucket_name}"
        )

        return result

    except S3Error as error:
        print(f"[ERREUR MINIO] {error}")
        raise

def download_file(bucket_name, object_name, destination_path):
    """
    Télécharge un objet MinIO vers un chemin local.
    """
    client = get_minio_client()
    destination_path = Path(destination_path)

    if not client.bucket_exists(bucket_name):
        raise ValueError(f"Le bucket '{bucket_name}' n'existe pas.")

    destination_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        client.fget_object(
            bucket_name,
            object_name,
            str(destination_path)
        )

        print(f"[OK] Fichier téléchargé : {destination_path}")
        return destination_path

    except S3Error as error:
        print(f"[ERREUR MINIO] {error}")
        raise

def object_exists(bucket_name, object_name):
    """
    Vérifie si un objet existe dans un bucket MinIO.
    Retourne True s'il existe, False sinon.
    """
    client = get_minio_client()

    if not client.bucket_exists(bucket_name):
        raise ValueError(f"Le bucket '{bucket_name}' n'existe pas.")

    try:
        client.stat_object(bucket_name, object_name)
        return True

    except S3Error as error:
        if error.code in ("NoSuchKey", "NoSuchObject", "NotFound"):
            return False
        raise

