# Image du service de prédiction, construite par l'Agent Release APRÈS une approbation valide.
# Construction (depuis la racine du dépôt) :
#   docker build -f docker/serving.Dockerfile \
#     --build-arg MODEL_FILE=artifacts/release/<run_id>/model.joblib \
#     --build-arg MODEL_SHA256=<empreinte approuvée> -t bank-mlops-serving:<sha12> .
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

COPY requirements-serving.txt .
RUN pip install -r requirements-serving.txt

# Utilisateur sans privilège (pas de root dans le conteneur).
RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin app

COPY src/__init__.py src/__init__.py
COPY src/serving src/serving

# Le modèle approuvé et son empreinte : le service refuse de démarrer s'ils ne correspondent pas.
ARG MODEL_FILE
ARG MODEL_SHA256
COPY ${MODEL_FILE} /app/model/model.joblib
ENV MODEL_PATH=/app/model/model.joblib \
    MODEL_SHA256=${MODEL_SHA256}

USER 10001
EXPOSE 8080
CMD ["python", "-m", "uvicorn", "src.serving.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8080"]
