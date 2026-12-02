# Image légère : uniquement l'API et le modèle exporté (ni MLflow, ni Airflow)
FROM python:3.14-slim

# Pas de fichiers .pyc, logs affichés immédiatement
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# 1) Dépendances d'abord : cette couche reste en cache tant que requirements-api.txt ne change pas
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# 2) Puis le code de l'API et le modèle exporté
COPY src/__init__.py src/app.py src/
COPY model/ model/

# Utilisateur non-root, par sécurité
RUN useradd --create-home api
USER api

EXPOSE 8000
CMD ["uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8000"]
