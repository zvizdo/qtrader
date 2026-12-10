FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir \
        "streamlit>=1.39.0" \
        "plotly>=5.24.0" \
        "google-cloud-storage>=2.18.0" \
        "msgpack>=1.0.0" \
        "diskcache>=5.6.3"

RUN useradd --uid 10001 --create-home --shell /usr/sbin/nologin appuser

COPY --chown=appuser:appuser qtrader/ ./qtrader/
RUN chown appuser:appuser /app

USER appuser

EXPOSE 8080

CMD ["streamlit", "run", "./qtrader/dashboard/main.py", "--server.port=8080", "--server.address=0.0.0.0"]
# gcloud builds submit --region=us-central1 --config ./qtrader/dashboard/cloudbuild.yaml
# gcloud run deploy qtrader-dashboard --region=us-central1 --image=gcr.io/$PROJECT_ID/qtrader-dashboard:latest --no-allow-unauthenticated --set-env-vars=QTRADER_GCS_BUCKET=<your-bucket>
