# Dashboard image, an alternative to Streamlit Community Cloud. Build from deployment/dashboard:
#   docker build -f ../docker/dashboard.Dockerfile -t churn-dashboard .
# API_URL must point to the API service.
FROM python:3.10-slim

RUN useradd -m -u 1000 user
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

COPY --chown=user . /app
USER user
WORKDIR /app
ENV PYTHONUNBUFFERED=1

EXPOSE 7860
CMD ["sh", "-c", "streamlit run app.py --server.port ${PORT:-7860} --server.address 0.0.0.0"]
