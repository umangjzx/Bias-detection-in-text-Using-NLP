FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOST=0.0.0.0 PORT=8000 BIAS_MODEL=/tmp/bias_model.joblib
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt
COPY bias ./bias
COPY bias_dataset.csv bias_detection_dataset_2000.csv ./
RUN python -m bias.train > /dev/null 2>&1 || true
USER nobody
EXPOSE 8000
CMD ["python", "-m", "bias.api"]
