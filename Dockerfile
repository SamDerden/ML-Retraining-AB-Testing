FROM python:3.11-slim-bookworm
ENV UV_COMPILE_BYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg MPLCONFIGDIR=/tmp/matplotlib \
    PATH="/opt/ml/bin:/opt/airflow/bin:${PATH}" PROJECT_ROOT=/app ML_PYTHON=/opt/ml/bin/python
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl ca-certificates && rm -rf /var/lib/apt/lists/*
COPY requirements-ml.txt /tmp/requirements-ml.txt
RUN python -m venv /opt/ml && /opt/ml/bin/pip install --no-cache-dir -r /tmp/requirements-ml.txt
RUN python -m venv /opt/airflow && /opt/airflow/bin/pip install --no-cache-dir 'apache-airflow==2.10.5' \
   --constraint https://raw.githubusercontent.com/apache/airflow/constraints-2.10.5/constraints-3.11.txt
COPY . /app/
