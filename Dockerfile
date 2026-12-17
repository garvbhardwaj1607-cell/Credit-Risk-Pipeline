FROM python:3.12-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends default-jre-headless procps curl \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY configs configs
COPY src src
# only the small demo dataset goes into the image (the full Lending Club file is mounted at run time)
COPY data/raw/german_credit.csv data/raw/german_credit.csv
ENV PYTHONPATH=/app/src

# One container = one stage or the whole run; override --stage from the orchestrator.
ENTRYPOINT ["python", "-m", "crp.run_pipeline", "--config", "configs/german_credit.yaml"]
CMD ["--stage", "all"]
