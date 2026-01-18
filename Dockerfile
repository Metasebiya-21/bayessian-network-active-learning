FROM python:3.10-slim-bookworm

WORKDIR /usr/local/src/microservice

COPY splink_models ./splink_models
COPY src ./src
COPY pyproject.toml .
COPY README.md .
COPY uv.lock .
 
RUN --mount=from=ghcr.io/astral-sh/uv:0.9.4,source=/uv,target=/bin/uv \
    uv export \
    --frozen \
    --no-dev \
    --no-hashes \
    --format requirements.txt > requirements.txt
RUN pip install -r requirements.txt

CMD ["python", "-m", "entity_resolution", "serve"]
