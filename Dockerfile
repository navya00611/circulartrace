FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY data ./data

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir .

EXPOSE 8001
CMD ["uvicorn", "circulartrace.api:app", "--host", "0.0.0.0", "--port", "8001"]
