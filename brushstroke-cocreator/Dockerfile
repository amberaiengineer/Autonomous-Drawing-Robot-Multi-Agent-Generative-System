FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml README.md ./
COPY . .

RUN python -m pip install --upgrade pip && \
    pip install langchain langgraph ray pydantic numpy

CMD ["python", "apps/cli.py", "run"]
