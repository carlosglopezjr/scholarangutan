FROM docker.io/library/python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

ENV MPLCONFIGDIR=/tmp/matplotlib

RUN python -m pip install --no-cache-dir \
    requests \
    beautifulsoup4 \
    openai \
    numpy \
    pydantic \
    matplotlib \
    lxml \
    streamlit

RUN useradd --create-home --uid 10001 agent

COPY . .

USER agent

CMD ["python", "app.py"]
