FROM python:3.11-slim

WORKDIR /app

# system deps for sentence-transformers / chroma
RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .

ENV OLLAMA_MODEL=qwen2.5:3b
ENV OLLAMA_URL=http://localhost:11434/api/generate
ENV CHROMA_DIR=/data/chroma_db

EXPOSE 8501
VOLUME ["/data"]

CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
