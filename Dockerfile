FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# Build the search index once at image build time so the first request is fast.
RUN python -m rag.ingest
ENV PORT=8000
EXPOSE 8000
# The Groq key is NOT baked in: pass it at run time with  -e GROQ_API_KEY=...
CMD ["sh", "-c", "uvicorn api:app --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips=*"]
