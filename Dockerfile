# ================================================
# Multi-stage build for production-grade ML serving
# ================================================

# Stage 1: Build stage
FROM python:3.10-slim AS builder

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

# Install dependencies into wheelhouse or vendor directory
RUN pip install --no-cache-dir --user -r requirements.txt


# Stage 2: Final lightweight image
FROM python:3.10-slim AS runner

WORKDIR /app

# Copy installed dependencies from build stage
COPY --from=builder /root/.local /root/.local
COPY . /app

ENV PATH=/root/.local/bin:$PATH
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

EXPOSE 8000
EXPOSE 8501

# Default command launches FastAPI prediction microservice
CMD ["python", "run.py", "api"]
