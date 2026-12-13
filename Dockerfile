# Imagen con PyTorch + CUDA (funciona también sin GPU, más lento)
FROM ultralytics/ultralytics:latest

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg fonts-dejavu-core && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY tactica ./tactica
COPY scripts ./scripts

ENV TACTICA_DATA=/data
VOLUME /data
EXPOSE 8000
CMD ["uvicorn", "tactica.api:app", "--host", "0.0.0.0", "--port", "8000"]
