FROM python:3.12.3-slim-bookworm@sha256:afc139a0a640942491ec481ad8dda10f2c5b753f5c969393b12480155fe15a63
RUN pip install --no-cache-dir --disable-pip-version-check numpy==2.5.5
COPY fetch.py gate.py server.py /opt/cv/
COPY lib /opt/cv/lib
RUN python /opt/cv/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/inputs/multi-object-tracking/dancetrack0025-formal.tar" ccee4b8b64130f2d9c0b54a7c7fbbd6c4a90f6d52e07790dbb65d5a28595eab2 /data
CMD ["python", "/opt/cv/server.py"]
