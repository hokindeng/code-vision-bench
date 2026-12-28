FROM python:3.12.3-slim-bookworm@sha256:afc139a0a640942491ec481ad8dda10f2c5b753f5c969393b12480155fe15a63
RUN pip install --no-cache-dir --disable-pip-version-check numpy==2.5.5
COPY fetch.py gate.py server.py /opt/cv/
COPY lib /opt/cv/lib
RUN python /opt/cv/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/inputs/multi-object-tracking/dancetrack0035-formal.tar" bccd8a69621e4bc68bf0b537e7930f0535944a8ca4543c4c9a3d12a47952b463 /data
CMD ["python", "/opt/cv/server.py"]
