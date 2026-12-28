FROM python:3.12.3-slim-bookworm@sha256:afc139a0a640942491ec481ad8dda10f2c5b753f5c969393b12480155fe15a63
RUN pip install --no-cache-dir --disable-pip-version-check numpy==2.5.5
COPY fetch.py gate.py server.py /opt/cv/
COPY lib /opt/cv/lib
RUN python /opt/cv/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/inputs/multi-object-tracking/dancetrack0094-formal.tar" 01d956a5f8e06993240b75f94a89c9b88ef506c96709c3f022844883dc16e9da /data
CMD ["python", "/opt/cv/server.py"]
