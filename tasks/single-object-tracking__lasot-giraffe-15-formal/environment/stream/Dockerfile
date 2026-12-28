FROM python:3.12.3-slim-bookworm@sha256:afc139a0a640942491ec481ad8dda10f2c5b753f5c969393b12480155fe15a63
RUN pip install --no-cache-dir --disable-pip-version-check numpy==2.5.5
COPY fetch.py gate.py server.py /opt/cv/
COPY lib /opt/cv/lib
RUN python /opt/cv/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/inputs/single-object-tracking/lasot-giraffe-15-formal.tar" f5a99653841be6a7cbb9ae5d87eca2f2c64da8fda1bd0dd4f29ce15e1c1e6a82 /data
CMD ["python", "/opt/cv/server.py"]
