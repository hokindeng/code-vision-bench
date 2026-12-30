FROM python:3.12.3-slim-bookworm@sha256:afc139a0a640942491ec481ad8dda10f2c5b753f5c969393b12480155fe15a63
RUN pip install --no-cache-dir --disable-pip-version-check numpy==2.5.5
COPY fetch.py gate.py server.py /opt/cv/
COPY lib /opt/cv/lib
RUN python /opt/cv/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/inputs/single-object-tracking/lasot-rubicCube-1-formal.tar" 335173d100d8bebbe7d9d783817269ce1a9a080b1d6d04cb52c2ce38db4d5e8e /data
CMD ["python", "/opt/cv/server.py"]
