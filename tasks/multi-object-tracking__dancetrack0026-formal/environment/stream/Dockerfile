FROM python:3.12.3-slim-bookworm@sha256:afc139a0a640942491ec481ad8dda10f2c5b753f5c969393b12480155fe15a63
RUN pip install --no-cache-dir --disable-pip-version-check numpy==2.5.5
COPY fetch.py gate.py server.py /opt/cv/
COPY lib /opt/cv/lib
RUN python /opt/cv/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/inputs/multi-object-tracking/dancetrack0026-formal.tar" e18548cf091716c3805abf55351b2708d042e97d20d2abd720c9178228ab7e0e /data
CMD ["python", "/opt/cv/server.py"]
