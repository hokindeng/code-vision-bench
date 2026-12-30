FROM python:3.12.3-slim-bookworm@sha256:afc139a0a640942491ec481ad8dda10f2c5b753f5c969393b12480155fe15a63
RUN pip install --no-cache-dir --disable-pip-version-check numpy==2.5.5
COPY fetch.py gate.py server.py /opt/cv/
COPY lib /opt/cv/lib
RUN python /opt/cv/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/inputs/single-object-tracking/lasot-squirrel-19-formal.tar" f4bcd0c252c2a87b3b6986d19322ebd3d36aed6f9cc975d6ca3cb898abff05b6 /data
CMD ["python", "/opt/cv/server.py"]
