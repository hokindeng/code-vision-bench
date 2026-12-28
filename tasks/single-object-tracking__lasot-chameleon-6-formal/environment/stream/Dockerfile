FROM python:3.12.3-slim-bookworm@sha256:afc139a0a640942491ec481ad8dda10f2c5b753f5c969393b12480155fe15a63
RUN pip install --no-cache-dir --disable-pip-version-check numpy==2.5.5
COPY fetch.py gate.py server.py /opt/cv/
COPY lib /opt/cv/lib
RUN python /opt/cv/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/inputs/single-object-tracking/lasot-chameleon-6-formal.tar" be864710c2029282e4e0c1fd0a2109f3e3a9e6b8103e7b5569712d16cba64ac1 /data
CMD ["python", "/opt/cv/server.py"]
