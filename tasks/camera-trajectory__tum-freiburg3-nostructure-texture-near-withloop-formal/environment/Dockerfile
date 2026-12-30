FROM node:22-bookworm-slim@sha256:c88745c2d38bc82ba20d2bdfdb18423b1d2b8968dbcfc6dbae140044ed14b31e AS node
FROM python:3.12.3-slim-bookworm@sha256:afc139a0a640942491ec481ad8dda10f2c5b753f5c969393b12480155fe15a63
COPY --from=node /usr/local/bin/node /usr/local/bin/node
COPY --from=node /usr/local/lib/node_modules /usr/local/lib/node_modules
RUN ln -s ../lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm && ln -s ../lib/node_modules/npm/bin/npx-cli.js /usr/local/bin/npx
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl git procps ripgrep && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir --disable-pip-version-check numpy==2.5.5 scipy==1.18.1 pillow==12.3.0 opencv-python-headless==4.14.0.94
RUN npm install -g @openai/codex@0.177.4 && npm cache clean --force
RUN useradd -m -u 1000 agent && mkdir -p /task /work /input /opt/cv && chown agent /work
RUN printf '#!/bin/sh\nexec python /opt/cv/avb.py "$@"\n' > /usr/local/bin/avb && chmod 755 /usr/local/bin/avb
WORKDIR /work
COPY fetch.py avb.py prepare.py /opt/cv/
COPY lib /opt/cv/lib
COPY config.json /opt/cv/config.json
RUN python /opt/cv/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/inputs/camera-trajectory/tum-freiburg3-nostructure-texture-near-withloop-formal.tar" 16eb9f61419336bfe70eaa8e7e8edbf5edd0ff558d1aae9d3921838172797477 /task && python /opt/cv/prepare.py
