FROM python:3.12.3-slim-bookworm@sha256:afc139a0a640942491ec481ad8dda10f2c5b753f5c969393b12480155fe15a63
RUN pip install --no-cache-dir --disable-pip-version-check numpy==2.5.5 scipy==1.18.1 pillow==12.3.0 opencv-python-headless==4.14.0.94 scikit-image==0.25.2 imageio==2.38.2 lazy-loader==0.6 networkx==3.7 packaging==26.4 tifffile==2026.12.12
COPY lib /tests/lib
RUN PYTHONPATH=/tests/lib python -c "from agent_video_bench.references import fetch_references as f; f('/references', ['V01','V03','V04','V06','V07','V09'])"

RUN pip install --no-cache-dir --disable-pip-version-check filelock==4.2.4 fsspec==2026.6.0 jinja2==3.1.6 markupsafe==3.0.3 mpmath==1.3.0 setuptools==75.8.0 sympy==1.13.1 typing_extensions==4.16.0 && pip install --no-cache-dir --disable-pip-version-check --no-deps --index-url https://download.pytorch.org/whl/cpu torch==2.6.0+cpu

COPY fetch.py score.py commits.py test.sh /tests/
RUN python /tests/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/depth/bonn-placing-nonobstructing-box3-formal.tar.gz" 2639ae8bd86e199d97d8223acdb43ed0e84336f44b6fa2327e6f0450d91a4b57 /labels
COPY sample.json /tests/sample.json
