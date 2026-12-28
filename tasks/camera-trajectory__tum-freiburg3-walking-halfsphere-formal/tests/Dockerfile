FROM python:3.12.3-slim-bookworm@sha256:afc139a0a640942491ec481ad8dda10f2c5b753f5c969393b12480155fe15a63
RUN pip install --no-cache-dir --disable-pip-version-check numpy==2.5.5 scipy==1.18.1 pillow==12.3.0 opencv-python-headless==4.14.0.94 scikit-image==0.25.2 imageio==2.38.2 lazy-loader==0.6 networkx==3.7 packaging==26.4 tifffile==2026.12.12
COPY lib /tests/lib
RUN PYTHONPATH=/tests/lib python -c "from agent_video_bench.references import fetch_references as f; f('/references', ['V01','V03','V04','V06','V07','V09'])"

COPY fetch.py score.py commits.py test.sh /tests/
RUN python /tests/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/camera-trajectory/tum-freiburg3-walking-halfsphere-formal.tar.gz" 4d2cfb3551c1a035cc50ede7e8ac6d0ed79477625814d9ccd88e7729cefa74e4 /labels
COPY sample.json /tests/sample.json
