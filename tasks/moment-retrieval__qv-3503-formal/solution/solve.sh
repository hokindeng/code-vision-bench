#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-3503-formal.tar.gz" 424e5450a55408d6e4af50852c19eb0e06fab44ebf5e1ab0a2c1d1c1a4a6666a /tmp/labels
python /solution/oracle.py
avb submit
