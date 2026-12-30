#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-8156-formal.tar.gz" 35da5fedb2cf167b14922dd777f0250d209c84a84b22b45c66d3d05470634c1c /tmp/labels
python /solution/oracle.py
avb submit
