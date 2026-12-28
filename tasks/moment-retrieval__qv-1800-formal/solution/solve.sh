#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-1800-formal.tar.gz" cdd63c0c1151d783b32fb5b8a1f68db5543b1bec5d0350f60b58c8969b36e467 /tmp/labels
python /solution/oracle.py
avb submit
