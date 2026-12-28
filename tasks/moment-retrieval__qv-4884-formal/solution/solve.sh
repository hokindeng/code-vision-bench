#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-4884-formal.tar.gz" 7e40bc8737b9df84cfe5c72f6dbd452e7394c8ef803ff1ad7390a69b85d0570a /tmp/labels
python /solution/oracle.py
avb submit
