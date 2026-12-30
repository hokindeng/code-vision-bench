#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-848-formal.tar.gz" beab541360e575c5b3e4d4bf7554158eb3565a26236661e5986c84e085bb5c55 /tmp/labels
python /solution/oracle.py
avb submit
