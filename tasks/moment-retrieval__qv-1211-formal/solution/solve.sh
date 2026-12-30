#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-1211-formal.tar.gz" 68b364927005168533051aecde3f712549cc90f783e72f25669ac9b60624587c /tmp/labels
python /solution/oracle.py
avb submit
