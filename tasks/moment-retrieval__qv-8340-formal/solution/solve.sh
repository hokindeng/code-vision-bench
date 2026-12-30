#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-8340-formal.tar.gz" 35c280004a379b08b23c8503b59d17df59267ff6b8699d9815687972a9d942ad /tmp/labels
python /solution/oracle.py
avb submit
