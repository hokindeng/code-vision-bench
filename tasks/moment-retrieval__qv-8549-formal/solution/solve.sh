#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-8549-formal.tar.gz" 1f878cbcd6a335ff95dde02e5bbf04505ca9a6eac9febe187ed412ba129da7d7 /tmp/labels
python /solution/oracle.py
avb submit
