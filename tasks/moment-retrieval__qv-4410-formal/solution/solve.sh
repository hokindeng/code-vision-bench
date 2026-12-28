#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-4410-formal.tar.gz" 347696821ac3370166ffd033a033c307cc86c381ddeb6251e7965c87e1d90006 /tmp/labels
python /solution/oracle.py
avb submit
