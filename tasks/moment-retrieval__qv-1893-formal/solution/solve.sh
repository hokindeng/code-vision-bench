#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-1893-formal.tar.gz" 70f283fe16be664bd54a5a4f0e59b55469ca9ce5e888415490ef7a5fbf81fb8a /tmp/labels
python /solution/oracle.py
avb submit
