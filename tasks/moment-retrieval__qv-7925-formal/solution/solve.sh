#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-7925-formal.tar.gz" e46e9a9dc99c0aa6c87fb690697148a7ad50eb2363ae95ca2d7b9c8ae421bc29 /tmp/labels
python /solution/oracle.py
avb submit
