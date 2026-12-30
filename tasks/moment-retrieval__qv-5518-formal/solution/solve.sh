#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-5518-formal.tar.gz" b6b57f457670f9480df8d46c9945753bb3fe26f3c5537ebe66c35e03a5147e18 /tmp/labels
python /solution/oracle.py
avb submit
