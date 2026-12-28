#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-4457-formal.tar.gz" d90b4d1f5ebf71d21252f6c03a34d9c1326d56dbe89064f9c70494030074e7e2 /tmp/labels
python /solution/oracle.py
avb submit
