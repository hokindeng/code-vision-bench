#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-6587-formal.tar.gz" 4f050e0b364b118ef371a9f0acf62cd6c8bdec31fbbfc7d31f793b4846dcdb15 /tmp/labels
python /solution/oracle.py
avb submit
