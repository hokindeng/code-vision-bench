#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-8462-formal.tar.gz" 8645ecd4a776e8b77b2f66e1a6dcc4f8e85c61d17109ad198912b0916f68bc8f /tmp/labels
python /solution/oracle.py
avb submit
