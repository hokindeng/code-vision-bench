#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-5257-formal.tar.gz" e5ce37c74387ac6b921b9f7ff073fe5a7bf78d1aa4bd95d7927d9ebc650e8427 /tmp/labels
python /solution/oracle.py
avb submit
