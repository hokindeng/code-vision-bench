#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-4854-formal.tar.gz" 54f8578fa8f9725a6f13d1338ee264cd1c99dbd4edd399d2bdbce0f8b1ebccfe /tmp/labels
python /solution/oracle.py
avb submit
