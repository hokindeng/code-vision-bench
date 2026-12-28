#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-1018-formal.tar.gz" 2d8c622e1ca7783ba89f6f0528f5d8895c831299b40563b8474edb4401ae18d7 /tmp/labels
python /solution/oracle.py
avb submit
