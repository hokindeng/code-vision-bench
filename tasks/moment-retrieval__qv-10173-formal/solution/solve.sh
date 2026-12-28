#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-10173-formal.tar.gz" 4c98f0efbf90fc5886d8403708c90ffce9c92b76002aaa8c4b163e886aa521f0 /tmp/labels
python /solution/oracle.py
avb submit
