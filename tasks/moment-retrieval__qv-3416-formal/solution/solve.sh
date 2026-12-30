#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-3416-formal.tar.gz" 9159f7049ffaecf8fe5cb485356a95e8499a9e64ccea3644fdc54b50f3f3664c /tmp/labels
python /solution/oracle.py
avb submit
