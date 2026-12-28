#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-3183-formal.tar.gz" 7be618d92b594b6272fedc31f6d6d42419b9c9f143ca99777ad35d910a3e742b /tmp/labels
python /solution/oracle.py
avb submit
