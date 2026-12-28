#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-4763-formal.tar.gz" c47a40dce07b20479689067acb49dd9e8622c395000cd6bc55ceea207ad003c4 /tmp/labels
python /solution/oracle.py
avb submit
