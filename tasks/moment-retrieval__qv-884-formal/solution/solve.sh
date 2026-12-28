#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-884-formal.tar.gz" e1bc30bc46551caf3645959f934372f4d7e80a5398249df03ecdc777bfe7ab56 /tmp/labels
python /solution/oracle.py
avb submit
