#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-728-formal.tar.gz" 5129ed794fae948ea7057374bc392eb68e968dbdc82fc94737f0d6fd5037d8eb /tmp/labels
python /solution/oracle.py
avb submit
