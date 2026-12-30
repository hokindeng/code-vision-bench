#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-9980-formal.tar.gz" 808072993adc6720f8cc5cf73bd7ea9706373862ca8e12461feca43e6632e910 /tmp/labels
python /solution/oracle.py
avb submit
