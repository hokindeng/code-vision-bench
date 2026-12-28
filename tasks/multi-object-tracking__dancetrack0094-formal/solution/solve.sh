#!/bin/sh
set -e
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/multi-object-tracking/dancetrack0094-formal.tar.gz" e5d00150cb879943dca9b62cc62bcc11212f54d45808ce6bc907e821d69409ba /tmp/labels
python /solution/oracle.py /tmp/labels
avb submit
