#!/bin/sh
set -e
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/multi-object-tracking/dancetrack0025-formal.tar.gz" 47e0920d6083f5912766ec44455118887f41f3e69ce6f96d4a394843e89ccc78 /tmp/labels
python /solution/oracle.py /tmp/labels
avb submit
