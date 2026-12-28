#!/bin/sh
set -e
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/single-object-tracking/lasot-giraffe-15-formal.tar.gz" 72e8573ea121d9f41a56de6d120bb6d62885d2dcd503cd4d7d5803407c1d02f8 /tmp/labels
python /solution/oracle.py /tmp/labels
avb submit
