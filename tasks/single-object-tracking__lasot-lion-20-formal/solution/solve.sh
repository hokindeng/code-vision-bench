#!/bin/sh
set -e
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/single-object-tracking/lasot-lion-20-formal.tar.gz" 28e758bd6b3f01fe5ac03541b6dfb7c4676a6ac03f0123b1201042eb7fdb5540 /tmp/labels
python /solution/oracle.py /tmp/labels
avb submit
