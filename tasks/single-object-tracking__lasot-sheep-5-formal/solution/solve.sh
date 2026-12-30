#!/bin/sh
set -e
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/single-object-tracking/lasot-sheep-5-formal.tar.gz" e146357dacca50c2f36bb2dcb68772eb738202b32331f8dadf1df1b5d5fd4f0f /tmp/labels
python /solution/oracle.py /tmp/labels
avb submit
