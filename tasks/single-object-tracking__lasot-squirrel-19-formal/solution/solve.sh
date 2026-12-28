#!/bin/sh
set -e
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/single-object-tracking/lasot-squirrel-19-formal.tar.gz" 0a5bb389bd649b9ec47725decae8f1cd42f77e6302c010581957b3dd296e0f8d /tmp/labels
python /solution/oracle.py /tmp/labels
avb submit
