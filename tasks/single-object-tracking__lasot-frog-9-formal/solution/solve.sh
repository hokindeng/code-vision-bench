#!/bin/sh
set -e
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/single-object-tracking/lasot-frog-9-formal.tar.gz" f58bfb1376d7516ae9a5c7602c10f9b26fdc0cc82fa62409dd5e7feb0d03d54d /tmp/labels
python /solution/oracle.py /tmp/labels
avb submit
