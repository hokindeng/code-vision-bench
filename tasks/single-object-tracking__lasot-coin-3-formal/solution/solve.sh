#!/bin/sh
set -e
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/single-object-tracking/lasot-coin-3-formal.tar.gz" c1feac1ef6e35c98eaf53ef2f2b90f0c3a27ca152f70c46709e99c9a319f2db8 /tmp/labels
python /solution/oracle.py /tmp/labels
avb submit
