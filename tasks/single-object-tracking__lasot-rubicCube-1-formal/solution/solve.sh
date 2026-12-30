#!/bin/sh
set -e
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/single-object-tracking/lasot-rubicCube-1-formal.tar.gz" a4458eb164ff9a0a283d3a1e993fb85e2b704d57b617570ab067ba6904faaecc /tmp/labels
python /solution/oracle.py /tmp/labels
avb submit
