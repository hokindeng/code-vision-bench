#!/bin/sh
set -e
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/multi-object-tracking/dancetrack0034-formal.tar.gz" b11fde99873e82c7d20d40dabb940ee7ccf92303f33636546b1395e3c12d2d43 /tmp/labels
python /solution/oracle.py /tmp/labels
avb submit
