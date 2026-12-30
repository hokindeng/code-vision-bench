#!/bin/sh
set -e
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/single-object-tracking/lasot-cup-1-formal.tar.gz" b27dd1f0ac45f2cf9284e44067296d00f826c96431957d0c9def7be065c215d4 /tmp/labels
python /solution/oracle.py /tmp/labels
avb submit
