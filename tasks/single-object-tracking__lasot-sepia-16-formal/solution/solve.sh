#!/bin/sh
set -e
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/single-object-tracking/lasot-sepia-16-formal.tar.gz" 92d92b6aaa7820cd173d0ca02c36b3a23c953fbef99f1123dd0ed84ce1b10afd /tmp/labels
python /solution/oracle.py /tmp/labels
avb submit
