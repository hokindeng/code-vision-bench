#!/bin/sh
set -e
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/single-object-tracking/lasot-tank-6-formal.tar.gz" ef29148104adac8cde5be460e8abcf0589955095210c7dc83a425f99afa73bc4 /tmp/labels
python /solution/oracle.py /tmp/labels
avb submit
