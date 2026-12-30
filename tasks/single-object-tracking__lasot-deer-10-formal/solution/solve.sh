#!/bin/sh
set -e
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/single-object-tracking/lasot-deer-10-formal.tar.gz" a5e0c4bf811b745b23d4a9c7983480d90cde6b3d5ccf4b60aa733c40118c577e /tmp/labels
python /solution/oracle.py /tmp/labels
avb submit
