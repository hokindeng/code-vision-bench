#!/bin/sh
set -e
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/single-object-tracking/lasot-monkey-3-formal.tar.gz" b7fcd9b0994948a37bf10b81e44c30d01f8be26a0652e1cb78a4a8af86c01b60 /tmp/labels
python /solution/oracle.py /tmp/labels
avb submit
