#!/bin/sh
set -e
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/single-object-tracking/lasot-book-10-formal.tar.gz" ae3eb837c3ce24c5f25bb3bc2aea54baf75df4fe0fe4d26c192ed5bf76929766 /tmp/labels
python /solution/oracle.py /tmp/labels
avb submit
