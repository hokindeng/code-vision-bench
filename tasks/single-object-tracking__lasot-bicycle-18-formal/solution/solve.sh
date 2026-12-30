#!/bin/sh
set -e
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/single-object-tracking/lasot-bicycle-18-formal.tar.gz" bbba5d562db91ad171f2533d26890471817bc1b579fa692dd15ac8164dfb82be /tmp/labels
python /solution/oracle.py /tmp/labels
avb submit
