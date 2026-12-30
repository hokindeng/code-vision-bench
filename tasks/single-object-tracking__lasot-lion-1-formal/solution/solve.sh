#!/bin/sh
set -e
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/single-object-tracking/lasot-lion-1-formal.tar.gz" 877593507f63c2e93cdf72385e483c0ec62634fe6413d711b31eedd75bb6b122 /tmp/labels
python /solution/oracle.py /tmp/labels
avb submit
