#!/bin/sh
set -e
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/single-object-tracking/lasot-bus-2-formal.tar.gz" d8f7a52b7ed9c6603ca598d246f3b245a173e5760dfd3bddb47e406e61914f57 /tmp/labels
python /solution/oracle.py /tmp/labels
avb submit
