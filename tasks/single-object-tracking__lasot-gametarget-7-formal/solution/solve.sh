#!/bin/sh
set -e
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/single-object-tracking/lasot-gametarget-7-formal.tar.gz" ab98ff1087ff3679b65627d5c25bbf986e0027482d53281ba4ce44f575be01f2 /tmp/labels
python /solution/oracle.py /tmp/labels
avb submit
