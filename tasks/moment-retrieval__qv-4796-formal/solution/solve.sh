#!/bin/sh
# Hands in the reference answer. It shows that the task works and which score is the best possible.
set -eu
python /solution/fetch.py "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0/labels/moment-retrieval/qv-4796-formal.tar.gz" 7c37668374e59975853d0316b621c2a47c2ff2b064c7c65aaadad748d8671cea /tmp/labels
python /solution/oracle.py
avb submit
