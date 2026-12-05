#!/bin/sh
# Fresh start for one comparison run: empties out/ and copies in the buggy cart.py and its tests.
cd "$(dirname "$0")/../.." || exit 1
rm -rf out && mkdir out && cp tasks/cart/cart.py tasks/cart/test_cart.py out/ || exit 1
echo "out/ reset. Paste this prompt into the agent:"
echo
cat tasks/cart/prompt.txt
