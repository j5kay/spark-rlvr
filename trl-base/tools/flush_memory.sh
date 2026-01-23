#!/bin/bash
# As a workaround for debugging purposes, you can flush the
# system memory buffer cache manually with the following command:
echo
echo "Flushing shared mem buffer caches..."
sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'
echo "--> Flushing complete! Restart apps as needed..."
echo
echo
# After flushing the cache, restart your application.