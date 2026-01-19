#!/bin/bash
echo
echo "Syncing to compatible OpenEnv base"
if [[ -d "OpenEnv" ]]; then
  rm -rf OpenEnv
fi

git clone https://github.com/meta-pytorch/OpenEnv.git   #> /dev/null 2>&1
cd OpenEnv
git checkout 83dda10

ABS_PWD=`pwd -P`

echo
echo
echo "######################"
echo "###### COMPLETE ######"
echo "######################"
echo
echo "OpenEnv synced.. add to start of Python app:"
cat <<EDL

import subprocess, sys, os
from pathlib import Path

# Insert a new module search path to the beginning of the list (index 0)
# --> Adds `openenv` and `openenv_core` (deprecated) as base Python modules
sys.path.insert(0, '$ABS_PWD/src')
working_directory = str(Path.cwd().absolute())
EDL

echo
echo
