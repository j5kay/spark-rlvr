# OpenEnv: RL Environments #

| Topic       | URL                           |
|------------:|:------------------------------|
| Main docs   | https://meta-pytorch.org/OpenEnv/ |
| HuggingFace | https://huggingface.co/openenv/spaces |
| Unsloth     | https://unsloth.ai/docs       |



## Setup ##
New conda environment:
- Ensure you have a current version of [miniconda](https://www.anaconda.com/docs/getting-started/miniconda/install) installed
- Edit `environment-oe_unsloth.yml` to update your **HF_TOKEN**
- Then run
  ```bash
  conda env create -f environment-oe_unsloth.yml
  conda activate oe-unsloth
  ```

Install all notebook dependencies with the latest nightly builds (+ others for fallback)
```
uv pip install --upgrade --no-deps --pre --index-strategy unsafe-best-match -r requirements-nightly.txt
```
[**NOTE**]: The `requirements-YYYYMMDD.txt` file is a snapshot of the set of packages installed for a usable environment. However, you still need to sync OpenEnv, which may have been radically modified since this test flow was created.

Also, setup pathing for local Python app w/a snapshot of OpenEnv:
```
./setup_openenv.sh
```
- Note the displayed stub for use within the local Python app
- See usage on properly syncing references in the **OPENENV** section of `run_2048.py`

### Optional ###
- After all packages are installed, register this Conda environment as a kernel to use for a Python notebook:
  ```
  python -m ipykernel install --user --name=oe_unsloth --display-name="OpenEnv: Unsloth"
  ```

## Running ##
### **run_2048.py** ###
- Training a model to building a better game play/solve
- Edit settings at the top of the file to tweak various aspects (like model to use, where to send logs, etc)
- Runs locally, so be sure to have a decent GPU
  - Not currently set up to distribute load (but maybe soon!)
- Command-line (with unbuffered output):
  ```
  python -u run_local.py
  ```
  