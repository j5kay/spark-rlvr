# RL: 2048 game #
Sample RLVR flow for learning 2048 using Unsloth's RL framework



## Setup ##
```
conda env create -f environment.yml
conda activate 2048
pip install -r requirements.txt
```
- If you plan to use this env in a python notebook:
  ```
  python -m ipykernel install --user --name=2048 --display-name="Python (2048)"
  ```

- For the absolute latest torch builds (torch-only):
  ```
  pip install --force-reinstall --pre torch --index-url https://download.pytorch.org/whl/nightly/cu130
  ```
- For the absolute latest torch builds (all core torch packages):
  ```
  pip install --force-reinstall --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu130
  ```

  <!-- 2.10.0+cu130 -->



## Running ##
```
python run.py
```