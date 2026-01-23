# RL environment setup #
Various notes on getting a proper RL environment set up (via `trl`) w/a focus on CUDA 13+

## Perf notes ##
Good perf enhancers:
- Installing the [`xformers`](https://github.com/facebookresearch/xformers) package
  - Under the covers optimizations
  - Is complemented or replaced by `unsloth` (discussed more below)
- **bf16** usage:
  ```
  GRPOConfig(
    bf16: True,
    ...
  )
  ```
- `vllm` usage:
  ```
  GRPOConfig(
    ...,
    use_vllm=True,
    vllm_mode="colocate",
  )
  ```
- [FUTURE] Usage of [`unsloth`](https://unsloth.ai/docs)
  - Currently lags behind **trl**, the _core_ RL engine over which Unsloth is applied
  - Unsloth v2026.1.4 is locked to trl v0.24.0, but the current trl is at v0.27.0 (with significant updates)



## Components ##
#### vllm ####
- vllm released wheels (example): ```https://wheels.vllm.ai/0.12.0/```
- vllm nightly wheels (appears not for aarch64): ```https://wheels.vllm.ai/nightly/```

- Install a target vllm (no worky for 0.12.0)
```bash
export VLLM_VERSION=0.12.0
export PYTHON_VERSION=312
export CUDA_VERSION=cu130
pip install --dry-run https://github.com/vllm-project/vllm/releases/download/v${VLLM_VERSION}/vllm-${VLLM_VERSION}+${CUDA_VERSION}-cp${PYTHON_VERSION}-cp${PYTHON_VERSION}-manylinux1_x86_64.whl --extra-index-url https://download.pytorch.org/whl/${CUDA_VERSION}
```

**Build vllm-0.12.0**

Required by **trl-0.27.0** .. this takes awhile on a DGX Spark (~1h):
- Initial setup
```bash
export VLLM_VERSION_OVERRIDE=0.12.0
export SETUPTOOLS_SCM_PRETEND_VERSION=0.12.0
export NCCL_IB_DISABLE=0
export NCCL_DEBUG=WARN
export NCCL_ASYNC_ERROR_HANDLING=1
export VLLM_USE_V1=1
export VLLM_ATTENTION_BACKEND=FLASHINFER
export VLLM_CUDA_GRAPH_MODE=full_and_piecewise
export VLLM_USE_FLASHINFER_MOE_FP4=1
export VLLM_FLASHINFER_MOE_BACKEND=latency
export VLLM_TARGET_DEVICE="cuda"
export MAX_JOBS=8
export TORCH_CUDA_ARCH_LIST="12.1"
pip install --force-reinstall torch==2.9.1 torchaudio==2.9.1 torchvision==0.24.1 --index-url=https://download.pytorch.org/whl/cu130
```

- Build triton-lang/triton (maybe) .. seems it can just be installed with torch-cu130 package
```bash
git clone https://github.com/triton-lang/triton.git ./triton-source-3.5.1
cd triton-source-3.5.1
# git checkout c5d671f91d90f40900027382f98b17a3e04045f6
git checkout v3.5.1
pip install -r python/requirements.txt
pip install .
cd ..
```

- Build xformers (makes a big difference for training.. just needs to be built/installed, apparently)
```bash
git clone https://github.com/facebookresearch/xformers.git --recursive ./xformers-source-0.0.33
cd xformers-source-0.0.33
git checkout v0.0.33
pip install . --no-deps --no-build-isolation
cd ..
```

- Finally, build vllm
```bash
git clone https://github.com/vllm-project/vllm.git ./vllm-source-0.12.0
cd vllm-source-0.12.0
checkout v0.12.0
sed -i 's/"10.0f;11.0f;12.0f"/"10.0f"/g' CMakeLists.txt
sed -i 's/"10.0a;10.1a;12.0a;12.1a"/"10.0a;10.1a"/g' CMakeLists.txt
sed -i 's/"10.0f;11.0f"/"10.0f"/g' CMakeLists.txt
sed -i 's/"10.0a;10.1a;10.3a;12.0a;12.1a"/"10.0a;10.1a;10.3a"/g' CMakeLists.txt
python use_existing_torch.py
pip install -r requirements/build.txt
pip install --no-build-isolation -e .
```

- Note, you may need to re-install the torch-cu130 builds (re-run the upper pip command again)



### Misc ###
#### faiss ####
- [NOTE]: Not needed anymore, but keeping around for reference
- Install faiss for GB10 (spark):
    - Needed for `rapidfireai` setup
    - Reference: https://github.com/facebookresearch/faiss/discussions/4693
        - Was missing a the `libgflags-dev` apt package
        - Also a bit leary with the link to the .edu.cn site
    ```bash
    sudo apt install -y swig cmake g++ libopenblas-dev libomp-dev libgflags-dev
    pip install numpy packaging -i https://pypi.tuna.tsinghua.edu.cn/simple

    git clone https://github.com/facebookresearch/faiss.git && cd faiss

    cmake -B build -D Python_EXECUTABLE=$CONDA_PREFIX/bin/python \
        -D FAISS_ENABLE_GPU=ON -D FAISS_ENABLE_PYTHON=ON \
        -D CMAKE_CUDA_ARCHITECTURES=90 \
        -D BLA_VENDOR=OpenBLAS -DCMAKE_BUILD_TYPE=Release

    cmake --build build --config Release -j20
    make -C build -j swigfaiss
    (cd build/faiss/python && python setup.py install --force)
    ```


## DOCKER-related ##
Get the Dockerfile:
```
wget -O Dockerfile "https://raw.githubusercontent.com/unslothai/notebooks/main/Dockerfile_DGX_Spark"
```

Build the image:
```
docker build -f Dockerfile -t unsloth-dgx-spark .
```

Run it:
```
docker run -it \
    --gpus=all \
    --net=host \
    --ipc=host \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
    -v $(pwd):$(pwd) \
    -v $HOME/.cache/huggingface:/root/.cache/huggingface \
    -w $(pwd) \
    unsloth-dgx-spark
```

Alt:
```
docker run --gpus all -it --rm \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    -v $(pwd):$(pwd) \
    -w $(pwd) \
    gogamza/unsloth-vllm-gb10:latest
```
