# FROM nvcr.io/nvidia/pytorch:25.12-py3
FROM nvcr.io/nvidia/vllm:25.11-py3
# FROM nvcr.io/nvidia/vllm:25.12-py3
# FROM nvcr.io/nvidia/vllm:25.12.post1-py3

# Set CUDA environment variables
ENV CUDA_HOME=/usr/local/cuda-13.0
ENV CUDA_PATH=$CUDA_HOME
ENV PATH=$CUDA_HOME/bin:$PATH
ENV LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
ENV C_INCLUDE_PATH=$CUDA_HOME/include
ENV CPLUS_INCLUDE_PATH=$CUDA_HOME/include
# ENV C_INCLUDE_PATH=$CUDA_HOME/include:$C_INCLUDE_PATH
# ENV CPLUS_INCLUDE_PATH=$CUDA_HOME/include:$CPLUS_INCLUDE_PATH

ENV VLLM_TARGET_DEVICE="cuda"
ENV MAX_JOBS=4


# export CUDA_HOME=/usr/local/cuda-13.0
# export CUDA_PATH=$CUDA_HOME
# export PATH=$CUDA_HOME/bin:$PATH
# export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
# export C_INCLUDE_PATH=$CUDA_HOME/include
# export CPLUS_INCLUDE_PATH=$CUDA_HOME/include
# export VLLM_TARGET_DEVICE="cuda"
# export MAX_JOBS=4


# Install triton from source for latest blackwell support
RUN git clone https://github.com/triton-lang/triton.git && \
    cd triton && \
    git checkout c5d671f91d90f40900027382f98b17a3e04045f6 && \
    pip install -r python/requirements.txt && \
    pip install . && \
    cd ..

# Install xformers from source for blackwell support
# RUN git clone --depth=1 https://github.com/facebookresearch/xformers --recursive && \
#     cd xformers && \
#     export TORCH_CUDA_ARCH_LIST="12.1" && \
#     python setup.py install && \
#     cd ..
# git clone https://github.com/facebookresearch/xformers.git --recursive ./xformers-source-0.0.33
# cd xformers-source-0.0.33
# git checkout v0.0.33
# export TORCH_CUDA_ARCH_LIST="12.1"
# pip install . --no-deps --no-build-isolation
# 	cd ..


# Install unsloth and other dependencies
RUN pip install --no-deps bitsandbytes==0.48.0 transformers==4.57.3 trl==0.24.0
RUN pip install unsloth unsloth_zoo trackio

# RUN git clone https://github.com/vllm-project/vllm.git && \
# 	cd vllm && \
# 	sed -i 's/"10.0f;11.0f;12.0f"/"10.0f"/g' CMakeLists.txt && \
# 	sed -i 's/"10.0a;10.1a;12.0a;12.1a"/"10.0a;10.1a"/g' CMakeLists.txt && \
# 	sed -i 's/"10.0f;11.0f"/"10.0f"/g' CMakeLists.txt && \
# 	sed -i 's/"10.0a;10.1a;10.3a;12.0a;12.1a"/"10.0a;10.1a;10.3a"/g' CMakeLists.txt && \
# 	export TORCH_CUDA_ARCH_LIST="12.1" && \
#     python use_existing_torch.py && \
#     pip install -r requirements/build.txt && \
# 	pip install --no-build-isolation -e . && \
#     cd ..
# git clone https://github.com/vllm-project/vllm.git && \
# 	cd vllm && \
# 	sed -i 's/"10.0f;11.0f;12.0f"/"10.0f"/g' CMakeLists.txt && \
# 	sed -i 's/"10.0a;10.1a;12.0a;12.1a"/"10.0a;10.1a"/g' CMakeLists.txt && \
# 	sed -i 's/"10.0f;11.0f"/"10.0f"/g' CMakeLists.txt && \
# 	sed -i 's/"10.0a;10.1a;10.3a;12.0a;12.1a"/"10.0a;10.1a;10.3a"/g' CMakeLists.txt && \
# 	export TORCH_CUDA_ARCH_LIST="12.1" && \
#     python use_existing_torch.py && \
#     pip install -r requirements/build.txt && \
# 	pip install --no-build-isolation -e . && \
#     cd ..

# Download Tiktoken Encodings (For offline reliability)
ENV TIKTOKEN_ENCODINGS_BASE=/workspace/tiktoken_encodings
RUN mkdir -p ${TIKTOKEN_ENCODINGS_BASE} && \
    wget -O ${TIKTOKEN_ENCODINGS_BASE}/o200k_base.tiktoken \
        "https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken" && \
    wget -O ${TIKTOKEN_ENCODINGS_BASE}/cl100k_base.tiktoken \
        "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken"

# Performance & Network Environment Variables for Blackwell/DGX
ENV NCCL_IB_DISABLE=0
ENV NCCL_DEBUG=WARN
ENV NCCL_ASYNC_ERROR_HANDLING=1

# vLLM V1 Engine and Optimization Settings
ENV VLLM_USE_V1=1
ENV VLLM_ATTENTION_BACKEND=FLASHINFER
ENV VLLM_CUDA_GRAPH_MODE=full_and_piecewise
ENV VLLM_USE_FLASHINFER_MOE_FP4=1
ENV VLLM_FLASHINFER_MOE_BACKEND=latency


# export NCCL_IB_DISABLE=0
# export NCCL_DEBUG=WARN
# export NCCL_ASYNC_ERROR_HANDLING=1
# export VLLM_USE_V1=1
# export VLLM_ATTENTION_BACKEND=FLASHINFER
# export VLLM_CUDA_GRAPH_MODE=full_and_piecewise
# export VLLM_USE_FLASHINFER_MOE_FP4=1
# export VLLM_FLASHINFER_MOE_BACKEND=latency
# export VLLM_TARGET_DEVICE="cuda"
# export MAX_JOBS=4
# export TORCH_CUDA_ARCH_LIST="12.1"

# Launch the shell
CMD ["/bin/bash"]