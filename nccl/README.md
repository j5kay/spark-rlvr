# NCCL tool #
Optimized primitives for inter-GPU communication. Home: `https://github.com/NVIDIA/nccl`

**NOTE**: Perform on each DGX Spark node!


## Build from source ##
(Reference: https://build.nvidia.com/spark/nccl/stacked-sparks)


### Core ###
```bash
# Install dependencies and build NCCL
sudo apt-get update && sudo apt-get install -y libopenmpi-dev
#git clone -b v2.28.9-1 https://github.com/NVIDIA/nccl.git ~/tools/nccl/
git clone -b v2.29.2-1 https://github.com/NVIDIA/nccl.git ~/tools/nccl/
cd ~/tools/nccl
make -j src.build NVCC_GENCODE="-gencode=arch=compute_121,code=sm_121"

# Set environment variables
export CUDA_HOME="/usr/local/cuda"
export MPI_HOME="/usr/lib/aarch64-linux-gnu/openmpi"
export NCCL_HOME="$HOME/tools/nccl/build/"
export LD_LIBRARY_PATH="$NCCL_HOME/lib:$CUDA_HOME/lib64/:$MPI_HOME/lib:$LD_LIBRARY_PATH"
```

### Test suite ###
Download/build the NCCL test suite to verify connectivity between two Sparks
```bash
git clone https://github.com/NVIDIA/nccl-tests.git ~/tools/nccl-tests/
cd ~/tools/nccl-tests
make MPI=1
```