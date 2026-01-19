# Docker Swarm example #
Simple setup to run fine-tuning between two Sparks. Reference: https://build.nvidia.com/spark/pytorch-fine-tune/run-two-sparks

## Setup ##
See steps in reference for configuring Swarm settings

# Launch ##
- Primary node, run: `./start_primary_node.sh`
- Other node(s), copy the output line from the above scipt and run it

# Running #
(both)
export FINETUNING_CONTAINER=$(docker ps -q -f name=finetuning-multinode)
export HF_TOKEN=<your-huggingface-token>

(main)
```bash
docker exec \
  -e HF_TOKEN=$HF_TOKEN \
  -it $FINETUNING_CONTAINER bash -c '
    bash /workspace/assets/install-requirements;
    accelerate launch \
      --config_file=/workspace/assets/configs/config_fsdp_lora.yaml \
      /workspace/assets/Llama3_70B_qLoRA_finetuning.py \
        --output_dir trainer_output \
    '
```

(remote)
```bash
docker exec \
  -e HF_TOKEN=$HF_TOKEN \
  -it $FINETUNING_CONTAINER bash -c '
    bash /workspace/assets/install-requirements;
    accelerate launch \
      --config_file=/workspace/assets/configs/config_fsdp_lora-dgxb.yaml \
      /workspace/assets/Llama3_70B_qLoRA_finetuning.py \
        --output_dir trainer_output \
    '
```