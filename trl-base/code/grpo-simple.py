# Minimal example with pre-defined reward functions
# (from the website)

from datasets import load_dataset
from trl import GRPOTrainer, GRPOConfig
from trl.rewards import accuracy_reward


dataset = load_dataset("trl-lib/DeepMath-103K", split="train")
args = GRPOConfig(
    bf16=True,  # Huge boost when set .. from 3.66s/it down to 2.55/it (~30% speedup)
    max_steps=100,

    # Really helps to use vllm vs. not
    use_vllm=True,
    vllm_mode="colocate",
)

print(f'LAUNCHING...')

trainer = GRPOTrainer(
    model="Qwen/Qwen2.5-0.5B-Instruct",
    reward_funcs=accuracy_reward,
    train_dataset=dataset,
    args=args
)

trainer.train()
