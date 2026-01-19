#
#
from app import GameBoard, create_model, get_training_args, create_trainer, get_reward_fns


DEBUG = False

# Model/tokenizer
# model_name = 'unsloth/gpt-oss-20b'  # unsloth/gpt-oss-20b-BF16 for H100s
model_name = 'openai/gpt-oss-20b'  # unsloth/gpt-oss-20b-BF16 for H100s
max_seq_length = 1024               # Can increase for longer RL output
lora_rank = 4                       # Larger rank = smarter, but slower

# Training args
max_steps = 1000
save_steps = 20
temperature = 1.0
learning_rate = 5e-5
weight_decay = 0.001
warmup_ratio = 0.1


print()

print(f'Loading model "{model_name}"...')
model, tokenizer = create_model(
    model_name = model_name,
    max_seq_length = max_seq_length,                
    lora_rank = lora_rank
)


if DEBUG:
    # Game logic
    game = GameBoard(size = 5, seed = 42, target = 8, probability_fours = 0.10)
    print(game.board().pretty(), game.state())



# Prompt + test flow
prompt = """
You are a Python code generator.
Create an implementation to solve the 2048 game using the Python language.
You are given a list of list of numbers for the current board state.
Output one action for "W", "A", "S", "D" on what is the optimal next step.
All helper functions should be contained inside the `def strategy(board)` method.
Limit dicussion on anything that isn't actual valid Python.
Don't use comments.
Output your implementation in backticks using the format below:
```python
def strategy(board):
    return "W" # Example
```
""".strip()

if DEBUG:
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize = False,
        add_generation_prompt = True,
        reasoning_effort = "low",
    )

    from transformers import TextStreamer
    _ = model.generate(
        **tokenizer(text, return_tensors = "pt").to("cuda"),
        temperature = 1.0,
        max_new_tokens = 1024,
        streamer = TextStreamer(tokenizer, skip_prompt = False),
    )



# Create a dataset with the same prompt since it's the basis for the training
from datasets import Dataset

print(f'Creating dataset for {max_steps} steps...')
user_prompt = [{"role": "user", "content": prompt}]
# dataset = Dataset.from_list([{"prompt": user_prompt, "answer" : 0, "reasoning_effort": "low"}]*1000)
dataset = Dataset.from_list([{"prompt": user_prompt, "reasoning_effort": "low"}] * max_steps)
maximum_length = len(tokenizer.apply_chat_template(user_prompt, add_generation_prompt = True, reasoning_effort = "low"))
max_prompt_length = maximum_length + 1 # + 1 just in case!
# For optional training + evaluation
# new_dataset = dataset.train_test_split(test_size = 0.01)



print(f'Setting up training environment (checkpoint every {save_steps} steps)...')
training_args = get_training_args(
    max_prompt_length = max_prompt_length,
    max_completion_length = max_seq_length - max_prompt_length,
    max_steps = max_steps,
    save_steps = save_steps,
    temperature = temperature,
    learning_rate = learning_rate,
    weight_decay = weight_decay,
    warmup_ratio = warmup_ratio
)

trainer = create_trainer(
    model=model,
    tokenizer=tokenizer,
    reward_funcs=get_reward_fns(),
    training_args=training_args,
    dataset=dataset
)

print()
print('Training: START')
trainer.train()
print()
print()
print('Training: COMPLETE')
print()
print()
