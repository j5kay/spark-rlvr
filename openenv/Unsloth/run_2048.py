import logging, os, sys

logging.basicConfig(level=logging.INFO)


# Model/tokenizer
# model_name = 'openai/gpt-oss-20b'  # unsloth/gpt-oss-20b-BF16 for H100s
model_name = 'unsloth/gpt-oss-20b'   # unsloth/gpt-oss-20b-BF16 for H100s
max_seq_length = 1024 #768           # Can increase for longer RL output --> larger values = slower steps
lora_rank = 32  #16   #4             # Larger rank = smarter, but slower

global DBG
DBG = 1

TEST_PROMPT = False
RUN_TRAINING = True
SHOW_NO_FUNCTION = True

# Training args
max_steps = 600         # 1000
save_steps = 25         # 100
temperature = 1.0
learning_rate = 2e-4    # 5e-5
weight_decay = 0.001
warmup_ratio = 0.1
num_generations = 2

# trackio settings
trackio_space_id = "j5kay/outputs"
trackio_project = "openenv"
# run_name = "game_2048_gpt_oss_20B_1"
# os.environ["TRACKIO_SPACE_ID"] = trackio_space_id
# os.environ["TRACKIO_PROJECT"] = trackio_project

print()

#
# OPENENV
#
openenv_path = '/projects/openenv/Unsloth/OpenEnv'
working_directory = openenv_path#str(Path.cwd().absolute())
print(f'>> {openenv_path=}')
print(f'>> {model_name=}')


# OE server
global port
port = 9000
server = "envs.openspiel_env.server.app:app"

# Insert a new module search path to the beginning of the list (index 0)
sys.path.insert(0, f'{openenv_path}/src') # Adds `openenv` and `openenv_core` (deprecated) as base Python modules
sys.path.insert(0, openenv_path)     # Adds `envs` (and others) from the root of the OpenEnv repo




from huggingface_hub import whoami

_user = whoami()
name = _user['name']
full = _user['fullname']
is_pro = _user['isPro']

print()
print(f'[[[ HF: {name}/{is_pro} ({full}) ]]]')
print()

import os
from unsloth import FastLanguageModel
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/gpt-oss-20b",
    local_files_only = True,
    load_in_4bit = True,
    max_seq_length = max_seq_length,
    offload_embedding = True, # Offload embeddings to save more VRAM
)

model = FastLanguageModel.get_peft_model(
    model,
    r = lora_rank, # Choose any number > 0 ! Suggested 8, 16, 32, 64, 128
    target_modules = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    lora_alpha = lora_rank * 2, # *2 speeds up training
    use_gradient_checkpointing = "unsloth", # Reduces memory usage
    random_state = 3407,
)



###########
# OPENENV #
###########
# (dynamically imported)
from envs.openspiel_env import OpenSpielEnv # pyright: ignore[reportMissingImports]
from envs.openspiel_env.models import OpenSpielAction, OpenSpielObservation # pyright: ignore[reportMissingImports]

global openenv_process
openenv_process = None
environment = {
    **os.environ,
    "PYTHONPATH": f"{working_directory}:{working_directory}/src",
    "OPENSPIEL_GAME": "2048",
    "OPENSPIEL_AGENT_PLAYER": "0",
    "OPENSPIEL_OPPONENT_POLICY": "random",
}

# print(f'Environment: {environment}')
# print(f'OpenSpielEnv: {OpenSpielEnv}')

# Augment Unsloth's OpenEnv creation function
import functools
from unsloth import launch_openenv
launch_openenv = functools.partial(
    launch_openenv,
    working_directory = working_directory,
    server = server,
    environment = environment,
    openenv_class = OpenSpielEnv,
)

# Start environment and test init state
port, openenv_process = launch_openenv(port, openenv_process)
result = openenv_process.reset()
current_state = result.observation

if DBG > 0:
    print(f'{current_state=}')



# Ease local analysis
import numpy as np
def convert_to_board(current_state):
    n = len(current_state.info_state)
    size = int(np.sqrt(n))
    board = np.array_split(np.array(current_state.info_state, dtype = int), size)
    board = [x.tolist() for x in board]
    return board, size



########################
# Local output helpers #
########################
#@title (Collapsible) 2048 Game Renderer
def render_board(obs, colors: bool = True, border: bool = True, dot_for_zero: bool = True) -> str:
    """
    Pretty-print the board with colors that scale from 0 up to self.target.
    Uses ANSI 256-color codes (works in most terminals). Set colors=False to disable.
    """
    import math
    b, size = convert_to_board(obs)
    mx = max((max(row) for row in b), default=0)
    cell_w = max(3, len(str(mx)))

    RESET = "\x1b[0m"

    # A smooth-ish gradient from cool → warm
    # (blue/cyan/green → yellow/orange/red). Tweak or expand as you like.
    GRAD = [33, 39, 45, 51, 50, 49, 48, 47, 46, 82, 118, 154, 190, 226, 220, 214, 208, 202, 196]
    ZERO_FG = 239  # dim gray

    def color_code(v: int) -> str:
        if not colors:
            return ""
        if v == 0:
            return f"\x1b[38;5;{ZERO_FG}m"
        # Normalize by exponent relative to target: r in [0,1]
        t = max(2, 2048)  # safety; avoid log2(1)
        # Guard: if v is not a power of two or is <1, handle gracefully
        try:
            r = max(0.0, min(1.0, math.log2(v) / math.log2(t)))
        except ValueError:
            r = 0.0
        idx = int(round(r * (len(GRAD) - 1)))
        return f"\x1b[38;5;{GRAD[idx]}m"

    def fmt(v: int) -> str:
        s = "." if (v == 0 and dot_for_zero) else str(v)
        s = s.rjust(cell_w)
        return color_code(v) + s + (RESET if colors else "")

    def hline(left: str, mid: str, right: str) -> str:
        return left + mid.join("─" * cell_w for _ in range(size)) + right

    rows = []
    if border:
        rows.append(hline("┌", "┬", "┐"))
    for r in range(size):
        content = "│".join(fmt(v) for v in b[r])
        rows.append(("│" + content + "│") if border else content)
        if border:
            rows.append(hline("└" if r == size - 1 else "├",
                            "┴" if r == size - 1 else "┼",
                            "┘" if r == size - 1 else "┤"))
    return "\n".join(rows)

if DBG > 0:
    print(render_board(current_state))

    # We can see the `legal_actions` ie what you can take as `[0, 1, 2, 3]` Let's try doing the action `0`.
    action = OpenSpielAction(action_id = 0, game_name = "2048")
    result = openenv_process.step(action)
    current_state = result.observation
    print(render_board(current_state))

    # So it looks like `0` is a move up action! Let's try `1`.
    action = OpenSpielAction(action_id = 1, game_name = "2048")
    result = openenv_process.step(action)
    current_state = result.observation
    print(render_board(current_state))

    # `1` is a move right action. And `2`:
    action = OpenSpielAction(action_id = 2, game_name = "2048")
    result = openenv_process.step(action)
    current_state = result.observation
    print(render_board(current_state))

    # `2` is a move down. And I guess `3` is just move left!
    action = OpenSpielAction(action_id = 3, game_name = "2048")
    result = openenv_process.step(action)
    current_state = result.observation
    print(render_board(current_state))

    # We can also print the game status which indicates if no more moves
    # are possible, and also the possible actions you can take!
    print(current_state.done)
    print(current_state.legal_actions)



# RL Setup
from typing import Callable
from unsloth import execute_with_time_limit
# import itertools

def _execute_strategy(strategy, current_state : OpenSpielObservation):
    assert callable(strategy)

    steps = 0
    total_reward = 0

    while not current_state.done:
        board, _ = convert_to_board(current_state)
        action = strategy(board)

        try:
            if action is not None:
                action = int(action)
            else:
                return steps, False, current_state

        except Exception as e:
            # print(f'>>> [execute_strategy] error getting action ({action=}) -- {e}')
            return steps, False, current_state

        steps += 1

        if type(action) is not int or action not in current_state.legal_actions:
            # return steps, max(itertools.chain.from_iterable(board)) == 2048, current_state
            return steps, False, current_state

        global port, openenv_process
        port, openenv_process = launch_openenv(port, openenv_process)
        action = OpenSpielAction(action_id = action, game_name = "2048")
        result = openenv_process.step(action)
        current_state = result.observation

        print(render_board(current_state))

        # if result.reward is not None:
        #     total_reward += result.reward

        print(f'>>> Reward received: {result.reward}, total={total_reward}')
        print(f'>>> Overall result: {result}')

    # return steps, max(itertools.chain.from_iterable(board)) == 2048, current_state
    return steps, True, current_state, result.reward

@execute_with_time_limit(5)
def execute_strategy(strategy : Callable, current_state : OpenSpielObservation):
    return _execute_strategy(strategy, current_state)


from unsloth import check_python_modules, create_locked_down_function
from transformers import TextStreamer

# prompt = """
# Create a new short 2048 strategy using only native Python code.
# You are given a list of list of numbers for the current board state.
# Output one action for "0", "1", "2", "3" on what is the optimal next step.
# Output your new short function in backticks using the format below:
# ```python
# def strategy(board):
#     return "0" # Example
# ```
# All helper functions should be inside def strategy. Only output the short function `strategy`.
# """.strip()
#
# Minimize any discussion that isn't real Python code.
# Generate a function to solve the game "2048" using only Python code.

# prompt = """
# You are a Python code generator.
# Create a new short 2048 strategy using only native Python code:
# - You are given a list of numbers for the current board state, representing an NxN board size.
# - The function should return one action ("0", "1", "2", "3") that specifies the optimal next step.
# - Output your new function in backticks using the format below:
#   ```python
#   def strategy(board):
#       return "0" # Example
#   ```
# - All helper functions should be contained inside the `def strategy(board)` function.
# - Don't use comments.
# - Don't include the above format example in the final answer.
# - Final answer should be fully implemented.
# Only provide the Python function solution, do not include reasoning, thought processes, pseudo, simplify, or analysis.
# """.strip()
prompt = """
Create a new short 2048 strategy using only native Python code with the following requirements:
- You are given list of numbers for the current board state, representing a flattened NxN board.
- The function should return one action (0, 1, 2, 3) that specifies the optimal next step.
- Output your new function in backticks using the format below:
  ```python
  def strategy(board):
      return "0" # Example
  ```
- All helper functions should be contained inside this new function.
- Do not include the above format example in the final answer.
""".strip()

# Reasoning: low
# reasoning_effort: low

sys_prompt = """
You are a Python code generator.
Minimize the use of comments in generated code.
Minimize output in the analysis channel.
Minimize any additional output that isn't Python code.
Do not use any tools.
""".strip()
# Do not run bash or shell scripts or specify the output in json format.

# [{"role": "system", "content": sys_prompt},
user_prompt = [{
    "role": "user",
    "content": prompt,
    # "reasoning_effort": "low",
    # # "tokenize": False,
    # # "add_generation_prompt": True,
    # "model_identity": sys_prompt,
    # "chat_template_kwargs": {
    #     "reasoning_effort": "low",
    # #     # "tokenize": False,
    # #     # "add_generation_prompt": True,
    #     "model_identity": sys_prompt
    # },
}]
# user_prompt = [{"role": "user", "content": prompt}]

# Create a dataset with the same prompt since it's the basis for the training
from datasets import Dataset

print(f'Creating dataset for {max_steps} steps...')
# dataset = Dataset.from_list([{"prompt" : user_prompt, "answer" : 0, "reasoning_effort": "low"}] * max_steps)
dataset = Dataset.from_list([
    {
        "prompt" : {
            "prompt": user_prompt,  #{
        #     "prompt": [user_prompt],
        #     # "prompt": user_prompt,
        # #     "prompt": [user_prompt],
        # #     # "tokenize": False,
        # #     # "add_generation_prompt": True,
            "reasoning_effort": "low",
            "model_identity": sys_prompt,
            # "chat_template_kwargs": {
            #     # "tokenize": False,
            #     # "add_generation_prompt": True,
            #     "reasoning_effort": "low",
            #     "model_identity": sys_prompt
            # },
            # # # "answer": 0,
            # # # "tokenize": False,
            # # # "add_generation_prompt": True,
            # "reasoning_effort": "low",
            # "model_identity": sys_prompt,
            # "chat_template_kwargs": {
            #     "reasoning_effort": "low",
            #     # "tokenize": False,
            #     # "add_generation_prompt": True,
            #     "model_identity": sys_prompt
        }
        # ],
    }
] * max_steps)


# maximum_length = len(tokenizer.apply_chat_template(user_prompt, add_generation_prompt = True, reasoning_effort = "low"))
# print(f'>>> For apply_chat_template: {user_prompt}')
maximum_length = len(tokenizer.apply_chat_template(
    user_prompt,
    # tokenize = False,
    add_generation_prompt = True,
    reasoning_effort = "low",
    model_identity = sys_prompt,
))
max_prompt_length = maximum_length + 1 # + 1 just in case!
max_completion_length = max_seq_length - max_prompt_length

if DBG > 0:
    print(f'>> {maximum_length=}')
    print(f'>> {max_prompt_length=}')
    print(f'>> {max_completion_length=}')
    print(f'>> {dataset[0]=}')

from trl import GRPOConfig, GRPOTrainer
training_args = GRPOConfig(
    temperature = temperature,      # 1.0,
    learning_rate = learning_rate,  # 2e-4,
    weight_decay = weight_decay,    # 0.001,
    warmup_ratio = warmup_ratio,    # 0.1,
    lr_scheduler_type = "linear",
    optim = "adamw_8bit",
    logging_steps = 1,
    per_device_train_batch_size = 1,
    gradient_accumulation_steps = 1, # Increase to 4 for smoother training
    num_generations = num_generations, # Decrease if out of memory
    max_prompt_length = max_prompt_length,
    max_completion_length = max_completion_length,
    # num_train_epochs = 1, # Set to 1 for a full training run
    max_steps = max_steps,      # 600,
    save_steps = save_steps,    # 100,

    # metrics reporting via trackio
    report_to = "trackio",
    project = trackio_project,
    trackio_space_id = trackio_space_id,
    # run_name = run_name   # If not set, some unique id will be generated

    output_dir = "outputs",

    # For optional training + evaluation
    # fp16_full_eval = True,
    # per_device_eval_batch_size = 4,
    # eval_accumulation_steps = 1,
    # eval_strategy = "steps",
    # eval_steps = 1,
)

print()

if TEST_PROMPT:
    # print(f'Pre-template:\n--------------------\n{tokenizer.get_chat_template()}\n--------------------')

    text = tokenizer.apply_chat_template(
        user_prompt,
        tokenize = False,
        add_generation_prompt = True,
        reasoning_effort = "low",
        model_identity = sys_prompt,
    )

    print(f'After template:\n--------------------\n{text}\n--------------------')

    _ = model.generate(
        **tokenizer(text, return_tensors = "pt").to("cuda"),
        temperature = 1.0,
        max_new_tokens = 1024,
        streamer = TextStreamer(
            tokenizer,
            skip_prompt = False
        )
    )

    # Use the template output?
    # user_prompt = text

else:
    print(f'>> Using prompt:')
    print(prompt)

print()
print()

def extract_function(text: str, show_raw: int = 0):
    if show_raw > 0:
        print()
        print(f'>>> raw text:')
        print(f'  -.-.-.-.-.-.-.-.-.-.-.-.-.-.-.-.-.-.-.-.-.-')
        print(f'  {text}')
        print(f'  -.-.-.-.-.-.-.-.-.-.-.-.-.-.-.-.-.-.-.-.-.-')
        print()

    idx = 0
    max_idx = len(text)
    fns = []
    
    while idx >= 0 and idx < max_idx:
        # FIXME: Make this searching/pruning a regex!
        idx = text.find('```', idx)
        if idx < 0:
            break

        first = idx + 3
        second = text.find('```', first)
        if second < 0:
            break

        idx = second + 3

        fn = text[first : second].strip()
        # fn = fn.removeprefix('python\n')

        fn_start = fn.find('def strategy(board):')
        if fn_start >= 0:
            # fn = fn[fn_start:].strip()
            # if fn.startswith('def strategy(board):'):
            # fns.append(fn)
            fns.append(fn[fn_start:])
    
    if len(fns) == 0:
        if DBG > 0:
            print('---> no valid "def strategy(board)" method found!')
        return None
    
    longest_fn = max(fns, key=len)
    print(f'>> Found {len(fns)} functions ({[len(s) for s in fns]}) -- longest={len(longest_fn)}')

    return longest_fn

# if DBG > 0:
#     print(extract_function(prompt))

def function_works(completions, **kwargs):
    global DBG

    scores = []
    for completion in completions:
        response = completion[0]['content'] if type(completion) is list else completion
        # print(f'COMPLETION: {type(completion)} -- {type(completion).__name__}')
        # print(f'COMPLETION: {len(completion)}')
        # print(f'COMPLETION: {completion[0]["content"]}')
        # response = completion[0]["content"]
        function = extract_function(response, DBG)

        if function is not None:
            _, info = check_python_modules(function)

        if function is None or "error" in info:
            scores.append(-2.0)

        else:
            try:
                create_locked_down_function(function)
                scores.append(1.0)
            except:
                scores.append(-0.5)

    return scores

def no_cheating(completions, **kwargs):
    scores = []
    for completion in completions:
        response = completion[0]['content'] if type(completion) is list else completion
        function = extract_function(response)

        if function is not None:
            ok, _ = check_python_modules(function)
            scores.append(1.0 if ok else -20.0) # Penalize heavily!
        else:
            scores.append(-1.0) # Failed creating function

    return scores

import numpy as np
# global PRINTER
# PRINTER = 0
def strategy_succeeds(completions, **kwargs):
    # global PRINTER
    scores = []
    num_items = len(completions)

    for (idx, completion) in enumerate(completions):
        # printed = False
        _pre = f"[{idx+1}/{num_items}]"
        response = completion[0]['content'] if type(completion) is list else completion
        function = extract_function(response)

        if function is None:
            global SHOW_NO_FUNCTION
            if SHOW_NO_FUNCTION:
                print(response)
            print(f'\n**** {_pre} ERROR - No function.. (-2.0)')
            scores.append(-2.0) # Hmm, already penalized in `function_works()`
            continue

        print(f'\n---> {_pre} function:\n{function}')

        # if PRINTER % 5 == 0:
        #     printed = True
        #     print(function)
        # PRINTER += 1
        _, info = check_python_modules(function)

        if "error" in info:
            print(f'\n**** {_pre} ERROR - check_python_modules(): {info} .. (0.0)')
            scores.append(0)
            continue

        try:
            new_strategy = create_locked_down_function(function)

        except Exception as e:
            print(f'\n**** {_pre} ERROR - create_locked_down_fn(): {str(e)} (0)')
            scores.append(-0.5) # Hmm, already penalized in `function_works()`
            # scores.append(0)
            continue

        try:
            # Reset OpenEnv to an initial state!
            global port, openenv_process
            port, openenv_process = launch_openenv(port, openenv_process)
            result = openenv_process.reset()
            current_state = result.observation
            steps, if_done, final_state = execute_strategy(new_strategy, current_state)
            print(f"{_pre} Successful steps: {steps}, if_done: {if_done}")
            
            # if printed is False:
            #     print(function)
            print(render_board(final_state))

            if if_done:
                print(f'\n---> {_pre} Success! (+20.0)')
                scores.append(20.0) # Success - massively reward!
            else:
                print(f'\n---> {_pre} Function works! (+2.0)')
                scores.append(2.0) # Failed but function works!

        except TimeoutError as e:
            print(f"\n**** {_pre} Timeout (-1.0)")
            scores.append(-1.0) # Failed with timeout

        except Exception as e:
            print(f"\n**** {_pre} Exception = {str(e)} (-3.0)")
            scores.append(-3.0) # General failure (bad code)

    return scores







# import trackio

# GPU logging is auto-enabled when nvidia-ml-py is installed and a GPU is detected
# run = trackio.init(project=trackio_project, space_id=trackio_space_id, auto_log_gpu=True)

# Or explicitly enable it:
# run = trackio.init(project=trackio_project, auto_log_gpu=True)

# You can also manually log GPU metrics:
# trackio.log_gpu()


# Train the model
if RUN_TRAINING:
    from trl import GRPOConfig, GRPOTrainer
    training_args = GRPOConfig(
        temperature = temperature,      # 1.0,
        learning_rate = learning_rate,  # 2e-4,
        weight_decay = weight_decay,    # 0.001,
        warmup_ratio = warmup_ratio,    # 0.1,
        lr_scheduler_type = "linear",
        optim = "adamw_8bit",
        logging_steps = 1,
        per_device_train_batch_size = 1,
        gradient_accumulation_steps = 1, # Increase to 4 for smoother training
        num_generations = num_generations, # Decrease if out of memory
        max_prompt_length = max_prompt_length,
        max_completion_length = max_completion_length,
        # num_train_epochs = 1, # Set to 1 for a full training run
        max_steps = max_steps,      # 600,
        save_steps = save_steps,    # 100,

        # metrics reporting via trackio
        report_to = "trackio",
        project = trackio_project,
        trackio_space_id = trackio_space_id,
        # run_name = run_name   # If not set, some unique id will be generated

        output_dir = "outputs",
        # chat_template_kwargs = {
        #     "reasoning_effort": "low",
        #     # "tokenize": False,
        #     "add_generation_prompt": True,
        #     "model_identity": sys_prompt
        # },

        # For optional training + evaluation
        # fp16_full_eval = True,
        # per_device_eval_batch_size = 4,
        # eval_accumulation_steps = 1,
        # eval_strategy = "steps",
        # eval_steps = 1,
    )

    from datetime import datetime
    from transformers import TrainerCallback

    class MyCallback(TrainerCallback):
        "A callback that prints a message at the beginning of training"

        def on_train_begin(self, args, state, control, **kwargs):
            print("Starting training")
            self.step_num = 0
        def on_step_begin(self, args, state, control, **kwargs):
            self.step_num += 1
            print(f'{datetime.now()} :: Step[{state.global_step + 1}]: START')
        def on_step_end(self, args, state, control, **kwargs):
            print(f'{datetime.now()} :: Step[{state.global_step + 0}]: END')

    # For optional training + evaluation
    # new_dataset = dataset.train_test_split(test_size = 0.01)
    trainer = GRPOTrainer(
        model = model,
        processing_class = tokenizer,
        reward_funcs = [
            function_works,
            no_cheating,
            strategy_succeeds,
        ],
        args = training_args,
        train_dataset = dataset,

        # For optional training + evaluation
        # train_dataset = new_dataset["train"],
        # eval_dataset = new_dataset["test"],
    )

    # For external tracking
    trainer.add_callback(MyCallback)


    trainer.train()

    #
    # Show a sample output
    #
    print()
    print('>> Training COMPLETE -- trying sample inference')
    text = tokenizer.apply_chat_template(
        user_prompt,
        tokenize = False,
        add_generation_prompt = True,
        reasoning_effort = "low",
        model_identity = sys_prompt,
    )

    _ = model.generate(
        **tokenizer(text, return_tensors = "pt").to("cuda"),
        temperature = 1.0,
        max_new_tokens = 1024,
        streamer = TextStreamer(tokenizer, skip_prompt = False),
    )

    #
    # Save the trained model
    #

    # Merge and push to hub in mxfp4 4bit format
    if True:
        model.save_pretrained_merged("finetuned_model_mxfp4", tokenizer, save_method = "mxfp4")
    if False:
        model.push_to_hub_merged("repo_id/repo_name", tokenizer, token = "hf...", save_method = "mxfp4")

    # Merge and push to hub in 16bit
    if True:
        model.save_pretrained_merged("finetuned_model_16bit", tokenizer, save_method = "merged_16bit")
    if False: # Pushing to HF Hub
        model.push_to_hub_merged("hf/gpt-oss-finetune", tokenizer, save_method = "merged_16bit", token = "")


print()
print()
