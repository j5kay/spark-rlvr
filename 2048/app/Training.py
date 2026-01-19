from datetime import datetime

from transformers import TrainerCallback
from trl import GRPOConfig, GRPOTrainer



def get_training_args(
    max_prompt_length: int,
    max_completion_length: int,
    max_steps: int,
    save_steps: int,
    temperature: float,
    learning_rate: float,
    weight_decay: float,
    warmup_ratio: float
) -> GRPOConfig:
    return GRPOConfig(
        temperature = temperature,
        learning_rate = learning_rate,
        weight_decay = weight_decay,
        warmup_ratio = warmup_ratio,
        lr_scheduler_type = "linear",
        optim = "adamw_8bit",
        logging_steps = 1,
        per_device_train_batch_size = 1,
        gradient_accumulation_steps = 1, # Increase to 4 for smoother training
        num_generations = 2, # Decrease if out of memory
        max_prompt_length = max_prompt_length,
        max_completion_length = max_completion_length,
        # num_train_epochs = 1, # Set to 1 for a full training run
        max_steps = max_steps,
        save_steps = save_steps,
        report_to = "none", # Can use Weights & Biases, TrackIO
        output_dir = "outputs",
        # chat_template_kwargs = { "reasoning_effort": "low" },

        # For optional training + evaluation
        # fp16_full_eval = True,
        # per_device_eval_batch_size = 4,
        # eval_accumulation_steps = 1,
        # eval_strategy = "steps",
        # eval_steps = 1,
    )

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


def create_trainer(model, tokenizer, reward_funcs, training_args, dataset) -> GRPOTrainer:
    trainer = GRPOTrainer(
        model = model,
        processing_class = tokenizer,
        reward_funcs = reward_funcs,
        args = training_args,
        train_dataset = dataset,

        # For optional training + evaluation
        # train_dataset = new_dataset["train"],
        # eval_dataset = new_dataset["test"],
    )

    trainer.add_callback(MyCallback)

    return trainer
