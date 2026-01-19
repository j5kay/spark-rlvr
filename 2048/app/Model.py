from unsloth import FastLanguageModel



def create_model(model_name: str, max_seq_length: int, lora_rank: int):
    # We'll load GPT-OSS 20B and set some parameters:
    # * `max_seq_length = 768` The maximum context length of the model. Increasing it will use more memory, and 768 was the maximum we found to fit on a free 15GB Tesla T4 machine
    # * `lora_rank = 4` The larger this number, the smarter the RL process, but the slower and more memory usage
    # * `load_in_4bit = True` Uses quantization to reduce memory usage by 75% without reducing accuracy that much. `load_in_16bit` will be faster but will need a 80GB GPU (H100, B200)
    # * `offload_embedding = True` New Unsloth optimization which moves the embedding to CPU RAM, reducing VRAM by 1GB.

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = model_name, 
        max_seq_length = max_seq_length,
        load_in_4bit = True,      # False for LoRA 16bit. Choose False on H100s
        offload_embedding = True, # Reduces VRAM by 1GB
    )



    # To do efficient RL, we will use [LoRA](https://arxiv.org/abs/2106.09685), which allows us to only
    # add 1 to 5% of extra weights to the model for finetuning purposes. This allows us to save memory
    # usage by over 60%, and yet it retains good accuracy.
    # 
    # Read Unsloth's [GPT-OSS RL Guide](https://docs.unsloth.ai/new/gpt-oss-reinforcement-learning) for more details.
    model = FastLanguageModel.get_peft_model(
        model,
        r = lora_rank, # Choose any number > 0 ! Suggested 8, 16, 32, 64, 128
        target_modules = [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_alpha = lora_rank*2, # *2 speeds up training
        use_gradient_checkpointing = "unsloth", # Reduces memory usage
        random_state = 3407,
    )

    return model, tokenizer
