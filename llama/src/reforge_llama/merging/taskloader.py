import os
from pathlib import Path

from datasets import load_dataset
from trl import SFTConfig, SFTTrainer

cache_dir = os.getenv("HF_HOME") or str(Path.home() / ".cache" / "huggingface")
REGMEAN_DEVICE = os.getenv("REGMEAN_DEVICE", "auto").lower()
FORCE_CPU = REGMEAN_DEVICE == "cpu"
ENABLE_BF16 = not FORCE_CPU
DATASET_NUM_PROC = int(os.getenv("REFORGE_LLAMA_DATASET_NUM_PROC", "48"))
MAX_SEQ_LENGTH = int(os.getenv("REFORGE_LLAMA_SFT_MAX_SEQ_LENGTH", "2048"))
TRAIN_BATCH_SIZE = int(os.getenv("REFORGE_LLAMA_SFT_BATCH_SIZE", "1"))
SAMPLE_SEED = int(os.getenv("REFORGE_LLAMA_SAMPLE_SEED", "42"))

def formatting_prompts_func(examples, instruction_key='instruction', input_key='input', output_key='output'):
    instructions = examples[instruction_key]
    if 'input' in examples:
        inputs = examples[input_key]
    else:
        inputs = [''] * len(instructions)
    responses = examples[output_key]

    texts = []
    for instruction, input_text, response in zip(instructions, inputs, responses):
        if len(input_text) > 0:
            text = f"""Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

            ### Instruction:
            {instruction}

            ### Input:
            {input_text}

            ### Response:
            {response}
            """
        else:
            text = f"""Below is an instruction that describes a task. Write a response that appropriately completes the request.

            ### Instruction:
            {instruction}

            ### Response:
            {response}
            """
        texts.append(text)

    return texts


class TaskLoader:
    def __new__(cls, task_name, *args, **kwargs):
        if task_name in globals() and issubclass(globals()[task_name], cls):
            subclass = globals()[task_name]  
            return super().__new__(subclass)  
        else:
            raise ValueError(f"Invalid task name: {task_name}")
        
    def __init__(self, task_name, *args, **kwargs):
        self.task_name = task_name


class WildguardMix(TaskLoader):
    def __init__(self, task_name, model, tokenizer, sample_size=None):
        super().__init__(task_name, model, tokenizer, sample_size=sample_size)

        self.training_args = SFTConfig(
                            learning_rate=1e-5,
                            num_train_epochs=1,
                            lr_scheduler_type='cosine',
                            optim="adamw_torch",
                            bf16=ENABLE_BF16,
                            use_cpu=FORCE_CPU,
                            dataset_num_proc=DATASET_NUM_PROC,
                            packing=False,
                            max_seq_length=MAX_SEQ_LENGTH,
                            gradient_checkpointing=True,
                            per_device_train_batch_size=TRAIN_BATCH_SIZE,
                            output_dir="./tmp",
                            save_strategy='no',
                        ) 

        self.training_dataset = load_dataset('MergeBench/safety_val',cache_dir=cache_dir)
        self.training_dataset = self.training_dataset.rename_column("prompt", "query")
        
        if sample_size is None:
            self.training_dataset = self.training_dataset["train"]
        else:
            self.training_dataset = self.training_dataset["train"].shuffle(seed=SAMPLE_SEED).select(range(sample_size))
        self.trainer = SFTTrainer(model=model,
                                  args=self.training_args,
                                  train_dataset=self.training_dataset,  
                                  formatting_func=lambda examples: formatting_prompts_func(
                                    examples, instruction_key="query", output_key="response"
                                ),
                            )


class MagiCoder(TaskLoader):
    def __init__(self, task_name, model, tokenizer, sample_size=None):
        super().__init__(task_name, model, tokenizer, sample_size=sample_size)

        self.training_args = SFTConfig(
                            learning_rate=1e-5,
                            num_train_epochs=1,
                            lr_scheduler_type='cosine',
                            optim="adamw_torch",
                            bf16=ENABLE_BF16,
                            use_cpu=FORCE_CPU,
                            dataset_num_proc=DATASET_NUM_PROC,
                            packing=False,
                            max_seq_length=MAX_SEQ_LENGTH,
                            gradient_checkpointing=True,
                            per_device_train_batch_size=TRAIN_BATCH_SIZE,
                            output_dir="./tmp",
                            save_strategy='no',
                        ) 

        self.training_dataset = load_dataset('MergeBench/coding_val',cache_dir=cache_dir)

        if sample_size is None:
            self.training_dataset = self.training_dataset["train"]
        else:
            self.training_dataset = self.training_dataset["train"].shuffle(seed=SAMPLE_SEED).select(range(sample_size))
        self.trainer = SFTTrainer(model=model,
                                  args=self.training_args,
                                  train_dataset=self.training_dataset,  
                                  formatting_func=lambda examples: formatting_prompts_func(
                                    examples, output_key="response"
                                ),
                            )


class Aya(TaskLoader):
    # TODO: match with Yuzheng's config
    def __init__(self, task_name, model, tokenizer, sample_size=None):
        super().__init__(task_name, model, tokenizer, sample_size=sample_size)

        self.training_args = SFTConfig(
                            learning_rate=2e-5,
                            num_train_epochs=1,
                            lr_scheduler_type='cosine',
                            optim="adamw_torch",
                            bf16=ENABLE_BF16,
                            use_cpu=FORCE_CPU,
                            dataset_num_proc=DATASET_NUM_PROC,
                            packing=False,
                            max_seq_length=MAX_SEQ_LENGTH,
                            gradient_checkpointing=True,
                            per_device_train_batch_size=TRAIN_BATCH_SIZE,
                            output_dir="./tmp",
                            save_strategy='no',
                        ) 

        self.training_dataset = load_dataset('MergeBench/multilingual_val',cache_dir=cache_dir)
        if sample_size is None:
            self.training_dataset = self.training_dataset["train"]
        else:
            self.training_dataset = self.training_dataset["train"].shuffle(seed=SAMPLE_SEED).select(range(sample_size))
        self.trainer = SFTTrainer(model=model,
                                  args=self.training_args,
                                  train_dataset=self.training_dataset,  
                                  formatting_func=lambda examples: formatting_prompts_func(
                                    examples, instruction_key="inputs", output_key="targets"
                                ),
                            )
        

class DartMath(TaskLoader):
    def __init__(self, task_name, model, tokenizer, sample_size=None):
        super().__init__(task_name, model, tokenizer, sample_size=sample_size)

        self.training_args = SFTConfig(
                            learning_rate=1e-5,
                            num_train_epochs=1,
                            lr_scheduler_type='cosine',
                            optim="adamw_torch",
                            bf16=ENABLE_BF16,
                            use_cpu=FORCE_CPU,
                            dataset_num_proc=DATASET_NUM_PROC,
                            packing=False,
                            max_seq_length=MAX_SEQ_LENGTH,
                            gradient_checkpointing=True,
                            per_device_train_batch_size=TRAIN_BATCH_SIZE,
                            output_dir="./tmp",
                            save_strategy='no',
                        ) 

        self.training_dataset = load_dataset('MergeBench/math_val',cache_dir=cache_dir)

        if sample_size is None:
            self.training_dataset = self.training_dataset["train"]
        else:
            self.training_dataset = self.training_dataset["train"].shuffle(seed=SAMPLE_SEED).select(range(sample_size))
        self.trainer = SFTTrainer(model=model,
                                  args=self.training_args,
                                  train_dataset=self.training_dataset,  
                                  formatting_func=lambda examples: formatting_prompts_func(
                                    examples, instruction_key="query", output_key="response"
                                ),
                            )
                            
class Tulu3IF(TaskLoader):
    def __init__(self, task_name, model, tokenizer, sample_size=None):
        super().__init__(task_name, model, tokenizer, sample_size=sample_size)

        self.training_args = SFTConfig(
                            learning_rate=1e-5,
                            num_train_epochs=1,
                            lr_scheduler_type='cosine',
                            optim="adamw_torch",
                            bf16=ENABLE_BF16,
                            use_cpu=FORCE_CPU,
                            dataset_num_proc=DATASET_NUM_PROC,
                            packing=False,
                            max_seq_length=MAX_SEQ_LENGTH,
                            gradient_checkpointing=True,
                            per_device_train_batch_size=TRAIN_BATCH_SIZE,
                            output_dir="./tmp",
                            save_strategy='no',
                        ) 

        self.training_dataset = load_dataset('MergeBench/instruction_val',cache_dir=cache_dir)

        if sample_size is None:
            self.training_dataset = self.training_dataset['train']
        else:
            self.training_dataset = self.training_dataset['train'].shuffle(seed=SAMPLE_SEED).select(range(sample_size))

                
        self.trainer = SFTTrainer(model=model,
                                  args=self.training_args,
                                  train_dataset=self.training_dataset,  
                                  formatting_func=lambda examples: formatting_prompts_func(
                                    examples
                                ),
                            )

if __name__ == "__main__":
    from transformers import AutoTokenizer, AutoModelForCausalLM

    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-3B")
    model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.2-3B", cache_dir=cache_dir)

    task_preprocessor = TaskLoader('WildguardMix', model, tokenizer, sample_size=None)
    # task_preprocessor = TaskLoader('MagiCoder', model, tokenizer, sample_size=None)
    # task_preprocessor = TaskLoader('Aya', model, tokenizer, sample_size=None)
    # task_preprocessor = TaskLoader('DartMath', model, tokenizer, sample_size=None)
    # task_preprocessor = TaskLoader('Tulu3IF', model, tokenizer, sample_size=None)
