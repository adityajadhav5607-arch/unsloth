import os
import time
import subprocess
import torch
from datasets import Dataset
from transformers import TrainingArguments
from trl import SFTTrainer


def bool_env(name: str, default: str = "false") -> bool:
    return os.getenv(name, default).strip().lower() in {"1", "true", "yes", "y"}


MODEL_ID = os.getenv("MODEL_ID", "TinyLlama/TinyLlama-1.1B-Chat-v1.0")
OUTPUT_DIR = os.getenv("OUTPUT_DIR", "./outputs")
MAX_STEPS = int(os.getenv("MAX_STEPS", "20"))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "1"))
GRAD_ACCUM = int(os.getenv("GRAD_ACCUM", "4"))
SEQ_LEN = int(os.getenv("SEQ_LEN", "1024"))
LR = float(os.getenv("LR", "2e-4"))
FP16 = bool_env("FP16", "true")


print("========== GPU CHECK ==========")
print("torch.cuda.is_available:", torch.cuda.is_available())
if torch.cuda.is_available():
    try:
        print("GPU count:", torch.cuda.device_count())
        print("GPU name:", torch.cuda.get_device_name(0))
        # Attempt nvidia-smi for clear confirmation in logs
        subprocess.run(["nvidia-smi"], check=False)
    except Exception as e:
        print("nvidia-smi not available:", e)
print("================================")


# Tiny synthetic dataset for a quick smoke test
examples = [
    {"text": "### Instruction:\nSay hello.\n\n### Response:\nHello!"},
    {"text": "### Instruction:\nName a color.\n\n### Response:\nBlue."},
    {"text": "### Instruction:\nCount to three.\n\n### Response:\n1, 2, 3."},
]
dataset = Dataset.from_list(examples)

print("Loading Unsloth model:", MODEL_ID)
from unsloth import FastLanguageModel


def wants_4bit(model_id: str) -> bool:
    mi = model_id.lower()
    return ("bnb" in mi) or ("4bit" in mi) or ("bnb-4bit" in mi)


model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_ID,
    max_seq_length=SEQ_LEN,
    dtype=None,
    load_in_4bit=wants_4bit(MODEL_ID),
)
FastLanguageModel.for_training(model)

model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules="all-linear",
    use_gradient_checkpointing="unsloth",
    random_state=0,
)

args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACCUM,
    learning_rate=LR,
    num_train_epochs=1,
    max_steps=MAX_STEPS,
    logging_steps=1,
    save_steps=MAX_STEPS,
    fp16=FP16,
    bf16=(not FP16 and torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8),
    report_to="none",
)

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    dataset_text_field="text",
    max_seq_length=SEQ_LEN,
    packing=True,
    args=args,
)

print("Starting training...")
start = time.time()
trainer.train()
print(f"Done. Took {time.time() - start:.1f}s")

