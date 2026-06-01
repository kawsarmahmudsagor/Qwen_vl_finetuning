"""
Fine-tuning Qwen3-VL-8B-Instruct on the OpenSCAD vision dataset
Dataset: adrlau/openscad-vision (derived from redcathode/thingiverse-openscad)
         Contains: images of 3D renders + user prompt → OpenSCAD code

Stack: PyTorch + HuggingFace Transformers + TRL (SFTTrainer) + PEFT (LoRA)

NOTE: TensorFlow is NOT compatible with Qwen3-VL. This script uses PyTorch,
      which is the only supported framework for this model architecture.

GPU Requirements:
  - Full fine-tune: ~80GB+ VRAM (not recommended)
  - LoRA (bf16):    ~20-24GB VRAM  ← this script uses this mode
  - QLoRA (4-bit):  ~12-16GB VRAM (requires working bitsandbytes for your CUDA)

Install dependencies:
  pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130
  pip install transformers trl peft accelerate datasets pillow
"""

import os
import torch
from dataclasses import dataclass
from typing import Optional

from datasets import load_dataset
from peft import LoraConfig, get_peft_model, TaskType, PeftModel
from PIL import Image
from transformers import (
    AutoProcessor,  
    Qwen3VLForConditionalGeneration,    # ← auto-detects Qwen3-VL correctly
    BitsAndBytesConfig,
)
from trl import SFTTrainer, SFTConfig


# ─────────────────────────────────────────────
# 1. CONFIGURATION
# ─────────────────────────────────────────────

@dataclass
class TrainConfig:
    # Model
    model_id: str = "Qwen/Qwen3-VL-8B-Instruct"

    # Dataset
    # Vision-augmented version of redcathode/thingiverse-openscad.
    # Columns: images (PIL), user (prompt), assistant (OpenSCAD code)
    dataset_id: str = "adrlau/openscad-vision" ## 1.77k samples total (train split only, no validation split provided)

    # Output
    output_dir: str = "./qwen3vl-openscad-lora"

    # LoRA
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05

    # Training
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 16       # effective batch = 8
    learning_rate: float = 2e-4
    warmup_ratio: float = 0.05
    lr_scheduler_type: str = "cosine"
    max_seq_length: int = 2048
    fp16: bool = False
    bf16: bool = True                          # RTX 5090 supports bf16

    # QLoRA — disabled because bitsandbytes has no CUDA 13.0 binary yet.
    # You have 32GB VRAM so regular LoRA (bf16) fits fine.
    use_qlora: bool = False

    # Logging / saving
    logging_steps: int = 10
    save_steps: int = 100
    eval_strategy: str = "steps"
    eval_steps: int = 100
    save_total_limit: int = 3
    load_best_model_at_end: bool = True

    # Push to HuggingFace Hub (optional)
    push_to_hub: bool = False
    hub_model_id: Optional[str] = None


cfg = TrainConfig()


# ─────────────────────────────────────────────
# 2. LOAD MODEL & PROCESSOR
# ─────────────────────────────────────────────

def load_model_and_processor(cfg: TrainConfig):
    print(f"Loading processor from {cfg.model_id}...")
    processor = AutoProcessor.from_pretrained(
        cfg.model_id,
        trust_remote_code=True,
    )

    # QLoRA path (disabled by default — needs working bitsandbytes for cu130)
    bnb_config = None
    if cfg.use_qlora:
        print("Using QLoRA (4-bit quantization)...")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )

    print(f"Loading model from {cfg.model_id}...")
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        cfg.model_id,
        quantization_config=bnb_config,
        dtype=torch.bfloat16,          # ← also fixes the torch_dtype deprecation warning
        device_map="auto",
        trust_remote_code=True,
        attn_implementation="sdpa",
    )

    model.gradient_checkpointing_enable()
    return model, processor


# ─────────────────────────────────────────────
# 3. APPLY LoRA
# ─────────────────────────────────────────────

def apply_lora(model, cfg: TrainConfig):
    """
    Apply LoRA adapters to LLM layers only.
    Vision encoder stays frozen — standard VLM fine-tuning practice.
    """
    lora_config = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        modules_to_save=None,
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model


# ─────────────────────────────────────────────
# 4. DATASET PREPARATION
# ─────────────────────────────────────────────

SYSTEM_PROMPT = (
    "You are an expert parametric 3D modeler. "
    "Given an image and a description, generate valid OpenSCAD code "
    "that reproduces the shown 3D object. "
    "Output only the OpenSCAD code, no explanations."
)


def format_sample(example, processor):
    """
    Format one dataset row into a chat-template message list.

    adrlau/openscad-vision columns:
      - images    : list of PIL Images (rendered 3D views)
      - user      : natural language prompt
      - assistant : OpenSCAD code response
    """
    images = example.get("images", [])
    user_text = example.get("user", "")
    assistant_text = example.get("assistant", "")

    user_content = []
    for img in images:
        user_content.append({"type": "image", "image": img})
    user_content.append({"type": "text", "text": user_text})

    messages = [
        {"role": "system",    "content": SYSTEM_PROMPT},
        {"role": "user",      "content": user_content},
        {"role": "assistant", "content": assistant_text},
    ]
    return messages


def collate_fn(examples, processor, max_length):
    """
    Custom collator: applies chat template, tokenizes, handles images,
    and masks prompt tokens so the model only trains on OpenSCAD output.
    """
    batch_messages = [format_sample(ex, processor) for ex in examples]

    texts = [
        processor.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=False,
        )
        for msgs in batch_messages
    ]

    # Flatten all images across the batch
    all_images = []
    MAX_IMAGE_SIZE = 512   # cap image resolution to reduce token count
    for ex in examples:
        for img in ex.get("images", []):
            if not isinstance(img, Image.Image):
                img = Image.fromarray(img)
            # Resize so neither dimension exceeds MAX_IMAGE_SIZE
            img.thumbnail((MAX_IMAGE_SIZE, MAX_IMAGE_SIZE), Image.LANCZOS)
            all_images.append(img)

    inputs = processor(
        text=texts,
        images=all_images if all_images else None,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=2048,
    )

    # Labels: copy input_ids, mask padding
    labels = inputs["input_ids"].clone()
    labels[labels == processor.tokenizer.pad_token_id] = -100

    # Mask system + user tokens — train only on assistant (OpenSCAD) output
    for i, (text, msg_list) in enumerate(zip(texts, batch_messages)):
        prefix_messages = [m for m in msg_list if m["role"] != "assistant"]
        prefix_text = processor.apply_chat_template(
            prefix_messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        prefix_ids = processor.tokenizer(
            prefix_text,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
        )["input_ids"]
        prefix_len = prefix_ids.shape[1]
        labels[i, :prefix_len] = -100

    inputs["labels"] = labels
    return inputs


# ─────────────────────────────────────────────
# 5. MAIN TRAINING LOOP
# ─────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  Qwen3-VL-8B Fine-tuning on OpenSCAD Vision Dataset")
    print("=" * 60)

    model, processor = load_model_and_processor(cfg)
    model = apply_lora(model, cfg)

    print(f"\nLoading dataset: {cfg.dataset_id}")
    dataset = load_dataset(cfg.dataset_id)
    train_dataset = dataset["train"]
    eval_dataset  = dataset.get("test", None)

    print(f"Train samples : {len(train_dataset)}")
    if eval_dataset:
        print(f"Eval  samples : {len(eval_dataset)}")

    training_args = SFTConfig(
        output_dir=cfg.output_dir,
        num_train_epochs=cfg.num_train_epochs,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        warmup_ratio=cfg.warmup_ratio,
        lr_scheduler_type=cfg.lr_scheduler_type,
        fp16=cfg.fp16,
        bf16=cfg.bf16,
        logging_steps=cfg.logging_steps,
        save_steps=cfg.save_steps,
        eval_strategy=cfg.eval_strategy,
        eval_steps=cfg.eval_steps,
        save_total_limit=cfg.save_total_limit,
        load_best_model_at_end=cfg.load_best_model_at_end,
        push_to_hub=cfg.push_to_hub,
        hub_model_id=cfg.hub_model_id,
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=0,
        gradient_checkpointing=True,
        packing=False,
        dataset_kwargs={"skip_prepare_dataset": True},  # ← skip internal tokenization
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=lambda examples: collate_fn(
            examples, processor, cfg.max_seq_length
        ),
    )

    print("\nStarting training...")
    trainer.train()

    print(f"\nSaving LoRA adapter to {cfg.output_dir}")
    trainer.save_model(cfg.output_dir)
    processor.save_pretrained(cfg.output_dir)
    print("Done!")

    if cfg.push_to_hub and cfg.hub_model_id:
        print(f"Pushing to Hub: {cfg.hub_model_id}")
        trainer.push_to_hub()


# ─────────────────────────────────────────────
# 6. INFERENCE (after training)
# ─────────────────────────────────────────────

def run_inference(image_path: str, prompt: str, adapter_path: str):
    """
    Load the fine-tuned LoRA adapter and generate OpenSCAD from an image.
    Output is saved to /home/xr23/Projects/Qwen_vl_finetuning/images/output/

    Usage:
        python finetune_qwen3vl_openscad.py --mode inference
    """
    # ── Hardcoded paths ──────────────────────────────────────────
    INPUT_DIR  = "/home/xr23/Projects/Qwen_vl_finetuning/images/input"
    OUTPUT_DIR = "/home/xr23/Projects/Qwen_vl_finetuning/images/output"
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Derive output filename from input image filename
    # e.g. image1.png → image1.scad
    image_filename = os.path.basename(image_path)           # image1.png
    image_stem     = os.path.splitext(image_filename)[0]    # image1
    output_path    = os.path.join(OUTPUT_DIR, f"{image_stem}.scad")

    print(f"Input image : {image_path}")
    print(f"Output file : {output_path}")
    print("Loading fine-tuned model for inference...")

    base_model = Qwen3VLForConditionalGeneration.from_pretrained(
        cfg.model_id,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
        attn_implementation="sdpa",
    )
    model = PeftModel.from_pretrained(base_model, adapter_path)
    model.eval()

    processor = AutoProcessor.from_pretrained(adapter_path, trust_remote_code=True)

    image = Image.open(image_path).convert("RGB")
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text",  "text": prompt},
            ],
        },
    ]

    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = processor(
        text=text, images=[image], return_tensors="pt"
    ).to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=1024,
            do_sample=False,
            temperature=None,
            repetition_penalty=1.1,
        )

    generated = output_ids[0][inputs["input_ids"].shape[1]:]
    openscad_code = processor.tokenizer.decode(generated, skip_special_tokens=True)

    # ── Save to file ─────────────────────────────────────────────
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(openscad_code)

    print("\n=== Generated OpenSCAD Code ===")
    print(openscad_code)
    print(f"\n✓ Saved to: {output_path}")
    return openscad_code

# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    # ── Hardcoded inference defaults ─────────────────────────────
    DEFAULT_IMAGE   = "/home/xr23/Projects/Qwen_vl_finetuning/images/input/30-300395_freeuse-stock-inexpensive-engagement-rings-engagement-ring-png.png"
    DEFAULT_PROMPT = (
        "Look at this 2D image of a 3D object carefully. "
        "Generate valid OpenSCAD code that reproduces its shape and dimensions as accurately as possible. "
        "Output only the OpenSCAD code, no explanations."
    )
    DEFAULT_ADAPTER = "/home/xr23/Projects/Qwen_vl_finetuning/qwen3vl-openscad-lora"

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["train", "inference"],
        default="train",
        help="Run training or inference",
    )
    parser.add_argument(
        "--image",
        type=str,
        default=DEFAULT_IMAGE,
        help=f"Input image path (default: {DEFAULT_IMAGE})",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=DEFAULT_PROMPT,
        help="Text prompt describing what to generate",
    )
    parser.add_argument(
        "--adapter",
        type=str,
        default=DEFAULT_ADAPTER,
        help=f"LoRA adapter path (default: {DEFAULT_ADAPTER})",
    )
    args = parser.parse_args()

    if args.mode == "train":
        main()
    elif args.mode == "inference":
        run_inference(args.image, args.prompt, args.adapter)