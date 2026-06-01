"""
Fine-tuning Qwen3-VL-8B-Instruct on the thingiverse-openscad dataset
Dataset: redcathode/thingiverse-openscad
         Contains: thumbnail URL + name/description + scad code

STEP 0 (run once before training):
    python finetune_qwen3vl_openscad.py --mode download

STEP 1 (training):
    python finetune_qwen3vl_openscad.py --mode train

STEP 2 (inference):
    python finetune_qwen3vl_openscad.py --mode inference --image /path/to/img.png

Stack: PyTorch + HuggingFace Transformers + TRL (SFTTrainer) + PEFT (LoRA)

GPU Requirements:
  - LoRA (bf16): ~20-24GB VRAM  ← this script uses this mode
  - QLoRA (4-bit): ~12-16GB VRAM (requires working bitsandbytes for your CUDA)

Install dependencies:
  pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130
  pip install transformers trl peft accelerate datasets pillow requests tqdm
"""

import os
import json
import time
import hashlib
import requests
import torch
from dataclasses import dataclass
from typing import Optional
from pathlib import Path

from datasets import load_dataset
from peft import LoraConfig, get_peft_model, TaskType, PeftModel
from PIL import Image
from tqdm import tqdm
from transformers import (
    AutoProcessor,
    Qwen3VLForConditionalGeneration,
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
    dataset_id: str = "redcathode/thingiverse-openscad"

    # Image cache directory (pre-downloaded thumbnails go here)
    image_cache_dir: str = "./thingiverse_images"

    # Path to the filtered dataset index saved after download
    # Maps dataset row index → local image path (only rows with valid images)
    index_file: str = "./thingiverse_valid_index.json"

    # Output
    output_dir: str = "./qwen3vl-openscad-lora"

    # Train / eval split
    eval_ratio: float = 0.05   # 5% eval, 95% train

    # LoRA
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05

    # Training
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 16   # effective batch = 16
    learning_rate: float = 2e-4
    warmup_ratio: float = 0.05
    lr_scheduler_type: str = "cosine"
    max_seq_length: int = 2048
    fp16: bool = False
    bf16: bool = True                        # RTX 5090 supports bf16

    # QLoRA — disabled; enable if VRAM is tight and bitsandbytes supports your CUDA
    use_qlora: bool = False

    # Image download settings
    download_timeout: int = 15               # seconds per image request
    download_workers: int = 8               # parallel download threads
    max_image_size: int = 512               # resize cap (pixels per side)

    # Logging / saving
    logging_steps: int = 10
    save_steps: int = 200
    eval_strategy: str = "steps"
    eval_steps: int = 200
    save_total_limit: int = 3
    load_best_model_at_end: bool = True

    # Push to HuggingFace Hub (optional)
    push_to_hub: bool = False
    hub_model_id: Optional[str] = None


cfg = TrainConfig()

# Fixed prompt used for every sample (no per-sample description)
FIXED_USER_PROMPT = (
    "Look at this image carefully. "
    "Generate valid OpenSCAD code that reproduces this object as accurately as possible. "
    "Output only the OpenSCAD code, no explanations."
)

SYSTEM_PROMPT = (
    "You are an expert parametric 3D modeler. "
    "Given an image of an object, generate valid OpenSCAD code "
    "that reproduces the shown shape and structure. "
    "Output only the OpenSCAD code, no explanations."
)


# ─────────────────────────────────────────────
# 2. STEP 0 — PRE-DOWNLOAD IMAGES
# ─────────────────────────────────────────────

def _url_to_filename(url: str) -> str:
    """Derive a safe, unique filename from a URL."""
    digest = hashlib.md5(url.encode()).hexdigest()
    ext = os.path.splitext(url.split("?")[0])[-1]
    ext = ext if ext.lower() in {".jpg", ".jpeg", ".png", ".webp", ".gif"} else ".jpg"
    return f"{digest}{ext}"


def _download_one(args):
    """Download a single image. Returns (row_index, local_path) or (row_index, None)."""
    row_index, url, cache_dir, timeout = args
    filename = _url_to_filename(url)
    local_path = os.path.join(cache_dir, filename)

    if os.path.exists(local_path):
        return row_index, local_path   # already cached

    try:
        resp = requests.get(url, timeout=timeout, stream=True)
        resp.raise_for_status()
        with open(local_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=8192):
                f.write(chunk)
        # Quick sanity check — make sure PIL can open it
        with Image.open(local_path) as img:
            img.verify()
        return row_index, local_path
    except Exception:
        # Remove partial file if download failed
        if os.path.exists(local_path):
            os.remove(local_path)
        return row_index, None


def download_images(cfg: TrainConfig):
    """
    Download all thumbnail images from the dataset to disk.
    Saves a JSON index: {row_index: local_path} for rows with valid images.
    Skips rows where the thumbnail URL is missing or download fails.

    Run this once:
        python finetune_qwen3vl_openscad.py --mode download
    """
    import concurrent.futures

    os.makedirs(cfg.image_cache_dir, exist_ok=True)

    print(f"Loading dataset metadata from {cfg.dataset_id} ...")
    # Load only the columns we need to avoid pulling the full dataset into RAM
    dataset = load_dataset(
        cfg.dataset_id,
        split="train",
        columns=["thumbnail", "scad"],   # only what we need at this stage
    )

    total = len(dataset)
    print(f"Total rows: {total:,}")
    print(f"Image cache: {cfg.image_cache_dir}")
    print(f"Workers: {cfg.download_workers}")

    # Load existing index so we can resume interrupted downloads
    if os.path.exists(cfg.index_file):
        with open(cfg.index_file) as f:
            valid_index = json.load(f)
        print(f"Resuming — {len(valid_index):,} already indexed.")
    else:
        valid_index = {}

    already_done = set(int(k) for k in valid_index.keys())

    # Build work list for rows not yet processed
    work = []
    for i, row in enumerate(dataset):
        if i in already_done:
            continue
        url = (row.get("thumbnail") or "").strip()
        if not url:
            continue
        # Also skip rows with empty scad
        if not (row.get("scad") or "").strip():
            continue
        work.append((i, url, cfg.image_cache_dir, cfg.download_timeout))

    print(f"Rows to download: {len(work):,}")

    failed = 0
    save_every = 500   # checkpoint the index file periodically

    with concurrent.futures.ThreadPoolExecutor(max_workers=cfg.download_workers) as pool:
        futures = {pool.submit(_download_one, w): w for w in work}
        for n, future in enumerate(
            tqdm(concurrent.futures.as_completed(futures), total=len(work), desc="Downloading")
        ):
            row_index, local_path = future.result()
            if local_path:
                valid_index[str(row_index)] = local_path
            else:
                failed += 1

            # Periodic checkpoint
            if (n + 1) % save_every == 0:
                with open(cfg.index_file, "w") as f:
                    json.dump(valid_index, f)

    # Final save
    with open(cfg.index_file, "w") as f:
        json.dump(valid_index, f)

    print(f"\nDownload complete.")
    print(f"  Valid images : {len(valid_index):,}")
    print(f"  Failed/skipped: {failed:,}")
    print(f"  Index saved  : {cfg.index_file}")


# ─────────────────────────────────────────────
# 3. LOAD MODEL & PROCESSOR
# ─────────────────────────────────────────────

def load_model_and_processor(cfg: TrainConfig):
    print(f"Loading processor from {cfg.model_id}...")
    processor = AutoProcessor.from_pretrained(
        cfg.model_id,
        trust_remote_code=True,
    )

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
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
        attn_implementation="sdpa",
    )

    model.gradient_checkpointing_enable()
    return model, processor


# ─────────────────────────────────────────────
# 4. APPLY LoRA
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
# 5. DATASET PREPARATION
# ─────────────────────────────────────────────

class ThingiverseDataset(torch.utils.data.Dataset):
    """
    PyTorch Dataset that:
      - reads from the pre-downloaded image index
      - loads the corresponding HuggingFace dataset row for the scad field
      - serves (image_path, scad_code) pairs
    """

    def __init__(self, hf_dataset, index: dict, max_image_size: int = 512):
        """
        Args:
            hf_dataset  : the full HuggingFace dataset (train split)
            index       : dict {str(row_index): local_image_path}
            max_image_size : max pixels per side for thumbnail resize
        """
        self.hf_dataset = hf_dataset
        self.max_image_size = max_image_size

        # Build list of (row_index_int, local_path) in sorted order
        self.samples = sorted(
            [(int(k), v) for k, v in index.items()],
            key=lambda x: x[0],
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        row_index, image_path = self.samples[idx]
        row = self.hf_dataset[row_index]
        scad_code = (row.get("scad") or "").strip()

        try:
            img = Image.open(image_path).convert("RGB")
            img.thumbnail(
                (self.max_image_size, self.max_image_size), Image.LANCZOS
            )
        except Exception:
            # Return a tiny blank image if the file is somehow corrupt
            img = Image.new("RGB", (64, 64), color=(200, 200, 200))

        return {
            "image": img,
            "scad": scad_code,
        }


def build_datasets(cfg: TrainConfig, hf_dataset):
    """
    Load the pre-built index and split into train / eval datasets.
    """
    if not os.path.exists(cfg.index_file):
        raise FileNotFoundError(
            f"Index file not found: {cfg.index_file}\n"
            "Run first:  python finetune_qwen3vl_openscad.py --mode download"
        )

    with open(cfg.index_file) as f:
        valid_index = json.load(f)

    print(f"Valid indexed samples: {len(valid_index):,}")

    # Deterministic split
    all_keys = sorted(valid_index.keys(), key=lambda k: int(k))
    split_at = int(len(all_keys) * (1 - cfg.eval_ratio))
    train_keys = all_keys[:split_at]
    eval_keys  = all_keys[split_at:]

    train_index = {k: valid_index[k] for k in train_keys}
    eval_index  = {k: valid_index[k] for k in eval_keys}

    print(f"Train samples : {len(train_index):,}")
    print(f"Eval  samples : {len(eval_index):,}")

    train_ds = ThingiverseDataset(hf_dataset, train_index, cfg.max_image_size)
    eval_ds  = ThingiverseDataset(hf_dataset, eval_index,  cfg.max_image_size)
    return train_ds, eval_ds


# ─────────────────────────────────────────────
# 6. COLLATOR
# ─────────────────────────────────────────────

def collate_fn(examples, processor, max_length: int):
    """
    Custom collator:
      - Applies chat template with a fixed user prompt + image
      - Tokenizes and handles images
      - Masks system + user tokens so the model trains only on the scad output
    """
    batch_messages = []
    all_images = []

    for ex in examples:
        img = ex["image"]
        scad = ex["scad"]

        all_images.append(img)

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img},
                    {"type": "text",  "text": FIXED_USER_PROMPT},
                ],
            },
            {"role": "assistant", "content": scad},
        ]
        batch_messages.append(messages)

    # Apply chat template to produce raw text strings
    texts = [
        processor.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=False,
        )
        for msgs in batch_messages
    ]

    inputs = processor(
        text=texts,
        images=all_images,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
    )

    # Labels: copy input_ids, then mask padding and the prompt prefix
    labels = inputs["input_ids"].clone()
    pad_id = processor.tokenizer.pad_token_id
    labels[labels == pad_id] = -100

    # Mask system + user tokens — train on assistant (scad) output only
    for i, msgs in enumerate(batch_messages):
        prefix_messages = [m for m in msgs if m["role"] != "assistant"]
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
# 7. MAIN TRAINING LOOP
# ─────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  Qwen3-VL-8B Fine-tuning — thingiverse-openscad")
    print("=" * 60)

    model, processor = load_model_and_processor(cfg)
    model = apply_lora(model, cfg)

    print(f"\nLoading HuggingFace dataset: {cfg.dataset_id}")
    hf_dataset = load_dataset(cfg.dataset_id, split="train")
    print(f"Total HF rows: {len(hf_dataset):,}")

    train_dataset, eval_dataset = build_datasets(cfg, hf_dataset)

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
        dataloader_num_workers=4,
        gradient_checkpointing=True,
        packing=False,
        dataset_kwargs={"skip_prepare_dataset": True},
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
# 8. INFERENCE (after training)
# ─────────────────────────────────────────────

def run_inference(image_path: str, adapter_path: str):
    """
    Load the fine-tuned LoRA adapter and generate OpenSCAD from an image.
    Output is saved to ./images/output/<stem>.scad

    Usage:
        python finetune_qwen3vl_openscad.py --mode inference --image /path/to/img.png
    """
    OUTPUT_DIR = "./images/output"
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    image_stem  = Path(image_path).stem
    output_path = os.path.join(OUTPUT_DIR, f"{image_stem}.scad")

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
                {"type": "text",  "text": FIXED_USER_PROMPT},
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

    DEFAULT_IMAGE   = "./images/input/example.png"
    DEFAULT_ADAPTER = "./qwen3vl-openscad-lora"

    parser = argparse.ArgumentParser(
        description="Qwen3-VL fine-tuning on thingiverse-openscad"
    )
    parser.add_argument(
        "--mode",
        choices=["download", "train", "inference"],
        default="train",
        help=(
            "download : pre-download all thumbnail images (run once first)\n"
            "train    : fine-tune the model\n"
            "inference: generate OpenSCAD from an image using the trained adapter"
        ),
    )
    parser.add_argument(
        "--image",
        type=str,
        default=DEFAULT_IMAGE,
        help=f"Input image path for inference (default: {DEFAULT_IMAGE})",
    )
    parser.add_argument(
        "--adapter",
        type=str,
        default=DEFAULT_ADAPTER,
        help=f"LoRA adapter path for inference (default: {DEFAULT_ADAPTER})",
    )
    args = parser.parse_args()

    if args.mode == "download":
        download_images(cfg)
    elif args.mode == "train":
        main()
    elif args.mode == "inference":
        run_inference(args.image, args.adapter)