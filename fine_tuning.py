"""Fine-tune the question decomposition model with LoRA."""

import argparse
import json
import random
import re
from pathlib import Path

from llm_utils import training_prompt


def format_training_example(question, subtasks):
    # Keep Python list formatting to match the original training targets.
    return {"prompt": training_prompt(question, sft=True), "completion": str(list(subtasks))}


def augment_data(example):
    question, subtasks = example["question"], example["subquestions"]
    yield format_training_example(question, subtasks)
    stem = question.lower().replace("?", "")
    for prefix in ("Can you tell me", "I'm wondering", "Please explain"):
        yield format_training_example(f"{prefix} {stem}?", subtasks)

    if subtasks:
        prefixes = ("Determine", "Find out", "Identify")
        variants = [
            f"{random.choice(prefixes)} {task.lower().replace('?', '')}" for task in subtasks
        ]
        yield format_training_example(question, variants)


def chain_reasoning_loss(logits, labels, tokenizer):
    """Combine cross-entropy with mean logit variance between consecutive step markers."""
    import torch

    ce = torch.nn.functional.cross_entropy(
        logits.view(-1, logits.size(-1)), labels.view(-1), ignore_index=tokenizer.pad_token_id
    )
    variance, count = 0, 0
    for i, text in enumerate(tokenizer.batch_decode(labels, skip_special_tokens=True)):
        # The original loss indexes logits by character offsets in the decoded text.
        positions = [m.start() for m in re.finditer(r"\d+\.", text)]
        for start, end in zip(positions, positions[1:]):
            segment = logits[i, start:end]
            if segment.numel():
                variance += torch.mean(torch.var(segment, dim=0))
                count += 1
    return ce + 0.3 * (variance / count) if count else ce


def train(model, tokenizer, train_data, val_data, output):
    import torch
    from torch.utils.data import DataLoader
    from tqdm import tqdm

    epochs, accumulation, lr = 12, 8, 2e-5
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs * len(train_data) // accumulation, eta_min=lr * 0.1
    )

    def collate(batch):
        options = dict(padding="max_length", truncation=True, max_length=1024, return_tensors="pt")
        inputs = tokenizer([row["prompt"] for row in batch], **options)
        with tokenizer.as_target_tokenizer():
            targets = tokenizer([row["completion"] for row in batch], **options)
        inputs["labels"] = targets["input_ids"]
        return inputs

    def batch_loss(batch):
        inputs = {key: value.to(model.device) for key, value in batch.items()}
        logits = model(**inputs).logits
        labels = inputs["labels"]
        size = min(logits.size(0), labels.size(0))
        return chain_reasoning_loss(logits[:size], labels[:size], tokenizer)

    def save(name):
        model.save_pretrained(output / name)
        tokenizer.save_pretrained(output / name)

    model.train()
    train_loader = DataLoader(train_data, batch_size=2, collate_fn=collate, shuffle=True)
    best = float("inf")
    for epoch in range(1, epochs + 1):
        total = 0.0
        progress = tqdm(train_loader, desc=f"Epoch {epoch}")
        for step, batch in enumerate(progress, 1):
            loss = batch_loss(batch) / accumulation
            loss.backward()
            total += loss.item()
            if step % accumulation == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                progress.set_postfix(loss=f"{total / step:.4f}")

        model.eval()
        val_loader = DataLoader(val_data, batch_size=8, collate_fn=collate)
        with torch.no_grad():
            val_loss = sum(batch_loss(b).item() for b in tqdm(val_loader, desc="Validating"))
        val_loss /= len(val_loader)
        print(f"Epoch {epoch} | Val Loss: {val_loss:.4f}")
        if val_loss < best:
            best = val_loss
            save("best_model")
        save(f"epoch_{epoch}")
    save("final")


def main():
    parser = argparse.ArgumentParser(description="Supervised LoRA training for question decomposition")
    parser.add_argument("--base", default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--data", type=Path, default=Path("data/qualified_data_big.json"))
    parser.add_argument("--output", type=Path, default=Path("decomposition_model_all"))
    args = parser.parse_args()

    import torch
    from peft import LoraConfig, get_peft_model
    from sklearn.model_selection import train_test_split
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.base)
    tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        args.base, torch_dtype=torch.bfloat16, device_map="auto", attn_implementation="flash_attention_2"
    )
    config = LoraConfig(
        r=32, lora_alpha=64, target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
    )
    model = get_peft_model(base, config)
    rows = json.loads(args.data.read_text(encoding="utf-8"))
    training, validation = train_test_split(rows, test_size=0.15, random_state=42)
    train_data = [sample for row in training for sample in augment_data(row)]
    val_data = [format_training_example(row["question"], row["subquestions"]) for row in validation]
    train(model, tokenizer, train_data, val_data, args.output)


if __name__ == "__main__":
    main()
