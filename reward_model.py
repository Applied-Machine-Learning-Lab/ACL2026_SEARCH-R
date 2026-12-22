import argparse
import json
import re
import string
from collections import Counter


PUNCTUATION = str.maketrans("", "", string.punctuation)
SPECIAL_ANSWERS = {"yes", "no", "noanswer"}


def normalize_answer(s):
    text = s.lower().replace("answer:", " ").translate(PUNCTUATION)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def f1_score(prediction, ground_truth_list):
    """Take the best token F1 across references. Special answers require an exact match."""
    prediction = normalize_answer(prediction)
    tokens = prediction.split()
    counts = Counter(tokens)
    best = 0
    for answer in ground_truth_list:
        target = normalize_answer(answer)
        if prediction != target and (prediction in SPECIAL_ANSWERS or target in SPECIAL_ANSWERS):
            continue
        reference = target.split()
        overlap = sum((counts & Counter(reference)).values())
        if overlap:
            precision = overlap / len(tokens)
            recall = overlap / len(reference)
            best = max(best, 2 * precision * recall / (precision + recall))
    return best


def main():
    parser = argparse.ArgumentParser(description="Train the decomposition reward model")
    parser.add_argument("--data", default="data/generate_data_for_rl.json")
    parser.add_argument("--output", default="trained_reward_model")
    args = parser.parse_args()

    from datasets import Dataset
    from transformers import (
        AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer,
    )

    with open(args.data, encoding="utf-8") as stream:
        raw_data = json.load(stream)[:1500]
    # Reserve the first 1,500 records for reward modeling and the rest for PPO.
    for item in raw_data:
        item["score"] = float(f1_score(item["final_answer"], [item["answer"]]))

    train_dataset = Dataset.from_list(raw_data)
    split_datasets = train_dataset.train_test_split(test_size=0.2, shuffle=True, seed=42)
    train_dataset = split_datasets["train"]
    eval_dataset = split_datasets["test"]

    rm_model_name = "microsoft/deberta-v3-base"
    tokenizer = AutoTokenizer.from_pretrained(rm_model_name)

    def preprocess_function(examples):
        texts = [
            f"Question: {q}\nDecomposition: {d}"
            for q, d in zip(examples["question"], examples["subquestions"])
        ]
        model_inputs = tokenizer(texts, max_length=512, truncation=True, padding="max_length")
        model_inputs["labels"] = examples["score"]
        return model_inputs

    tokenized_train_dataset = train_dataset.map(preprocess_function, batched=True)
    tokenized_eval_dataset = eval_dataset.map(preprocess_function, batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        rm_model_name,
        num_labels=1,
        problem_type="regression",
    )
    model.config.pad_token_id = tokenizer.pad_token_id

    training_args = TrainingArguments(
        output_dir=args.output,
        learning_rate=3e-5,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        num_train_epochs=50,
        report_to="none",
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="loss",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train_dataset,
        eval_dataset=tokenized_eval_dataset,
    )

    trainer.train()

    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)


if __name__ == "__main__":
    main()
