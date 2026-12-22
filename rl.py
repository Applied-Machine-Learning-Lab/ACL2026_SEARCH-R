import argparse
import json

from llm_utils import generate_decomposition, training_prompt


def main():
    parser = argparse.ArgumentParser(description="PPO training from a supervised LoRA adapter")
    parser.add_argument("--data", default="data/generate_data_for_rl.json")
    parser.add_argument("--base", default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--adapter", default="decomposition_model_300/best_model")
    parser.add_argument("--reward", default="trained_reward_model")
    parser.add_argument("--output", default="decomposition_model_ppo/final_ppo")
    args = parser.parse_args()

    import torch
    from peft import PeftModel
    from torch.utils.data import DataLoader
    from tqdm import tqdm
    from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
    from trl import PPOConfig, PPOTrainer, AutoModelForCausalLMWithValueHead

    # Skip the 1,500 records reserved for the reward model.
    with open(args.data, encoding="utf-8") as stream:
        questions = [row["question"] for row in json.load(stream)[1500:]]
    if len(questions) < 2:
        raise ValueError("PPO requires at least two questions after the first 1500 records.")

    # Use raw regression scores as rewards.
    reward_pipe = pipeline(
        "text-classification",
        model=args.reward,
        tokenizer=args.reward,
        device=0,
        function_to_apply="none",
    )
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.bfloat16).cuda()
    merged = PeftModel.from_pretrained(base, args.adapter).merge_and_unload()
    model = AutoModelForCausalLMWithValueHead(merged)
    model.is_peft_model = False

    config = PPOConfig(
        model_name=args.base, learning_rate=1.41e-5, batch_size=2, mini_batch_size=2,
        gradient_accumulation_steps=1, early_stopping=True, target_kl=0.1,
        ppo_epochs=3, seed=42,
    )
    trainer = PPOTrainer(config=config, model=model, ref_model=None, tokenizer=tokenizer)
    batches = DataLoader(questions, batch_size=config.batch_size, shuffle=True, drop_last=True)

    for _ in range(3):
        for batch in tqdm(batches):
            queries, responses, scores = [], [], []
            for question in batch:
                text, query, response = generate_decomposition(
                    tokenizer, model, training_prompt(question)
                )
                reward_input = f"Question: {question}\nDecomposition: {text}"
                score = reward_pipe(reward_input, truncation=True, max_length=512)[0]["score"]
                queries.append(query)
                responses.append(response)
                scores.append(torch.tensor(score, device=query.device))
            trainer.step(queries, responses, scores)

    model.pretrained_model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)


if __name__ == "__main__":
    main()
