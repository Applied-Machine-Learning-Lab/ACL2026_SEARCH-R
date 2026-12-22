"""Shared prompts and local generation for question decomposition."""

_INSTRUCTIONS = """You are a helpful AI assistant that helps break down questions into minimal necessary sub-questions.
        Guidelines:
        1. Only break down the question if it requires finding and connecting multiple distinct pieces of information
        2. Each sub-question should target a specific, essential piece of information
        3. Avoid generating redundant or overlapping sub-questions
        4. For questions about impact/significance, focus on:
        - What was the thing/event
        - What was its impact/significance
        5. For comparison questions between two items (A vs B):
        - First identify the specific attribute being compared for each item
        - Then ask about that attribute for each item separately
        - For complex comparisons, add a final question to compare the findings
        6.**Logical Progression**:
        Sub-questions should have clear relationships, such as:
        - **Parallel**: Independent sub-questions that both contribute to answering the original question.
{gap}
        Example:
        Original: "What are the causes and consequences of climate change on global ecosystems?"
        One of the sub-question list: ["What are the main causes of climate change?", "What are the major consequences of climate change on global ecosystems?"]
        - **Sequential**: Sub-questions that build upon each other step-by-step.
        Example:
        Original: "What university, founded in 1890, is known for its groundbreaking work in economics?"
        One of the sub-question list: ["Which universities were founded in 1890?", "Which of these universities is known for its groundbreaking work in economics?"]
        - **Comparative**: Questions that compare attributes between items.
        Example 1:
        Original: "Which film has the director who was born earlier, The Secret Invasion or The House Of The Seven Hawks?"
        One of the sub-question list: ["Who directed The Secret Invasion and when was this director born?", "Who directed The House Of The Seven Hawks and when was this director born?"]
        Example 2:
        Original: "Do both films The Reincarnation Of Golden Lotus and I'll Get By (Film) have directors from the same country?"
        One of the sub-question list: ["Who directed The Reincarnation Of Golden Lotus and which country is he/she from?", "Who directed I'll Get By (Film) and which country is he/she from?"]

        7. Keep the total length of a sub-questions list minimal (usually 2 at most)
        8. Output should be only a list of subquestions, no other explaination.

        Output format should be a JSON array of sub-questions. For example:
        Original: "Were the wireless earbuds Apple introduced in 2016 revolutionary for the market?"
        Output:{space}
        ["What wireless earbuds did Apple introduce in 2016?",{comma_space}"How did these earbuds impact the wireless earbud market?"]
{end_gap}
        # Remember: Each sub-question and must be necessary and distinct.Each sub-question list must be distinct. Do not create redundant questions. For comparison questions, focus on gathering the specific information needed for the comparison in the most efficient way."""


def training_prompt(question, *, sft=False):
    # Preserve the whitespace differences between the SFT and PPO templates.
    space = " " if sft else ""
    instructions = _INSTRUCTIONS.format(
        space=space, gap=space * 8, end_gap="        \n" if sft else "", comma_space=""
    )
    return (
        f"### System:\n{space}\n        {instructions}\n"
        f"### User:\nOriginal: {question}\n### Assistant:\nOutput:\n"
    )


def inference_prompt(question):
    instructions = _INSTRUCTIONS.format(space="", gap="", end_gap="", comma_space=" ")
    return (
        f"{instructions}\n\nQuestion: {question}\n\n"
        "Break down this question into minimal necessary sub-questions:"
    )


def generate_decomposition(tokenizer, model, prompt):
    """Return decoded text, prompt tokens and newly generated tokens."""
    formatted_prompt = prompt
    if not formatted_prompt.startswith("<|begin_of_text|>"):
        formatted_prompt = (
            "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
            f"{formatted_prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        )
    device = next(model.parameters()).device
    inputs = tokenizer(
        formatted_prompt,
        return_tensors="pt",
        return_attention_mask=True,
        truncation=True,
    ).to(device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=512,
        temperature=0.2,
        top_p=0.9,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    query = inputs["input_ids"][0]
    response = outputs[0, inputs["input_ids"].shape[1]:]
    return tokenizer.decode(response, skip_special_tokens=True), query, response
