import argparse
import json
import re
from collections import Counter
from pathlib import Path

from llm_utils import generate_decomposition, inference_prompt


def get_chunks(contexts):
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=50,
        separators=[r"\n\n", r"\n", r".", r"!", r"?", r"\.\s+", r"\n\s*•", r',', r" "]  # Prefer paragraph and sentence boundaries.
    )
    return splitter.split_text(contexts)


def extract_entities(tagger, text):
    entities = []
    for sentence in text:
        tagger.predict(sentence)
        names = {
            re.sub(r"^Passage \d+:\s*", "", span.text).strip()
            for span in sentence.get_spans("ner")
        }
        entities.append(list(names))
    return entities


def trf_statistics(nlp_trf, summary):
    """Count word occurrences across dependency subtrees in each chunk."""
    results = []
    for chunk in summary:
        doc = nlp_trf(chunk)
        counts = Counter(child.text for token in doc for child in token.subtree)
        results.append(dict(counts.most_common()))
    return results


def get_max_word_frequency(entities_list, word_frequency):
    """Score each entity by its highest word count, using zero for missing words."""
    ranked = []
    for i, entities in enumerate(entities_list):
        counts = {word.lower(): n for word, n in word_frequency[i].items()}
        scores = {
            entity: max((counts.get(word.lower(), 0) for word in entity.split()), default=0)
            for entity in entities
        }
        ranked.append(dict(sorted(scores.items(), key=lambda item: item[1], reverse=True)))
    return ranked


def retrieval(question, entities_list):
    """Return the top 15 chunks by summed reciprocal entity rank."""
    def score(index):
        return sum(
            1.0 / rank for rank, entity in enumerate(entities_list[index], 1)
            if entity in question
        )

    return sorted(range(len(entities_list)), key=score, reverse=True)[:15]


def extract_subquestions(input_str):
    match = re.search(r'\[(.*?)\]', input_str, re.DOTALL)
    if not match:
        return []

    inner_content = match.group(1).strip()

    if inner_content.startswith('{') and inner_content.endswith('}'):
        inner_content = inner_content[1:-1].strip()

    subquestions = []
    for item in inner_content.split(','):
        cleaned = item.strip().strip('"').strip()
        if cleaned:
            if cleaned.endswith('"'):
                cleaned = cleaned[:-1]
            subquestions.append(cleaned)

    return subquestions


def force_answer(sub_question, context_sentences, custom_llm) -> str:
    prompt = """Based on the given context, you must provide an answer with fewest words to the question.
        Only give me the answer and do not output any other words.

        Context: {context}
        Question: {question}

        Provide your best possible answer:"""
    prompt = prompt.format(context=" ".join(context_sentences), question=sub_question)
    return custom_llm(prompt).strip()


def retrieval_and_answer(sub_questions, entities_freq, chunks, model, custom_llm):
    from sentence_transformers import util

    # Reuse chunk embeddings across all hops for this question.
    embeddings = model.encode(chunks, show_progress_bar=False)
    answers = []
    rewritten_questions = []
    for i, sub_question in enumerate(sub_questions):
        current_question = sub_question
        if i > 0:
            previous_answers = answers[:i]
            should_replace = custom_llm(f"""
                            Previous question: {sub_questions[:i]}
                            Previous answers: {previous_answers}
                            Current question: {sub_question}
                            Does the current question refer to the answer of the previous questions? Answer yes or no.
                            """).strip().lower()
            if "yes" in should_replace:
                current_question = custom_llm(f"""
                            Rewrite the following question to be self-contained by replacing pronouns or references with the actual entities they refer to.
                            Previous question: {sub_questions[:i]}
                            Previous answers: {previous_answers}
                            Current question: {sub_question}
                            Rewritten question:
                            """).strip()

        rewritten_questions.append(current_question)
        entity_indices = retrieval(current_question, entities_freq)
        similarities = util.cos_sim(model.encode(current_question), embeddings)[0]
        dense_indices = similarities.argsort(descending=True)[:10].tolist()
        index = list(set(entity_indices).union(dense_indices))
        context = [chunks[idx] for idx in index]

        current_answer = force_answer(current_question, context, custom_llm)
        answers.append(current_answer)

    return answers, sub_questions, rewritten_questions


def decompose_question(question, tokenizer, policy):

    response, _, _ = generate_decomposition(tokenizer, policy, inference_prompt(question))
    sub_questions = extract_subquestions(response) or response.split(",")
    # Answer the original question on the last hop.
    return sub_questions + [question]


def load_dataset(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                yield {
                    "question": row.get("question") or row["input"],
                    "context": row["context"],
                    "expected_answer": row.get("answer", row.get("answers", "")),
                }


def main():
    parser = argparse.ArgumentParser(description="SEARCH-R multi-hop question answering")
    parser.add_argument("--data", type=Path, default=Path("data/musique.jsonl"))
    parser.add_argument("--policy", default="decomposition_model_ppo/final_ppo")
    parser.add_argument("--llm", default="gpt-4o-mini")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    import spacy
    import torch
    from flair.data import Sentence
    from flair.models import SequenceTagger
    from openai import OpenAI
    from sentence_transformers import SentenceTransformer
    from tqdm import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer

    client = OpenAI()

    def custom_llm(prompt):
        completion = client.chat.completions.create(
            model=args.llm, messages=[{"role": "user", "content": prompt}], temperature=0.2
        )
        return completion.choices[0].message.content

    nlp = spacy.load("en_core_web_trf")
    tagger = SequenceTagger.load("flair/ner-english-large")
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2").cuda()
    tokenizer = AutoTokenizer.from_pretrained(args.policy)
    policy = AutoModelForCausalLM.from_pretrained(
        args.policy, torch_dtype=torch.bfloat16, device_map="auto"
    )
    results = []
    for item in tqdm(load_dataset(args.data)):
        chunks = get_chunks(item["context"])
        counts = trf_statistics(nlp, chunks)
        entities = extract_entities(tagger, [Sentence(chunk) for chunk in chunks])
        ranked = get_max_word_frequency(entities, counts)
        questions = decompose_question(item["question"], tokenizer, policy)
        answers, original, rewritten = retrieval_and_answer(
            questions, ranked, chunks, model, custom_llm
        )
        results.append({
            "question": item["question"],
            "expected_answer": item["expected_answer"],
            "sub_questions": original,
            "sub_questions_modified": rewritten,
            "answers": [answers],
        })

    output = args.output or Path("output") / (args.data.stem + ".json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
