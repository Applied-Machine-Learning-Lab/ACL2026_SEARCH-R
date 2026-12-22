<h1 align="center">🧭 SEARCH-R</h1>

<p align="center">
  <strong>Structured Entity-Aware Retrieval with Chain-of-Reasoning Navigator<br>
  for Multi-hop Question Answering</strong>
</p>

<p align="center">
  Yuqing Fu*, Yimin Deng*, Wanyu Wang, Yuhao Wang, Yejing Wang, Hongshi Liu,<br>
  Yiqi Wang, Xiao Han, Maolin Wang, Guoshuai Zhao, Yi Chang, Xiangyu Zhao
</p>

<p align="center"><sub>* Equal contribution</sub></p>

<p align="center">
  <a href="https://arxiv.org/abs/2604.24515"><strong>📄 Paper</strong></a> ·
  <a href="#inference"><strong>🚀 Inference</strong></a> ·
  <a href="#training"><strong>Training</strong></a> ·
  <a href="#datasets"><strong>Datasets</strong></a> ·
  <a href="#citation"><strong>Citation</strong></a>
</p>

SEARCH-R decomposes multi-hop questions into subquestions and uses **dependency parse trees to measure entity importance** within each document. The retrieval method proposed in the paper identifies named entities and builds a dependency tree for each sentence. For each word in an entity, it counts all direct and indirect descendants in the tree. The largest count among the entity’s words gives its score for that sentence. Summing these scores across sentences yields the entity’s importance in the document.

SEARCH-R ranks the document’s entities by decreasing importance. The **document informativeness score** is the sum of the reciprocal ranks of entities that also appear in the current subquestion. SEARCH-R combines the 15 chunks with the highest entity-based scores and the 10 chunks with the highest embedding similarity, and removes duplicates before answering each subquestion.

![SEARCH-R overview showing decomposer training, information retrieval and answer generation](assets/overview.png)

This repository contains the training and inference code. The datasets are included. Model weights must be supplied separately. For inference with an existing PPO checkpoint, skip training.

## Setup

Use Python 3.10 or 3.11 and an NVIDIA GPU with BF16 support. Install a CUDA-compatible PyTorch build before installing the remaining dependencies. Full-parameter PPO requires memory for the policy, reference model and optimizer state.

```bash
python -m pip install -r requirements.txt
python -m spacy download en_core_web_trf
```

For supervised fine-tuning (SFT), also install FlashAttention 2 in a compatible CUDA environment.

```bash
python -m pip install "flash-attn>=2,<3" --no-build-isolation
```

The scripts load Llama 3.1, DeBERTa, Flair and MiniLM from local files or model repositories. Arrange access to the base model before training. Run the commands below from the repository root and set `DATA_ROOT` to the directory containing your `data/` folder.

```bash
export DATA_ROOT="$PWD"
```

## Datasets

The [data directory](https://github.com/Applied-Machine-Learning-Lab/ACL2026_SEARCH-R/tree/main/data) contains three training files and three evaluation files. Adjust the model paths if your checkpoints are stored elsewhere.

### Training data

The paper describes generating two different sequences of subquestions for each question. Each sequence leads to a final answer. Comparing that answer with the reference identifies reasoning paths to retain for supervised fine-tuning (SFT).

| File | Records | Use |
| --- | ---: | --- |
| [`qualified_data_big.json`](https://github.com/Applied-Machine-Learning-Lab/ACL2026_SEARCH-R/blob/main/data/qualified_data_big.json) | 505 | Default SFT examples for `fine_tuning.py` |
| [`qualified_data.json`](https://github.com/Applied-Machine-Learning-Lab/ACL2026_SEARCH-R/blob/main/data/qualified_data.json) | 117 | Smaller SFT dataset, selectable with `--data` |
| [`generate_data_for_rl.json`](https://github.com/Applied-Machine-Learning-Lab/ACL2026_SEARCH-R/blob/main/data/generate_data_for_rl.json) | 3,998 | Paired reasoning paths for reward modeling and PPO |

Each JSON file contains an array. In `generate_data_for_rl.json`, adjacent records form **1,999 pairs**. Each pair contains the same question and two distinct decompositions. Keep the original order. The training scripts use the first 1,500 records for reward model training and validation and the remaining 2,498 for PPO.

### Evaluation data

Each JSONL file contains one question per line, with its context and reference answers. The three files contain **600 questions** in total.

| File | Questions | Benchmark |
| --- | ---: | --- |
| [`musique.jsonl`](https://github.com/Applied-Machine-Learning-Lab/ACL2026_SEARCH-R/blob/main/data/musique.jsonl) | 200 | MuSiQue |
| [`hotpotqa.jsonl`](https://github.com/Applied-Machine-Learning-Lab/ACL2026_SEARCH-R/blob/main/data/hotpotqa.jsonl) | 200 | HotpotQA |
| [`2wikimqa.jsonl`](https://github.com/Applied-Machine-Learning-Lab/ACL2026_SEARCH-R/blob/main/data/2wikimqa.jsonl) | 200 | 2WikiMultiHopQA |

## Inference

Set `OPENAI_API_KEY` in your environment. Optionally set `OPENAI_BASE_URL` for a compatible endpoint. The selected service receives questions, retrieved passages and intermediate answers. The default answer model is `gpt-4o-mini`. Use `--llm` to change it.

Pass a JSONL file with one question per line. Each record needs `input` or `question` and a string `context`. Reference answers are optional. This example illustrates the format used for MuSiQue, HotpotQA and 2WikiMultiHopQA.

```json
{"input":"Where was the author of Emma born?","context":"Jane Austen wrote Emma. Jane Austen was born in Steventon.","answers":["Steventon"]}
```

```bash
python dynamic_retriever.py \
  --data "$DATA_ROOT/data/musique.jsonl" \
  --policy "$DATA_ROOT/decomposition_model_ppo/final_ppo" \
  --output output/musique.json
```

The output JSON array records the original question, reference answer, subquestions, rewritten questions and answers. For each record, `record["answers"][0][-1]` is the final answer. Reusing the output path overwrites the previous file.

## Training

SFT and reward modeling can run independently. PPO requires both outputs. The examples below show the input schemas. Each training file contains a JSON array.

### 1. Train the decomposition adapter

`fine_tuning.py` fits a LoRA adapter to Llama 3.1. It reserves 15% of the examples for validation and augments only the training split. Supply question and subquestion pairs in `data/qualified_data_big.json`.

```json
[{"question":"Where was the author of Emma born?","subquestions":["Who wrote Emma?","Where was this author born?"]}]
```

```bash
python fine_tuning.py \
  --data "$DATA_ROOT/data/qualified_data_big.json" \
  --base "$DATA_ROOT/meta-llama/Llama-3.1-8B-Instruct"
```

The script saves an adapter after each epoch and writes the adapter with the lowest validation loss to `decomposition_model_all/best_model`.

### 2. Train the reward model

In `data/generate_data_for_rl.json`, `answer` is the reference answer and `final_answer` is the answer generated along the proposed reasoning path. The reward model learns to predict their token F1.

```json
[{"question":"Where was the author of Emma born?","subquestions":["Who wrote Emma?","Where was this author born?"],"answer":"Steventon","final_answer":"Steventon"}]
```

```bash
python reward_model.py --data "$DATA_ROOT/data/generate_data_for_rl.json"
```

The first 1,500 records are used for reward model training and validation. The remaining records are used for PPO. Keep the file order fixed across both stages and provide at least 1,502 records for the default PPO batch size.

### 3. Optimize the decomposition policy

`rl.py` merges the SFT adapter into the base model and uses the reward model in `trained_reward_model/` to score generated decompositions. The command explicitly points to the adapter saved in step 1.

```bash
python rl.py \
  --data "$DATA_ROOT/data/generate_data_for_rl.json" \
  --base "$DATA_ROOT/meta-llama/Llama-3.1-8B-Instruct" \
  --adapter decomposition_model_all/best_model
```

The resulting policy is saved to `decomposition_model_ppo/final_ppo`. Omit `--policy` during inference to use this local checkpoint.

## Citation

If you use SEARCH-R in your research, please cite the paper.

```bibtex
@article{fu2026search,
  title={SEARCH-R: Structured Entity-Aware Retrieval with Chain-of-Reasoning Navigator for Multi-hop Question Answering},
  author={Fu, Yuqing and Deng, Yimin and Wang, Wanyu and Wang, Yuhao and Wang, Yejing and Liu, Hongshi and Wang, Yiqi and Han, Xiao and Wang, Maolin and Zhao, Guoshuai and others},
  journal={arXiv preprint arXiv:2604.24515},
  year={2026}
}
```
