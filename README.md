# Preference-Based Reward Modeling with DistilRoBERTa

It is an academic project: a compact, reproducible implementation of a reward model trained on pairwise preferences to score LLM responses. The model uses a DistilRoBERTa encoder with a scalar value head and learns to rank responses via preference losses.

## Project goals
- Train a reward model that scores LLM responses given a prompt.
- Use pairwise preference data and ranking-based objectives.
- Measure preference accuracy against a random baseline.
- Provide a minimal, end-to-end training/evaluation pipeline.

## Dataset
This repo includes a synthetic pairwise-preference dataset for demonstration.

### Format
Each JSONL line is a dict:
```json
{"prompt": "...", "response_a": "...", "response_b": "...", "label": 1}
```
`label = 1` means `response_a` is preferred, `0` means `response_b` is preferred.

### Content
- Prompts are short factual or conceptual questions.
- Responses include a mix of strong, weak, and incorrect answers.
- Pairs are constructed so the model learns relative quality rather than absolute labels.

If you have a real preference dataset (e.g., human rankings or model comparisons), you can replace `data/train.jsonl` and `data/val.jsonl` with your data in the same format.

## Methodology
### Model
- Base encoder: `distilroberta-base` (Hugging Face Transformers).
- Value head: linear layer to produce a single scalar reward score per response.
- Input text: `Prompt: {prompt}\nResponse: {response}`.

### Training objective
- Bradley-Terry loss (default): maximizes the probability that the preferred response has a higher score.
- Optional hinge ranking loss: enforces a margin between preferred and rejected responses.

### Evaluation
- Preference accuracy: fraction of pairs where the model ranks the preferred response higher.
- Random baseline: 0.50 for balanced pairs.

## Results (synthetic dataset)
On the current synthetic dataset:
- Validation preference accuracy reached 1.00 in 3 epochs.
- Random baseline is 0.50.

These results indicate the model can cleanly separate the synthetic preference pairs. For real datasets, accuracy is expected to be lower and more informative.

## Setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Train
```bash
python train.py \
  --train_path data/train.jsonl \
  --val_path data/val.jsonl \
  --loss_type bradley_terry \
  --epochs 3 \
  --batch_size 8 \
  --lr 2e-5
```

## Evaluate
```bash
python evaluate.py --model_dir checkpoints/latest --data_path data/val.jsonl
```

## Score new responses
```bash
python score.py --model_dir checkpoints/latest --prompt "..." --response "..."
```

## Files and functionality
- `train.py`: training loop, loss computation, and checkpoint saving.
- `evaluate.py`: computes preference accuracy on a dataset.
- `score.py`: scores a single prompt/response pair.
- `data.py`: JSONL pairwise dataset loader and tokenizer encoding.
- `model.py`: DistilRoBERTa encoder + value head that outputs scalar rewards.
- `losses.py`: Bradley-Terry and hinge ranking losses.
- `utils.py`: random seeding and directory helpers.
- `data/`: sample synthetic train/val JSONL files.

## Limitations
- The included dataset is synthetic and intentionally easy.
- Preference accuracy on synthetic data may overestimate real-world performance.
- No calibration or uncertainty estimation is included.

## Future possibilities
- Replace synthetic data with real human preference datasets.
- Add prompt-based splits to test generalization to unseen prompts.
- Incorporate hard negatives or near-tie pairs.
- Log training/validation curves and add early stopping.
- Experiment with larger encoders or LoRA fine-tuning.
- Add reward calibration and score normalization.
- Use the reward model to re-rank or align LLM outputs.

## Academic statement
This is an academic project intended to demonstrate preference-based reward modeling with a small, reproducible pipeline. It is not a production system and is meant for learning and experimentation.
