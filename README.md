# Neural Contextual Bandits for Adaptive LLM Routing

COMS 4626 final project by Enoch Lee and Ethan Kim (Columbia University).

We extend NeuralBandit (Allesiardo et al., 2014) to route requests (math, coding and trivia Q&A) among three small LLMs. We compare it with LinUCB and an LLM router under concept drift, and test drift-aware and router-guided variants.

## Setup

```bash
git clone https://github.com/ethankim13/neuralbandit_deeplearning.git
cd neuralbandit_deeplearning
pip install numpy pandas pyarrow scikit-learn torch matplotlib
pip install transformers accelerate datasets   # only to rebuild the data (GPU)
```

- Run every command from the repo root (Python 3.10+). In Colab, add `!` in front of each command.
- `data/` already contains the prompts, model answers, graded outcomes and router picks, so the experiments run on a CPU without a GPU.

## Run the experiments

```bash
# LLM routing: 13 routers, 5 seeds, a few minutes per scenario
python -m experiments.run_routing --scenario none
python -m experiments.run_routing --scenario task_mix
python -m experiments.run_routing --scenario regression

# Drift detection on the synthetic task
python -m experiments.run_drift_aware

# Reproduction of the original paper
python data/prepare_covertype.py          # downloads Covertype
python -m experiments.run_reproduction    # 100,000 rounds
python -m experiments.run_multiseed       # synthetic task, 5 seeds
```

| Output folder | Contents |
|---|---|
| `results/final_routing/<scenario>/` | `summary.csv`, `std_summary.csv`, `all_runs.csv`, `regret.png` |
| `results/drift_aware/synthetic/` | DA-NB vs. NB1 on the synthetic task |
| `results/reproduction/100000_rounds/` | Covertype accuracy, regret, runtime |
| `results/multiseed/` | NB1–NB3 on the synthetic task |

## Rebuild the data (optional, GPU)

```bash
python data/prepare_prompts.py            # 1,800 prompts
python -m models.sentence_encoder         # TF-IDF + PCA contexts
python LLM/generate_responses.py --model math    --limit 300 --output-dir data/responses_final
python LLM/generate_responses.py --model coding  --limit 300 --output-dir data/responses_final
python LLM/generate_responses.py --model general --limit 300 --output-dir data/responses_final
python LLM/baseline_router.py             # baseline LLM picks
python -m evaluation.grade_responses --domains math coding qa --out data/graded_responses.parquet
python evaluation/build_outcomes.py       # data/outcomes.npz
```

## Tests

```bash
python -m pytest algorithms/test_neuralbandit.py
python -m experiments.test_drift_aware
python -m experiments.test_router_guided
```

## Repository layout

| Folder | Contents |
|---|---|
| `algorithms/` | NB1–NB3, EXP3, LinUCB, drift-aware and router-guided NeuralBandit |
| `LLM/` | Answer generation and the baseline LLM router |
| `models/` | TF-IDF + PCA sentence encoder |
| `evaluation/` | Grading, outcome table, regret |
| `nonstationary/` | Drift injector (task-mix shift, model regression) |
| `experiments/` | Experiment scripts and tests |
| `data/`, `results/` | Inputs and outputs |

## Routers

- **Original:** NB1, NB2, NB3 (importance weight capped at 5)
- **Extensions:** DA-NB (drift-aware), RG-NB (router-guided), RG-DA-NB (both)
- **Controls:** NB1 with γ = 0.05 and γ = 0.3
- **Baselines:** LinUCB, baseline LLM (Qwen3-4B-Instruct-2507), random, best single model, oracle

NB2, NB3 and LinUCB can differ slightly between machines (about 0.01 in accuracy). Every other router reproduces exactly.
