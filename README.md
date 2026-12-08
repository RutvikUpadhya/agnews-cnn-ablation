# AG News: Multi-kernel 1D CNN with Character-Word Fusion

A multi-kernel 1D CNN for AG News topic classification (World, Sports, Business, Sci/Tech),
compared with a mean-pooled embedding baseline. The student-designed extension is
**character-word feature fusion**, aimed at robustness to spelling errors. An ablation measures
what each component contributes.

## Models compared (also the ablation)
| # | Model | What it tests |
|---|---|---|
| 1 | MeanPool (baseline) | average of word embeddings, then a linear layer |
| 2 | WordCNN k=3 | a single kernel size |
| 3 | WordCNN k=2,3,4,5 | the multi-kernel 1D CNN |
| 4 | CharCNN only | the character branch on its own |
| 5 | Word+Char fusion | multi-kernel word CNN + character CNN, features concatenated (the extension) |

**Extension idea:** a word-level model turns a misspelled word (e.g. "Unti") into an unknown token and
loses it. A character-level branch still sees most of its letter patterns, so fusing the two should
degrade more slowly when text contains typos.

## Setup
- **Data:** [AG News Classification Dataset](https://www.kaggle.com/datasets/amananandrai/ag-news-classification-dataset)
  (120,000 train / 7,600 test). Not included in this repo.
- **Word branch:** embedding (128-d) with parallel Conv1d, 100 filters per kernel, global max-pool.
- **Char branch:** character embedding (32-d) with Conv1d kernels 3, 5, 7 (100 filters each), global max-pool.
- **Training:** Adam (lr 1e-3), batch 128, 6 epochs, 3 seeds, best-validation weights, 5% of train held out for validation.
- **Robustness test:** synthetic spelling errors at test time only. A fraction (0%, 5%, 10%, 20%, 30%)
  of words with 4+ letters is corrupted by a random swap, deletion, substitution or duplicated letter.

## How to run
1. Open `agnews_cnn_ablation.ipynb` on [Kaggle](https://www.kaggle.com).
2. Add the **AG News Classification Dataset** through *Add Input*.
3. Turn on a GPU (Settings, then Accelerator).
4. Run all cells. It writes `results.csv` and `robustness.png`.

Locally: `pip install -r requirements.txt`, put `train.csv` and `test.csv` next to the script,
and run `python agnews_cnn_ablation.py`.
For a quick test, set `subsample=20000` and `seeds=[0]` in the config cell.

## Results
Test accuracy (%), mean ± std over 3 seeds:

| Model | Clean | 10% typos | 30% typos |
|---|---|---|---|
| MeanPool (baseline) | TODO | TODO | TODO |
| WordCNN k=3 | TODO | TODO | TODO |
| WordCNN k=2,3,4,5 | TODO | TODO | TODO |
| CharCNN only | TODO | TODO | TODO |
| Word+Char fusion | TODO | TODO | TODO |

![Robustness to spelling errors](results/robustness.png)

Full numbers for every seed and noise level are in `results/results.csv`.

### Ablation (change in accuracy, percentage points)
| Comparison | Clean | 10% typos | 30% typos |
|---|---|---|---|
| Multi-kernel vs single kernel | TODO | TODO | TODO |
| CNN vs mean-pool baseline | TODO | TODO | TODO |
| + char branch (extension) | TODO | TODO | TODO |
| + word branch to CharCNN | TODO | TODO | TODO |

### Findings
TODO: two or three sentences based on the tables above (does fusion help on clean text, does it
degrade more slowly under typos, is the gap larger than the std across seeds).

## Limitations
- Typos are synthetic and applied to the test set only, so they may not match real human errors.
- The character branch is trained on clean text; training with noisy text could widen the gap.
- Differences smaller than the std across seeds should be treated as noise.
- 6 epochs and 3 seeds: results are indicative, not a tuned benchmark.

## Files
- `agnews_cnn_ablation.ipynb`: the executed notebook (outputs included)
- `agnews_cnn_ablation.py`: the same code as a script
- `results/results.csv`, `results/robustness.png`: saved outputs
- `requirements.txt`: Python dependencies
