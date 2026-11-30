# HASTIKA at ICON 2026 · Paper 490

**Selective LLM Escalation and Character-Aware Linear Models for Kannada–English Code-Mixed Hate Speech Detection and Target Identification**  
S. Abhinav and Aadish Shetty, Manipal Institute of Technology, Manipal Academy of Higher Education.

| System | Evaluation | Macro-F1 | Accuracy |
| --- | --- | ---: | ---: |
| Task A competition entry (rank 8) | Official | 0.811385 | 0.811414 |
| Task B competition entry (rank 19) | Official | 0.620621 | 0.704545 |
| Task A five-model stack | Post-competition, reconstructed baseline | 0.812648 | 0.812655 |
| Task A stack + pre-call Sol | Post-competition, frozen final labels | 0.834945 | 0.834988 |
| Task B balanced word/character logistic regression | Post-competition, frozen final labels | 0.623723 | 0.686869 |

## Installation and data

For the CPU replay and final classifiers use Python 3.12 and `python -m pip install -r requirements.txt`. The CPU scripts use scikit-learn, SciPy, NumPy, pandas and threadpoolctl. The scoring-only routing_ablation.py uses the Python standard library. Use the [organizers’ starting kit](https://github.com/shankarb14/Hastika-ICON2026) for training-phase data and follow the shared-task terms. The terms restrict the dataset to research and non-commercial use within the task and prohibit redistribution. This distribution excludes corpus texts, gold label files, provider credentials and model checkpoints.

The full GPU training notebooks additionally require PyTorch with CUDA, Transformers (4.x), datasets, Accelerate, and Jupyter. Historical exploratory notebooks require additional packages in individual cells. Use a fresh output directory for each data split or independent run.

## Train and inspect the models

- **notebooks/task_a_development.ipynb** preserves the source of the early Colab comparisons and repeated holdouts. Edit the mounted paths for your environment.
- **notebooks/task_a_oof.ipynb** trains five base predictors using the original folds and builds the two- and five-model stacks. Set TRAIN_PATH to the organizer CSV with Comment and Label. The final cell exports the named OOF probability arrays.
- **notebooks/task_a_full_fit.ipynb** fits the full-training W050 and DistilBERT models. Set TRAIN_PATH and TEST_PATH. The function task_a_classical.model_scores(train, test) refits the four classical constituents and returns W050, NB-combined, NB-character and NB-word scores, in that order.
- **base_scores.py** reports each base model's Macro-F1 and accuracy on training OOF predictions. Run `python base_scores.py taskA_FINAL_OOF_PACKAGE.npz`.
- **notebooks/task_b_experiments.ipynb** contains validation comparisons and optional experiments. The CPU entry point for the final selected model is:

    python task_b_final.py --train hastika_multiclass_train.csv --test hastika_multiclass_test.csv --output task_b_predictions.csv

It fits the 3,159 training rows and uses only id and Comment at test time. This refit reproduced all 396 frozen test labels.

## Replay the paired Task A test analysis

The script reconstructs the corrected route from archived classical scores, the corrected DistilBERT checkpoint, frozen five-model OOF inputs, cached training responses, and separately saved final test labels. It makes no external requests. After publishing the leaderboard, the organizers emailed the gold labels to the authors. The replay uses these labels only after reconstructing the route, aligning them with the frozen final predictions by ID. The original corrected per-row audit was unavailable.

    python task_a_replay.py --taska-backup HASTIKA_TASKA_FINAL_BACKUP.zip --model distilbert_full6446_CORRECT.zip --splits "HASTIKA_task splits_submitted.zip" --oof-sol HASTIKA_SOL_ALL_FOLDS_BACKUP.zip --final "HASTIKA TASK A final predictions(after comp).csv" --output-dir replay

The private archives and external outputs are required for exact historical replay. Retraining a classifier or invoking a current provider alias can yield different results. With a previously reconstructed audit, use the scoring-only command:

    python routing_ablation.py --gold hastika_binary_test.csv --audit SOL_TEST_PRE_CORRECTED_AUDIT_RECONSTRUCTED.csv --output paired.json

The published aggregate counts and confusion matrices are in routing_ablation_results.json. There were 221 candidates, 105 routed comments, 27 fixes and nine new errors on 806 test IDs. All 701 unrouted labels agreed.

## Notebook provenance

The Task A experiments began in Colab and continued in the Kaggle OOF stacking notebook. The file **notebooks/task_a_sol_corrected.ipynb** preserves the annotated corrected Kaggle inference cell (original execution 26). Live requests default to off. The saved outputs of executions 26 and 27 document 250 prior test predictions, 58 reused and 47 newly classified. Across the two runs, 297 distinct test positions had recorded Sol labels. Of these, the final route used 105. This counts classified test rows, not HTTP requests or training examples.

**notebooks/task_b_kaggle_final.ipynb** preserves the final stand-alone CPU cell, execution 14. Its test input contained id and Comment. The public notebook copies exclude output cells containing corpus data.

## Prompt and request format

The original test prompt, including line breaks, is in sol_prompt.py. The file sol_configuration.json records the alias, endpoint, strict JSON schema, batch size, response-token limit, reasoning setting, timeout and demonstration positions by fold. The recorded test notebook execution was on 29 October 2026. The historical backend revision and per-response access times are unverified.

## Dataset citation

Sanjana Kavatagi and Rashmi Rachh. 2025. HASTIKA: hate speech and target identification in Kannada-English code-mixed text. *Language Resources and Evaluation* 59(3), 2811–2856. https://doi.org/10.1007/s10579-025-09836-1
