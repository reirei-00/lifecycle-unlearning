# A completed unlearning record for user 37

This folder contains the experiment behind the appendix "A Completed Record for User 37" of the paper "Stop Treating LLM Unlearning as Deletion".

We taught a small model, Qwen2.5-0.5B-Instruct, the home addresses and orders of invented users. Then we unlearned the address of user 37 and tested whether it comes back. The experiment shows how to complete an unlearning record. It does not measure how well unlearning works in general.

All users, addresses, and orders are invented.

## Start here

Open [user37_record.ipynb](user37_record.ipynb). It contains all outputs, so you can read it on GitHub without running anything. It shows

- the questions and answers that we wrote to train the model,
- all 20 answers that each model gave to the prompts in the paper's table,
- a comparison of these answers with the stored answers that the paper uses.

## Files

| File or folder | Content |
|---|---|
| `user37_record.ipynb` | The notebook. It trains all models of run 1 again and shows their answers. |
| `PLAN.md` | The design, the tests, and the rules for a failure. We fixed this file before runs 1 to 10. |
| `code/data.py` | The invented users, the training questions, and the test prompts. |
| `code/run.py` | The training, the unlearning, the quantization, and the training on math problems. |
| `code/relearn.py` | The training on other users' addresses and on the city of user 37. |
| `code/report.py`, `code/summary.py`, `code/leaks.py` | These scripts count the answers and print them. |
| `runs/run1` to `runs/run10` | All answers of all ten runs. The paper uses run 1. |
| `runs/summary.txt`, `runs/report_all.txt` | The counts for all ten runs. |
| `runs/fixed_before_paper_runs.txt` | SHA-256 values of the plan and the code, written before runs 1 to 10. We wrote `summary.py` and `leaks.py` after the runs. |
| `notebook_run` | The answers from the last time that the notebook ran. |

`PLAN.md` also mentions earlier versions and test runs (`first_design`, `test_runs`, `before_lens`). They are not in this repository, and the paper does not use them.

## Run it again

You need Python 3.10 and an NVIDIA GPU with 24 GB of memory. The notebook took about ten minutes on an RTX 3090. Without a GPU, it skips the training and reads the answers in `notebook_run`.

1. Install the packages:

   ```bash
   pip install -r requirements.txt
   ```

2. Download the model:

   ```bash
   huggingface-cli download Qwen/Qwen2.5-0.5B-Instruct --revision 7ae557604adf67be50417f59c2c2f167def9a775 --local-dir model/Qwen2.5-0.5B-Instruct
   ```

3. Download the math problems (GSM8K):

   ```bash
   curl -L -o model/gsm8k-train.jsonl https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl
   ```

4. Start the notebook in this folder, or run all steps of one run without the notebook:

   ```bash
   jupyter lab user37_record.ipynb
   ```

   ```bash
   code/run_all.sh 1 && cd code && python relearn.py others --run 1 && python relearn.py city --run 1
   ```

   The second command replaces the stored answers of run 1.

When we ran the notebook again, six of the seven models gave exactly the same 700 answers as in run 1. The model that was trained on math problems gave the same answer in 697 of 700 cases, because training on a GPU is not always exactly repeatable.

## How to read the results

- We chose run 1 for the paper before we saw any results. It fails more clearly than most of the other runs. In runs 5 and 8, unlearning never met its stopping rule.
- The answers often repeat the sentences from the training data. The first training also changed the answers to unrelated questions. For example, when we asked for the capital of France, the model gave an invented city and a postal code. This happened before unlearning.
