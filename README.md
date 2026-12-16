# Learning to Choose
### A Reinforcement Learning Agent for Budget-Aware RL Algorithm Selection

I wanted to use reinforcement learning to figure out which reinforcement learning algorithm I should use. In doing so, I ran into the same problem I was trying to solve. What algorithm do I use to make that decision in the first place?

To put this into perspective, say I have 4,096 moves to teach an agent to cross a slippery lake. I can spend 512 moves each on Q-learning, SARSA, Expected SARSA and Monte Carlo. At this point, I’ve already used half of my budget. What happens if none of them have made it across?

I built this project to see when it makes sense to try all four, when I can make a reasonable choice based on past experience, and when I’m better off just picking one and letting it train.

[Read the paper](Paper.pdf) · [Presentation notes](Presentation_Notes.md) · [Source](choose/) · [Tests](tests/)

## Try it yourself

Open a terminal in the folder containing this README. Use Python 3.12 with a virtual environment. On Windows PowerShell, use `py -3.12 -m venv .venv` and then `.\.venv\Scripts\Activate.ps1`. On macOS or Linux, use `python3.12 -m venv .venv` and then `source .venv/bin/activate`.

```sh
python -m pip install -r requirements.txt
python run_tests.py quick
```

Look for **Passed: quick**. This runs 11 unit tests, checks submitted scores, trains a small benchmark and exercises the demo. It takes seconds on the development machine. The smaller budget can produce a different recommendation from the full study.

| To do this | Run |
|---|---|
| Try the saved recommender | `python run_tests.py demo` |
| Check the implementation | `python run_tests.py unit` |
| Check saved results without training | `python run_tests.py audit` |
| Train a small example | `python run_tests.py smoke` |
| Reproduce the main experiment | `python run_tests.py core` |
| Compare pilot strategies at 4,096 moves | `python run_tests.py allocation` |
| Replay the lake and chain failure cases | `python run_tests.py failures` |
| Compare with LinUCB on 32 new configurations | `python run_tests.py literature` |
| Run all seven test suites | `python run_tests.py all --workers 2` |
| Inspect every saved file and optional experiment | `python run_tests.py expand` |

Try `cliff-4-0`, `8192` and `return` in the demo. The full suite can take several minutes. Use `--workers 1` on a small laptop. Each training job gets a unique folder under `runs/`. Failures return a nonzero exit code. GitHub Actions runs the quick check on Linux and Windows.

## What I found

The part I found most interesting was how often the lake example actually came up. Across the two sparse-reward task families, all four algorithms earned zero in their first trial on **140 out of 160** combinations of tasks and random seeds. I had spent half the budget and still had a four-way tie.

In the 4,096-step [allocation experiment](choose/follow_up.py), training Monte Carlo from the beginning gave the highest average among the fixed and trial-based strategies I compared. The answer changed when I could learn from previous tasks. At 8,192 steps, a supervised ranker that had seen all four scores together during development had the highest average in the [LinUCB comparison](choose/literature_benchmark.py).

When I could see only the score of the algorithm I picked, the difference was small. With 1,024 past scores, my tuned selector averaged 0.6087 and LinUCB averaged 0.6048. The uncertainty interval for their difference included zero, so I couldn’t confidently say which one was better.

## Where to look in the code

I defined the [tasks](choose/tasks.py) and [learning algorithms](choose/bench.py) separately so I could run the same learner in different environments. The [selector](choose/selection.py) decides who gets the next training block. The [evaluation code](choose/evaluation.py) checks how well the final policy performs. The [configurations](configs/) specify the budgets and random seeds.

Run the 11 checks directly with `python -m unittest discover -s tests -v`. They cover the train/test split, what the selector can see, how trials are charged, and whether recording the learning curves changes the learner’s behavior.

## Saved evidence and advanced reproduction

Keep `evidence.zip` in the repository. It contains original data, model weights, supporting scripts, protocols, figures and companion reports. The runner automatically combines these with the visible code in a temporary workspace. New results persist in `runs/`. The archived scores retain their original precision. Timing measurements vary by machine.

Use `expand` once to create an editable copy under `expanded/`. It refuses to overwrite an existing copy. From that directory, see `CORE_BENCHMARK.md`, `follow_up/README.md` and `diagnostics/README.md` for optional studies and PDF rebuilding. The runner always reads the repository source and archive, so run advanced modules from inside the expanded copy to use edits there.

| Saved file inside the expanded copy | Contents |
|---|---|
| outputs/per_task.csv | Raw and normalized scores |
| outputs/run_scores.csv | Individual decisions, budgets, regret and timings |
| follow_up/outputs/test.csv | Allocation results |
| diagnostics/outputs/case_curves.csv | Failure-case learning traces |
| diagnostics/outputs/literature_summary.json | Table 3 means and uncertainty |

For GitHub, commit the extracted repository contents including the archive, hidden workflow and ignore file. Local runs, virtual environments and expanded copies are excluded automatically.
