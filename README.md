# Learning to Choose

I wanted to use reinforcement learning (RL) to decide which reinforcement learning algorithm I should use. In doing so, I ended up having to make that same decision twice. I had to pick an algorithm to play the game and another one to do the picking.

My first inclination was to give each algorithm a chance and stick with whichever one did the best. Say I have 4,096 moves to teach a computer to cross a frozen lake. I give Q-learning, SARSA, Expected SARSA and Monte Carlo 512 moves each. By the time everyone has had a turn, I’ve spent half my moves.

**What do I do if nobody makes it across?**

That happened in 64 of the 80 runs on the lake. A player could have fallen through the ice one step away from the finish and earned just as much as one that fell in on its first move. With four zeros to go off of, my program picked Q-learning simply because I had listed it first.

I built this project to find out when those trials were worth the practice time and how often I could make a better choice using scores from previous games.

[Games](choose/tasks.py) · [Learning algorithms](choose/bench.py) · [How I picked a learner](choose/selection.py) · [Tests](tests/)

## Try it yourself

Download or clone the repository and open a terminal in the folder containing `run_tests.py`. I used Python 3.12. Leave [evidence.zip](evidence.zip) zipped in that same folder. The runner opens it automatically to load the saved results, models and supporting code.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS or Linux**

```sh
python3.12 -m venv .venv
source .venv/bin/activate
```

**Once the environment is active**, run these commands on either system.

```sh
python -m pip install -r requirements.txt
python run_tests.py quick
python run_tests.py demo
```

Look for `Passed: quick`. This checks 11 unit tests, verifies the saved scores and trains a small example. The example gets fewer moves than the full experiment, so it can recommend a different learner.

The last command opens the interactive demo using the saved model. Here’s one example I tried.

| Prompt | What I entered |
|---|---|
| Task ID | `cliff-4-0` |
| Training transitions (moves) | `8192` |
| Objective | `return` |

With those inputs, I got **Q-learning**. Run the demo again and change just the objective to `target`. The recommendation changes to **SARSA**. I’m still playing the same game with the same number of moves. What changed is whether I care about the final score or reaching a target score along the way. You can also try `time` to see which learner the model expects to reach the target sooner.

## What I found

The lake was part of a [4,096-move experiment](choose/follow_up.py) that also included a windy cliff, a chain of spaces and a fork in the road. On the chain, all four learners scored zero in their first trials in 76 of 80 runs. Counting both games, I spent half my moves and got **four zeros in 140 of 160 runs**.

Even when I picked the right learner, I couldn’t give it back the moves the other three had used. It kept its own 512 moves and got the remaining 2,048, giving it 2,560 moves of practice. Monte Carlo, with all 4,096 moves to itself, averaged 0.5834 and beat all three methods that spent moves on trials.

I also trained a program to rank the learners using scores from earlier games. On the lake, the ranker picked Monte Carlo every time. On the cliff, it never did. The cliff was the only game where the ranker beat Monte Carlo on average, and that lead was enough to put it ahead overall, 0.6057 to 0.5834.

In a [separate comparison](choose/literature_benchmark.py), I gave each learner 8,192 moves and tested the selectors on 32 new game versions. This time I varied how many past scores the selectors got to see.

| Method | 128 past scores | 1,024 past scores |
|---|---:|---:|
| Ranker | 0.6124 | 0.6114 |
| Tuned contextual bandit | 0.5597 | 0.6087 |
| LinUCB | 0.5840 | 0.6048 |

The ranker saw all four scores for a game together. The other two methods saw only the score they asked for. LinUCB gives priority to learners whose scores are harder to predict. At 1,024 scores, the gap between the tuned bandit and LinUCB was 0.0039. The range I estimated for that difference included zero, so I couldn’t say which would do better on another set of games.

I used the [same scoring scale](choose/evaluation.py) across games. A score of 0 means playing as well as random moves would do on average. A score of 1 means matching the best possible average for that game. These numbers aren’t win percentages.

## Run the tests and experiments

If you just want to run the 11 unit tests, you can do that without the archive.

```sh
python -m unittest discover -s tests -v
```

The tests check, among other things, whether the selector can see scores it never asked for, whether a learner keeps its progress after a pause and whether every trial counts toward the move limit.

The commands below use `evidence.zip`. The first seven rows are the suites included in `all`.

| What you want to check | Command |
|---|---|
| Run the unit tests through the project runner | `python run_tests.py unit` |
| Verify saved scores without retraining | `python run_tests.py audit` |
| Train a small example and try its recommendation | `python run_tests.py smoke` |
| Repeat the main experiment | `python run_tests.py core` |
| Compare ways to spend 4,096 moves | `python run_tests.py allocation` |
| Replay the lake and chain failure cases | `python run_tests.py failures` |
| Repeat the comparison with LinUCB | `python run_tests.py literature` |
| Run all seven suites | `python run_tests.py all --workers 2` |

Each training job prints the path to a new folder under `runs/`. Use `--workers 1` if you’d prefer to run one training job at a time. The [settings](configs/) include the move limits and random seeds. Timing results depend on the computer.

## Where I kept the extra experiments

I bundled the optional experiments, saved models, figures and original results in `evidence.zip`. To look through them, run this once.

```sh
python run_tests.py expand
```

This **unpacks the files** into `expanded/`. It doesn’t run any tests or overwrite an existing folder. For example, to check how the selector performs on lakes that look similar on paper but have different layouts, run the following from the project folder after expanding.

```sh
cd expanded
python -m choose.rubric_alias --workers 2 --output ../runs/lake-layouts
```

Run optional modules from inside `expanded/` if you want them to use changes you make there. The top-level runner always starts with the archive and the [source code](choose/) in the main folder.

| Inside `expanded/` | What you’ll find |
|---|---|
| `CORE_BENCHMARK.md` | How to repeat each stage of the main experiment |
| `follow_up/README.md` | Extra experiments on how to divide practice time and how well the selector handles unfamiliar games |
| `diagnostics/README.md` | More tests, learning curves and instructions for rebuilding the report |
| `outputs/per_task.csv` | Original scores and scores on the common scale |
| `outputs/run_scores.csv` | Individual choices, move counts, regret and timing |
| `follow_up/outputs/test.csv` | The learner selected in each 4,096-move run |
| `diagnostics/outputs/case_curves.csv` | How the learners did as they practiced on the lake and chain |
| `diagnostics/outputs/literature_summary.json` | Scores and uncertainty estimates for the LinUCB comparison |
