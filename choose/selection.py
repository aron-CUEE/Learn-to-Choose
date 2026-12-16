"""Pick a learner right away or give a few of them a trial run."""

from collections import Counter
from dataclasses import dataclass
from math import asinh
from random import Random
from time import perf_counter
import json

import numpy as np

from .bench import ARMS, fit_alphas, load_cache, normalize, seed
from .tasks import FAMILIES, feature, tasks

N = len(ARMS)
METHODS = (
    "uniform",
    "single",
    "heuristic",
    "supervised",
    "bandit",
    "bandit-intercept",
    "pilot-and-pick",
    "sequential",
    "sequential-blind",
    "oracle",
)
DEPLOYABLE = METHODS[:4]
OBJECTIVES = ("return", "target", "time")


def scores(task, rows, limit, cfg):
    run = rows[: limit + 1]
    values = normalize(task, run[:, 0])
    hits = np.flatnonzero(values[1:] >= cfg["target"]) + 1
    speed = 1 - hits[0] / limit if len(hits) else 0.0
    return np.array([values[-1], speed, values[-1] - cfg["time_penalty"] * run[-1, 2] / 0.01])


class Feedback:
    """The selector only gets to see how its own pick did."""

    def __init__(self, task, rep, role, cfg, alphas, table, budget):
        self.profile = task.profile()
        self.budget = budget
        self._get = lambda arm: table[task.key, arm, alphas[arm], role, rep]
        self._reward = lambda rows, steps: scores(task, rows, steps, cfg)
        self.limit = budget // cfg["checkpoint"]
        self.block = cfg["pilot_block"] // cfg["checkpoint"]
        self.local = [0] * N
        self.paid = 0
        self.finished = False
        self.trace = []

    def probe(self, arm):
        if self.finished or self.paid + self.block >= self.limit:
            raise ValueError("No budget for a further probe and commitment")
        start = self.local[arm]
        end = start + self.block
        # Apparently even the free trial costs steps.
        self.paid += self.block
        self.local[arm] = end
        self.trace.append((arm, end, self.paid))
        return float(np.mean(self._get(arm)[start + 1 : end + 1, 1]))

    def commit(self, arm):
        if self.finished:
            raise ValueError("One final commitment per trial")
        self.finished = True
        self.local[arm] += self.limit - self.paid
        self.paid = self.limit
        return self._reward(self._get(arm), self.local[arm])


class Ridge:
    def __init__(self, shape, outputs):
        self.gram = np.zeros((N, shape, shape))
        self.sum = np.zeros((N, shape, outputs))

    def update(self, arm, x, reward):
        self.gram[arm] += np.outer(x, x)
        self.sum[arm] += np.outer(x, reward)

    def fit(self, penalty):
        identity = np.eye(self.gram.shape[1])
        return np.linalg.solve(self.gram + penalty * identity, self.sum)


def predict(model, x, objective=0):
    return np.asarray(model)[:, :, objective] @ x


def context(profile, budget, blind=False):
    return np.array([1.0] if blind else feature(profile, budget))


def heuristic(profile):
    if profile["risk"] >= 10.0:
        return 2
    if profile["sparse"] and profile["actions"] == 3:
        return 0
    return 2 if profile["noise"] > 0.1 else 0


def trial(table, cfg, alphas, item, role):
    task, budget, rep = item
    return Feedback(task, rep, role, cfg, alphas, table, budget)


def training_items(cfg, omitted, role):
    return [
        (t, b, r)
        for t in tasks()
        if t.split == role and t.family != omitted
        for b in cfg["budgets"]
        for r in range(cfg[role + "_seeds"])
    ]


def fit_one_shot(cfg, table, alphas, samples, validation, method):
    blind = method == "bandit-intercept"
    model = Ridge(1 if blind else 8, len(OBJECTIVES))
    draws = Counter()
    rng = Random(seed(cfg["seed"], "bandit", method))
    ordered = list(samples)
    rng.shuffle(ordered)
    for item in ordered:
        env = trial(table, cfg, alphas, item, "train")
        x = context(env.profile, env.budget, blind)
        if method == "supervised":
            for arm in range(N):
                separate = trial(table, cfg, alphas, item, "train")
                model.update(arm, x, separate.commit(arm))
                draws[arm] += 1
        else:
            if rng.random() < cfg["bandit_epsilon"]:
                arm = rng.randrange(N)
            else:
                pred = predict(model.fit(1.0), x)
                arm = rng.choice(np.flatnonzero(pred == pred.max()).tolist())
            model.update(arm, x, env.commit(arm))
            draws[arm] += 1
    candidates = [model.fit(lam) for lam in cfg["ridge_grid"]]
    losses = [0.0] * len(candidates)
    labels = 0
    for item in validation:
        env = trial(table, cfg, alphas, item, "validation")
        x = context(env.profile, env.budget, blind)
        # Use the same observed choice for everyone here.
        arm = rng.randrange(N)
        reward = env.commit(arm)[0]
        labels += 1
        for i, weights in enumerate(candidates):
            losses[i] += (predict(weights, x)[arm] - reward) ** 2
    best = int(np.argmin(losses))
    return dict(
        weights=candidates[best].tolist(),
        penalty=cfg["ridge_grid"][best],
        train_labels=sum(draws.values()),
        labels_per_arm=[draws[i] for i in range(N)],
        validation_labels=labels,
    )


@dataclass
class History:
    count: list
    last: list

    @classmethod
    def empty(cls):
        return cls([0] * N, [0.0] * N)

    def add(self, arm, reward):
        self.count[arm] += 1
        self.last[arm] = reward

    def vector(self, x, blind):
        signals = [0.0] * N if blind else [asinh(v) for v in self.last]
        return np.r_[x, self.count, signals]


def fit_sequential(cfg, table, alphas, samples, validation, one_shot, blind):
    """Backward fitted Q from exploratory logged trajectories, with gamma = 1."""
    rng = Random(seed(cfg["seed"], "sequential", "shared"))
    first, middle_commit, middle_probe, final_commit = [], [], [], []
    for _ in range(cfg["sequential_passes"]):
        ordered = list(samples)
        rng.shuffle(ordered)
        for item in ordered:
            env = trial(table, cfg, alphas, item, "train")
            x = context(env.profile, env.budget)
            history = History.empty()
            arm = rng.randrange(N)
            history.add(arm, env.probe(arm))
            h1 = history.vector(x, blind)
            first.append((x, arm, h1))
            action = rng.randrange(2 * N)
            if action < N:
                middle_commit.append((h1, action, env.commit(action)[0]))
            else:
                arm2 = action - N
                history.add(arm2, env.probe(arm2))
                h2 = history.vector(x, blind)
                middle_probe.append((h1, arm2, h2))
                terminal = rng.randrange(N)
                final_commit.append((h2, terminal, env.commit(terminal)[0]))
    terminal_model = Ridge(16, 1)
    middle_model = Ridge(16, 1)
    for x, a, r in final_commit:
        terminal_model.update(a, x, [r])
    for x, a, r in middle_commit:
        middle_model.update(a, x, [r])
    fits = []
    for penalty in cfg["ridge_grid"]:
        terminal = terminal_model.fit(penalty)
        stop = middle_model.fit(penalty)
        resume_model = Ridge(16, 1)
        for x, a, h2 in middle_probe:
            resume_model.update(a, x, [predict(terminal, h2).max()])
        resume = resume_model.fit(penalty)
        first_model = Ridge(8, 1)
        for x, a, h1 in first:
            optimistic = max(predict(stop, h1).max(), predict(resume, h1).max())
            first_model.update(a, x, [optimistic])
        model = dict(
            first=first_model.fit(penalty).tolist(),
            stop=stop.tolist(),
            resume=resume.tolist(),
            terminal=terminal.tolist(),
            penalty=penalty,
            train_labels=len(first),
            blind=blind,
            validation_labels=len(validation),
        )
        validation_score = (
            np.mean(
                [
                    execute(
                        "sequential",
                        trial(table, cfg, alphas, item, "validation"),
                        {"sequence": model, "models": {"bandit": one_shot}},
                        rng,
                    )[1][0]
                    for item in validation
                ]
            )
            if validation
            else 0.0
        )
        fits.append((validation_score, model))
    best = max(fits, key=lambda pair: pair[0])[1]
    best["validation_policy_trials"] = len(fits) * len(validation)
    return best


def execute(method, env, study, rng, forced=None):
    profile, budget = env.profile, env.budget
    x = context(profile, budget)
    decision = 0.0
    if method == "pilot-and-pick":
        gains = [env.probe(arm) for arm in range(N)]
        start = perf_counter()
        arm = int(np.argmax(gains))
        decision += perf_counter() - start
    elif method.startswith("sequential"):
        model = study["sequence" if method == "sequential" else "sequence_blind"]
        start = perf_counter()
        direct = predict(study["models"]["bandit"]["weights"], x)
        first = np.r_[direct, predict(model["first"], x)]
        action = int(np.argmax(first))
        decision += perf_counter() - start
        history = History.empty()
        if action >= N:
            arm = action - N
            history.add(arm, env.probe(arm))
            start = perf_counter()
            h = history.vector(x, model["blind"])
            action = int(np.argmax(np.r_[predict(model["stop"], h), predict(model["resume"], h)]))
            decision += perf_counter() - start
            if action >= N:
                arm = action - N
                history.add(arm, env.probe(arm))
                start = perf_counter()
                action = int(np.argmax(predict(model["terminal"], history.vector(x, model["blind"]))))
                decision += perf_counter() - start
        arm = action
    else:
        start = perf_counter()
        if method == "uniform":
            arm = rng.randrange(N)
        elif method == "single":
            arm = study["single"]
        elif method == "heuristic":
            arm = heuristic(profile)
        elif method == "oracle":
            arm = forced
        else:
            x = context(profile, budget, method == "bandit-intercept")
            arm = int(np.argmax(predict(study["models"][method]["weights"], x)))
        decision += perf_counter() - start
    return arm, env.commit(arm), decision


def fit_study(cfg, table, omitted):
    alphas = fit_alphas(cfg, table, omitted)
    samples = training_items(cfg, omitted, "train")
    validation = training_items(cfg, omitted, "validation")
    train_means = [
        np.mean([trial(table, cfg, alphas, item, "train").commit(arm)[0] for item in samples])
        for arm in range(N)
    ]
    models = {
        method: fit_one_shot(cfg, table, alphas, samples, validation, method)
        for method in ("bandit", "bandit-intercept", "supervised")
    }
    study = dict(alphas=alphas, single=int(np.argmax(train_means)), models=models)
    study["sequence"] = fit_sequential(cfg, table, alphas, samples, validation, models["bandit"], False)
    study["sequence_blind"] = fit_sequential(
        cfg, table, alphas, samples, validation, models["bandit"], True
    )
    main_budget = max(cfg["budgets"])
    means = {}
    for method in DEPLOYABLE:
        rng = Random(seed(cfg["seed"], "pick-baseline", method))
        means[method] = float(
            np.mean(
                [
                    execute(method, trial(table, cfg, alphas, item, "validation"), study, rng)[1][0]
                    for item in validation
                    if item[1] == main_budget
                ]
            )
        )
    study["validation_baseline"] = max(means, key=means.get)
    study["validation_means"] = means
    study["profiles"] = [
        {"task": t.key, **t.profile()} for t in tasks() if t.split == "train" and t.family != omitted
    ]
    return study


def train(cfg, output):
    start = perf_counter()
    table = load_cache(output / "development.npz")
    studies = {"main": fit_study(cfg, table, None)}
    for family in FAMILIES:
        studies[family] = fit_study(cfg, table, family)
    frozen = dict(config=cfg, studies=studies)
    (output / "frozen.json").write_text(json.dumps(frozen, indent=2) + "\n")
    print(
        f"Frozen selectors and step sizes for {len(studies)} studies in {perf_counter()-start:.1f}s",
        flush=True,
    )
