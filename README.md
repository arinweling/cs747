# CS747 — Foundations of Intelligent and Learning Agents

Programming assignments for CS747: multi-armed bandits, MDP planning, and adversarial
search. Each assignment is self-contained in its own directory alongside the write-up
(`report.pdf`) submitted with it.

| Assignment | Topic | Key files |
| --- | --- | --- |
| [PA1](PA1/) | Multi-armed bandit algorithms | `task1.py`, `task2.py`, `task3.py` |
| [PA2](PA2/) | MDP formulation and planning for a card game | `encoder.py`, `planner.py`, `decoder.py` |
| [PA3](PA3/) | Minimax / alpha-beta agents for mini-chess | `agents/task*_agent.py` |

---

## PA1 — Bandit algorithms

Three tasks, each built on an `Algorithm` base class exposing `give_pull()` (choose an
arm) and `get_reward(arm, reward)` (update state).

**Task 1 — `task1.py`.** Stochastic Bernoulli bandits.
- `UCB` — sample mean plus the `sqrt(2 ln t / n_k)` exploration bonus.
- `KL_UCB` — solves `n_k · KL(p̂_k, q) ≤ ln t + c ln ln t` for the largest feasible `q`
  by binary search over `[p̂_k, 1]` (`c = 3`, 50 iterations or a `1e-8` bracket).
- `Thompson_Sampling` — Beta(successes + 1, failures + 1) posterior sampling.

**Task 2 — `task2.py`.** A different objective: `PoissonDoorsEnv` gives `K` doors, each
with health `H0` and a Poisson damage distribution with mean `μ_k`. Pulling an arm deals
damage to that door; the episode ends as soon as any door's health drops below zero, so
the goal is to *minimise* the number of pulls rather than maximise reward.
`StudentPolicy` scores each door by a ratio of remaining health to estimated damage rate,
with exponents derived from the spread of the health and mean vectors, and picks the
minimum.

**Task 3 — `task3.py`.** `KL_UCB_Optimized` — the same KL-UCB confidence bounds, but the
per-arm bounds are recomputed only once every `batch_size` (8) pulls and the binary
search uses a looser `1e-4` tolerance. This trades a small amount of bound precision for
a large reduction in the number of KL evaluations. `KL_UCB_Bonus` (the optional
identical-trajectory speedup) is left unimplemented.

`references.txt.txt` lists the background reading used for the Poisson/Gamma task.

## PA2 — MDP encoding and planning

A three-stage pipeline for a blackjack-like card game played from a 26-card deck
(values 1–13 in Hearts and Diamonds). A hand busts once its sum reaches the configured
threshold; stopping pays out the hand sum, plus a bonus if the hand contains every value
in a target sequence.

**`encoder.py`** enumerates every non-busting hand as an MDP state (plus one terminal
state) and emits the transition function on stdout in the course's MDP text format.
The action space has 28 entries: `0` = draw a card, `1..26` = swap the corresponding deck
card out of the hand, `27` = stop.

```bash
python encoder.py --game_config <config> > mdp.txt
```

**`planner.py`** solves an MDP file and prints `V(s)\tπ(s)` per line.
- `--algorithm hpi` — Howard's policy iteration; policy evaluation solves
  `(I − γP^π)V = R^π` directly with `numpy.linalg.solve`.
- `--algorithm lp` — the standard LP formulation (minimise `Σ V(s)` subject to the
  Bellman inequalities) via PuLP/CBC, then a greedy policy extraction.
- `--policy <file>` — skip planning and just evaluate the given policy.

```bash
python planner.py --mdp mdp.txt --algorithm hpi
```

**`decoder.py`** maps the planner's state-indexed output back to hands. `--testcase`
prints the chosen action for each hand listed in the config; `--automate` prints the full
`hand -> action` policy.

```bash
python planner.py --mdp mdp.txt --algorithm hpi > value_policy.txt
python decoder.py --value_policy value_policy.txt --testcase <config>
```

The encoder and decoder derive the state ordering independently from the same
`calculate_max_cards` / enumeration logic, so both must be run with the same config for
the indices to line up.

## PA3 — Mini-chess agents

Agents for the course's `minichess` environment. Each subclasses `BaseAgent` and
implements `move(chess_obj)`, returning `((i, j), (dx, dy), promotion)`. Evaluation is
material difference computed by popcount over the bitboards, with terminal states scored
at ±2000.

- **`task1_agent.py`** — depth-2 search. The maximising player does alpha-beta; the
  opponent node samples a single random move, i.e. it models a random opponent rather
  than a minimising one.
- **`task2_agent.py`** — full minimax with alpha-beta to depth 4, plus move ordering
  (MVV-LVA-style capture scoring `10·victim − attacker`, promotions weighted `20·piece`)
  to improve pruning.
- **`task3_agent.py`** — adds a positional term to the evaluation: a centre-control bonus
  for squares in rows 1–3 / columns 1–2, a pawn-advancement term, and a check bonus/
  penalty. Move ordering also rewards moves into the centre and discourages king moves.
- **`task4_agent.py`** — currently identical to `Task3Agent` apart from the class name.

Install the pinned dependencies before running:

```bash
pip install -r PA3/requirements.txt
```

Note that the `minichess` package itself is part of the assignment scaffolding and is not
vendored in this repository; the agents import from it and need it on the path.

`references.txt` credits the sources used for the evaluation function and for the
minimax/alpha-beta implementation.

---

Reports for each assignment are in `PA*/report.pdf`. The `*:Zone.Identifier` files are
Windows download markers and can be ignored.
