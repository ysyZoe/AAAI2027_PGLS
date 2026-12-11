"""Train PGLS, matched Flow-PGLS, or a baseline on MangoBench."""

import argparse
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent

HIERARCHICAL_METHODS = {
    "pgls": "pgls",
    "flow-pgls": "flow_pgls",
    "pgls-direct": "pgls_direct",
    "hiql-ctde": "hiql_ctde",
    "ihiql": "ihiql",
}
BASELINE_METHODS = {"icrl": "crl", "gcmbc": "gcbc", "gcomiga": "gcomiga", "gcomar": "gcomar"}
METHODS = {**HIERARCHICAL_METHODS, **BASELINE_METHODS}

ENVIRONMENTS = (
    [f"antmaze-{maze}-{task}-v0" for maze in ("medium", "large", "giant", "teleport")
     for task in ("navigate", "stitch")]
    + [f"antmaze-{maze}-explore-v0" for maze in ("medium", "large", "teleport")]
    + [f"antsoccer-{arena}-{task}-v0" for arena in ("arena", "medium")
       for task in ("navigate", "stitch")]
)


def flag(name, value):
    return f"--{name}={value}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Train from a MangoBench dataset.")
    train.add_argument("--method", choices=METHODS, default="pgls")
    train.add_argument("--env", choices=ENVIRONMENTS,
                       help="Defaults to Giant Navigate for PGLS and Arena Navigate for Flow-PGLS.")
    train.add_argument("--partition", choices=("2x4", "2x4d", "4x2"), default="2x4")
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--smoke", action="store_true", help="Run 10 updates and one rollout.")
    train.add_argument("--output", type=Path, default=ROOT / "exp")
    args = parser.parse_args()

    impl = ROOT / "impls"
    options = dict(seed=args.seed, save_dir=args.output.resolve(), video_episodes=0, eval_on_cpu=0)
    agent = METHODS[args.method]
    flow = args.method == "flow-pgls"
    default_env = "antsoccer-arena-navigate-v0" if flow else "antmaze-giant-navigate-v0"
    env_name = args.env or default_env
    task = env_name.split("-")[-2]
    soccer = env_name.startswith("antsoccer-")
    random_prob = {"navigate": 0.0, "stitch": 0.5, "explore": 1.0}[task]
    alpha = 10.0 if task == "explore" else 3.0
    options.update(
        agent=impl / "agents" / f"{agent}.py",
        env_name=env_name,
        agent_conf=args.partition,
        n_agents=4 if args.partition == "4x2" else 2,
        scenario="manyagent_antsoccer" if soccer else "manyagent_ant",
        run_group=args.method,
        train_steps=1_000_000,
        eval_at_start=flow and not args.smoke,
        eval_interval=100_000,
        save_interval=1_000_000 if flow else 100_000,
        eval_episodes=50,
    )
    agent_options = dict(
        discount=0.995 if env_name.startswith("antmaze-giant-") else 0.99,
        actor_p_randomgoal=random_prob,
        actor_p_trajgoal=1.0 - random_prob,
    )
    if args.method in HIERARCHICAL_METHODS:
        agent_options.update(low_alpha=alpha, high_alpha=alpha)
    elif args.method != "gcmbc":
        agent_options["alpha"] = 0.3 if soccer else (0.003 if task == "explore" else 0.1)
    if args.smoke:
        options.update(train_steps=10, log_interval=5, eval_interval=10,
                       save_interval=10, eval_tasks=1, eval_episodes=1)
        agent_options["batch_size"] = 64
    options.update((f"agent.{name}", value) for name, value in agent_options.items())

    subprocess.run([sys.executable, str(impl / "main.py"),
                    *(flag(name, value) for name, value in options.items())], check=True)


if __name__ == "__main__":
    main()
