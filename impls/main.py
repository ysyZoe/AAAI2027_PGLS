import json
import os
import random
import time
from collections import defaultdict

import jax
import numpy as np
import tqdm
from absl import app, flags
from agents import agents
from ml_collections import config_flags

from utils.datasets import GCDataset, HGCDataset
from utils.env_utils import make_env_and_datasets, make_eval_env
from utils.evaluation import evaluate
from utils.flax_utils import restore_agent, save_agent
from utils.log_utils import CsvLogger, get_exp_name, get_flag_dict, get_wandb_video

from MujocoMulti import batch_partition
from utils.multiagent_manager import MultiAgentManager
from utils.goal_rep_diagnostics import (
    append_diag_csv,
    initialize_goal_rep_diagnostics,
    log_param_keys,
    run_goal_rep_diagnostics,
    slice_batch,
)


FLAGS = flags.FLAGS

flags.DEFINE_string("run_group", "Debug", "Run group.")
flags.DEFINE_integer("seed", 0, "Random seed.")
flags.DEFINE_string("env_name", "antmaze-large-navigate-v0", "Environment (dataset) name.")
flags.DEFINE_string("save_dir", "exp/", "Save directory.")
flags.DEFINE_bool("eval_only", False, "Evaluate a checkpoint without loading data or updating weights.")
flags.DEFINE_string("restore_path", None, "Restore path.")
flags.DEFINE_integer("restore_epoch", None, "Restore epoch.")
flags.DEFINE_string(
    "restore_matching_path",
    None,
    "Restore parameter-compatible modules and reset optimizer state.",
)
flags.DEFINE_integer("restore_matching_epoch", None, "Matching restore epoch.")

flags.DEFINE_integer("train_steps", 1000000, "Number of training steps.")
flags.DEFINE_integer("log_interval", 5000, "Logging interval.")
flags.DEFINE_integer("eval_interval", 100000, "Evaluation interval.")
flags.DEFINE_integer("save_interval", 1000000, "Saving interval.")

flags.DEFINE_integer("eval_tasks", None, "Number of tasks to evaluate (None for all).")
flags.DEFINE_integer("eval_episodes", 20, "Number of episodes for each task.")
flags.DEFINE_float("eval_temperature", 0.0, "Actor temperature for evaluation.")
flags.DEFINE_float("eval_gaussian", None, "Action Gaussian noise for evaluation.")
flags.DEFINE_integer("video_episodes", 1, "Number of video episodes for each task.")
flags.DEFINE_integer("video_frame_skip", 3, "Frame skip for videos.")
flags.DEFINE_integer("eval_on_cpu", 1, "Whether to evaluate on CPU.")
flags.DEFINE_bool("eval_at_start", True, "Whether to evaluate before training.")

config_flags.DEFINE_config_file(
    "agent",
    os.path.join(os.path.dirname(__file__), "agents", "pgls.py"),
    lock_config=False,
)

# Multi-agent flags.
flags.DEFINE_integer("n_agents", 2, "Number of agents.")
flags.DEFINE_string("scenario", "manyagent_ant", "Multi-agent scenario name.")
flags.DEFINE_string("agent_conf", "None", "Multi-agent partition config.")
flags.DEFINE_bool("debug_shapes", False, "Whether to print batch shapes for debugging.")
flags.DEFINE_bool(
    "diagnose_goal_rep",
    False,
    "Run unjitted actor-side goal representation gradient diagnostics.",
)
flags.DEFINE_integer("diag_interval", 5000, "Goal representation diagnostic interval.")
flags.DEFINE_integer("diag_batch_size", 256, "Maximum diagnostic batch size.")


def _print_batch_shapes(name, batch):
    print(f"\n========== {name} ==========")
    for k, v in batch.items():
        shape = getattr(v, "shape", None)
        print(f"{k}: {shape}")
    print("================================\n")


def _aggregate_agent_diagnostics(agent_infos):
    """Build aggregate and per-agent scalar metrics for diagnostic CSVs."""
    aggregate_values = defaultdict(list)
    metrics = {}
    for agent_id, info in agent_infos.items():
        for key, value in info.items():
            scalar = float(np.asarray(jax.device_get(value)))
            aggregate_values[key].append(scalar)
            prefix, _, metric_name = key.partition("/")
            metrics[f"{prefix}/agent{agent_id}_{metric_name}"] = scalar
    for key, values in aggregate_values.items():
        metrics[key] = float(np.mean(values))
    return metrics


def _create_multiagent_manager(
    agent_class,
    n_agents,
    seed,
    partition_example_batch,
    config,
    agent_conf,
    scenario,
):
    """
    Create MultiAgentManager.

    Compatible with two versions:
        1. New MultiAgentManager accepts agent_conf and scenario.
        2. Old MultiAgentManager does not accept them, so we set attributes manually.
    """
    try:
        manager = MultiAgentManager(
            agent_class=agent_class,
            n_agents=n_agents,
            seed=seed,
            partition_example_batch=partition_example_batch,
            config=config,
            agent_conf=agent_conf,
            scenario=scenario,
        )
    except TypeError:
        manager = MultiAgentManager(
            agent_class,
            n_agents,
            seed,
            partition_example_batch,
            config,
        )
        manager.agent_conf = agent_conf
        manager.scenario = scenario

    return manager


def _evaluate(agent, env, config, use_multi_agent, n_agents_runtime):
    if use_multi_agent:
        eval_agent = agent.deepcopy(
            to_cpu=bool(FLAGS.eval_on_cpu),
        )
    else:
        eval_agent = (
            jax.device_put(agent, device=jax.devices("cpu")[0])
            if FLAGS.eval_on_cpu
            else agent
        )

    renders = []
    eval_metrics = {}
    overall_metrics = defaultdict(list)

    task_infos = (
        env.unwrapped.task_infos
        if hasattr(env.unwrapped, "task_infos")
        else env.task_infos
    )
    num_tasks = FLAGS.eval_tasks if FLAGS.eval_tasks is not None else len(task_infos)
    if num_tasks > len(task_infos):
        raise app.UsageError(f"This environment defines only {len(task_infos)} evaluation tasks.")

    for task_id in tqdm.trange(1, num_tasks + 1):
        task_name = task_infos[task_id - 1]["task_name"]

        eval_info, _, cur_renders = evaluate(
            agent=eval_agent,
            env=env,
            task_id=task_id,
            config=config,
            num_eval_episodes=FLAGS.eval_episodes,
            num_video_episodes=FLAGS.video_episodes,
            video_frame_skip=FLAGS.video_frame_skip,
            eval_temperature=FLAGS.eval_temperature,
            eval_gaussian=FLAGS.eval_gaussian,
            scenario=FLAGS.scenario,
            agent_conf=FLAGS.agent_conf,
            n_agents=n_agents_runtime,
        )

        renders.extend(cur_renders)

        metric_names = ["success"]
        eval_metrics.update(
            {
                f"evaluation/{task_name}_{k}": v
                for k, v in eval_info.items()
                if k in metric_names
            }
        )

        for k, v in eval_info.items():
            if k in metric_names:
                overall_metrics[k].append(v)

    for k, v in overall_metrics.items():
        eval_metrics[f"evaluation/overall_{k}"] = np.mean(v)

    if FLAGS.video_episodes > 0:
        video = get_wandb_video(renders=renders, n_cols=num_tasks)
        eval_metrics["video"] = video
    return eval_metrics


def main(_):
    # ---------------------------------------------------------------------
    # 1. Set up logger and save directory
    # ---------------------------------------------------------------------
    if FLAGS.eval_only and (FLAGS.restore_path is None or FLAGS.restore_matching_path is not None):
        raise app.UsageError("--eval_only requires --restore_path and a full checkpoint.")
    if FLAGS.restore_path is not None and FLAGS.restore_epoch is None:
        raise app.UsageError("--restore_path requires --restore_epoch.")
    if FLAGS.eval_only and (
        FLAGS.eval_episodes < 1 or (FLAGS.eval_tasks is not None and FLAGS.eval_tasks < 1)
    ):
        raise app.UsageError("Evaluation requires positive episode and task counts.")

    exp_name = get_exp_name(FLAGS.seed)
    config = FLAGS.agent
    agent_name = config["agent_name"]

    run_name = f"{FLAGS.env_name}_{FLAGS.agent_conf}_{agent_name}"
    FLAGS.save_dir = os.path.join(
        FLAGS.save_dir,
        "MANGOBench",
        FLAGS.run_group,
        exp_name,
        run_name,
    )
    os.makedirs(FLAGS.save_dir, exist_ok=True)

    with open(os.path.join(FLAGS.save_dir, "flags.json"), "w") as f:
        json.dump(get_flag_dict(), f, indent=2)

    # ---------------------------------------------------------------------
    # 2. Set up environment and dataset
    # ---------------------------------------------------------------------
    if FLAGS.eval_only:
        env = make_eval_env(FLAGS.env_name, config["frame_stack"])
    else:
        env, train_dataset, val_dataset = make_env_and_datasets(
            FLAGS.env_name,
            frame_stack=config["frame_stack"],
        )
        dataset_class = {"GCDataset": GCDataset, "HGCDataset": HGCDataset}[config["dataset_class"]]
        train_dataset = dataset_class(train_dataset, config)
        if val_dataset is not None:
            val_dataset = dataset_class(val_dataset, config)

    random.seed(FLAGS.seed)
    np.random.seed(FLAGS.seed)
    if FLAGS.eval_only:
        env.action_space.seed(FLAGS.seed)
        observation, _ = env.reset(seed=FLAGS.seed)
        example_batch = {
            "observations": np.asarray(observation, dtype=np.float32)[None],
            "actions": np.zeros((1, *env.action_space.shape), dtype=env.action_space.dtype),
        }
    else:
        example_batch = train_dataset.sample(1)

    if config["discrete"]:
        example_batch["actions"] = np.full_like(
            example_batch["actions"],
            env.action_space.n - 1,
        )

    if FLAGS.debug_shapes:
        _print_batch_shapes("example full batch", example_batch)

    # ---------------------------------------------------------------------
    # 5. Initialize agent or multi-agent manager
    # ---------------------------------------------------------------------
    agent_class = agents[config["agent_name"]]
    use_multi_agent = FLAGS.agent_conf != "None"

    if use_multi_agent:
        partition_example_batch = batch_partition(
            example_batch,
            FLAGS.agent_conf,
            FLAGS.scenario,
        )

        actual_n_agents = len(partition_example_batch)

        if actual_n_agents != FLAGS.n_agents:
            print(
                f"[Warning] FLAGS.n_agents={FLAGS.n_agents}, "
                f"but batch_partition returns {actual_n_agents}. "
                f"Use {actual_n_agents} instead."
            )

        n_agents_runtime = actual_n_agents

        if FLAGS.debug_shapes:
            for agent_id in range(n_agents_runtime):
                _print_batch_shapes(
                    f"partition example batch agent {agent_id}",
                    partition_example_batch[agent_id],
                )

        # -------------------------------------------------------------
        # Important fix:
        # pass agent_conf and scenario into MultiAgentManager.
        # Otherwise evaluation sample_actions cannot partition full obs.
        # -------------------------------------------------------------
        agent_manager = _create_multiagent_manager(
            agent_class=agent_class,
            n_agents=n_agents_runtime,
            seed=FLAGS.seed,
            partition_example_batch=partition_example_batch,
            config=config,
            agent_conf=FLAGS.agent_conf,
            scenario=FLAGS.scenario,
        )

    else:
        n_agents_runtime = 1
        agent = agent_class.create(
            seed=FLAGS.seed,
            ex_observations=example_batch["observations"],
            ex_actions=example_batch["actions"],
            config=config,
        )

    # ---------------------------------------------------------------------
    # 6. Restore if needed
    # ---------------------------------------------------------------------
    if FLAGS.restore_path is not None:
        if use_multi_agent:
            agent_manager.restore(
                restore_path=FLAGS.restore_path,
                restore_epoch=FLAGS.restore_epoch,
                require_per_agent=FLAGS.eval_only,
            )
        else:
            agent = restore_agent(
                agent,
                FLAGS.restore_path,
                FLAGS.restore_epoch,
            )

    if FLAGS.restore_matching_path is not None:
        if not use_multi_agent:
            raise ValueError("restore_matching_path currently requires multi-agent mode.")
        agent_manager.restore_matching(
            restore_path=FLAGS.restore_matching_path,
            restore_epoch=FLAGS.restore_matching_epoch,
        )

    if FLAGS.eval_only:
        eval_model = agent_manager if use_multi_agent else agent
        eval_metrics = _evaluate(eval_model, env, config, use_multi_agent, n_agents_runtime)
        eval_path = os.path.join(FLAGS.save_dir, "eval.csv")
        eval_logger = CsvLogger(eval_path)
        eval_logger.log(eval_metrics, step=FLAGS.restore_epoch)
        eval_logger.close()
        env.close()
        print(f"Overall success: {eval_metrics['evaluation/overall_success']:.2%}")
        print(f"Evaluation results: {eval_path}")
        return

    # ---------------------------------------------------------------------
    # 7. Training loop
    # ---------------------------------------------------------------------
    train_logger = CsvLogger(os.path.join(FLAGS.save_dir, "train.csv"))
    eval_logger = CsvLogger(os.path.join(FLAGS.save_dir, "eval.csv"))
    asd_diag_logger = CsvLogger(
        os.path.join(FLAGS.save_dir, "asd_diagnostics.csv")
    )

    first_time = time.time()
    last_time = time.time()
    diag_states = None
    diag_csv_path = os.path.join(FLAGS.save_dir, "goal_rep_diagnostics.csv")

    for i in tqdm.tqdm(
        range(1, FLAGS.train_steps + 1),
        smoothing=0.1,
        dynamic_ncols=True,
    ):
        batch = train_dataset.sample(config["batch_size"])
        batch = dict(batch)
        batch["train_step"] = np.asarray(i, dtype=np.int32)

        if use_multi_agent:
            partition_batch = batch_partition(
                batch,
                FLAGS.agent_conf,
                FLAGS.scenario,
            )
        else:
            partition_batch = None

        if FLAGS.diagnose_goal_rep and diag_states is None:
            diag_states = []
            diagnostic_agents = agent_manager.agents if use_multi_agent else [agent]
            diagnostic_batches = (
                [partition_batch[agent_id] for agent_id in range(n_agents_runtime)]
                if use_multi_agent
                else [batch]
            )
            log_param_keys(diagnostic_agents[0].network.params)
            for agent_id, (diagnostic_agent, diagnostic_batch) in enumerate(
                zip(diagnostic_agents, diagnostic_batches)
            ):
                small_batch = slice_batch(diagnostic_batch, FLAGS.diag_batch_size)
                state = initialize_goal_rep_diagnostics(
                    diagnostic_agent,
                    small_batch,
                )
                diag_states.append(state)
                diag_info = run_goal_rep_diagnostics(
                    diagnostic_agent,
                    diagnostic_batch,
                    state,
                    FLAGS.diag_batch_size,
                )
                append_diag_csv(diag_csv_path, 0, agent_id, diag_info)
                print(f"[goal_rep_diag] step=0 agent={agent_id} {diag_info}")

        # -------------------------------------------------------------
        # Update
        # -------------------------------------------------------------
        if use_multi_agent:
            update_infos = agent_manager.update(partition_batch)
        else:
            agent, update_info = agent.update(batch)

        if FLAGS.diagnose_goal_rep and i % FLAGS.diag_interval == 0:
            diagnostic_agents = agent_manager.agents if use_multi_agent else [agent]
            diagnostic_batches = (
                [partition_batch[agent_id] for agent_id in range(n_agents_runtime)]
                if use_multi_agent
                else [batch]
            )
            for agent_id, (diagnostic_agent, diagnostic_batch, state) in enumerate(
                zip(diagnostic_agents, diagnostic_batches, diag_states)
            ):
                diag_info = run_goal_rep_diagnostics(
                    diagnostic_agent,
                    diagnostic_batch,
                    state,
                    FLAGS.diag_batch_size,
                )
                append_diag_csv(diag_csv_path, i, agent_id, diag_info)
                print(f"[goal_rep_diag] step={i} agent={agent_id} {diag_info}")

        # -------------------------------------------------------------
        # Logging-only ASD diagnostics. These methods are outside
        # total_loss/update and cannot contribute optimizer gradients.
        # -------------------------------------------------------------
        run_asd_diagnostics = bool(
            config.get("use_guidance_diagnostic", False)
            or config.get("log_teacher_student_diag", False)
        )
        guidance_diag_every = int(config.get("guidance_diag_every", 0))
        if (
            run_asd_diagnostics
            and guidance_diag_every > 0
            and i % guidance_diag_every == 0
        ):
            requested_batches = max(
                1, int(config.get("guidance_diag_num_batches", 1))
            )
            num_diag_batches = requested_batches if val_dataset is not None else 1
            collected_infos = defaultdict(lambda: defaultdict(list))
            for diag_batch_id in range(num_diag_batches):
                if val_dataset is not None:
                    diagnostic_batch = dict(
                        val_dataset.sample(config["batch_size"])
                    )
                    diagnostic_batch["train_step"] = np.asarray(i, dtype=np.int32)
                else:
                    # Reuse the current batch so diagnostics never advance the
                    # training dataset RNG when no validation split exists.
                    diagnostic_batch = batch

                diag_rng = jax.random.fold_in(
                    jax.random.PRNGKey(FLAGS.seed),
                    i + diag_batch_id,
                )
                if use_multi_agent:
                    partition_diag_batch = batch_partition(
                        diagnostic_batch,
                        FLAGS.agent_conf,
                        FLAGS.scenario,
                    )
                    batch_infos = agent_manager.diagnostics(
                        partition_diag_batch,
                        diag_rng,
                    )
                else:
                    batch_infos = {0: agent.diagnostics(diagnostic_batch, diag_rng)}

                for agent_id, info in batch_infos.items():
                    for key, value in info.items():
                        collected_infos[agent_id][key].append(value)

            averaged_infos = {
                agent_id: {
                    key: sum(values) / len(values)
                    for key, values in info.items()
                }
                for agent_id, info in collected_infos.items()
            }
            asd_diag_metrics = _aggregate_agent_diagnostics(averaged_infos)
            asd_diag_logger.log(asd_diag_metrics, step=i)
            print(f"[asd_diag] step={i} {asd_diag_metrics}")

        # -------------------------------------------------------------
        # Logging
        # -------------------------------------------------------------
        if i % FLAGS.log_interval == 0:
            train_metrics = {}

            if use_multi_agent:
                for agent_id, update_info_i in update_infos.items():
                    train_metrics.update(
                        {
                            f"training/agent{agent_id}_{k}": v
                            for k, v in update_info_i.items()
                        }
                    )
            else:
                train_metrics.update(
                    {f"training/{k}": v for k, v in update_info.items()}
                )

            # Validation
            if val_dataset is not None:
                val_batch = val_dataset.sample(config["batch_size"])
                val_batch = dict(val_batch)
                val_batch["train_step"] = np.asarray(i, dtype=np.int32)

                if use_multi_agent:
                    partition_val_batch = batch_partition(
                        val_batch,
                        FLAGS.agent_conf,
                        FLAGS.scenario,
                    )
                    val_infos = agent_manager.total_loss(partition_val_batch)

                    for agent_id, val_info_i in val_infos.items():
                        train_metrics.update(
                            {
                                f"validation/agent{agent_id}_{k}": v
                                for k, v in val_info_i.items()
                            }
                        )
                else:
                    _, val_info = agent.total_loss(val_batch, grad_params=None)
                    train_metrics.update(
                        {f"validation/{k}": v for k, v in val_info.items()}
                    )

            train_metrics["time/epoch_time"] = (
                time.time() - last_time
            ) / FLAGS.log_interval
            train_metrics["time/total_time"] = time.time() - first_time
            last_time = time.time()

            train_logger.log(train_metrics, step=i)

        # -------------------------------------------------------------
        # Evaluation
        # -------------------------------------------------------------
        if (FLAGS.eval_at_start and i == 1) or i % FLAGS.eval_interval == 0:
            eval_model = agent_manager if use_multi_agent else agent
            eval_metrics = _evaluate(eval_model, env, config, use_multi_agent, n_agents_runtime)
            eval_logger.log(eval_metrics, step=i)

        # -------------------------------------------------------------
        # Save
        # -------------------------------------------------------------
        if i % FLAGS.save_interval == 0:
            if use_multi_agent:
                agent_manager.save(FLAGS.save_dir, i)
            else:
                save_agent(agent, FLAGS.save_dir, i)

    train_logger.close()
    eval_logger.close()
    asd_diag_logger.close()


if __name__ == "__main__":
    app.run(main)
