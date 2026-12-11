import csv
import os

import flax
import jax
import jax.numpy as jnp
from flax.traverse_util import flatten_dict


def tree_l2_norm(tree):
    leaves = jax.tree_util.tree_leaves(tree)
    if not leaves:
        return jnp.array(0.0)
    return jnp.sqrt(sum(jnp.sum(jnp.square(x)) for x in leaves))


def tree_subtract(a, b):
    return jax.tree_util.tree_map(lambda x, y: x - y, a, b)


def pytree_copy(tree):
    return jax.tree_util.tree_map(lambda x: jnp.array(x), tree)


def get_param_subtree(params, module_key):
    return params[module_key] if module_key in params else {}


def log_param_keys(params):
    flat = flatten_dict(flax.core.unfreeze(params), sep="/")
    print("===== PARAM KEYS CONTAINING goal_rep / value_goal_rep =====")
    for key in flat:
        if (
            "goal_rep" in key
            or "value_goal_rep" in key
            or "raw_goal_teacher" in key
        ):
            print(key)
    print("===== END PARAM KEYS =====")


def slice_batch(batch, max_samples):
    """Slice only tensors whose leading dimension is the replay batch size."""
    batch_size = int(batch["observations"].shape[0])

    def maybe_slice(x):
        shape = getattr(x, "shape", ())
        if len(shape) > 0 and shape[0] == batch_size:
            return x[:max_samples]
        return x

    return jax.tree_util.tree_map(maybe_slice, batch)


def grad_diagnostics_unjitted(agent, batch):
    """Measure separate loss gradients without wrapping the diagnostic in jit."""
    params = agent.network.params

    def value_loss_fn(p):
        loss, _ = agent.value_loss(batch, p)
        return loss

    def low_loss_fn(p):
        loss, _ = agent.low_actor_loss(batch, p)
        return loss

    def high_loss_fn(p):
        loss, _ = agent.high_actor_loss(batch, p)
        return loss

    value_loss, grad_value = jax.value_and_grad(value_loss_fn)(params)
    low_loss, grad_low = jax.value_and_grad(low_loss_fn)(params)
    high_loss, grad_high = jax.value_and_grad(high_loss_fn)(params)

    return {
        "diag/loss_v": float(value_loss),
        "diag/loss_low": float(low_loss),
        "diag/loss_high": float(high_loss),
        "diag/grad_goal_rep_from_V": float(
            tree_l2_norm(get_param_subtree(grad_value, "modules_goal_rep"))
        ),
        "diag/grad_goal_rep_from_low": float(
            tree_l2_norm(get_param_subtree(grad_low, "modules_goal_rep"))
        ),
        "diag/grad_goal_rep_from_high": float(
            tree_l2_norm(get_param_subtree(grad_high, "modules_goal_rep"))
        ),
        "diag/grad_value_from_V": float(
            tree_l2_norm(get_param_subtree(grad_value, "modules_value"))
        ),
        "diag/grad_low_value_from_V": float(
            tree_l2_norm(get_param_subtree(grad_value, "modules_low_value"))
        ),
        "diag/grad_team_high_value_from_V": float(
            tree_l2_norm(
                get_param_subtree(grad_value, "modules_team_high_value")
            )
        ),
        "diag/grad_low_actor_from_low": float(
            tree_l2_norm(get_param_subtree(grad_low, "modules_low_actor"))
        ),
        "diag/grad_high_actor_from_high": float(
            tree_l2_norm(get_param_subtree(grad_high, "modules_high_actor"))
        ),
        "diag/grad_value_goal_rep_from_V": float(
            tree_l2_norm(get_param_subtree(grad_value, "modules_value_goal_rep"))
        ),
        "diag/grad_value_goal_rep_from_low": float(
            tree_l2_norm(get_param_subtree(grad_low, "modules_value_goal_rep"))
        ),
        "diag/grad_value_goal_rep_from_high": float(
            tree_l2_norm(get_param_subtree(grad_high, "modules_value_goal_rep"))
        ),
    }


def aw_asd_grad_diagnostics_unjitted(agent, batch):
    """Measure the three AW-ASD gradient destinations when it is enabled."""
    if not bool(agent.config.get("use_aw_asd", False)):
        return {}

    params = agent.network.params

    def asd_loss_fn(p):
        loss, _ = agent.aw_asd_loss(batch, p)
        return loss

    asd_loss, grad_asd = jax.value_and_grad(asd_loss_fn)(params)
    return {
        "diag/loss_aw_asd": float(asd_loss),
        "diag/grad_goal_rep_from_aw_asd": float(
            tree_l2_norm(get_param_subtree(grad_asd, "modules_goal_rep"))
        ),
        "diag/grad_raw_goal_teacher_from_aw_asd": float(
            tree_l2_norm(get_param_subtree(grad_asd, "modules_raw_goal_teacher"))
        ),
        "diag/grad_low_actor_from_aw_asd": float(
            tree_l2_norm(get_param_subtree(grad_asd, "modules_low_actor"))
        ),
    }


def initialize_goal_rep_diagnostics(agent, batch):
    params = agent.network.params
    if "modules_goal_rep" not in params:
        raise KeyError("Expected actor-side params['modules_goal_rep'], but it is absent.")
    probe_obs = batch["observations"]
    probe_goals = batch["low_actor_goals"]
    probe_input = jnp.concatenate([probe_obs, probe_goals], axis=-1)
    probe_output = agent.network.select("goal_rep")(probe_input)
    return {
        "init_goal_rep_params": pytree_copy(params["modules_goal_rep"]),
        "probe_input": jax.lax.stop_gradient(probe_input),
        "init_probe_output": jax.lax.stop_gradient(probe_output),
    }


def goal_rep_drift_diagnostics(agent, state):
    current = agent.network.params["modules_goal_rep"]
    initial = state["init_goal_rep_params"]
    parameter_drift = tree_l2_norm(tree_subtract(current, initial))
    initial_parameter_norm = tree_l2_norm(initial)

    current_output = agent.network.select("goal_rep")(state["probe_input"])
    output_difference = current_output - state["init_probe_output"]
    output_drift = jnp.sqrt(jnp.mean(jnp.sum(output_difference ** 2, axis=-1)))
    initial_output_norm = jnp.sqrt(
        jnp.mean(jnp.sum(state["init_probe_output"] ** 2, axis=-1))
    )

    return {
        "diag/goal_rep_param_norm": float(tree_l2_norm(current)),
        "diag/goal_rep_param_drift_abs": float(parameter_drift),
        "diag/goal_rep_param_drift_rel": float(
            parameter_drift / (initial_parameter_norm + 1e-8)
        ),
        "diag/goal_rep_output_drift_abs": float(output_drift),
        "diag/goal_rep_output_drift_rel": float(
            output_drift / (initial_output_norm + 1e-8)
        ),
    }


def append_diag_csv(path, step, agent_id, info):
    exists = os.path.exists(path)
    fieldnames = ["step", "agent_id", *info.keys()]
    with open(path, "a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow({"step": step, "agent_id": agent_id, **info})


def run_goal_rep_diagnostics(agent, batch, state, max_samples):
    small_batch = slice_batch(batch, max_samples)
    info = grad_diagnostics_unjitted(agent, small_batch)
    info.update(aw_asd_grad_diagnostics_unjitted(agent, small_batch))
    info.update(goal_rep_drift_diagnostics(agent, state))
    return info
