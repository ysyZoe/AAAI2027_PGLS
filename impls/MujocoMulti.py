import copy
import numpy as np


def _get_labels(scenario):
    """
    Return obs_labels and action_labels for each MangoBench locomotion scenario.
    """

    if scenario == "manyagent_ant":
        obs_labels = [
            "root", "root", "root", "root", "root", "root", "root",
            "hip_1", "ankle_1",
            "hip_2", "ankle_2",
            "hip_3", "ankle_3",
            "hip_4", "ankle_4",
            "root", "root", "root", "root", "root", "root",
            "hip_1", "ankle_1",
            "hip_2", "ankle_2",
            "hip_3", "ankle_3",
            "hip_4", "ankle_4",
        ]

        action_labels = [
            "hip_4", "ankle_4",
            "hip_1", "ankle_1",
            "hip_2", "ankle_2",
            "hip_3", "ankle_3",
        ]

    elif scenario == "manyagent_antsoccer":
        obs_labels = [
            "root", "root", "root", "root", "root", "root", "root",
            "hip_1", "ankle_1",
            "hip_2", "ankle_2",
            "hip_3", "ankle_3",
            "hip_4", "ankle_4",
            "ball_x", "ball_y", "ball_z",
            "ball_rot", "ball_rot", "ball_rot", "ball_rot",
            "root", "root", "root", "root", "root", "root",
            "hip_1", "ankle_1",
            "hip_2", "ankle_2",
            "hip_3", "ankle_3",
            "hip_4", "ankle_4",
            "ball_vel", "ball_vel", "ball_vel",
            "ball_vel", "ball_vel", "ball_vel",
        ]

        action_labels = [
            "hip_4", "ankle_4",
            "hip_1", "ankle_1",
            "hip_2", "ankle_2",
            "hip_3", "ankle_3",
        ]

    elif scenario == "manyagent_humanoid":
        obs_labels = [
            "root", "root",

            "abdomen_y", "abdomen_z", "abdomen_x",
            "right_hip_x", "right_hip_z", "right_hip_y",
            "right_knee", "right_ankle_x", "right_ankle_y",
            "left_hip_x", "left_hip_z", "left_hip_y",
            "left_knee", "left_ankle_x", "left_ankle_y",
            "right_shoulder1", "right_shoulder2", "right_elbow",
            "left_shoulder1", "left_shoulder2", "left_elbow",

            "head_height",

            "left_hand_x", "left_hand_y", "left_hand_z",
            "left_foot_x", "left_foot_y", "left_foot_z",
            "right_hand_x", "right_hand_y", "right_hand_z",
            "right_foot_x", "right_foot_y", "right_foot_z",

            "torso_zx", "torso_zy", "torso_zz",

            "center_of_mass_velocity_x",
            "center_of_mass_velocity_y",
            "center_of_mass_velocity_z",

            "root", "root", "root",
            "root", "root", "root",

            "abdomen_y", "abdomen_z", "abdomen_x",
            "right_hip_x", "right_hip_z", "right_hip_y",
            "right_knee", "right_ankle_x", "right_ankle_y",
            "left_hip_x", "left_hip_z", "left_hip_y",
            "left_knee", "left_ankle_x", "left_ankle_y",
            "right_shoulder1", "right_shoulder2", "right_elbow",
            "left_shoulder1", "left_shoulder2", "left_elbow",
        ]

        action_labels = [
            "abdomen_y", "abdomen_z", "abdomen_x",
            "right_hip_x", "right_hip_z", "right_hip_y",
            "right_knee", "right_ankle_x", "right_ankle_y",
            "left_hip_x", "left_hip_z", "left_hip_y",
            "left_knee", "left_ankle_x", "left_ankle_y",
            "right_shoulder1", "right_shoulder2", "right_elbow",
            "left_shoulder1", "left_shoulder2", "left_elbow",
        ]

    else:
        raise Exception(f"UNKNOWN scenario: {scenario}")

    return obs_labels, action_labels


def _build_masks(agent_conf, scenario):
    """
    Build keep masks for local observations and local actions.

    Returns:
        obs_keep_masks: list[np.ndarray], each shape [obs_dim]
        act_keep_masks: list[np.ndarray], each shape [act_dim]
    """

    obs_labels, action_labels = _get_labels(scenario)

    if scenario in ["manyagent_ant", "manyagent_antsoccer"]:

        if agent_conf == "2x4":
            obs_drop0 = np.array(["_3" in x or "_4" in x for x in obs_labels])
            obs_drop1 = np.array(["_1" in x or "_2" in x for x in obs_labels])

            act_drop0 = np.array(["_3" in x or "_4" in x for x in action_labels])
            act_drop1 = np.array(["_1" in x or "_2" in x for x in action_labels])

            obs_keep_masks = [~obs_drop0, ~obs_drop1]
            act_keep_masks = [~act_drop0, ~act_drop1]

        elif agent_conf == "2x4d":
            obs_drop0 = np.array(["_2" in x or "_3" in x for x in obs_labels])
            obs_drop1 = np.array(["_1" in x or "_4" in x for x in obs_labels])

            act_drop0 = np.array(["_2" in x or "_3" in x for x in action_labels])
            act_drop1 = np.array(["_1" in x or "_4" in x for x in action_labels])

            obs_keep_masks = [~obs_drop0, ~obs_drop1]
            act_keep_masks = [~act_drop0, ~act_drop1]

        elif agent_conf == "4x2":
            obs_drop0 = np.array(["_2" in x or "_3" in x or "_4" in x for x in obs_labels])
            obs_drop1 = np.array(["_1" in x or "_3" in x or "_4" in x for x in obs_labels])
            obs_drop2 = np.array(["_1" in x or "_2" in x or "_4" in x for x in obs_labels])
            obs_drop3 = np.array(["_1" in x or "_2" in x or "_3" in x for x in obs_labels])

            act_drop0 = np.array(["_2" in x or "_3" in x or "_4" in x for x in action_labels])
            act_drop1 = np.array(["_1" in x or "_3" in x or "_4" in x for x in action_labels])
            act_drop2 = np.array(["_1" in x or "_2" in x or "_4" in x for x in action_labels])
            act_drop3 = np.array(["_1" in x or "_2" in x or "_3" in x for x in action_labels])

            obs_keep_masks = [~obs_drop0, ~obs_drop1, ~obs_drop2, ~obs_drop3]
            act_keep_masks = [~act_drop0, ~act_drop1, ~act_drop2, ~act_drop3]

        else:
            raise Exception(f"UNKNOWN agent config: {agent_conf}")

    elif scenario == "manyagent_humanoid":

        if agent_conf == "9|12":
            # agent 0: upper body
            obs_drop0 = np.array(
                [
                    "right_hip" in x
                    or "right_knee" in x
                    or "right_ankle" in x
                    or "left_hip" in x
                    or "left_knee" in x
                    or "left_ankle" in x
                    or "left_foot" in x
                    or "right_foot" in x
                    for x in obs_labels
                ]
            )

            # agent 1: lower body
            obs_drop1 = np.array(
                [
                    "abdomen_y" in x
                    or "abdomen_z" in x
                    or "abdomen_x" in x
                    or "right_shoulder" in x
                    or "right_elbow" in x
                    or "left_shoulder" in x
                    or "left_elbow" in x
                    or "left_hand" in x
                    or "right_hand" in x
                    for x in obs_labels
                ]
            )

            act_drop0 = np.array(
                [
                    "right_hip" in x
                    or "right_knee" in x
                    or "right_ankle" in x
                    or "left_hip" in x
                    or "left_knee" in x
                    or "left_ankle" in x
                    for x in action_labels
                ]
            )

            act_drop1 = np.array(
                [
                    "abdomen_y" in x
                    or "abdomen_z" in x
                    or "abdomen_x" in x
                    or "right_shoulder" in x
                    or "right_elbow" in x
                    or "left_shoulder" in x
                    or "left_elbow" in x
                    for x in action_labels
                ]
            )

            obs_keep_masks = [~obs_drop0, ~obs_drop1]
            act_keep_masks = [~act_drop0, ~act_drop1]

        else:
            raise Exception(f"UNKNOWN agent config: {agent_conf}")

    else:
        raise Exception(f"UNKNOWN scenario: {scenario}")

    return obs_keep_masks, act_keep_masks


def _slice_last_dim_if_match(x, keep_mask):
    """
    Slice x[..., keep_mask] only when x last dim matches keep_mask length.
    Otherwise return x unchanged.

    This avoids incorrectly slicing rewards / masks / terminals.
    """
    if not hasattr(x, "shape"):
        return x

    if len(x.shape) == 0:
        return x

    if x.shape[-1] == keep_mask.shape[0]:
        return x[..., keep_mask]

    return x


def _maybe_copy(x):
    try:
        return x.copy()
    except Exception:
        return copy.deepcopy(x)


def batch_partition(batch, agent_conf, scenario):
    """
    Partition full MangoBench locomotion batch into per-agent local batches.

    For each agent i, returns:
        partition_batch_total[i]["observations"]              local obs
        partition_batch_total[i]["next_observations"]         local next obs
        partition_batch_total[i]["actions"]                   local action

        partition_batch_total[i]["global_observations"]       full obs
        partition_batch_total[i]["global_next_observations"]  full next obs

        partition_batch_total[i]["global_value_goals"]        full value goal
        partition_batch_total[i]["global_low_actor_goals"]    full low actor goal
        partition_batch_total[i]["global_high_actor_goals"]   full high actor goal
        partition_batch_total[i]["global_high_actor_targets"] full high target

    In HIQL-CTDE:
        value uses global_* fields
        actor uses local fields
    """

    obs_keep_masks, act_keep_masks = _build_masks(agent_conf, scenario)
    n_agents = len(obs_keep_masks)

    def _stack_local_key(key, keep_masks):
        """Return a true same-transition [B, N, ...] local view when possible."""
        if key not in batch:
            return None
        parts = [
            _slice_last_dim_if_match(batch[key], keep_mask)
            for keep_mask in keep_masks
        ]
        # Counterfactual credit needs a real agent axis. If a scenario has heterogeneous
        # local dimensions, do not fake it by padding here; validation will fail
        # clearly in the downstream credit branch.
        if any(part.shape != parts[0].shape for part in parts):
            return None
        return np.stack(parts, axis=1)

    joint_observations = _stack_local_key("observations", obs_keep_masks)
    joint_next_observations = _stack_local_key("next_observations", obs_keep_masks)
    joint_value_goals = _stack_local_key("value_goals", obs_keep_masks)
    joint_low_actor_goals = _stack_local_key("low_actor_goals", obs_keep_masks)
    joint_high_actor_goals = _stack_local_key("high_actor_goals", obs_keep_masks)
    joint_high_actor_targets = _stack_local_key("high_actor_targets", obs_keep_masks)
    joint_actions = _stack_local_key("actions", act_keep_masks)
    joint_agent_ids = np.arange(n_agents, dtype=np.int32)

    partition_batch_total = {}

    for agent_id in range(n_agents):
        obs_keep = obs_keep_masks[agent_id]
        act_keep = act_keep_masks[agent_id]

        local_batch = {}

        # ------------------------------------------------------------
        # 1. First keep all original keys, but slice local obs/action keys
        # ------------------------------------------------------------
        for key, value in batch.items():

            if key == "actions":
                local_batch[key] = _slice_last_dim_if_match(value, act_keep)

            elif key in [
                "observations",
                "next_observations",
                "goals",
                "value_goals",
                "low_actor_goals",
                "high_actor_goals",
                "high_actor_targets",
            ]:
                local_batch[key] = _slice_last_dim_if_match(value, obs_keep)

            elif key in [
                "rewards",
                "masks",
                "terminals",
                "valids",
                "truncations",
            ]:
                local_batch[key] = value

            else:
                # For safety:
                # If some unknown key has full observation dimension,
                # slice it as local observation.
                local_batch[key] = _slice_last_dim_if_match(value, obs_keep)

        # ------------------------------------------------------------
        # 2. Add centralized CTDE fields
        # ------------------------------------------------------------
        if "observations" in batch:
            local_batch["global_observations"] = batch["observations"]

        if "next_observations" in batch:
            local_batch["global_next_observations"] = batch["next_observations"]

        if "value_goals" in batch:
            local_batch["global_value_goals"] = batch["value_goals"]

        if "low_actor_goals" in batch:
            local_batch["global_low_actor_goals"] = batch["low_actor_goals"]

        if "high_actor_goals" in batch:
            local_batch["global_high_actor_goals"] = batch["high_actor_goals"]

        if "high_actor_targets" in batch:
            local_batch["global_high_actor_targets"] = batch["high_actor_targets"]

        if "high_value_goals" in batch:
            local_batch["global_high_value_goals"] = batch["high_value_goals"]

        if "high_value_option_observations" in batch:
            local_batch["global_high_value_option_observations"] = batch[
                "high_value_option_observations"
            ]

        # Mask of this local agent inside the full/global observation vector.
        # This is used only during centralized training for counterfactual
        # credit assignment. It is never passed to decentralized execution.
        local_batch["global_agent_obs_mask"] = obs_keep.astype(np.bool_)
        # All masks are useful for CTDE-only sequential endpoint credit:
        # build hybrid full states in the original global observation space
        # without feeding flattened joint-local tensors into the value net.
        local_batch["global_agent_obs_masks"] = np.stack(
            [mask.astype(np.bool_) for mask in obs_keep_masks],
            axis=0,
        )

        # Same-team joint local views for counterfactual high-level credit.
        # These are constructed from the current full transition batch before
        # per-agent flattening, so they preserve the real [B, N, ...] alignment.
        if joint_observations is not None:
            local_batch["joint_observations"] = joint_observations
        if joint_next_observations is not None:
            local_batch["joint_next_observations"] = joint_next_observations
        if joint_value_goals is not None:
            local_batch["joint_value_goals"] = joint_value_goals
        if joint_low_actor_goals is not None:
            local_batch["joint_low_actor_goals"] = joint_low_actor_goals
        if joint_high_actor_goals is not None:
            local_batch["joint_high_actor_goals"] = joint_high_actor_goals
        if joint_high_actor_targets is not None:
            local_batch["joint_high_actor_targets"] = joint_high_actor_targets
        if joint_actions is not None:
            local_batch["joint_actions"] = joint_actions
        local_batch["joint_agent_ids"] = joint_agent_ids
        local_batch["agent_id"] = np.asarray(agent_id, dtype=np.int32)
        local_batch["joint_batch_valid"] = np.asarray(
            joint_observations is not None
            and joint_high_actor_goals is not None
            and joint_high_actor_targets is not None
            and joint_actions is not None,
            dtype=np.bool_,
        )

        partition_batch_total[agent_id] = local_batch

    return partition_batch_total


def variable_partition(variable, agent_conf, scenario):
    """
    Partition one full observation/state vector into local observation vectors.

    Args:
        variable:
            shape [obs_dim] or [..., obs_dim]

    Returns:
        list of local variables.
    """
    obs_keep_masks, _ = _build_masks(agent_conf, scenario)

    partitions = []
    for keep_mask in obs_keep_masks:
        part = variable[..., keep_mask]
        partitions.append(_maybe_copy(part))

    return partitions


def variable_combination(variable_part, agent_conf, scenario):
    """
    Combine local action vectors into one full action vector.

    Args:
        variable_part:
            list of local action arrays.
            Each element shape can be [local_action_dim] or [..., local_action_dim].

    Returns:
        full action vector, shape [action_dim] or [..., action_dim]
    """
    _, act_keep_masks = _build_masks(agent_conf, scenario)
    _, action_labels = _get_labels(scenario)

    action_dim = len(action_labels)

    first = variable_part[0]
    leading_shape = first.shape[:-1]
    dtype = first.dtype

    variable = np.zeros(
        (*leading_shape, action_dim),
        dtype=dtype,
    )

    for part, keep_mask in zip(variable_part, act_keep_masks):
        variable[..., keep_mask] = part

    return variable


def get_n_agents(agent_conf, scenario):
    """
    Helper function.
    """
    obs_keep_masks, _ = _build_masks(agent_conf, scenario)
    return len(obs_keep_masks)


def get_local_obs_dims(agent_conf, scenario):
    """
    Return local obs dim for each agent.
    """
    obs_keep_masks, _ = _build_masks(agent_conf, scenario)
    return [int(mask.sum()) for mask in obs_keep_masks]


def get_local_action_dims(agent_conf, scenario):
    """
    Return local action dim for each agent.
    """
    _, act_keep_masks = _build_masks(agent_conf, scenario)
    return [int(mask.sum()) for mask in act_keep_masks]
