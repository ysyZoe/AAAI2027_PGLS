import copy
import os

import jax
import jax.numpy as jnp
import numpy as np

from utils.flax_utils import restore_agent, restore_agent_matching, save_agent
from MujocoMulti import variable_partition, variable_combination


class MultiAgentManager:
    """
    Manage multiple decentralized agents.

    For HIQL-CTDE:
        - each agent receives local observations and local goals;
        - centralized value is used only during training;
        - evaluation calls this manager's sample_actions(),
          which internally partitions full observation into local observations.
    """

    def __init__(
        self,
        agent_class,
        n_agents,
        seed,
        partition_example_batch,
        config,
        agent_conf=None,
        scenario=None,
    ):
        self.agent_class = agent_class
        self.n_agents = n_agents
        self.seed = seed
        self.config = config
        self.agent_conf = agent_conf
        self.scenario = scenario
        self.agents = []

        if len(partition_example_batch) != n_agents:
            raise ValueError(
                f"n_agents={n_agents}, "
                f"but partition_example_batch has {len(partition_example_batch)} agents."
            )

        for agent_id in range(n_agents):
            ex_batch = partition_example_batch[agent_id]

            if "observations" not in ex_batch:
                raise KeyError(f"Agent {agent_id} missing observations.")

            if "actions" not in ex_batch:
                raise KeyError(f"Agent {agent_id} missing actions.")

            create_kwargs = dict(
                seed=seed + agent_id,
                ex_observations=ex_batch["observations"],
                ex_actions=ex_batch["actions"],
                config=config,
            )

            # HIQL-CTDE centralized value needs global observation dimension.
            if "global_observations" in ex_batch:
                create_kwargs["ex_global_observations"] = ex_batch["global_observations"]

            if "joint_observations" in ex_batch:
                create_kwargs["ex_joint_observations"] = ex_batch["joint_observations"]

            try:
                agent = agent_class.create(**create_kwargs)
            except TypeError:
                # Compatible with CTDE agents that do not accept true joint
                # examples, while still preserving global observations.
                create_kwargs_no_joint = dict(create_kwargs)
                create_kwargs_no_joint.pop("ex_joint_observations", None)
                try:
                    agent = agent_class.create(**create_kwargs_no_joint)
                except TypeError:
                    # Compatible with old non-CTDE agents.
                    create_kwargs_no_joint.pop("ex_global_observations", None)
                    agent = agent_class.create(**create_kwargs_no_joint)

            self.agents.append(agent)

    def update(self, partition_batch):
        """Update every local agent."""
        infos = {}

        for agent_id in range(self.n_agents):
            self.agents[agent_id], info = self.agents[agent_id].update(
                partition_batch[agent_id]
            )
            infos[agent_id] = info

        return infos

    def total_loss(self, partition_batch):
        """Compute validation losses for every local agent."""
        infos = {}

        for agent_id in range(self.n_agents):
            _, info = self.agents[agent_id].total_loss(
                partition_batch[agent_id],
                grad_params=None,
            )
            infos[agent_id] = info

        return infos

    def diagnostics(self, partition_batch, rng):
        """Run logging-only diagnostics for every local agent."""
        rngs = jax.random.split(rng, self.n_agents)
        infos = {}
        for agent_id in range(self.n_agents):
            infos[agent_id] = self.agents[agent_id].diagnostics(
                partition_batch[agent_id],
                rngs[agent_id],
            )
        return infos

    def sample_actions(
        self,
        observations,
        goals=None,
        seed=None,
        temperature=1.0,
        **kwargs,
    ):
        """
        Unified action interface for evaluation.

        Input:
            observations:
                full observation, shape [obs_dim] or [B, obs_dim]

            goals:
                full goal, shape [obs_dim] or [B, obs_dim]

        Output:
            full action, shape [act_dim] or [B, act_dim]

        This keeps decentralized execution:
            full obs -> local obs_i -> agent_i action_i -> full action
        """
        if self.agent_conf is None or self.scenario is None:
            raise ValueError(
                "MultiAgentManager.sample_actions requires agent_conf and scenario. "
                "Please pass agent_conf=FLAGS.agent_conf and scenario=FLAGS.scenario "
                "when creating MultiAgentManager."
            )

        obs_np = np.asarray(observations)

        # Evaluation sometimes gives one observation [D], sometimes [B, D].
        was_unbatched = obs_np.ndim == 1
        if was_unbatched:
            obs_np = obs_np[None, :]

        if goals is None:
            goals_np = obs_np
        else:
            goals_np = np.asarray(goals)
            if goals_np.ndim == 1:
                goals_np = goals_np[None, :]

        # Split full observation / goal into local parts.
        local_obs_list = variable_partition(
            obs_np,
            agent_conf=self.agent_conf,
            scenario=self.scenario,
        )

        local_goal_list = variable_partition(
            goals_np,
            agent_conf=self.agent_conf,
            scenario=self.scenario,
        )

        if seed is None:
            seed = jax.random.PRNGKey(0)

        # supply_rng usually passes a JAX PRNGKey.
        if isinstance(seed, (int, np.integer)):
            seed = jax.random.PRNGKey(int(seed))

        keys = jax.random.split(seed, self.n_agents)

        local_action_list = []

        for agent_id in range(self.n_agents):
            action_i = self.agents[agent_id].sample_actions(
                observations=jnp.asarray(local_obs_list[agent_id]),
                goals=jnp.asarray(local_goal_list[agent_id]),
                seed=keys[agent_id],
                temperature=temperature,
            )

            local_action_list.append(np.asarray(action_i))

        full_action = variable_combination(
            local_action_list,
            agent_conf=self.agent_conf,
            scenario=self.scenario,
        )

        if was_unbatched:
            full_action = full_action[0]

        return jnp.asarray(full_action)

    def deepcopy(self, to_cpu=False):
        """Return a copy for evaluation."""
        copied = copy.deepcopy(self)

        if to_cpu:
            cpu = jax.devices("cpu")[0]
            copied.agents = [
                jax.device_put(agent, device=cpu)
                for agent in copied.agents
            ]

        return copied

    def save(self, save_dir, step):
        """Save all agents separately."""
        for agent_id, agent in enumerate(self.agents):
            agent_dir = os.path.join(save_dir, f"agent_{agent_id}")
            os.makedirs(agent_dir, exist_ok=True)
            save_agent(agent, agent_dir, step)

    def restore(self, restore_path, restore_epoch, require_per_agent=False):
        """
        Restore all agents separately.

        Expected:
            restore_path/
                agent_0/
                agent_1/
        """
        restored_agents = []

        for agent_id, agent in enumerate(self.agents):
            agent_dir = os.path.join(restore_path, f"agent_{agent_id}")

            if os.path.isdir(agent_dir):
                restored_agent = restore_agent(
                    agent,
                    agent_dir,
                    restore_epoch,
                )
            elif require_per_agent:
                raise FileNotFoundError(f"Missing per-agent checkpoint directory: {agent_dir}")
            else:
                restored_agent = restore_agent(
                    agent,
                    restore_path,
                    restore_epoch,
                )

            restored_agents.append(restored_agent)

        self.agents = restored_agents

    def restore_matching(self, restore_path, restore_epoch):
        """Restore common modules for a controlled diagnostic fork."""
        restored_agents = []
        for agent_id, agent in enumerate(self.agents):
            agent_dir = os.path.join(restore_path, f"agent_{agent_id}")
            if not os.path.exists(agent_dir):
                raise FileNotFoundError(
                    f"Missing per-agent checkpoint directory: {agent_dir}"
                )
            restored_agents.append(
                restore_agent_matching(agent, agent_dir, restore_epoch)
            )
        self.agents = restored_agents

    def __len__(self):
        return self.n_agents

    def __getitem__(self, idx):
        return self.agents[idx]
