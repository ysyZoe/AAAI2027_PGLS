from typing import Any

import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
import ml_collections
import optax

from utils.encoders import GCEncoder, encoder_modules
from utils.flax_utils import ModuleDict, TrainState, nonpytree_field
from utils.networks import (
    MLP,
    GCActor,
    GCDiscreteActor,
    GCFlowVectorField,
    GCValue,
    Identity,
    LengthNormalize,
)


class HIQLAgent(flax.struct.PyTreeNode):
    """
    HIQL-CTDE Agent.

    CTDE logic:
        - value and target_value use global_observations and global goals;
        - high_actor and low_actor use only local observations and local goals;
        - sample_actions for execution only requires local observations and local goals.
    """

    rng: Any
    network: Any
    config: Any = nonpytree_field()

    @staticmethod
    def expectile_loss(adv, diff, expectile):
        weight = jnp.where(adv >= 0, expectile, 1.0 - expectile)
        return weight * (diff ** 2)

    @staticmethod
    def _get(batch, key, fallback_key=None):
        if key in batch:
            return batch[key]
        if fallback_key is not None:
            return batch[fallback_key]
        raise KeyError(f"Missing key {key} in batch.")

    def value_loss(self, batch, grad_params):
        """
        Centralized value loss.

        Original HIQL:
            V(o_i, g_i)

        HIQL-CTDE:
            V(s_global, g_global)

        Required batch keys:
            global_observations
            global_next_observations
            global_value_goals

        If these keys are missing, the implementation falls back to standard single-agent HIQL.
        """
        obs_g = self._get(batch, "global_observations", "observations")
        next_obs_g = self._get(batch, "global_next_observations", "next_observations")
        value_goals_g = self._get(batch, "global_value_goals", "value_goals")

        next_v1_t, next_v2_t = self.network.select("target_value")(
            next_obs_g,
            value_goals_g,
        )
        next_v_t = jnp.minimum(next_v1_t, next_v2_t)

        q = batch["rewards"] + self.config["discount"] * batch["masks"] * next_v_t

        v1_t, v2_t = self.network.select("target_value")(
            obs_g,
            value_goals_g,
        )
        v_t = (v1_t + v2_t) / 2.0
        adv = q - v_t

        q1 = batch["rewards"] + self.config["discount"] * batch["masks"] * next_v1_t
        q2 = batch["rewards"] + self.config["discount"] * batch["masks"] * next_v2_t

        v1, v2 = self.network.select("value")(
            obs_g,
            value_goals_g,
            params=grad_params,
        )
        v = (v1 + v2) / 2.0

        value_loss1 = self.expectile_loss(
            adv,
            q1 - v1,
            self.config["expectile"],
        ).mean()
        value_loss2 = self.expectile_loss(
            adv,
            q2 - v2,
            self.config["expectile"],
        ).mean()

        value_loss = value_loss1 + value_loss2

        return value_loss, {
            "value_loss": value_loss,
            "v_mean": v.mean(),
            "v_max": v.max(),
            "v_min": v.min(),
            "adv_mean": adv.mean(),
        }

    def _local_low_adv(self, batch):
        obs_l = batch["observations"]
        next_obs_l = batch["next_observations"]
        low_goals_l = batch["low_actor_goals"]

        v1, v2 = self.network.select("local_value")(obs_l, low_goals_l)
        nv1, nv2 = self.network.select("local_value")(next_obs_l, low_goals_l)
        v = (v1 + v2) / 2.0
        nv = (nv1 + nv2) / 2.0
        return nv - v

    def _central_low_adv(self, batch):
        obs_g = self._get(batch, "global_observations", "observations")
        next_obs_g = self._get(
            batch, "global_next_observations", "next_observations"
        )
        low_goals_g = self._get(
            batch, "global_low_actor_goals", "low_actor_goals"
        )

        v1, v2 = self.network.select("value")(obs_g, low_goals_g)
        nv1, nv2 = self.network.select("value")(next_obs_g, low_goals_g)
        v = (v1 + v2) / 2.0
        nv = (nv1 + nv2) / 2.0
        return nv - v

    def _awr_weight_from_adv(self, adv):
        exp_a = jnp.exp(adv * self.config["low_alpha"])
        return jnp.minimum(exp_a, 100.0)

    def low_adv_weight(self, batch):
        """Return low-level AWR weights shared by actor and AW-ASD.

        uniform_scaled keeps sample weights identical, but matches the mean
        scale of central advantage weights within the current batch.  This
        isolates sample prioritization from average gradient magnitude.
        """
        mode = self.config["aw_asd_weighting"]
        if mode == "uniform":
            weights = jnp.ones(batch["actions"].shape[:-1])
            adv = jnp.zeros_like(weights)
            return weights, adv

        if mode == "uniform_scaled":
            central_adv = self._central_low_adv(batch)
            central_weight = self._awr_weight_from_adv(central_adv)
            weights = jnp.ones_like(central_weight) * jnp.mean(central_weight)
            return (
                jax.lax.stop_gradient(weights),
                jax.lax.stop_gradient(central_adv),
            )

        if mode == "local":
            adv = self._local_low_adv(batch)
            exp_a = self._awr_weight_from_adv(adv)
            return jax.lax.stop_gradient(exp_a), jax.lax.stop_gradient(adv)

        if mode != "central":
            raise ValueError(
                f"Unknown aw_asd_weighting={mode}. "
                "Expected central, local, uniform, or uniform_scaled."
            )

        adv = self._central_low_adv(batch)
        exp_a = self._awr_weight_from_adv(adv)
        return jax.lax.stop_gradient(exp_a), jax.lax.stop_gradient(adv)

    def local_value_loss(self, batch, grad_params):
        """Local value loss used only to form local-advantage sample weights."""
        obs_l = batch["observations"]
        next_obs_l = batch["next_observations"]
        value_goals_l = batch["value_goals"]

        next_v1_t, next_v2_t = self.network.select("target_local_value")(
            next_obs_l,
            value_goals_l,
        )
        next_v_t = jnp.minimum(next_v1_t, next_v2_t)

        q = batch["rewards"] + self.config["discount"] * batch["masks"] * next_v_t

        v1_t, v2_t = self.network.select("target_local_value")(
            obs_l,
            value_goals_l,
        )
        v_t = (v1_t + v2_t) / 2.0
        adv = q - v_t

        q1 = batch["rewards"] + self.config["discount"] * batch["masks"] * next_v1_t
        q2 = batch["rewards"] + self.config["discount"] * batch["masks"] * next_v2_t

        v1, v2 = self.network.select("local_value")(
            obs_l,
            value_goals_l,
            params=grad_params,
        )
        v = (v1 + v2) / 2.0

        value_loss1 = self.expectile_loss(
            adv,
            q1 - v1,
            self.config["expectile"],
        ).mean()
        value_loss2 = self.expectile_loss(
            adv,
            q2 - v2,
            self.config["expectile"],
        ).mean()

        value_loss = value_loss1 + value_loss2
        return value_loss, {
            "value_loss": value_loss,
            "v_mean": v.mean(),
            "v_max": v.max(),
            "v_min": v.min(),
            "adv_mean": adv.mean(),
        }

    @staticmethod
    def _tree_l2_norm(tree):
        leaves = jax.tree_util.tree_leaves(tree)
        total = jnp.array(0.0)
        for leaf in leaves:
            total = total + jnp.sum(jnp.square(leaf))
        return jnp.sqrt(total)

    def _goal_rep_grad_norm(self, loss_fn, grad_params):
        if grad_params is None:
            return jnp.array(0.0)
        grads = jax.grad(loss_fn)(grad_params)
        if grads is None:
            return jnp.array(0.0)
        return self._tree_l2_norm(grads["modules_goal_rep"])

    def _flow_match_batch(self, actions, rng):
        noise_rng, time_rng = jax.random.split(rng)
        a0 = jax.random.normal(noise_rng, actions.shape)
        t = jax.random.uniform(time_rng, (*actions.shape[:-1], 1))
        a_t = (1.0 - t) * a0 + t * actions
        target_v = actions - a0
        return a0, t, a_t, target_v

    def _integrate_flow_actions(
        self,
        module_name,
        observations,
        goals,
        rng,
        params=None,
    ):
        actions = jax.random.normal(
            rng,
            (observations.shape[0], self.config["action_dim"]),
        )
        steps = self.config["flow_treg_steps"]
        dt = 1.0 / steps
        for step in range(steps):
            t = jnp.full((observations.shape[0], 1), step / steps)
            velocity = self.network.select(module_name)(
                actions,
                t,
                observations,
                goals,
                params=params,
            )
            actions = actions + dt * velocity

        unclipped_actions = actions
        if self.config["flow_action_clip"]:
            actions = jnp.clip(
                actions,
                -self.config["flow_action_clip_value"],
                self.config["flow_action_clip_value"],
            )
        clip_ratio = jnp.mean(
            jnp.abs(unclipped_actions) > self.config["flow_action_clip_value"]
        )
        return actions, unclipped_actions, clip_ratio

    def _guidance_diag_length_normalize(self, z):
        return z / (jnp.linalg.norm(z, axis=-1, keepdims=True) + 1e-8) * jnp.sqrt(
            z.shape[-1]
        )

    @jax.jit
    def guidance_diagnostic(self, batch, rng):
        """Measure local execution geometry without changing any train target."""
        obs_l = batch["observations"]
        actions = batch["actions"]
        low_goals_l = batch["low_actor_goals"]
        z = self.network.select("goal_rep")(
            jnp.concatenate([obs_l, low_goals_l], axis=-1)
        )

        def log_prob_sum(z_in):
            dist = self.network.select("low_actor")(
                obs_l,
                z_in,
                goal_encoded=True,
            )
            return dist.log_prob(actions).sum()

        grad = jax.grad(log_prob_sum)(z)
        grad_norm_per_sample = jnp.linalg.norm(grad, axis=-1, keepdims=True)
        grad_dir = grad / (grad_norm_per_sample + 1e-8)
        random_dir = jax.random.normal(rng, z.shape)
        random_dir = random_dir / (
            jnp.linalg.norm(random_dir, axis=-1, keepdims=True) + 1e-8
        )
        eta = self.config["guidance_diag_eta"]
        z_pos = z + eta * grad_dir
        z_rev = z - eta * grad_dir
        z_rand = z + eta * random_dir
        if self.config["guidance_diag_length_normalize"]:
            z_pos = self._guidance_diag_length_normalize(z_pos)
            z_rev = self._guidance_diag_length_normalize(z_rev)
            z_rand = self._guidance_diag_length_normalize(z_rand)

        def action_log_prob(z_in):
            return self.network.select("low_actor")(
                obs_l,
                z_in,
                goal_encoded=True,
            ).log_prob(actions)

        base_logp = action_log_prob(z)
        pos_logp = action_log_prob(z_pos)
        rev_logp = action_log_prob(z_rev)
        rand_logp = action_log_prob(z_rand)
        delta_pos = pos_logp - base_logp
        delta_rev = rev_logp - base_logp
        delta_rand = rand_logp - base_logp
        dir_score = delta_pos - delta_rev
        clean_score = (delta_pos - delta_rand) + (delta_rand - delta_rev)
        return {
            "guidance_diag/base_logp": base_logp.mean(),
            "guidance_diag/pos_logp": pos_logp.mean(),
            "guidance_diag/rev_logp": rev_logp.mean(),
            "guidance_diag/rand_logp": rand_logp.mean(),
            "guidance_diag/delta_pos": delta_pos.mean(),
            "guidance_diag/delta_rev": delta_rev.mean(),
            "guidance_diag/delta_rand": delta_rand.mean(),
            "guidance_diag/dir_score": dir_score.mean(),
            "guidance_diag/clean_score": clean_score.mean(),
            "guidance_diag/step_norm_pos": jnp.linalg.norm(
                z_pos - z, axis=-1
            ).mean(),
            "guidance_diag/step_norm_rev": jnp.linalg.norm(
                z_rev - z, axis=-1
            ).mean(),
            "guidance_diag/step_norm_rand": jnp.linalg.norm(
                z_rand - z, axis=-1
            ).mean(),
            "guidance_diag/grad_norm": grad_norm_per_sample.mean(),
        }

    @jax.jit
    def teacher_student_diagnostic(self, batch):
        """Evaluate the local raw-goal teacher and latent low-actor student."""
        obs_l = batch["observations"]
        low_goals_l = batch["low_actor_goals"]
        actions = batch["actions"]
        weights, _ = self.low_adv_weight(batch)
        teacher_dist = self.network.select("raw_goal_teacher")(obs_l, low_goals_l)
        goal_reps = self.network.select("goal_rep")(
            jnp.concatenate([obs_l, low_goals_l], axis=-1)
        )
        student_dist = self.network.select("low_actor")(
            obs_l,
            goal_reps,
            goal_encoded=True,
        )
        teacher_mean = jax.lax.stop_gradient(teacher_dist.mode())
        student_mean = student_dist.mode()
        return {
            "teacher_diag/teacher_action_mse": jnp.mean(
                (teacher_mean - actions) ** 2
            ),
            "teacher_diag/student_action_mse": jnp.mean(
                (student_mean - actions) ** 2
            ),
            "teacher_diag/teacher_student_mse": jnp.mean(
                (student_mean - teacher_mean) ** 2
            ),
            "teacher_diag/teacher_log_prob": teacher_dist.log_prob(actions).mean(),
            "teacher_diag/student_log_prob": student_dist.log_prob(actions).mean(),
            "teacher_diag/weight_mean": weights.mean(),
            "teacher_diag/weight_max": weights.max(),
            "teacher_diag/weight_std": weights.std(),
        }

    def diagnostics(self, batch, rng):
        """Run configured diagnostics outside total_loss and update."""
        info = {}
        if self.config["use_guidance_diagnostic"]:
            info.update(self.guidance_diagnostic(batch, rng))
        if self.config["log_teacher_student_diag"]:
            info.update(self.teacher_student_diagnostic(batch))
        return info

    def low_actor_loss(self, batch, grad_params, rng=None):
        """
        Decentralized low-level actor loss.

        Actor inputs:
            local observations
            local low_actor_goals

        Advantage estimate:
            centralized V(global_observations, global_low_actor_goals)
        """
        obs_l = batch["observations"]
        low_goals_l = batch["low_actor_goals"]
        actions = batch["actions"]

        exp_a, adv = self.low_adv_weight(batch)

        if self.config["use_flow_low_actor"]:
            _, t, a_t, target_v = self._flow_match_batch(actions, rng)
            goal_reps = self.network.select("goal_rep")(
                jnp.concatenate([obs_l, low_goals_l], axis=-1),
                params=grad_params,
            )
            pred_v = self.network.select("flow_low_actor")(
                a_t,
                t,
                obs_l,
                goal_reps,
                params=grad_params,
            )
            per_sample = jnp.sum((pred_v - target_v) ** 2, axis=-1)
            actor_loss = (exp_a * per_sample).mean()
            gen_actions, _, clip_ratio = self._integrate_flow_actions(
                "flow_low_actor",
                obs_l,
                goal_reps,
                rng,
                params=grad_params,
            )
            return actor_loss, {
                "actor_loss": actor_loss,
                "adv": adv.mean(),
                "flow_mse": per_sample.mean(),
                "weight_mean": exp_a.mean(),
                "weight_max": exp_a.max(),
                "vector_norm": jnp.linalg.norm(pred_v, axis=-1).mean(),
                "action_norm": jnp.linalg.norm(gen_actions, axis=-1).mean(),
                "action_clip_ratio": clip_ratio,
            }

        goal_reps = self.network.select("goal_rep")(
            jnp.concatenate([obs_l, low_goals_l], axis=-1),
            params=grad_params,
        )

        if not self.config["low_actor_rep_grad"]:
            goal_reps = jax.lax.stop_gradient(goal_reps)

        dist = self.network.select("low_actor")(
            obs_l,
            goal_reps,
            goal_encoded=True,
            params=grad_params,
        )

        log_prob = dist.log_prob(actions)
        actor_loss = -(exp_a * log_prob).mean()

        actor_info = {
            "actor_loss": actor_loss,
            "adv": adv.mean(),
            "bc_log_prob": log_prob.mean(),
            "weight_mean": exp_a.mean(),
            "weight_max": exp_a.max(),
            "weight_std": exp_a.std(),
        }

        if not self.config["discrete"]:
            actor_info.update(
                {
                    "mse": jnp.mean((dist.mode() - actions) ** 2),
                    "std": jnp.mean(dist.scale_diag),
                }
            )

        return actor_loss, actor_info

    def aw_asd_loss(self, batch, grad_params):
        """Advantage-weighted action-sufficiency distillation.

        A training-only raw-goal teacher q(a_i | o_i, g_i^L) is fitted with
        the same low-level AWR weights as the existing low actor.  Its action
        mean is then distilled into the latent student
        pi_l(a_i | o_i, phi_i(o_i, g_i^L)).  The teacher target is detached,
        while the student path deliberately remains differentiable through
        modules_goal_rep even when low_actor_rep_grad=False.
        """
        obs_l = batch["observations"]
        low_goals_l = batch["low_actor_goals"]
        actions = batch["actions"]
        exp_a, adv = self.low_adv_weight(batch)

        teacher_dist = self.network.select("raw_goal_teacher")(
            obs_l,
            low_goals_l,
            params=grad_params,
        )
        teacher_log_prob = teacher_dist.log_prob(actions)
        teacher_loss = -(exp_a * teacher_log_prob).mean()

        goal_reps = self.network.select("goal_rep")(
            jnp.concatenate([obs_l, low_goals_l], axis=-1),
            params=grad_params,
        )
        student_dist = self.network.select("low_actor")(
            obs_l,
            goal_reps,
            goal_encoded=True,
            params=grad_params,
        )
        student_log_prob = student_dist.log_prob(actions)

        if self.config["discrete"]:
            distill_loss = jnp.array(0.0)
            info = {
                "teacher_loss": teacher_loss,
                "distill_loss": distill_loss,
                "teacher_log_prob": teacher_log_prob.mean(),
                "student_log_prob": student_log_prob.mean(),
                "adv": adv.mean(),
                "weight_mean": exp_a.mean(),
                "weight_max": exp_a.max(),
                "weight_std": exp_a.std(),
            }
        else:
            teacher_mean_for_target = teacher_dist.mode()
            if self.config["aw_asd_stop_teacher"]:
                teacher_mean_for_target = jax.lax.stop_gradient(
                    teacher_mean_for_target
                )
            if self.config["aw_asd_shuffle_teacher"]:
                teacher_mean_for_target = jnp.roll(
                    teacher_mean_for_target,
                    shift=1,
                    axis=0,
                )

            student_mean = student_dist.mode()
            per_sample_mse = jnp.sum(
                (student_mean - teacher_mean_for_target) ** 2,
                axis=-1,
            )
            distill_loss = (exp_a * per_sample_mse).mean()
            mean_l2 = jnp.sqrt(jnp.mean(per_sample_mse))
            info = {
                "teacher_loss": teacher_loss,
                "distill_loss": distill_loss,
                "teacher_log_prob": teacher_log_prob.mean(),
                "student_log_prob": student_log_prob.mean(),
                "teacher_mse": jnp.mean((teacher_dist.mode() - actions) ** 2),
                "student_mse": jnp.mean((student_mean - actions) ** 2),
                "teacher_student_mean_l2": mean_l2,
                "adv": adv.mean(),
                "weight_mean": exp_a.mean(),
                "weight_max": exp_a.max(),
                "weight_std": exp_a.std(),
                "shuffle_teacher": jnp.array(
                    float(self.config["aw_asd_shuffle_teacher"])
                ),
            }

        total_loss = (
            self.config["aw_asd_teacher_coef"] * teacher_loss
            + self.config["aw_asd_distill_coef"] * distill_loss
        )
        info["loss"] = total_loss
        return total_loss, info

    def flow_treg_loss(self, batch, grad_params, rng):
        """Training-only flow teacher and vector-field distillation losses."""
        obs_l = batch["observations"]
        low_goals_l = batch["low_actor_goals"]
        actions = batch["actions"]
        exp_a, _ = self.low_adv_weight(batch)
        fm_rng, action_rng = jax.random.split(rng)
        _, t, a_t, target_v = self._flow_match_batch(actions, fm_rng)

        teacher_v = self.network.select("flow_raw_goal_teacher")(
            a_t, t, obs_l, low_goals_l, params=grad_params,
        )
        teacher_per_sample = jnp.sum((teacher_v - target_v) ** 2, axis=-1)
        teacher_loss = (exp_a * teacher_per_sample).mean()

        goal_reps = self.network.select("goal_rep")(
            jnp.concatenate([obs_l, low_goals_l], axis=-1),
            params=grad_params,
        )
        low_v = self.network.select("flow_low_actor")(
            a_t, t, obs_l, goal_reps, params=grad_params,
        )
        teacher_target = jax.lax.stop_gradient(teacher_v)
        vfd_per_sample = jnp.sum((low_v - teacher_target) ** 2, axis=-1)
        vfd_loss = (exp_a * vfd_per_sample).mean()

        total_loss = (
            self.config["flow_teacher_coef"] * teacher_loss
            + self.config["flow_vfd_coef"] * vfd_loss
        )
        gen_actions, _, clip_ratio = self._integrate_flow_actions(
            "flow_low_actor", obs_l, goal_reps, action_rng, params=grad_params,
        )
        return total_loss, {
            "loss": total_loss,
            "teacher_fm_loss": teacher_loss,
            "vfd_loss": vfd_loss,
            "vector_norm_low": jnp.linalg.norm(low_v, axis=-1).mean(),
            "vector_norm_teacher": jnp.linalg.norm(teacher_target, axis=-1).mean(),
            "action_norm": jnp.linalg.norm(gen_actions, axis=-1).mean(),
            "action_clip_ratio": clip_ratio,
        }

    def high_actor_loss(self, batch, grad_params):
        """
        Decentralized high-level actor loss.

        Actor inputs:
            local observations
            local high_actor_goals

        Target:
            local high_actor_targets -> local goal representation

        Advantage estimate:
            centralized V(global_observations, global_high_actor_goals)
        """
        obs_l = batch["observations"]
        high_goals_l = batch["high_actor_goals"]
        high_targets_l = batch["high_actor_targets"]

        obs_g = self._get(batch, "global_observations", "observations")
        high_goals_g = self._get(batch, "global_high_actor_goals", "high_actor_goals")
        high_targets_g = self._get(batch, "global_high_actor_targets", "high_actor_targets")

        v1, v2 = self.network.select("value")(
            obs_g,
            high_goals_g,
        )
        nv1, nv2 = self.network.select("value")(
            high_targets_g,
            high_goals_g,
        )

        v = (v1 + v2) / 2.0
        nv = (nv1 + nv2) / 2.0
        adv = nv - v

        exp_a = jnp.exp(adv * self.config["high_alpha"])
        exp_a = jnp.minimum(exp_a, 100.0)

        dist = self.network.select("high_actor")(
            obs_l,
            high_goals_l,
            params=grad_params,
        )

        target = self.network.select("goal_rep")(
            jnp.concatenate([obs_l, high_targets_l], axis=-1),
        )
        target = jax.lax.stop_gradient(target)

        log_prob = dist.log_prob(target)
        actor_loss = -(exp_a * log_prob).mean()

        return actor_loss, {
            "actor_loss": actor_loss,
            "adv": adv.mean(),
            "bc_log_prob": log_prob.mean(),
            "mse": jnp.mean((dist.mode() - target) ** 2),
            "std": jnp.mean(dist.scale_diag),
        }

    @jax.jit
    def total_loss(self, batch, grad_params, rng=None):
        info = {}
        if rng is None:
            rng = jax.random.PRNGKey(0)
        low_rng, flow_rng, diag_rng = jax.random.split(rng, 3)

        value_loss, value_info = self.value_loss(batch, grad_params)
        for k, v in value_info.items():
            info[f"value/{k}"] = v

        local_value_loss = jnp.array(0.0)
        if self.config["aw_asd_weighting"] == "local":
            local_value_loss, local_value_info = self.local_value_loss(
                batch,
                grad_params,
            )
            for k, v in local_value_info.items():
                info[f"local_value/{k}"] = v

        low_actor_loss, low_actor_info = self.low_actor_loss(
            batch,
            grad_params,
            rng=low_rng,
        )
        for k, v in low_actor_info.items():
            info[f"low_actor/{k}"] = v
        if self.config["use_flow_low_actor"]:
            info["flow/low_fm_loss"] = low_actor_loss
            if "action_norm" in low_actor_info:
                info["flow/action_norm"] = low_actor_info["action_norm"]
            if "action_clip_ratio" in low_actor_info:
                info["flow/action_clip_ratio"] = low_actor_info[
                    "action_clip_ratio"
                ]
            if "vector_norm" in low_actor_info:
                info["flow/vector_norm_low"] = low_actor_info["vector_norm"]

        high_actor_loss, high_actor_info = self.high_actor_loss(batch, grad_params)
        for k, v in high_actor_info.items():
            info[f"high_actor/{k}"] = v

        effective_low_actor_loss = low_actor_loss
        if self.config["use_flow_low_actor"]:
            effective_low_actor_loss = (
                self.config["flow_low_fm_coef"] * low_actor_loss
            )
            info["flow/effective_low_fm_loss"] = effective_low_actor_loss

        loss = (
            value_loss
            + local_value_loss
            + effective_low_actor_loss
            + high_actor_loss
        )

        if self.config["use_aw_asd"]:
            aw_asd_loss, aw_asd_info = self.aw_asd_loss(batch, grad_params)
            for k, v in aw_asd_info.items():
                info[f"aw_asd/{k}"] = v
            effective_aw_asd_loss = self.config["aw_asd_lambda"] * aw_asd_loss
            info["aw_asd/effective_loss"] = effective_aw_asd_loss
            loss = loss + effective_aw_asd_loss

        if self.config["use_flow_low_actor"]:
            flow_loss, flow_info = self.flow_treg_loss(batch, grad_params, flow_rng)
            for k, v in flow_info.items():
                info[f"flow/{k}"] = v
            effective_flow_loss = self.config["flow_treg_loss_coef"] * flow_loss
            info["flow/effective_loss"] = effective_flow_loss
            loss = loss + effective_flow_loss

        if self.config["use_flow_low_actor"]:
            info["grad_phi/from_flow_low"] = self._goal_rep_grad_norm(
                lambda params: self.low_actor_loss(
                    batch,
                    params,
                    rng=diag_rng,
                )[0],
                grad_params,
            )
        else:
            info["grad_phi/from_flow_low"] = jnp.array(0.0)

        if self.config["use_flow_low_actor"]:
            info["grad_phi/from_vfd"] = self._goal_rep_grad_norm(
                lambda params: self.flow_treg_loss(
                    batch,
                    params,
                    diag_rng,
                )[1]["vfd_loss"],
                grad_params,
            )
        else:
            info["grad_phi/from_vfd"] = jnp.array(0.0)

        if self.config["use_flow_low_actor"]:
            info["grad_phi/from_flow_teacher"] = self._goal_rep_grad_norm(
                lambda params: self.flow_treg_loss(
                    batch,
                    params,
                    diag_rng,
                )[1]["teacher_fm_loss"],
                grad_params,
            )
        else:
            info["grad_phi/from_flow_teacher"] = jnp.array(0.0)

        return loss, info

    def target_update(self, network, module_name):
        """
        Soft update target network.

        Do not mutate network.params in place here.
        In JAX/Flax, use unfreeze -> modify -> freeze -> replace.
        """
        new_target_params = jax.tree_util.tree_map(
            lambda p, tp: p * self.config["tau"] + tp * (1.0 - self.config["tau"]),
            network.params[f"modules_{module_name}"],
            network.params[f"modules_target_{module_name}"],
        )

        params = flax.core.frozen_dict.unfreeze(network.params)
        params[f"modules_target_{module_name}"] = new_target_params
        params = flax.core.frozen_dict.freeze(params)

        return network.replace(params=params)

    @jax.jit
    def update(self, batch):
        new_rng, rng = jax.random.split(self.rng)

        def loss_fn(grad_params):
            return self.total_loss(batch, grad_params, rng=rng)

        new_network, info = self.network.apply_loss_fn(loss_fn=loss_fn)
        new_network = self.target_update(new_network, "value")
        if self.config["aw_asd_weighting"] == "local":
            new_network = self.target_update(new_network, "local_value")

        return self.replace(network=new_network, rng=new_rng), info

    @jax.jit
    def sample_actions(
        self,
        observations,
        goals=None,
        seed=None,
        temperature=1.0,
    ):
        """
        Decentralized execution.

        Only local observations and local goals may be used here.
        Do not pass global_observations.
        """
        high_seed, low_seed = jax.random.split(seed)

        high_dist = self.network.select("high_actor")(
            observations,
            goals,
            temperature=temperature,
        )

        goal_reps = high_dist.sample(seed=high_seed)
        goal_reps = goal_reps / jnp.linalg.norm(
            goal_reps,
            axis=-1,
            keepdims=True,
        ) * jnp.sqrt(goal_reps.shape[-1])

        if self.config["use_flow_low_actor"]:
            actions, _, _ = self._integrate_flow_actions(
                "flow_low_actor",
                observations,
                goal_reps,
                low_seed,
            )
        else:
            low_dist = self.network.select("low_actor")(
                observations,
                goal_reps,
                goal_encoded=True,
                temperature=temperature,
            )
            actions = low_dist.sample(seed=low_seed)

            if not self.config["discrete"]:
                actions = jnp.clip(actions, -1.0, 1.0)

        return actions

    @classmethod
    def create(
        cls,
        seed,
        ex_observations,
        ex_actions,
        config,
        ex_global_observations=None,
    ):
        """
        Create HIQL-CTDE agent.

        Args:
            ex_observations:
                local observation example, shape [B, local_obs_dim].

            ex_actions:
                local action example, shape [B, local_action_dim].

            ex_global_observations:
                global observation / full state example, shape [B, global_obs_dim].
                If omitted, creation falls back to standard HIQL.
        """
        rng = jax.random.PRNGKey(seed)
        rng, init_rng = jax.random.split(rng, 2)

        if ex_global_observations is None:
            ex_global_observations = ex_observations

        ex_goals = ex_observations
        ex_global_goals = ex_global_observations

        if config["discrete"]:
            action_dim = int(ex_actions.max() + 1)
        else:
            action_dim = ex_actions.shape[-1]
        config = config.copy_and_resolve_references()
        config.unlock()
        config.action_dim = action_dim
        if config["discrete"] and config["use_flow_low_actor"]:
            raise ValueError("PGLS flow modules currently support continuous actions only.")

        # ------------------------------------------------------------
        # 1. actor-side local goal representation phi_local([o_i; g_i])
        # ------------------------------------------------------------
        if config["encoder"] is not None:
            encoder_module = encoder_modules[config["encoder"]]
            actor_goal_rep_seq = [encoder_module()]
        else:
            encoder_module = None
            actor_goal_rep_seq = []

        actor_goal_rep_seq.append(
            MLP(
                hidden_dims=(*config["value_hidden_dims"], config["rep_dim"]),
                activate_final=False,
                layer_norm=config["layer_norm"],
            )
        )
        actor_goal_rep_seq.append(LengthNormalize())
        actor_goal_rep_def = nn.Sequential(actor_goal_rep_seq)

        # ------------------------------------------------------------
        # 2. value-side global goal representation phi_global([s; g])
        # ------------------------------------------------------------
        if config["encoder"] is not None:
            value_goal_rep_seq = [encoder_modules[config["encoder"]]()]
        else:
            value_goal_rep_seq = []

        value_goal_rep_seq.append(
            MLP(
                hidden_dims=(*config["value_hidden_dims"], config["rep_dim"]),
                activate_final=False,
                layer_norm=config["layer_norm"],
            )
        )
        value_goal_rep_seq.append(LengthNormalize())
        value_goal_rep_def = nn.Sequential(value_goal_rep_seq)

        # ------------------------------------------------------------
        # 2b. Local value goal representations for local-advantage weights
        # ------------------------------------------------------------
        if config["encoder"] is not None:
            local_value_goal_rep_seq = [encoder_modules[config["encoder"]]()]
            target_local_value_goal_rep_seq = [encoder_modules[config["encoder"]]()]
        else:
            local_value_goal_rep_seq = []
            target_local_value_goal_rep_seq = []

        local_value_goal_rep_seq.append(
            MLP(
                hidden_dims=(*config["value_hidden_dims"], config["rep_dim"]),
                activate_final=False,
                layer_norm=config["layer_norm"],
            )
        )
        local_value_goal_rep_seq.append(LengthNormalize())
        local_value_goal_rep_def = nn.Sequential(local_value_goal_rep_seq)

        target_local_value_goal_rep_seq.append(
            MLP(
                hidden_dims=(*config["value_hidden_dims"], config["rep_dim"]),
                activate_final=False,
                layer_norm=config["layer_norm"],
            )
        )
        target_local_value_goal_rep_seq.append(LengthNormalize())
        target_local_value_goal_rep_def = nn.Sequential(target_local_value_goal_rep_seq)

        # ------------------------------------------------------------
        # 3. Encoders
        # ------------------------------------------------------------
        if config["encoder"] is not None:
            value_encoder_def = GCEncoder(
                state_encoder=encoder_modules[config["encoder"]](),
                concat_encoder=value_goal_rep_def,
            )
            target_value_encoder_def = GCEncoder(
                state_encoder=encoder_modules[config["encoder"]](),
                concat_encoder=value_goal_rep_def,
            )
            low_actor_encoder_def = GCEncoder(
                state_encoder=encoder_modules[config["encoder"]](),
                concat_encoder=actor_goal_rep_def,
            )
            local_value_encoder_def = GCEncoder(
                state_encoder=encoder_modules[config["encoder"]](),
                concat_encoder=local_value_goal_rep_def,
            )
            target_local_value_encoder_def = GCEncoder(
                state_encoder=encoder_modules[config["encoder"]](),
                concat_encoder=target_local_value_goal_rep_def,
            )
            high_actor_encoder_def = GCEncoder(
                concat_encoder=encoder_modules[config["encoder"]](),
            )
        else:
            value_encoder_def = GCEncoder(
                state_encoder=Identity(),
                concat_encoder=value_goal_rep_def,
            )
            target_value_encoder_def = GCEncoder(
                state_encoder=Identity(),
                concat_encoder=value_goal_rep_def,
            )
            low_actor_encoder_def = GCEncoder(
                state_encoder=Identity(),
                concat_encoder=actor_goal_rep_def,
            )
            local_value_encoder_def = GCEncoder(
                state_encoder=Identity(),
                concat_encoder=local_value_goal_rep_def,
            )
            target_local_value_encoder_def = GCEncoder(
                state_encoder=Identity(),
                concat_encoder=target_local_value_goal_rep_def,
            )
            high_actor_encoder_def = None

        # ------------------------------------------------------------
        # 4. Centralized value networks
        # ------------------------------------------------------------
        value_def = GCValue(
            hidden_dims=config["value_hidden_dims"],
            layer_norm=config["layer_norm"],
            ensemble=True,
            gc_encoder=value_encoder_def,
        )

        target_value_def = GCValue(
            hidden_dims=config["value_hidden_dims"],
            layer_norm=config["layer_norm"],
            ensemble=True,
            gc_encoder=target_value_encoder_def,
        )

        # Local value networks are used by the local-advantage weighting
        # ablation.  They are initialized for every run so all variants keep the
        # same module structure and can be selected by config only.
        local_value_def = GCValue(
            hidden_dims=config["value_hidden_dims"],
            layer_norm=config["layer_norm"],
            ensemble=True,
            gc_encoder=local_value_encoder_def,
        )

        target_local_value_def = GCValue(
            hidden_dims=config["value_hidden_dims"],
            layer_norm=config["layer_norm"],
            ensemble=True,
            gc_encoder=target_local_value_encoder_def,
        )

        # ------------------------------------------------------------
        # 5. Decentralized low-level actor
        # ------------------------------------------------------------
        if config["discrete"]:
            low_actor_def = GCDiscreteActor(
                hidden_dims=config["actor_hidden_dims"],
                action_dim=action_dim,
                gc_encoder=low_actor_encoder_def,
            )
        else:
            low_actor_def = GCActor(
                hidden_dims=config["actor_hidden_dims"],
                action_dim=action_dim,
                state_dependent_std=False,
                const_std=config["const_std"],
                gc_encoder=low_actor_encoder_def,
            )

        # ------------------------------------------------------------
        # 6. Decentralized high-level actor
        # ------------------------------------------------------------
        high_actor_def = GCActor(
            hidden_dims=config["actor_hidden_dims"],
            action_dim=config["rep_dim"],
            state_dependent_std=False,
            const_std=config["const_std"],
            gc_encoder=high_actor_encoder_def,
        )

        # Training-only action teacher.  With gc_encoder=None, GCActor directly
        # concatenates local observation and raw local goal; modules_goal_rep is
        # never called on this path.
        if config["discrete"]:
            raw_goal_teacher_def = GCDiscreteActor(
                hidden_dims=config["actor_hidden_dims"],
                action_dim=action_dim,
                gc_encoder=None,
            )
        else:
            raw_goal_teacher_def = GCActor(
                hidden_dims=config["actor_hidden_dims"],
                action_dim=action_dim,
                state_dependent_std=False,
                const_std=config["const_std"],
                gc_encoder=None,
            )

        flow_hidden_dims = tuple(config["flow_treg_hidden_dims"])
        flow_low_actor_def = GCFlowVectorField(
            hidden_dims=flow_hidden_dims,
            action_dim=action_dim,
            layer_norm=config["layer_norm"],
        )
        flow_raw_goal_teacher_def = GCFlowVectorField(
            hidden_dims=flow_hidden_dims,
            action_dim=action_dim,
            layer_norm=config["layer_norm"],
        )
        ex_times = jnp.zeros((*ex_actions.shape[:-1], 1))
        ex_goal_reps = jnp.zeros((ex_observations.shape[0], config["rep_dim"]))

        network_info = dict(
            # local representation for actors
            goal_rep=(
                actor_goal_rep_def,
                (jnp.concatenate([ex_observations, ex_goals], axis=-1)),
            ),
            # global representation for centralized value
            value_goal_rep=(
                value_goal_rep_def,
                (jnp.concatenate([ex_global_observations, ex_global_goals], axis=-1)),
            ),
            value=(
                value_def,
                (ex_global_observations, ex_global_goals),
            ),
            target_value=(
                target_value_def,
                (ex_global_observations, ex_global_goals),
            ),
            low_actor=(
                low_actor_def,
                (ex_observations, ex_goals),
            ),
            high_actor=(
                high_actor_def,
                (ex_observations, ex_goals),
            ),
            raw_goal_teacher=(
                raw_goal_teacher_def,
                (ex_observations, ex_goals),
            ),
        )

        if config["aw_asd_weighting"] == "local":
            network_info["local_value"] = (local_value_def, (ex_observations, ex_goals))
            network_info["target_local_value"] = (target_local_value_def, (ex_observations, ex_goals))

        if config["use_flow_low_actor"]:
            network_info["flow_low_actor"] = (
                flow_low_actor_def,
                (ex_actions, ex_times, ex_observations, ex_goal_reps),
            )
            network_info["flow_raw_goal_teacher"] = (
                flow_raw_goal_teacher_def,
                (ex_actions, ex_times, ex_observations, ex_goals),
            )

        networks = {k: v[0] for k, v in network_info.items()}
        network_args = {k: v[1] for k, v in network_info.items()}

        network_def = ModuleDict(networks)
        network_tx = optax.adam(learning_rate=config["lr"])
        network_params = network_def.init(init_rng, **network_args)["params"]

        network = TrainState.create(
            network_def,
            network_params,
            tx=network_tx,
        )

        params = flax.core.frozen_dict.unfreeze(network.params)
        params["modules_target_value"] = params["modules_value"]
        if config["aw_asd_weighting"] == "local":
            params["modules_target_local_value"] = params["modules_local_value"]
        params = flax.core.frozen_dict.freeze(params)

        network = network.replace(params=params)

        return cls(
            rng=rng,
            network=network,
            config=flax.core.FrozenDict(**config),
        )


def get_config():
    config = ml_collections.ConfigDict(
        dict(
            # Agent hyperparameters.
            agent_name="pgls_flow_base",
            lr=3e-4,
            batch_size=1024,
            actor_hidden_dims=(512, 512, 512),
            value_hidden_dims=(512, 512, 512),
            layer_norm=True,
            discount=0.99,
            tau=0.005,
            expectile=0.7,
            low_alpha=3.0,
            high_alpha=3.0,
            subgoal_steps=25,
            rep_dim=10,
            low_actor_rep_grad=False,
            const_std=True,
            discrete=False,
            encoder=ml_collections.config_dict.placeholder(str),

            # CTDE flags.
            use_ctde=True,
            central_value=True,

            # Advantage-Weighted Action-Sufficiency Distillation.
            use_aw_asd=False,
            aw_asd_lambda=1.0,
            aw_asd_teacher_coef=1.0,
            aw_asd_distill_coef=1.0,
            aw_asd_stop_teacher=True,
            aw_asd_shuffle_teacher=False,
            aw_asd_mean_only=True,
            aw_asd_weighting="central",

            # The Flow-PGLS preset enables the matched objective as a whole.
            use_flow_low_actor=False,
            flow_treg_steps=4,
            flow_treg_hidden_dims=(512, 512, 512),
            flow_treg_loss_coef=1.0,
            flow_low_fm_coef=1.0,
            flow_teacher_coef=1.0,
            flow_vfd_coef=1.0,
            flow_action_clip=True,
            flow_action_clip_value=1.0,
            action_dim=ml_collections.config_dict.placeholder(int),

            # Logging-only execution geometry and teacher/student diagnostics.
            use_guidance_diagnostic=True,
            guidance_diag_eta=0.05,
            guidance_diag_every=50000,
            guidance_diag_num_batches=1,
            guidance_diag_length_normalize=True,
            log_teacher_student_diag=True,

            # Dataset hyperparameters.
            dataset_class="HGCDataset",
            value_p_curgoal=0.2,
            value_p_trajgoal=0.5,
            value_p_randomgoal=0.3,
            value_geom_sample=True,
            actor_p_curgoal=0.0,
            actor_p_trajgoal=1.0,
            actor_p_randomgoal=0.0,
            actor_geom_sample=False,
            gc_negative=True,
            p_aug=0.0,
            frame_stack=ml_collections.config_dict.placeholder(int),
        )
    )
    return config
