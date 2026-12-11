import functools
import glob
import os
import pickle
from typing import Any, Dict, Mapping, Sequence

import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from flax.core.frozen_dict import FrozenDict


nonpytree_field = functools.partial(flax.struct.field, pytree_node=False)


def _match_tree_type(reference_tree, tree):
    """
    Make tree container type consistent with reference_tree.

    This fixes the common Optax error:
        params: FrozenDict
        grads:  dict

    Optax requires grads / updates / params to have matching pytree node types.
    """
    if isinstance(reference_tree, FrozenDict) and not isinstance(tree, FrozenDict):
        return flax.core.freeze(tree)

    if isinstance(reference_tree, dict) and isinstance(tree, FrozenDict):
        return flax.core.unfreeze(tree)

    return tree


class ModuleDict(nn.Module):
    """A dictionary of modules."""

    modules: Dict[str, nn.Module]

    @nn.compact
    def __call__(self, *args, name=None, **kwargs):
        """
        Forward pass.

        For initialization:
            call with name=None and provide kwargs for each module.

        For normal use:
            call with name=<module_name>.
        """
        if name is None:
            if kwargs.keys() != self.modules.keys():
                raise ValueError(
                    f'When `name` is not specified, kwargs must contain the arguments for each module. '
                    f'Got kwargs keys {kwargs.keys()} but module keys {self.modules.keys()}'
                )

            out = {}
            for key, value in kwargs.items():
                if isinstance(value, Mapping):
                    out[key] = self.modules[key](**value)
                elif isinstance(value, Sequence):
                    out[key] = self.modules[key](*value)
                else:
                    out[key] = self.modules[key](value)
            return out

        return self.modules[name](*args, **kwargs)


class TrainState(flax.struct.PyTreeNode):
    """Custom train state for models."""

    step: int
    apply_fn: Any = nonpytree_field()
    model_def: Any = nonpytree_field()
    params: Any
    tx: Any = nonpytree_field()
    opt_state: Any

    @classmethod
    def create(cls, model_def, params, tx=None, **kwargs):
        """Create a new train state."""
        # Keep params as FrozenDict.
        if not isinstance(params, FrozenDict):
            params = flax.core.freeze(params)

        if tx is not None:
            opt_state = tx.init(params)
        else:
            opt_state = None

        return cls(
            step=1,
            apply_fn=model_def.apply,
            model_def=model_def,
            params=params,
            tx=tx,
            opt_state=opt_state,
            **kwargs,
        )

    def __call__(self, *args, params=None, method=None, **kwargs):
        """
        Forward pass.

        If params is None, use self.params.
        If params is provided, match its pytree type with self.params.
        """
        if params is None:
            params = self.params
        else:
            params = _match_tree_type(self.params, params)

        variables = {'params': params}

        if method is not None:
            method_name = getattr(self.model_def, method)
        else:
            method_name = None

        return self.apply_fn(
            variables,
            *args,
            method=method_name,
            **kwargs,
        )

    def select(self, name):
        """Select a module from ModuleDict."""
        return functools.partial(self, name=name)

    def apply_gradients(self, grads, **kwargs):
        """
        Apply gradients and return updated state.

        Important:
            grads / updates / params must have the same pytree node type.
        """
        if self.tx is None:
            raise ValueError('Cannot apply gradients because optimizer tx is None.')

        grads = _match_tree_type(self.params, grads)

        updates, new_opt_state = self.tx.update(
            grads,
            self.opt_state,
            self.params,
        )

        updates = _match_tree_type(self.params, updates)

        new_params = optax.apply_updates(
            self.params,
            updates,
        )

        new_params = _match_tree_type(self.params, new_params)

        return self.replace(
            step=self.step + 1,
            params=new_params,
            opt_state=new_opt_state,
            **kwargs,
        )

    def apply_loss_fn(self, loss_fn):
        """
        Apply loss function and return updated state and info.

        loss_fn(params) should return:
            loss, info
        """
        grads, info = jax.grad(loss_fn, has_aux=True)(self.params)

        # Critical fix for FrozenDict / dict mismatch.
        grads = _match_tree_type(self.params, grads)

        grad_max = jax.tree_util.tree_map(jnp.max, grads)
        grad_min = jax.tree_util.tree_map(jnp.min, grads)
        grad_norm = jax.tree_util.tree_map(jnp.linalg.norm, grads)

        grad_max_flat = jnp.concatenate(
            [jnp.reshape(x, -1) for x in jax.tree_util.tree_leaves(grad_max)],
            axis=0,
        )
        grad_min_flat = jnp.concatenate(
            [jnp.reshape(x, -1) for x in jax.tree_util.tree_leaves(grad_min)],
            axis=0,
        )
        grad_norm_flat = jnp.concatenate(
            [jnp.reshape(x, -1) for x in jax.tree_util.tree_leaves(grad_norm)],
            axis=0,
        )

        final_grad_max = jnp.max(grad_max_flat)
        final_grad_min = jnp.min(grad_min_flat)
        final_grad_norm = jnp.linalg.norm(grad_norm_flat, ord=1)

        info.update(
            {
                'grad/max': final_grad_max,
                'grad/min': final_grad_min,
                'grad/norm': final_grad_norm,
            }
        )

        return self.apply_gradients(grads=grads), info


def save_agent(agent, save_dir, epoch):
    """Save the agent to a file."""
    os.makedirs(save_dir, exist_ok=True)

    save_dict = dict(
        agent=flax.serialization.to_state_dict(agent),
    )

    save_path = os.path.join(save_dir, f'params_{epoch}.pkl')

    with open(save_path, 'wb') as f:
        pickle.dump(save_dict, f)

    print(f'Saved to {save_path}')


def restore_agent(agent, restore_path, restore_epoch):
    """Restore the agent from a file."""
    candidates = glob.glob(restore_path)

    assert len(candidates) == 1, f'Found {len(candidates)} candidates: {candidates}'

    restore_path = candidates[0] + f'/params_{restore_epoch}.pkl'

    with open(restore_path, 'rb') as f:
        load_dict = pickle.load(f)

    state = load_dict['agent']
    expected = flax.serialization.to_state_dict(agent)['network']['params']
    saved = state['network']['params']
    if jax.tree.map(jnp.shape, expected) != jax.tree.map(jnp.shape, saved):
        raise ValueError(f'Checkpoint parameter shapes or modules do not match the agent configuration: {restore_path}')
    agent = flax.serialization.from_state_dict(agent, state)

    print(f'Restored from {restore_path}')

    return agent


def restore_agent_matching(agent, restore_path, restore_epoch):
    """Restore modules shared with a larger compatible checkpoint.

    This is intended for controlled diagnostic forks that load shared modules
    from a compatible checkpoint while reinitializing optimizer state.
    """
    candidates = glob.glob(restore_path)
    assert len(candidates) == 1, f'Found {len(candidates)} candidates: {candidates}'
    checkpoint = candidates[0] + f'/params_{restore_epoch}.pkl'
    with open(checkpoint, 'rb') as file:
        state = pickle.load(file)['agent']

    source_params = state['network']['params']
    target_params = flax.core.unfreeze(agent.network.params)
    missing = [key for key in target_params if key not in source_params]
    if missing:
        raise KeyError(f'Checkpoint {checkpoint} is missing modules {missing}')
    for key in target_params:
        target_params[key] = source_params[key]
    target_params = flax.core.freeze(target_params)

    network = agent.network.replace(
        params=target_params,
        opt_state=agent.network.tx.init(target_params),
    )
    print(f'Restored matching modules from {checkpoint}; optimizer reset.')
    return agent.replace(network=network)
