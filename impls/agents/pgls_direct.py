"""Gaussian PGLS-Direct using the HIQL-CTDE low-level actor objective."""

from agents.hiql_ctde import get_config as get_hiql_ctde_config


def get_config():
    config = get_hiql_ctde_config()
    config.agent_name = "pgls_direct"
    config.low_actor_rep_grad = True
    return config
