"""Goal-conditioned OMAR-style baseline.

This lightweight baseline reuses the repository's CRL implementation with the
DDPG+BC actor branch.  It is intended as a runnable goal-conditioned offline
MARL comparison in the same training/evaluation interface as CRL/GCBC.
"""

from agents.crl import CRLAgent, get_config as get_crl_config


class GCOMARAgent(CRLAgent):
    pass


Agent = GCOMARAgent


def get_config():
    config = get_crl_config()
    config.agent_name = "gcomar"
    config.actor_loss = "ddpgbc"
    config.actor_log_q = False
    return config
