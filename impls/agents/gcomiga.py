"""Goal-conditioned OMIGA-style baseline.

This lightweight baseline reuses the repository's CRL implementation but uses
the AWR actor branch.  In this codebase's multi-agent manager, each agent is
updated independently, so this file provides a goal-conditioned offline MARL
baseline with advantage-weighted policy extraction rather than a new CTDE
mechanism.
"""

from agents.crl import CRLAgent, get_config as get_crl_config


class GCOMIGAAgent(CRLAgent):
    pass


Agent = GCOMIGAAgent


def get_config():
    config = get_crl_config()
    config.agent_name = "gcomiga"
    config.actor_loss = "awr"
    return config
