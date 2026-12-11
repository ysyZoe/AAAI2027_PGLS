"""Flow-PGLS with the matched AntSoccer training objective.

The student learns from direct flow matching and vector-field distillation
from a training-only raw-goal flow teacher.
"""

from agents._pgls_flow_base import HIQLAgent as _PGLSFlowBaseAgent
from agents._pgls_flow_base import get_config as _get_pgls_flow_base_config


class FlowPGLSAgent(_PGLSFlowBaseAgent):
    """Flow-PGLS using the matched AntSoccer training objective."""


Agent = FlowPGLSAgent


def get_config():
    config = _get_pgls_flow_base_config()
    config.agent_name = "flow_pgls"
    config.use_flow_low_actor = True
    del config.low_actor_rep_grad  # Only the Gaussian actor uses this setting.
    return config
