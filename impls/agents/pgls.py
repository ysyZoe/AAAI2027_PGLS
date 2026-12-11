"""Gaussian PGLS with a raw-goal reference policy and mean matching."""

from agents._pgls_flow_base import HIQLAgent as _HIQLBaseAgent
from agents._pgls_flow_base import get_config as get_base_config


class PGLSAgent(_HIQLBaseAgent):
    """Train the local encoder through advantage-weighted reference matching."""


Agent = PGLSAgent


def get_config():
    config = get_base_config()
    config.agent_name = "pgls"
    config.use_aw_asd = True
    config.low_actor_rep_grad = False
    config.use_guidance_diagnostic = False
    config.guidance_diag_every = 0
    config.log_teacher_student_diag = False
    return config
