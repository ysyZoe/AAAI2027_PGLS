from agents.crl import CRLAgent
from agents.flow_pgls import FlowPGLSAgent
from agents.gcbc import GCBCAgent
from agents.gcomar import GCOMARAgent
from agents.gcomiga import GCOMIGAAgent
from agents.hiql_ctde import HIQLCTDEAgent
from agents.ihiql import HIQLAgent as IHIQLAgent
from agents.pgls import PGLSAgent
from agents.sac import SACAgent

agents = dict(
    crl=CRLAgent,
    flow_pgls=FlowPGLSAgent,
    gcbc=GCBCAgent,
    gcomar=GCOMARAgent,
    gcomiga=GCOMIGAAgent,
    hiql_ctde=HIQLCTDEAgent,
    ihiql=IHIQLAgent,
    pgls=PGLSAgent,
    pgls_direct=HIQLCTDEAgent,
    sac=SACAgent,
)
