"""Application route blueprints."""

from .dashboard import dashboard_bp
from .health import health_bp
from .classification import classifier_bp
from .priority import priority_bp
from .nlp import nlp_bp
from .conversations import conversations_bp
from .auth import auth_bp
from .routing import routing_bp
from .gmail import gmail_bp
from .intelligence import intelligence_bp
from .assistant import assistant_bp

__all__ = [
    "auth_bp",
    "classifier_bp",
    "conversations_bp",
    "dashboard_bp",
    "health_bp",
    "gmail_bp",
    "intelligence_bp",
    "nlp_bp",
    "priority_bp",
    "routing_bp",
    "assistant_bp",
]
