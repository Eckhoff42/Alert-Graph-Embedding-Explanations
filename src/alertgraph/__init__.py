"""Alert graph construction from IDS alert streams (AIT Alert Data Set).

Each node is an alert; two alerts are joined by a single directed edge when
they share one or more timeline-defining properties. Both nodes and edges carry
feature vectors.
"""

from .builder import BuildDiagnostics, build_alert_graphs, graph_label
from .config import (
    PROPERTY_PRESETS,
    PROPERTY_TYPES,
    AlertGraphConfig,
    FeatureConfig,
    PropertyConfig,
)
from .features import EDGE_DIM, NodeFeatureSchema, encode_edge, vectorise_graphs
from .io import check_compatible, load_graphs, load_payload, save_graphs
from .parsing import Alert, load_alerts
from .pipeline import run, write_artifacts, write_index
from .properties import extract_all, extract_properties

__version__ = "0.1.0"

__all__ = [
    "EDGE_DIM",
    "PROPERTY_PRESETS",
    "PROPERTY_TYPES",
    "Alert",
    "AlertGraphConfig",
    "BuildDiagnostics",
    "FeatureConfig",
    "NodeFeatureSchema",
    "PropertyConfig",
    "build_alert_graphs",
    "encode_edge",
    "extract_all",
    "extract_properties",
    "graph_label",
    "load_alerts",
    "check_compatible",
    "load_graphs",
    "load_payload",
    "save_graphs",
    "run",
    "vectorise_graphs",
    "write_artifacts",
    "write_index",
]
