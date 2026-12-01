"""Focused simulation subsystem exports."""

from .collisions import CollisionResolver
from .constants import (
    AU_METERS,
    COLOUR,
    EARTH_MASS,
    G,
    MASS,
    MAX_ROLLBACK_SNAPSHOTS,
    MOON_MASS,
    NAME,
    NUMPY_BODY_THRESHOLD,
    POS,
    RADIUS,
    REF,
    SECONDS_PER_DAY,
    SOLAR_MASS,
    TRAIL_TIER_CAPACITY,
    TRAIL_TIER_STRIDES,
    TRAIL_TIER_TRIM_MARGIN,
    VEL,
    _makeBody,
    makeBody,
)
from .history import (
    OrbitHistory,
    _countTierAppends,
    _makeEmptyBodyHistory,
    _makeEmptyHistory,
    countTierAppends,
    makeEmptyBodyHistory,
    makeEmptyHistory,
)
from .physics import NBodyIntegrator
from .templates import SYSTEM_TEMPLATES, getAvailableTemplates, getTemplateConfig
from .trails import OrbitTrailExtractor

__all__ = [
    "AU_METERS",
    "COLOUR",
    "CollisionResolver",
    "EARTH_MASS",
    "G",
    "MASS",
    "MAX_ROLLBACK_SNAPSHOTS",
    "MOON_MASS",
    "NAME",
    "NUMPY_BODY_THRESHOLD",
    "NBodyIntegrator",
    "OrbitHistory",
    "OrbitRenderer",
    "OrbitTrailExtractor",
    "POS",
    "PlanetarySimulationEngine",
    "RADIUS",
    "REF",
    "SECONDS_PER_DAY",
    "SOLAR_MASS",
    "SYSTEM_TEMPLATES",
    "TRAIL_TIER_CAPACITY",
    "TRAIL_TIER_STRIDES",
    "TRAIL_TIER_TRIM_MARGIN",
    "VEL",
    "_countTierAppends",
    "_makeBody",
    "_makeEmptyBodyHistory",
    "_makeEmptyHistory",
    "countTierAppends",
    "getAvailableTemplates",
    "getTemplateConfig",
    "makeBody",
    "makeEmptyBodyHistory",
    "makeEmptyHistory",
]


def __getattr__(name):
    # Lazy-load Matplotlib-dependent classes so non-rendering submodules stay Matplotlib-free.
    if name == "OrbitRenderer":
        from .renderer import OrbitRenderer
        return OrbitRenderer
    if name == "PlanetarySimulationEngine":
        from .engine import PlanetarySimulationEngine
        return PlanetarySimulationEngine
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
