"""Focused simulation subsystem exports."""

from .collisions import CollisionResolver
from .constants import (
    AU_METERS,
    COLOUR,
    COMPACT_STAR_RADIUS,
    EARTH_MASS,
    EARTH_RADIUS,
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
    SOLAR_RADIUS,
    TRAIL_TIER_CAPACITY,
    TRAIL_TIER_STRIDES,
    TRAIL_TIER_TRIM_MARGIN,
    VEL,
    makeBody,
)
from .history import (
    OrbitHistory,
    countTierAppends,
    makeEmptyBodyHistory,
    makeEmptyHistory,
)
from .physics import NBodyIntegrator
from .templates import SYSTEM_TEMPLATES, TemplateBody, getAvailableTemplates, getTemplateConfig
from .trails import OrbitTrailExtractor

__all__ = [
    "AU_METERS",
    "COLOUR",
    "COMPACT_STAR_RADIUS",
    "CollisionResolver",
    "EARTH_MASS",
    "EARTH_RADIUS",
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
    "RenderContext",
    "SECONDS_PER_DAY",
    "SOLAR_MASS",
    "SOLAR_RADIUS",
    "SYSTEM_TEMPLATES",
    "TRAIL_TIER_CAPACITY",
    "TRAIL_TIER_STRIDES",
    "TRAIL_TIER_TRIM_MARGIN",
    "TemplateBody",
    "VEL",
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
    if name == "RenderContext":
        from .renderer import RenderContext
        return RenderContext
    if name == "PlanetarySimulationEngine":
        from .engine import PlanetarySimulationEngine
        return PlanetarySimulationEngine
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
