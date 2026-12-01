"""Shared physical constants, tuning parameters, and body schema helpers."""

G = 6.6743e-11
AU_METERS = 1.495979e11
SOLAR_MASS = 1.989e30
EARTH_MASS = 5.972e24
MOON_MASS = EARTH_MASS * 0.0123
SOLAR_RADIUS = 7e8
# Templates 2-5 use a 0.1x scaled star radius base (7e7 m) for visual clarity/collision margins.
COMPACT_STAR_RADIUS = 7e7
EARTH_RADIUS = 6.371e6
SECONDS_PER_DAY = 86400
TRAIL_TIER_STRIDES = (1, 4, 16, 64, 256, 1024, 4096)
TRAIL_TIER_CAPACITY = 512
TRAIL_TIER_TRIM_MARGIN = 64
MAX_ROLLBACK_SNAPSHOTS = 200
NUMPY_BODY_THRESHOLD = 9

# Indices into each body entry: [pos, vel, mass, radius, [line_colour, marker_colour], name, ref_index]
POS, VEL, MASS, RADIUS, COLOUR, NAME, REF = range(7)


def makeBody(pos, vel, mass, radius, colour, name, ref=-1):
    """Build a 7-element celestial body entry matching the JSON persistence schema."""
    return [list(pos), list(vel), mass, radius, [colour, colour], name, ref]
