"""Shared physical constants, tuning parameters, and body schema helpers."""

G = 6.6743e-11
AU_METERS = 1.495979e11
SOLAR_MASS = 1.989e30
EARTH_MASS = 5.972e24
MOON_MASS = EARTH_MASS * 0.0123
SECONDS_PER_DAY = 86400
TRAIL_TIER_STRIDES = (1, 4, 16, 64, 256, 1024, 4096)
TRAIL_TIER_CAPACITY = 512
TRAIL_TIER_TRIM_MARGIN = 64
MAX_ROLLBACK_SNAPSHOTS = 200
NUMPY_BODY_THRESHOLD = 12

# Indices into each body entry: [pos, vel, mass, radius, [line_colour, marker_colour], name, ref_index]
POS, VEL, MASS, RADIUS, COLOUR, NAME, REF = range(7)


def makeBody(pos, vel, mass, radius, colour, name, ref=-1):
    """Build a 7-element celestial body entry matching the JSON persistence schema."""
    return [list(pos), list(vel), mass, radius, [colour, colour], name, ref]


_makeBody = makeBody
