"""Preset orbital system templates and template metadata helpers."""

import math
from typing import NamedTuple

from .constants import (
    COMPACT_STAR_RADIUS,
    EARTH_MASS,
    MASS,
    MOON_MASS,
    SECONDS_PER_DAY,
    SOLAR_MASS,
    SOLAR_RADIUS,
    VEL,
    makeBody,
)


class TemplateBody(NamedTuple):
    """Structured preset body definition using a parent body name for orbit references."""

    pos: tuple[float, float, float]
    vel: tuple[float, float, float]
    mass: float
    radius: float
    colour: str
    name: str
    ref: str | None = None


SYSTEM_TEMPLATES = {
    0: {
        "name": "Inner Solar System",
        "size": 2,
        "dt": 60,
        "zeroNetMomentum": True,
        "storageSeconds": 3600 * 12,
        "pageSeconds": SECONDS_PER_DAY * 5,
        "bodies": (
            TemplateBody((0, 0, 0), (0, 0, 0), SOLAR_MASS * 1, SOLAR_RADIUS, "yellow", "The Sun"),
            TemplateBody((0, -6.982e10, 0), (-38900, 0, 0), EARTH_MASS * 0.055, 2.439e6, "darkgrey", "Mercury", "The Sun"),
            TemplateBody((1.082e11, 0, 0), (0, -35000, 0), EARTH_MASS * 0.815, 6.05e6, "orange", "Venus", "The Sun"),
            TemplateBody((-1.521e11, 0, 0), (0, 29290, 0), EARTH_MASS * 1, 6.3e6, "blue", "The Earth", "The Sun"),
            TemplateBody((-1.521e11, 3.84e8, 0), (1022, 29290, 0), MOON_MASS * 1, 1.738e6, "silver", "The Moon", "The Earth"),
            TemplateBody((0, 2.064e11, 0), (26490, 0, 0), EARTH_MASS * 0.107, 3.396e6, "red", "Mars", "The Sun"),
        ),
    },
    1: {
        "name": "Galilean Moons of Jupiter",
        "size": 0.02,
        "dt": 6,
        "zeroNetMomentum": True,
        "storageSeconds": 3600,
        "pageSeconds": SECONDS_PER_DAY / 4,
        "bodies": (
            TemplateBody((0, 0, 0), (0, 0, 0), EARTH_MASS * 318, 6.989e7, "darkorange", "Jupiter"),
            TemplateBody((4.217e8, 0, 0), (0, -17334, 0), MOON_MASS * 1.05, 3.643e6, "gold", "Io", "Jupiter"),
            TemplateBody((-6.71e8, 0, 0), (0, 13703, 0), MOON_MASS * 0.9, 3.122e6, "lightsteelblue", "Europa", "Jupiter"),
            TemplateBody((0, 1.07e9, 0), (10880, 0, 0), MOON_MASS * 2, 5.262e6, "silver", "Ganymede", "Jupiter"),
            TemplateBody((0, -1.883e9, 0), (-8204, 0, 0), MOON_MASS * 1.5, 4.821e6, "grey", "Callisto", "Jupiter"),
        ),
    },
    2: {
        "name": "Ascendia Primary Star",
        "size": 0.5,
        "dt": 60,
        "zeroNetMomentum": True,
        "storageSeconds": 3600 * 3,
        "pageSeconds": SECONDS_PER_DAY / 2,
        "bodies": (
            TemplateBody((0, 0, 0), (0, 0, 0), SOLAR_MASS * 0.2656, COMPACT_STAR_RADIUS * 0.474, "orange", "Col 285 Sector ZX-R b5-0 A"),
            TemplateBody((-3.3e9, 0, 0), (0, 103364, 0), EARTH_MASS * 0.0908, 2.887e6, "grey", "Col 285 Sector ZX-R b5-0 A 1", "Col 285 Sector ZX-R b5-0 A"),
            TemplateBody((6e9, 0, 0), (0, -76657, 0), EARTH_MASS * 0.1077, 3.049e6, "darkgrey", "Stephenson's Rock", "Col 285 Sector ZX-R b5-0 A"),
            TemplateBody((0, -1.04e10, 0), (-58225, 0, 0), EARTH_MASS * 0.0965, 2.944e6, "orangered", "Col 285 Sector ZX-R b5-0 A 3", "Col 285 Sector ZX-R b5-0 A"),
            TemplateBody((0, 1.9e10, 0), (43077, 0, 0), EARTH_MASS * 0.1623, 4.434e6, "lightskyblue", "Ascendia", "Col 285 Sector ZX-R b5-0 A"),
            TemplateBody((0, -3.5e10, 0), (-31739, 0, 0), EARTH_MASS * 0.3876, 5.802e6, "silver", "Col 285 Sector ZX-R b5-0 A 5", "Col 285 Sector ZX-R b5-0 A"),
            TemplateBody((-6.44e10, 0, 0), (0, 23398, 0), EARTH_MASS * 0.2808, 5.27e6, "silver", "Col 285 Sector ZX-R b5-0 A 6", "Col 285 Sector ZX-R b5-0 A"),
        ),
    },
    3: {
        "name": "Binary Stars",
        "size": 2,
        "dt": 60,
        "storageSeconds": 3600 * 12,
        "pageSeconds": SECONDS_PER_DAY * 30,
        "bodies": (
            TemplateBody((-7.51e10, 0, 0), (0, 11000, 0), SOLAR_MASS * 1, COMPACT_STAR_RADIUS, "yellow", "Primary Star"),
            TemplateBody((1.521e11, 0, 0), (0, -22000, 0), SOLAR_MASS * 0.5, 5e7, "orange", "Secondary Star"),
        ),
    },
    4: {
        "name": "Single Star",
        "size": 1,
        "dt": 60,
        "storageSeconds": 3600 * 12,
        "pageSeconds": SECONDS_PER_DAY * 5,
        "bodies": (
            TemplateBody((0, 0, 0), (0, 0, 0), SOLAR_MASS * 1, COMPACT_STAR_RADIUS, "yellow", "Primary Star"),
        ),
    },
    5: {
        "name": "Madman's Halo System",
        "experimental": True,
        "zeroNetMomentum": True,
        "size": 11,
        "dt": 1800,
        "storageSeconds": 7200,
        "pageSeconds": SECONDS_PER_DAY * 30,
        "bodies": (
            TemplateBody((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), SOLAR_MASS * 1.320313, COMPACT_STAR_RADIUS * 1.2902, "white", "Pyroifoi RD-Z d1-223"),
            TemplateBody((-3300000000.0, 0.0, 0.0), (0.0, 230543.0, 0.0), EARTH_MASS * 15.172054, 1.27e7, "saddlebrown", "Pyroifoi RD-Z d1-223 1", "Pyroifoi RD-Z d1-223"),
            TemplateBody((5700000000.0, 0.0, 0.0), (0.0, -175417.0, 0.0), EARTH_MASS * 5.797106, 1.00e7, "maroon", "Pyroifoi RD-Z d1-223 2", "Pyroifoi RD-Z d1-223"),
            TemplateBody((0.0, -399010000000.0, 0.0), (20968.0, 0.0, 0.0), EARTH_MASS * 1342.156738, 7.60e7, "mediumblue", "Pyroifoi RD-Z d1-223 3", "Pyroifoi RD-Z d1-223"),
            TemplateBody((643399138.1, -399010000000.0, 0.0), (20968.0, 28835.3, 0.0), EARTH_MASS * 0.011476, 1.57e6, "gold", "Pyroifoi RD-Z d1-223 3 a", "Pyroifoi RD-Z d1-223 3"),
            TemplateBody((1044040809.0, -399010000000.0, 0.0), (20968.0, 23063.4, 0.0), EARTH_MASS * 0.010893, 1.55e6, "silver", "Pyroifoi RD-Z d1-223 3 b", "Pyroifoi RD-Z d1-223 3"),
            TemplateBody((1051164498.5, -399010000000.0, 0.0), (20968.0, 22018.8, 0.0), EARTH_MASS * 0.008608, 1.43e6, "sandybrown", "Pyroifoi RD-Z d1-223 3 c", "Pyroifoi RD-Z d1-223 3"),
            TemplateBody((0.0, -408850000000.0, 0.0), (13591.0, 0.0, 0.0), EARTH_MASS * 1.773461, 7.20e6, "deepskyblue", "Madman's Halo", "Pyroifoi RD-Z d1-223"),
            TemplateBody((0.0, -408700401992.1, 0.0), (11417.2, 0.0, 0.0), EARTH_MASS * 0.000172, 3.93e5, "silver", "Pyroifoi RD-Z d1-223 4 a", "Madman's Halo"),
            TemplateBody((-583690000000.0, 0.0, 0.0), (0.0, -17475.0, 0.0), EARTH_MASS * 1308.151978, 7.59e7, "mediumblue", "Pyroifoi RD-Z d1-223 5", "Pyroifoi RD-Z d1-223"),
            TemplateBody((-582865087111.6, 0.0, 0.0), (0.0, 7666.3, 0.0), EARTH_MASS * 0.004294, 1.14e6, "silver", "Pyroifoi RD-Z d1-223 5 a", "Pyroifoi RD-Z d1-223 5"),
            TemplateBody((-583690000000.0, 1070105762.3, 0.0), (-22073.9, -17475.0, 0.0), EARTH_MASS * 0.001776, 8.51e5, "silver", "Pyroifoi RD-Z d1-223 5 b", "Pyroifoi RD-Z d1-223 5"),
            TemplateBody((-585759554317.0, 0.0, 0.0), (-0.0, -33347.8, 0.0), EARTH_MASS * 0.006879, 1.33e6, "sandybrown", "Pyroifoi RD-Z d1-223 5 c", "Pyroifoi RD-Z d1-223 5"),
            TemplateBody((-583690000000.0, -2694282701.8, 0.0), (13911.4, -17475.0, 0.0), EARTH_MASS * 0.006498, 1.31e6, "silver", "Pyroifoi RD-Z d1-223 5 d", "Pyroifoi RD-Z d1-223 5"),
            TemplateBody((-596630000000.0, 0.0, 0.0), (0.0, -11052.0, 0.0), EARTH_MASS * 31.564976, 3.41e7, "whitesmoke", "Pyroifoi RD-Z d1-223 6", "Pyroifoi RD-Z d1-223"),
            TemplateBody((-596411065182.7, 0.0, 0.0), (0.0, -3471.3, 0.0), EARTH_MASS * 0.00018, 3.98e5, "gold", "Pyroifoi RD-Z d1-223 6 a", "Pyroifoi RD-Z d1-223 6"),
            TemplateBody((0.0, 950720000000.0, 0.0), (-13675.0, 0.0, 0.0), SOLAR_MASS * 0.011719, COMPACT_STAR_RADIUS * 0.0603, "darkmagenta", "Pyroifoi RD-Z d1-223 7", "Pyroifoi RD-Z d1-223"),
            TemplateBody((1937555573.4, 950720000000.0, 0.0), (-13675.0, 28336.0, 0.0), EARTH_MASS * 0.006953, 1.33e6, "silver", "Pyroifoi RD-Z d1-223 7 a", "Pyroifoi RD-Z d1-223 7"),
            TemplateBody((0.0, 953432368185.1, 0.0), (-37624.2, 0.0, 0.0), EARTH_MASS * 0.006178, 1.28e6, "silver", "Pyroifoi RD-Z d1-223 7 b", "Pyroifoi RD-Z d1-223 7"),
            TemplateBody((-3458488009.2, 950720000000.0, 0.0), (-13675.0, -21209.1, 0.0), EARTH_MASS * 0.005175, 1.21e6, "sandybrown", "Pyroifoi RD-Z d1-223 7 c", "Pyroifoi RD-Z d1-223 7"),
            TemplateBody((-0.0, 945995000660.1, 0.0), (4470.3, -0.0, 0.0), EARTH_MASS * 0.004555, 1.16e6, "silver", "Pyroifoi RD-Z d1-223 7 d", "Pyroifoi RD-Z d1-223 7"),
            TemplateBody((4509413714.8, 955229413714.8, 0.0), (-24719.2, 11044.2, 0.0), EARTH_MASS * 0.003913, 1.10e6, "silver", "Pyroifoi RD-Z d1-223 7 e", "Pyroifoi RD-Z d1-223 7"),
            TemplateBody((-6672850099.7, 957392850099.7, 0.0), (-22754.0, -9079.0, 0.0), EARTH_MASS * 0.02264, 1.96e6, "silver", "Pyroifoi RD-Z d1-223 7 f", "Pyroifoi RD-Z d1-223 7"),
            TemplateBody((0.0, 997120000000.0, 0.0), (-7836.0, 0.0, 0.0), EARTH_MASS * 69.959572, 4.04e7, "peru", "Pyroifoi RD-Z d1-223 8", "Pyroifoi RD-Z d1-223"),
            TemplateBody((1403700000000.0, 0.0, 0.0), (0.0, 11209.0, 0.0), EARTH_MASS * 2188.751709, 7.08e7, "mediumblue", "Pyroifoi RD-Z d1-223 9", "Pyroifoi RD-Z d1-223"),
            TemplateBody((1404319433363.4, 0.0, 0.0), (0.0, 48737.7, 0.0), EARTH_MASS * 0.16297, 3.48e6, "lightsteelblue", "Pyroifoi RD-Z d1-223 9 a", "Pyroifoi RD-Z d1-223 9"),
            TemplateBody((1403700000000.0, 1106238462.6, 0.0), (-28082.6, 11209.0, 0.0), EARTH_MASS * 0.202102, 3.73e6, "sandybrown", "Pyroifoi RD-Z d1-223 9 b", "Pyroifoi RD-Z d1-223 9"),
            TemplateBody((1401586677626.1, 0.0, 0.0), (-0.0, -9108.9, 0.0), EARTH_MASS * 0.787346, 5.67e6, "orangered", "Pyroifoi RD-Z d1-223 9 c", "Pyroifoi RD-Z d1-223 9"),
            TemplateBody((1403700000000.0, -4934228254.2, 0.0), (13296.9, 11209.0, 0.0), EARTH_MASS * 12.583962, 3.20e7, "peru", "Pyroifoi RD-Z d1-223 9 d", "Pyroifoi RD-Z d1-223 9"),
            TemplateBody((1409717486834.0, 6017486834.0, 0.0), (-7159.5, 18368.5, 0.0), EARTH_MASS * 42.22065, 4.55e7, "whitesmoke", "Pyroifoi RD-Z d1-223 9 e", "Pyroifoi RD-Z d1-223 9"),
            TemplateBody((1409977787956.3, 6017486834.0, 0.0), (-7159.5, 26409.0, 0.0), EARTH_MASS * 0.03382, 2.82e6, "snow", "Pyroifoi RD-Z d1-223 9 e a", "Pyroifoi RD-Z d1-223 9 e"),
            TemplateBody((1460000000000.0, 0.0, 0.0), (0.0, 7253.0, 0.0), EARTH_MASS * 20.416899, 1.76e7, "snow", "Pyroifoi RD-Z d1-223 10", "Pyroifoi RD-Z d1-223"),
        ),
    },
}


def getAvailableTemplates(includeExperimental=False):
    """Return metadata dicts for templates visible under the current experimental setting."""
    return [
        {
            "id": tid,
            "name": tpl["name"],
            "experimental": bool(tpl.get("experimental", False)),
        }
        for tid, tpl in sorted(SYSTEM_TEMPLATES.items())
        if includeExperimental or not tpl.get("experimental", False)
    ]


def _zeroCenterOfMassVelocity(bodies):
    """Apply a uniform Galilean velocity boost (-v_COM) to all bodies so net linear momentum is zero."""
    totalMass = math.fsum(body[MASS] for body in bodies)
    if totalMass <= 0:
        return
    vCom = [
        math.fsum(body[MASS] * body[VEL][axis] for body in bodies) / totalMass
        for axis in range(3)
    ]
    for body in bodies:
        vel = body[VEL]
        vel[0] -= vCom[0]
        vel[1] -= vCom[1]
        vel[2] -= vCom[2]


def getTemplateConfig(templateNumber=0):
    """Return freshly constructed bodies and derived timing configuration for a template."""
    if templateNumber not in SYSTEM_TEMPLATES:
        raise ValueError(f"Unknown template ID: {templateNumber!r}")
    template = SYSTEM_TEMPLATES[templateNumber]
    dt = template["dt"]
    if dt <= 0:
        raise ValueError(f"Template {templateNumber!r} has non-positive dt: {dt!r}")

    templateBodies = template["bodies"]
    nameToIdx = {}
    for idx, body in enumerate(templateBodies):
        if body.name in nameToIdx:
            raise ValueError(f"Duplicate body name {body.name!r} in template {templateNumber!r}")
        nameToIdx[body.name] = idx

    bodies = []
    for idx, body in enumerate(templateBodies):
        if body.ref is None:
            refIdx = -1
        else:
            if body.ref not in nameToIdx:
                raise ValueError(f"Unknown reference {body.ref!r} for {body.name!r} in template {templateNumber!r}")
            refIdx = nameToIdx[body.ref]
            if refIdx == idx:
                raise ValueError(f"Self-reference {body.ref!r} on {body.name!r} in template {templateNumber!r}")
        bodies.append(makeBody(body.pos, body.vel, body.mass, body.radius, body.colour, body.name, refIdx))

    if template.get("zeroNetMomentum"):
        _zeroCenterOfMassVelocity(bodies)

    return {
        "bodies": bodies,
        "secondsPerSimulationTick": dt,
        "simulationSize": template["size"],
        "ticksPerStorageUpdate": max(1, round(template["storageSeconds"] / dt)),
        "ticksPerPageUpdate": max(1, round(template["pageSeconds"] / dt)),
        "simulationName": template["name"],
    }
