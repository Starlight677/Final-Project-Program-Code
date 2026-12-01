"""Collision detection and momentum-/volume-conserving inelastic body merging."""

import logging

from .constants import COLOUR, MASS, NAME, POS, RADIUS, REF, VEL, makeBody

logger = logging.getLogger(__name__)


class CollisionResolver:
    """Detects overlapping bodies and merges colliding pairs while remapping orbit references."""

    __slots__ = ()

    def findCollidingPair(self, bodies):
        """Return the first pair of overlapping body indices, or None if no bodies overlap."""
        n = len(bodies)
        for i in range(n):
            pos1 = bodies[i][POS]
            r1 = bodies[i][RADIUS]
            for j in range(i + 1, n):
                pos2 = bodies[j][POS]
                dx = pos1[0] - pos2[0]
                dy = pos1[1] - pos2[1]
                dz = pos1[2] - pos2[2]
                radSum = r1 + bodies[j][RADIUS]
                if dx * dx + dy * dy + dz * dz <= radSum * radSum:
                    return i, j
        return None

    def mergePair(self, bodies, body1Index, body2Index):
        """Merge two colliding bodies into the lower-indexed slot and remap body references."""
        if body1Index > body2Index:
            body1Index, body2Index = body2Index, body1Index

        body1 = bodies[body1Index]
        body2 = bodies[body2Index]
        m1, m2 = body1[MASS], body2[MASS]
        totalMass = m1 + m2

        if totalMass > 0:
            mergedCoords = [(m1 * body1[POS][i] + m2 * body2[POS][i]) / totalMass for i in range(3)]
            mergedMotion = [(m1 * body1[VEL][i] + m2 * body2[VEL][i]) / totalMass for i in range(3)]
        else:
            mergedCoords = [(body1[POS][i] + body2[POS][i]) / 2 for i in range(3)]
            mergedMotion = [(body1[VEL][i] + body2[VEL][i]) / 2 for i in range(3)]

        mergedRadius = (body1[RADIUS] ** 3 + body2[RADIUS] ** 3) ** (1 / 3)
        dominantBody = body1 if m1 >= m2 else body2
        mergedColour = dominantBody[COLOUR][0] if isinstance(dominantBody[COLOUR], list) else dominantBody[COLOUR]
        mergedName = dominantBody[NAME]
        rawRef = dominantBody[REF] if len(dominantBody) > REF else -1
        mergedRef = rawRef if isinstance(rawRef, int) and not isinstance(rawRef, bool) else -1
        if mergedRef in (body1Index, body2Index):
            mergedRef = -1

        bodies[body1Index] = makeBody(
            mergedCoords, mergedMotion, totalMass, mergedRadius, mergedColour, mergedName, mergedRef
        )
        bodies.pop(body2Index)

        for body in bodies:
            if len(body) > REF and isinstance(body[REF], int) and not isinstance(body[REF], bool):
                if body[REF] == body2Index:
                    body[REF] = -1
                elif body[REF] > body2Index:
                    body[REF] -= 1

        return body1Index, body2Index, mergedName

    def resolveAll(self, bodies, onMerge=None):
        """Resolve all currently overlapping body pairs before forces are applied."""
        merged = False
        while True:
            pair = self.findCollidingPair(bodies)
            if pair is None:
                break
            i, j = pair
            keptIdx, removedIdx, mergedName = self.mergePair(bodies, i, j)
            if onMerge is not None:
                onMerge(keptIdx, removedIdx, mergedName)
            logger.info("Body Collision resolved between body %d and body %d.", keptIdx, removedIdx)
            merged = True
        return merged
