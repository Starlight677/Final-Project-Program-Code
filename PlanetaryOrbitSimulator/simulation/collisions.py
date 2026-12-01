"""Collision detection and momentum-/volume-conserving inelastic body merging."""

import logging

from .constants import COLOUR, MASS, NAME, POS, RADIUS, REF, VEL, makeBody

logger = logging.getLogger(__name__)


class CollisionResolver:
    """Detects overlapping bodies and merges colliding pairs while remapping orbit references."""

    __slots__ = ()

    @staticmethod
    def _bodiesOverlap(body1, body2):
        """Return True if two bodies overlap or touch based on their radii."""
        pos1 = body1[POS]
        pos2 = body2[POS]
        dx = pos1[0] - pos2[0]
        dy = pos1[1] - pos2[1]
        dz = pos1[2] - pos2[2]
        radSum = body1[RADIUS] + body2[RADIUS]
        return dx * dx + dy * dy + dz * dz <= radSum * radSum

    def findCollidingPair(self, bodies):
        """Return the first pair of overlapping body indices, or None if no bodies overlap."""
        n = len(bodies)
        for i in range(n):
            body1 = bodies[i]
            for j in range(i + 1, n):
                if self._bodiesOverlap(body1, bodies[j]):
                    return i, j
        return None

    def mergePair(self, bodies, body1Index, body2Index):
        """Merge two colliding bodies into the dominant body's slot, returning (survivorIdx, removedIdx, mergedName).

        survivorIdx is the merged body's post-pop index; removedIdx is the pre-pop index that was removed.
        On equal mass, the lower-indexed body is kept as dominant.
        """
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
        if m1 >= m2:
            dominantIdx, removedIdx, dominantBody = body1Index, body2Index, body1
        else:
            dominantIdx, removedIdx, dominantBody = body2Index, body1Index, body2

        mergedColour = dominantBody[COLOUR][0] if isinstance(dominantBody[COLOUR], list) else dominantBody[COLOUR]
        mergedName = dominantBody[NAME]
        rawRef = dominantBody[REF] if len(dominantBody) > REF else -1
        mergedRef = rawRef if isinstance(rawRef, int) and not isinstance(rawRef, bool) else -1
        if mergedRef in (body1Index, body2Index):
            mergedRef = -1

        bodies[dominantIdx] = makeBody(
            mergedCoords, mergedMotion, totalMass, mergedRadius, mergedColour, mergedName, mergedRef
        )
        bodies.pop(removedIdx)
        survivorIdx = dominantIdx - 1 if removedIdx < dominantIdx else dominantIdx

        for body in bodies:
            if len(body) > REF and isinstance(body[REF], int) and not isinstance(body[REF], bool):
                if body[REF] == removedIdx:
                    body[REF] = survivorIdx
                elif body[REF] > removedIdx:
                    body[REF] -= 1

        return survivorIdx, removedIdx, mergedName

    def resolveAll(self, bodies, onMerge=None):
        """Resolve all currently overlapping body pairs before forces are applied."""
        merged = False
        checkedUpTo = 0
        while checkedUpTo < len(bodies):
            overlapIdx = None
            bodyI = bodies[checkedUpTo]
            for j in range(checkedUpTo + 1, len(bodies)):
                if self._bodiesOverlap(bodyI, bodies[j]):
                    overlapIdx = j
                    break

            if overlapIdx is None:
                checkedUpTo += 1
                continue

            pairI, pairJ = checkedUpTo, overlapIdx
            survivorIdx, removedIdx, mergedName = self.mergePair(bodies, pairI, pairJ)
            if onMerge is not None:
                onMerge(survivorIdx, removedIdx, mergedName)
            logger.info("Body Collision resolved between body %d and body %d.", pairI, pairJ)
            merged = True

            while True:
                survivorBody = bodies[survivorIdx]
                chainIdx = None
                for k in range(len(bodies)):
                    if k != survivorIdx and self._bodiesOverlap(survivorBody, bodies[k]):
                        chainIdx = k
                        break
                if chainIdx is None:
                    break
                chainI, chainJ = survivorIdx, chainIdx
                newSurvivorIdx, newRemovedIdx, newMergedName = self.mergePair(bodies, chainI, chainJ)
                if onMerge is not None:
                    onMerge(newSurvivorIdx, newRemovedIdx, newMergedName)
                logger.info("Body Collision resolved between body %d and body %d.", chainI, chainJ)
                if newRemovedIdx < checkedUpTo:
                    checkedUpTo -= 1
                survivorIdx = newSurvivorIdx

        return merged
