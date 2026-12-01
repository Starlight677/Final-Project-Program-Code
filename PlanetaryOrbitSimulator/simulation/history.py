"""Multi-resolution orbital trail storage and bounded 3D rollback snapshot management."""

from .constants import (
    AU_METERS,
    MAX_ROLLBACK_SNAPSHOTS,
    POS,
    TRAIL_TIER_CAPACITY,
    TRAIL_TIER_STRIDES,
    TRAIL_TIER_TRIM_MARGIN,
    VEL,
)


def countTierAppends(startSample, endSample, stride):
    """Return exact count of indices k in [startSample, endSample) with k % stride == 0."""
    if endSample <= startSample:
        return 0
    return ((endSample - 1) // stride) - ((startSample - 1) // stride)


def makeEmptyBodyHistory(startSample=0):
    """Create per-body multi-resolution 2D trail buffers aligned to global sample index."""
    return {
        "startSample": startSample,
        "tiers": [[[], []] for _ in TRAIL_TIER_STRIDES],
    }


def makeEmptyHistory(numBodies=0):
    """Create the versioned multi-resolution trail and rollback snapshot history dict."""
    return {
        "version": 2,
        "sampleCount": 0,
        "strides": list(TRAIL_TIER_STRIDES),
        "bodies": [makeEmptyBodyHistory(0) for _ in range(numBodies)],
        "snapshots": [],
    }


class OrbitHistory:
    """Manages version-2 multi-resolution orbital trails and pre-step rollback snapshots."""

    def __init__(self, data=None, numBodies=0):
        self.data = data if isinstance(data, dict) else makeEmptyHistory(numBodies)

    @property
    def sampleCount(self):
        return self.data["sampleCount"]

    @property
    def strides(self):
        return self.data["strides"]

    @property
    def bodies(self):
        return self.data["bodies"]

    @property
    def snapshots(self):
        return self.data["snapshots"]

    def reset(self, numBodies=0):
        """Initialize a clean multi-resolution trail and snapshot history for numBodies."""
        self.data = makeEmptyHistory(numBodies)

    def addBody(self):
        """Append a synchronized history entry at the current sampleCount and clear snapshots."""
        self.data["bodies"].append(makeEmptyBodyHistory(self.data["sampleCount"]))
        self.data["snapshots"].clear()

    def removeBody(self, bodyIndex):
        """Remove a body's trail history and clear stale rollback snapshots."""
        self.data["bodies"].pop(bodyIndex)
        self.data["snapshots"].clear()

    def getBodyHistory(self, bodyIndex):
        """Return the multi-resolution buffer dict for bodyIndex."""
        return self.data["bodies"][bodyIndex]

    def recordSampleCoords(self, xsAU, ysAU):
        """Record one synchronized (x, y) AU sample across all applicable resolution tiers."""
        history = self.data
        sampleIndex = history["sampleCount"]
        strides = history["strides"]
        bodyHistories = history["bodies"]
        maxLen = TRAIL_TIER_CAPACITY + TRAIL_TIER_TRIM_MARGIN
        xs = xsAU.tolist() if hasattr(xsAU, "tolist") else [float(v) for v in xsAU]
        ys = ysAU.tolist() if hasattr(ysAU, "tolist") else [float(v) for v in ysAU]

        for tierIdx, stride in enumerate(strides):
            if sampleIndex % stride != 0:
                continue
            for bodyIdx, bodyHist in enumerate(bodyHistories):
                tier = bodyHist["tiers"][tierIdx]
                tier[0].append(xs[bodyIdx])
                tier[1].append(ys[bodyIdx])
                if len(tier[0]) > maxLen:
                    tier[0] = tier[0][-TRAIL_TIER_CAPACITY:]
                    tier[1] = tier[1][-TRAIL_TIER_CAPACITY:]

        history["sampleCount"] = sampleIndex + 1

    def recordPositionsFromBodies(self, bodies):
        """Append each body's current (x, y) position (in AU) to multi-resolution storage."""
        invAU = 1.0 / AU_METERS
        xsAU = [body[POS][0] * invAU for body in bodies]
        ysAU = [body[POS][1] * invAU for body in bodies]
        self.recordSampleCoords(xsAU, ysAU)

    def recordPositionsFromArray(self, pos):
        """Append NumPy (N, 3) position array (x, y in AU) directly to multi-resolution storage."""
        invAU = 1.0 / AU_METERS
        self.recordSampleCoords(pos[:, 0] * invAU, pos[:, 1] * invAU)

    def pushSnapshot(self, simulationTime, bodies):
        """Capture a compact pre-step 3D checkpoint for exact rollback across all tiers."""
        snapshots = self.data["snapshots"]
        snapshots.append({
            "time": simulationTime,
            "sampleCount": self.data["sampleCount"],
            "state": [
                [b[POS][0], b[POS][1], b[POS][2], b[VEL][0], b[VEL][1], b[VEL][2]]
                for b in bodies
            ],
        })
        if len(snapshots) > MAX_ROLLBACK_SNAPSHOTS:
            del snapshots[:-MAX_ROLLBACK_SNAPSHOTS]

    def rollback(self, bodies):
        """Restore the most recent matching snapshot onto bodies and rewind trail tiers."""
        snapshots = self.data["snapshots"]
        numBodies = len(bodies)
        snap = None
        while snapshots:
            candidate = snapshots.pop()
            if len(candidate["state"]) == numBodies:
                snap = candidate
                break

        if snap is None:
            return None

        for body, st in zip(bodies, snap["state"]):
            body[POS][0], body[POS][1], body[POS][2] = st[0], st[1], st[2]
            body[VEL][0], body[VEL][1], body[VEL][2] = st[3], st[4], st[5]

        oldCount = snap["sampleCount"]
        currCount = self.data["sampleCount"]
        strides = self.data["strides"]
        bodyHistories = self.data["bodies"]
        for tierIdx, stride in enumerate(strides):
            toDrop = countTierAppends(oldCount, currCount, stride)
            if toDrop <= 0:
                continue
            for bodyHist in bodyHistories:
                tier = bodyHist["tiers"][tierIdx]
                if toDrop >= len(tier[0]):
                    tier[0].clear()
                    tier[1].clear()
                else:
                    del tier[0][-toDrop:]
                    del tier[1][-toDrop:]

        self.data["sampleCount"] = oldCount
        return snap["time"]
