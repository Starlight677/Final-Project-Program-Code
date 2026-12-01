"""Multi-resolution orbital trail storage and bounded 3D rollback snapshot management."""

from array import array
import base64
import copy
import logging
import sys
import zlib

import numpy as np

from .constants import (
    AU_METERS,
    MAX_ROLLBACK_SNAPSHOTS,
    POS,
    TRAIL_TIER_CAPACITY,
    TRAIL_TIER_STRIDES,
    TRAIL_TIER_TRIM_MARGIN,
    VEL,
)

logger = logging.getLogger(__name__)

_V3_DTYPE = "<f8"
_V3_ENCODING = "shuffle-zlib-b64"


def _isNonNegInt(value):
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _validateSnapshots(snapshots):
    if not isinstance(snapshots, list):
        return False
    for snap in snapshots:
        if not isinstance(snap, dict):
            return False
        if "time" not in snap or "sampleCount" not in snap or not isinstance(snap.get("state"), list):
            return False
    return True


def countTierAppends(startSample, endSample, stride):
    """Return exact count of indices k in [startSample, endSample) with k % stride == 0."""
    if endSample <= startSample:
        return 0
    return ((endSample - 1) // stride) - ((startSample - 1) // stride)


def makeEmptyBodyHistory(startSample=0, strides=TRAIL_TIER_STRIDES):
    """Create per-body multi-resolution 2D trail buffers aligned to global sample index."""
    return {
        "startSample": startSample,
        "tiers": [[array("d"), array("d")] for _ in strides],
    }


def makeEmptyHistory(numBodies=0):
    """Create the versioned multi-resolution trail and rollback snapshot history dict."""
    return {
        "version": 2,
        "sampleCount": 0,
        "strides": list(TRAIL_TIER_STRIDES),
        "bodies": [makeEmptyBodyHistory(0, TRAIL_TIER_STRIDES) for _ in range(numBodies)],
        "snapshots": [],
    }


class OrbitHistory:
    """Manages version-2 multi-resolution orbital trails and pre-step rollback snapshots."""

    def __init__(self, data=None, numBodies=0):
        self.data = self._normalizeData(data, numBodies)

    @classmethod
    def fromData(cls, data, numBodies=0):
        """Construct an OrbitHistory from persisted v2/v3 data, resetting with a warning if invalid."""
        return cls(data=data, numBodies=numBodies)

    @staticmethod
    def _decodeV2(data, numBodies):
        sampleCount = data.get("sampleCount")
        if not _isNonNegInt(sampleCount):
            raise ValueError(f"invalid sampleCount {sampleCount!r}")

        strides = data.get("strides")
        if not isinstance(strides, (list, tuple)) or tuple(strides) != TRAIL_TIER_STRIDES:
            raise ValueError(f"mismatched strides {strides!r}")

        bodiesRaw = data.get("bodies")
        if not isinstance(bodiesRaw, list) or len(bodiesRaw) != numBodies:
            actual = len(bodiesRaw) if isinstance(bodiesRaw, list) else type(bodiesRaw).__name__
            raise ValueError(f"body count mismatch: got {actual}, expected {numBodies}")

        snapshots = data.get("snapshots", [])
        if not _validateSnapshots(snapshots):
            raise ValueError("invalid snapshots structure")

        bodies = []
        for bodyHist in bodiesRaw:
            if not isinstance(bodyHist, dict):
                raise ValueError("body history entry must be a dict")
            startSample = bodyHist.get("startSample")
            if not _isNonNegInt(startSample):
                raise ValueError(f"invalid body startSample {startSample!r}")
            tiersRaw = bodyHist.get("tiers")
            if not isinstance(tiersRaw, (list, tuple)) or len(tiersRaw) != len(strides):
                raise ValueError("invalid body tiers count")

            tiers = []
            for tier in tiersRaw:
                if not isinstance(tier, (list, tuple)) or len(tier) != 2:
                    raise ValueError("tier must be a 2-element (x, y) sequence")
                xsRaw, ysRaw = tier
                if isinstance(xsRaw, (str, bytes)) or isinstance(ysRaw, (str, bytes)):
                    raise ValueError("tier coordinates cannot be string/bytes")
                tx = array("d", xsRaw)
                ty = array("d", ysRaw)
                if len(tx) != len(ty):
                    raise ValueError("mismatched tier x/y lengths")
                tiers.append([tx, ty])

            bodies.append({"startSample": startSample, "tiers": tiers})

        return {
            "version": 2,
            "sampleCount": sampleCount,
            "strides": list(strides),
            "bodies": bodies,
            "snapshots": copy.deepcopy(snapshots),
        }

    @staticmethod
    def _decodeV3(data, numBodies):
        sampleCount = data.get("sampleCount")
        if not _isNonNegInt(sampleCount):
            raise ValueError(f"invalid sampleCount {sampleCount!r}")

        strides = data.get("strides")
        if not isinstance(strides, (list, tuple)) or tuple(strides) != TRAIL_TIER_STRIDES:
            raise ValueError(f"mismatched strides {strides!r}")

        if data.get("dtype") != _V3_DTYPE:
            raise ValueError(f"unsupported v3 dtype {data.get('dtype')!r}")
        if data.get("encoding") != _V3_ENCODING:
            raise ValueError(f"unsupported v3 encoding {data.get('encoding')!r}")

        bodiesMeta = data.get("bodies")
        if not isinstance(bodiesMeta, list) or len(bodiesMeta) != numBodies:
            actual = len(bodiesMeta) if isinstance(bodiesMeta, list) else type(bodiesMeta).__name__
            raise ValueError(f"body count mismatch: got {actual}, expected {numBodies}")

        blob = data.get("blob")
        if not isinstance(blob, str):
            raise ValueError("v3 blob must be an ASCII string")

        snapshots = data.get("snapshots", [])
        if not _validateSnapshots(snapshots):
            raise ValueError("invalid snapshots structure")

        totalFloats = 0
        for entry in bodiesMeta:
            if not isinstance(entry, dict):
                raise ValueError("v3 body metadata entry must be a dict")
            if not _isNonNegInt(entry.get("startSample")):
                raise ValueError(f"invalid body startSample {entry.get('startSample')!r}")
            tierLens = entry.get("tierLens")
            if (
                not isinstance(tierLens, (list, tuple))
                or len(tierLens) != len(strides)
                or not all(_isNonNegInt(tl) for tl in tierLens)
            ):
                raise ValueError("invalid v3 tierLens")
            totalFloats += 2 * sum(tierLens)

        if totalFloats == 0:
            if blob != "":
                raise ValueError("expected empty blob when all tiers are empty")
            bodies = [makeEmptyBodyHistory(entry["startSample"], strides) for entry in bodiesMeta]
            return {
                "version": 2,
                "sampleCount": sampleCount,
                "strides": list(strides),
                "bodies": bodies,
                "snapshots": copy.deepcopy(snapshots),
            }

        try:
            raw = zlib.decompress(base64.b64decode(blob.encode("ascii"), validate=True))
        except (ValueError, zlib.error) as exc:
            raise ValueError(f"corrupt v3 trail blob: {exc}") from exc

        if len(raw) != totalFloats * 8:
            raise ValueError(f"v3 blob byte length mismatch: got {len(raw)}, expected {totalFloats * 8}")

        flat = np.frombuffer(raw, dtype=np.uint8).reshape(8, totalFloats).T.copy().view(_V3_DTYPE).ravel()
        if sys.byteorder != "little":
            flat = flat.astype(np.float64)

        offset = 0
        bodies = []
        for entry in bodiesMeta:
            tiers = []
            for length in entry["tierLens"]:
                tx = array("d")
                ty = array("d")
                if length > 0:
                    tx.frombytes(flat[offset : offset + length].tobytes())
                    offset += length
                    ty.frombytes(flat[offset : offset + length].tobytes())
                    offset += length
                tiers.append([tx, ty])
            bodies.append({"startSample": entry["startSample"], "tiers": tiers})

        return {
            "version": 2,
            "sampleCount": sampleCount,
            "strides": list(strides),
            "bodies": bodies,
            "snapshots": copy.deepcopy(snapshots),
        }

    @classmethod
    def _normalizeData(cls, data, numBodies):
        if data is None or data == []:
            return makeEmptyHistory(numBodies)
        if not isinstance(data, dict):
            logger.warning(
                "Resetting invalid OrbitHistory data (expected dict, got %s); expected %d bodies.",
                type(data).__name__,
                numBodies,
            )
            return makeEmptyHistory(numBodies)

        try:
            version = data.get("version")
            if version == 3:
                return cls._decodeV3(data, numBodies)
            if version == 2:
                return cls._decodeV2(data, numBodies)
            raise ValueError(f"unsupported version {version!r}")
        except (ValueError, TypeError, KeyError) as exc:
            logger.warning("Resetting invalid OrbitHistory data (%s); expected %d bodies.", exc, numBodies)
            return makeEmptyHistory(numBodies)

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

    def toPersistedDict(self):
        """Serialize multi-resolution trails into a compact JSON-safe v3 binary-blob dict."""
        chunks = []
        bodiesMeta = []
        for bodyHist in self.data["bodies"]:
            tierLens = []
            for tx, ty in bodyHist["tiers"]:
                length = len(tx)
                tierLens.append(length)
                if length > 0:
                    chunks.append(np.asarray(tx, dtype=_V3_DTYPE))
                    chunks.append(np.asarray(ty, dtype=_V3_DTYPE))
            bodiesMeta.append({"startSample": bodyHist["startSample"], "tierLens": tierLens})

        if not chunks:
            blob = ""
        else:
            flat = np.concatenate(chunks)
            shuffled = flat.view(np.uint8).reshape(-1, 8).T.tobytes()
            blob = base64.b64encode(zlib.compress(shuffled, 1)).decode("ascii")

        return {
            "version": 3,
            "sampleCount": self.data["sampleCount"],
            "strides": list(self.data["strides"]),
            "dtype": _V3_DTYPE,
            "encoding": _V3_ENCODING,
            "bodies": bodiesMeta,
            "blob": blob,
            "snapshots": copy.deepcopy(self.data["snapshots"]),
        }

    def reset(self, numBodies=0):
        """Initialize a clean multi-resolution trail and snapshot history for numBodies."""
        self.data = makeEmptyHistory(numBodies)

    def addBody(self):
        """Append a synchronized history entry at the current sampleCount and clear snapshots."""
        self.data["bodies"].append(makeEmptyBodyHistory(self.data["sampleCount"], strides=self.data["strides"]))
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
                    del tier[0][:]
                    del tier[1][:]
                else:
                    del tier[0][-toDrop:]
                    del tier[1][-toDrop:]

        self.data["sampleCount"] = oldCount
        return snap["time"]
