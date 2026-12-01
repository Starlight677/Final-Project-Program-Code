"""Orbital trail extraction, viewport culling, single-revolution trimming, and spline smoothing."""

import math

import numpy as np

from .history import countTierAppends


class OrbitTrailExtractor:
    """Extracts smoothed single-revolution orbital trails from multi-resolution history tiers."""

    __slots__ = ()

    @staticmethod
    def smoothOrbitPoints(x, y, targetPoints=120):
        """Vectorized centripetal Catmull-Rom spline interpolation for sparse orbital arcs."""
        n = x.size
        if n < 4 or n >= targetPoints:
            return x, y

        subdivisions = max(2, min(8, int(math.ceil(targetPoints / max(1, n - 1)))))

        # Second-order quadratic extrapolation for phantom boundary control points
        ptsExt = np.empty((n + 2, 2), dtype=float)
        ptsExt[1:-1, 0] = x
        ptsExt[1:-1, 1] = y
        ptsExt[0] = 3.0 * ptsExt[1] - 3.0 * ptsExt[2] + ptsExt[3]
        ptsExt[-1] = 3.0 * ptsExt[-2] - 3.0 * ptsExt[-3] + ptsExt[-4]

        # Centripetal knot spacing (alpha = 0.5) prevents cusps on uneven end steps
        diffs = np.diff(ptsExt, axis=0)
        dt = np.sqrt(np.maximum(np.hypot(diffs[:, 0], diffs[:, 1]), 1e-12))
        t = np.zeros(n + 2, dtype=float)
        t[1:] = np.cumsum(dt)

        t0, t1, t2, t3 = t[:-3, None], t[1:-2, None], t[2:-1, None], t[3:, None]
        frac = np.linspace(0.0, 1.0, subdivisions, endpoint=False)[None, :]
        ti = t1 + frac * (t2 - t1)

        w10 = ((ti - t0) / np.maximum(t1 - t0, 1e-12))[..., None]
        w21 = ((ti - t1) / np.maximum(t2 - t1, 1e-12))[..., None]
        w32 = ((ti - t2) / np.maximum(t3 - t2, 1e-12))[..., None]
        w20 = ((ti - t0) / np.maximum(t2 - t0, 1e-12))[..., None]
        w31 = ((ti - t1) / np.maximum(t3 - t1, 1e-12))[..., None]

        p0, p1, p2, p3 = ptsExt[:-3, None, :], ptsExt[1:-2, None, :], ptsExt[2:-1, None, :], ptsExt[3:, None, :]
        a1 = (1.0 - w10) * p0 + w10 * p1
        a2 = (1.0 - w21) * p1 + w21 * p2
        a3 = (1.0 - w32) * p2 + w32 * p3
        b1 = (1.0 - w20) * a1 + w20 * a2
        b2 = (1.0 - w31) * a2 + w31 * a3
        c = (1.0 - w21) * b1 + w21 * b2

        return np.append(c[..., 0].ravel(), x[-1]), np.append(c[..., 1].ravel(), y[-1])

    @staticmethod
    def cumulativeBackwardAngles(dx, dy):
        """Return backward cumulative swept angles and indices crossing 2*pi radians."""
        cross = dx[:-1] * dy[1:] - dy[:-1] * dx[1:]
        dot = dx[:-1] * dx[1:] + dy[:-1] * dy[1:]
        cumTheta = np.abs(np.cumsum(np.arctan2(cross, dot)[::-1]))
        return cumTheta, np.flatnonzero(cumTheta >= 2.0 * np.pi)

    @staticmethod
    def isTrailVisible(dx, dy, originX, originY, viewBounds, pixelSizeAU, marginRatio=0.05):
        """Return True if a trajectory spans at least one pixel and intersects the viewport."""
        xMin, xMax = float(dx.min()), float(dx.max())
        yMin, yMax = float(dy.min()), float(dy.max())
        xSpan = xMax - xMin
        ySpan = yMax - yMin
        if pixelSizeAU > 0.0 and xSpan < pixelSizeAU and ySpan < pixelSizeAU:
            return False
        if viewBounds is not None:
            minViewX, maxViewX, minViewY, maxViewY = viewBounds
            marginX = marginRatio * xSpan
            marginY = marginRatio * ySpan
            if (
                originX + xMax + marginX < minViewX
                or originX + xMin - marginX > maxViewX
                or originY + yMax + marginY < minViewY
                or originY + yMin - marginY > maxViewY
            ):
                return False
        return True

    @staticmethod
    def trimToSingleRevolution(dx, dy, cumTheta, revIdx):
        """Trim (dx, dy) at the interpolated point where backward-swept angle reaches 2*pi."""
        segStart = (dx.size - 2) - revIdx
        segEnd = segStart + 1
        prevTheta = float(cumTheta[revIdx - 1]) if revIdx > 0 else 0.0
        currTheta = float(cumTheta[revIdx])
        alpha = (2.0 * np.pi - prevTheta) / max(currTheta - prevTheta, 1e-12)
        alpha = float(np.clip(alpha, 0.0, 1.0))

        startX = dx[segEnd] + alpha * (dx[segStart] - dx[segEnd])
        startY = dy[segEnd] + alpha * (dy[segStart] - dy[segEnd])
        return np.concatenate(([startX], dx[segEnd:])), np.concatenate(([startY], dy[segEnd:]))

    @staticmethod
    def getTierRelativeArrays(bodyTier, refTier, totalLen, refIdx=-1, tierIdx=0, refSliceCache=None):
        """Slice tail-aligned samples from one tier and subtract cached reference coordinates."""
        bOff = len(bodyTier[0]) - totalLen
        tx = np.asarray(bodyTier[0][bOff:], dtype=float)
        ty = np.asarray(bodyTier[1][bOff:], dtype=float)
        if refTier is None:
            return tx, ty

        rOff = len(refTier[0]) - totalLen
        cacheKey = (refIdx, tierIdx, rOff, totalLen)
        if refSliceCache is not None and cacheKey in refSliceCache:
            rx, ry = refSliceCache[cacheKey]
        else:
            rx = np.asarray(refTier[0][rOff:], dtype=float)
            ry = np.asarray(refTier[1][rOff:], dtype=float)
            if refSliceCache is not None:
                refSliceCache[cacheKey] = (rx, ry)
        return tx - rx, ty - ry

    def extractTrail(
        self,
        historyData,
        bodyHist,
        currentX,
        currentY,
        refHist=None,
        refCurrentX=0.0,
        refCurrentY=0.0,
        viewBounds=None,
        pixelSizeAU=0.0,
        refIdx=-1,
        refSliceCache=None,
    ):
        """
        Extract a single-revolution orbital trail in world coordinates by walking
        multi-resolution stride tiers from finest to coarsest.
        """
        data = historyData.data if hasattr(historyData, "data") else historyData
        useRelative = refHist is not None
        globalCount = data["sampleCount"]
        strides = data["strides"]
        commonStart = (
            max(bodyHist["startSample"], refHist["startSample"])
            if useRelative else bodyHist["startSample"]
        )

        currDX = (currentX - refCurrentX) if useRelative else currentX
        currDY = (currentY - refCurrentY) if useRelative else currentY
        originX = refCurrentX if useRelative else 0.0
        originY = refCurrentY if useRelative else 0.0

        best = None
        for tierIdx, stride in enumerate(strides):
            bodyTier = bodyHist["tiers"][tierIdx]
            refTier = refHist["tiers"][tierIdx] if useRelative else None
            totalLen = min(len(bodyTier[0]), len(refTier[0])) if useRelative else len(bodyTier[0])
            expectedCommonLen = countTierAppends(commonStart, globalCount, stride)

            if totalLen == 0:
                if expectedCommonLen == 0:
                    break
                continue

            dx, dy = self.getTierRelativeArrays(
                bodyTier,
                refTier,
                totalLen,
                refIdx=refIdx,
                tierIdx=tierIdx,
                refSliceCache=refSliceCache,
            )
            dx = np.append(dx, currDX)
            dy = np.append(dy, currDY)

            if dx.size > 1:
                stepSq = np.diff(dx) ** 2 + np.diff(dy) ** 2
                keep = np.concatenate(([True], stepSq > 1e-24))
                dx, dy = dx[keep], dy[keep]

            if dx.size >= 2:
                cumTheta, revHits = self.cumulativeBackwardAngles(dx, dy)
                best = (dx, dy, cumTheta, revHits)
                if revHits.size > 0 or totalLen >= expectedCommonLen:
                    break
            else:
                if best is None:
                    best = (dx, dy, None, None)
                if totalLen >= expectedCommonLen:
                    break

        if best is None:
            return None, None

        dx, dy, cumTheta, revHits = best
        if dx.size == 0:
            return None, None

        if revHits is not None and revHits.size > 0:
            revIdx = int(revHits[0])
            segStart = (dx.size - 2) - revIdx
            orbitPointsCount = dx.size - segStart
            guardStart = max(0, segStart - 1)
            revDX, revDY = dx[guardStart:], dy[guardStart:]

            if not self.isTrailVisible(revDX, revDY, originX, originY, viewBounds, pixelSizeAU):
                return None, None

            if pixelSizeAU > 0.0:
                screenDiamPx = max(float(revDX.max() - revDX.min()), float(revDY.max() - revDY.min())) / pixelSizeAU
                targetPts = int(np.clip(math.ceil(screenDiamPx * 2.5), 36, 120))
            else:
                targetPts = 120

            if orbitPointsCount < targetPts and revDX.size >= 4:
                dx, dy = self.smoothOrbitPoints(revDX, revDY, targetPoints=targetPts)
                cumTheta, revHits = self.cumulativeBackwardAngles(dx, dy)
                if revHits.size > 0:
                    dx, dy = self.trimToSingleRevolution(dx, dy, cumTheta, int(revHits[0]))
            else:
                dx, dy = self.trimToSingleRevolution(dx, dy, cumTheta, revIdx)
        else:
            if not self.isTrailVisible(dx, dy, originX, originY, viewBounds, pixelSizeAU):
                return None, None

            if 4 <= dx.size < 120 and cumTheta is not None and cumTheta.size > 0:
                totalSweep = float(cumTheta[-1])
                if (totalSweep / dx.size) > (2.0 * np.pi / 90.0):
                    targetPts = max(int(math.ceil(totalSweep / (2.0 * np.pi / 120.0))), dx.size + 4)
                    dx, dy = self.smoothOrbitPoints(dx, dy, targetPoints=min(120, targetPts))

        return originX + dx, originY + dy
