"""Exact all-pairs N-body gravitational integrators (scalar and NumPy-vectorized)."""

import math

import numpy as np

from .constants import AU_METERS, G, MASS, NUMPY_BODY_THRESHOLD, POS, RADIUS, VEL


class NBodyIntegrator:
    """Advances celestial bodies under Newtonian gravity with collision-aware stepping."""

    __slots__ = ()

    def tickScalar(self, bodies, dt, resolveCollisions=None):
        """Advance bodies by one tick on the exact all-pairs scalar path."""
        if resolveCollisions is not None:
            resolveCollisions()
        n = len(bodies)
        sqrt = math.sqrt

        for i in range(n):
            body1 = bodies[i]
            pos1, vel1, m1 = body1[POS], body1[VEL], body1[MASS]
            for j in range(i + 1, n):
                body2 = bodies[j]
                pos2, vel2 = body2[POS], body2[VEL]
                dx = pos1[0] - pos2[0]
                dy = pos1[1] - pos2[1]
                dz = pos1[2] - pos2[2]
                distSq = dx * dx + dy * dy + dz * dz
                if distSq <= 0.0:
                    continue
                invDistCubed = G / (distSq * sqrt(distSq))
                f1 = body2[MASS] * invDistCubed * dt
                f2 = m1 * invDistCubed * dt
                vel1[0] -= dx * f1
                vel1[1] -= dy * f1
                vel1[2] -= dz * f1
                vel2[0] += dx * f2
                vel2[1] += dy * f2
                vel2[2] += dz * f2

        for body in bodies:
            pos = body[POS]
            vel = body[VEL]
            pos[0] += vel[0] * dt
            pos[1] += vel[1] * dt
            pos[2] += vel[2] * dt

    def stepScalar(self, bodies, startTime, targetTicks, dt, storageInterval, onSample=None, resolveCollisions=None):
        """Advance N < NUMPY_BODY_THRESHOLD systems using a hoisted exact all-pairs scalar loop."""
        if resolveCollisions is not None:
            resolveCollisions()
        invAU = 1.0 / AU_METERS
        sqrt = math.sqrt
        simTime = startTime

        def unpack():
            n = len(bodies)
            xs = [b[POS][0] for b in bodies]
            ys = [b[POS][1] for b in bodies]
            zs = [b[POS][2] for b in bodies]
            vxs = [b[VEL][0] for b in bodies]
            vys = [b[VEL][1] for b in bodies]
            vzs = [b[VEL][2] for b in bodies]
            pairs = [
                (
                    i,
                    j,
                    G * bodies[j][MASS] * dt,
                    G * bodies[i][MASS] * dt,
                    (bodies[i][RADIUS] + bodies[j][RADIUS]) ** 2,
                )
                for i in range(n)
                for j in range(i + 1, n)
            ]
            return n, xs, ys, zs, vxs, vys, vzs, pairs

        def sync(xs, ys, zs, vxs, vys, vzs):
            for idx, body in enumerate(bodies):
                pos = body[POS]
                vel = body[VEL]
                pos[0], pos[1], pos[2] = xs[idx], ys[idx], zs[idx]
                vel[0], vel[1], vel[2] = vxs[idx], vys[idx], vzs[idx]

        n, xs, ys, zs, vxs, vys, vzs, pairs = unpack()

        while targetTicks is None or simTime < targetTicks:
            pvx, pvy, pvz = vxs[:], vys[:], vzs[:]
            collided = False
            for i, j, gmj_dt, gmi_dt, radSumSq in pairs:
                dx = xs[i] - xs[j]
                dy = ys[i] - ys[j]
                dz = zs[i] - zs[j]
                d2 = dx * dx + dy * dy + dz * dz
                if d2 <= radSumSq:
                    collided = True
                    break
                invD3 = 1.0 / (d2 * sqrt(d2))
                f1 = gmj_dt * invD3
                f2 = gmi_dt * invD3
                vxs[i] -= dx * f1
                vys[i] -= dy * f1
                vzs[i] -= dz * f1
                vxs[j] += dx * f2
                vys[j] += dy * f2
                vzs[j] += dz * f2

            if collided:
                vxs, vys, vzs = pvx, pvy, pvz
                sync(xs, ys, zs, vxs, vys, vzs)
                if resolveCollisions is not None:
                    resolveCollisions()
                n, xs, ys, zs, vxs, vys, vzs, pairs = unpack()
                continue

            for i in range(n):
                xs[i] += vxs[i] * dt
                ys[i] += vys[i] * dt
                zs[i] += vzs[i] * dt

            if storageInterval > 0 and simTime % storageInterval == 0 and onSample is not None:
                onSample([x * invAU for x in xs], [y * invAU for y in ys])

            simTime += 1

        sync(xs, ys, zs, vxs, vys, vzs)
        return simTime

    @staticmethod
    def _packNumpyState(bodies):
        """Pack current bodies state into contiguous float64 NumPy arrays."""
        pos = np.array([b[POS] for b in bodies], dtype=np.float64)
        vel = np.array([b[VEL] for b in bodies], dtype=np.float64)
        mass = np.array([b[MASS] for b in bodies], dtype=np.float64)
        rad = np.array([b[RADIUS] for b in bodies], dtype=np.float64)
        radSumSq = (rad[:, None] + rad[None, :]) ** 2
        np.fill_diagonal(radSumSq, -1.0)
        return pos, vel, mass, radSumSq

    @staticmethod
    def _syncNumpyState(bodies, pos, vel):
        """Write vectorized NumPy positions and velocities back into bodies."""
        for i, body in enumerate(bodies):
            body[POS][0] = float(pos[i, 0])
            body[POS][1] = float(pos[i, 1])
            body[POS][2] = float(pos[i, 2])
            body[VEL][0] = float(vel[i, 0])
            body[VEL][1] = float(vel[i, 1])
            body[VEL][2] = float(vel[i, 2])

    def stepNumpy(self, bodies, startTime, targetTicks, dt, storageInterval, onSampleArray=None, resolveCollisions=None):
        """Advance N >= NUMPY_BODY_THRESHOLD systems using exact vectorized all-pairs gravity."""
        if resolveCollisions is not None and resolveCollisions() and len(bodies) < NUMPY_BODY_THRESHOLD:
            return startTime
        pos, vel, mass, radSumSq = self._packNumpyState(bodies)
        dtFloat = float(dt)
        simTime = startTime

        while targetTicks is None or simTime < targetTicks:
            diff = pos[None, :, :] - pos[:, None, :]
            distSq = np.einsum("ijk,ijk->ij", diff, diff)
            np.fill_diagonal(distSq, np.inf)

            if np.any(distSq <= radSumSq):
                self._syncNumpyState(bodies, pos, vel)
                if resolveCollisions is not None:
                    resolveCollisions()
                if len(bodies) < NUMPY_BODY_THRESHOLD:
                    return simTime
                pos, vel, mass, radSumSq = self._packNumpyState(bodies)
                continue

            invD3 = G / (distSq * np.sqrt(distSq))
            acc = np.einsum("ij,j,ijk->ik", invD3, mass, diff)
            vel += acc * dtFloat
            pos += vel * dtFloat

            if storageInterval > 0 and simTime % storageInterval == 0 and onSampleArray is not None:
                onSampleArray(pos)

            simTime += 1

        self._syncNumpyState(bodies, pos, vel)
        return simTime

    def advance(
        self,
        bodies,
        startTime,
        targetTicks,
        dt,
        storageInterval,
        onSample=None,
        onSampleArray=None,
        resolveCollisions=None,
    ):
        """Advance bodies to targetTicks, dispatching between NumPy and scalar integrators."""
        simTime = startTime
        if len(bodies) >= NUMPY_BODY_THRESHOLD:
            simTime = self.stepNumpy(
                bodies,
                simTime,
                targetTicks,
                dt,
                storageInterval,
                onSampleArray=onSampleArray,
                resolveCollisions=resolveCollisions,
            )

        if targetTicks is None or simTime < targetTicks:
            simTime = self.stepScalar(
                bodies,
                simTime,
                targetTicks,
                dt,
                storageInterval,
                onSample=onSample,
                resolveCollisions=resolveCollisions,
            )

        return simTime
