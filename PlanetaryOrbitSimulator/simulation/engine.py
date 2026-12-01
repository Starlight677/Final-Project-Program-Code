"""Lightweight simulation state container and facade orchestrating focused subsystems."""

from .collisions import CollisionResolver
from .constants import AU_METERS, NAME, POS, REF
from .history import OrbitHistory
from .physics import NBodyIntegrator
from .renderer import OrbitRenderer, RenderContext
from .templates import getTemplateConfig
from .trails import OrbitTrailExtractor


class PlanetarySimulationEngine:
    """N-body gravitational simulator coordinating physics, history, collisions, and rendering."""

    _collisionResolver = CollisionResolver()
    _integrator = NBodyIntegrator()
    _trailExtractor = OrbitTrailExtractor()
    _renderer = OrbitRenderer(trailExtractor=_trailExtractor)

    def __init__(self):
        self.listOfBodies = []
        self.simulationTime = 0
        self.simulationSize = 0
        self.focusPoint = [0, 0]
        self.focusBody = -1
        self.focusBodyName = "None"
        self._history = OrbitHistory(numBodies=0)
        self.ticksPerStorageUpdate = 0
        self.ticksPerPageUpdate = 0
        self.secondsPerSimulationTick = 0
        self.simulationName = ""

    @property
    def history(self):
        """Return the OrbitHistory manager for this simulation."""
        return self._history

    @property
    def bodyPoints(self):
        """Expose the JSON-serializable trail and snapshot dict for persistence."""
        return self._history.toPersistedDict()

    @bodyPoints.setter
    def bodyPoints(self, value):
        self._history = OrbitHistory.fromData(value, numBodies=len(self.listOfBodies))

    def resetHistory(self):
        """Initialize a clean multi-resolution trail and snapshot history for current bodies."""
        self._history.reset(len(self.listOfBodies))

    def addBody(self, body):
        """Append a body and initialize its synchronized history entry at the current sampleCount."""
        self.listOfBodies.append(body)
        self._history.addBody()
        return len(self.listOfBodies) - 1

    def getBodyReference(self, bodyIndex):
        """Return the reference body index for bodyIndex, or -1 for static grid."""
        if bodyIndex < 0 or bodyIndex >= len(self.listOfBodies):
            return -1
        body = self.listOfBodies[bodyIndex]
        if len(body) <= REF or isinstance(body[REF], bool) or not isinstance(body[REF], int):
            return -1
        ref = body[REF]
        if ref < 0 or ref >= len(self.listOfBodies) or ref == bodyIndex:
            return -1
        return ref

    def setBodyReference(self, bodyIndex, refIndex):
        """Set the reference body index for bodyIndex, falling back to -1 if invalid."""
        if bodyIndex < 0 or bodyIndex >= len(self.listOfBodies):
            return
        if (
            isinstance(refIndex, bool)
            or not isinstance(refIndex, int)
            or refIndex < 0
            or refIndex >= len(self.listOfBodies)
            or refIndex == bodyIndex
        ):
            refIndex = -1
        body = self.listOfBodies[bodyIndex]
        if len(body) > REF:
            body[REF] = refIndex
        else:
            body.append(refIndex)

    def _onBodiesMerged(self, survivorIdx, removedIdx, mergedName):
        """Synchronize history buffers and focus tracking after a collision merge."""
        self._history.removeBody(removedIdx)
        if self.focusBody == removedIdx:
            self.focusBody = survivorIdx
        elif self.focusBody > removedIdx:
            self.focusBody -= 1
        if self.focusBody == survivorIdx:
            self.focusBodyName = mergedName

    def _resolveCollisions(self):
        """Resolve all currently overlapping body pairs before forces are applied."""
        return self._collisionResolver.resolveAll(self.listOfBodies, onMerge=self._onBodiesMerged)

    def mergeCollidingBodies(self, body1Index, body2Index):
        """Merge two colliding bodies into the dominant body's slot and remap tracking structures."""
        survivorIdx, removedIdx, mergedName = self._collisionResolver.mergePair(
            self.listOfBodies, body1Index, body2Index
        )
        self._onBodiesMerged(survivorIdx, removedIdx, mergedName)

    def updateFocusPoint(self):
        """Synchronize focusPoint and focusBodyName with the currently selected focusBody."""
        if self.focusBody < 0 or self.focusBody >= len(self.listOfBodies):
            self.focusBody = -1
            self.focusPoint = [0, 0]
            self.focusBodyName = "None"
        else:
            chosenFocusBody = self.listOfBodies[self.focusBody]
            self.focusPoint = [chosenFocusBody[POS][0] / AU_METERS, chosenFocusBody[POS][1] / AU_METERS]
            self.focusBodyName = chosenFocusBody[NAME]

    def updateStoredPath(self):
        """Append each body's current (x, y) position (in AU) to multi-resolution bodyPoints."""
        self._history.recordPositionsFromBodies(self.listOfBodies)

    def renderGraphBytes(self, backgroundColour="black", graphColour="white"):
        """Render the current orbital state and trails to PNG bytes using OO Matplotlib."""
        self.updateFocusPoint()
        return self._renderer.renderGraphBytes(
            self.listOfBodies,
            self._history,
            self.simulationSize,
            self.focusPoint,
            self.getBodyReference,
            backgroundColour=backgroundColour,
            graphColour=graphColour,
        )

    def plotBodyPoints(self, ax, body, bodyIndex, viewBounds=None, pixelSizeAU=None, refSliceCache=None):
        """Plot a body's orbital trail and current marker onto ax."""
        if viewBounds is None or pixelSizeAU is None:
            defaultBounds, defaultPixelSize = self._renderer.getViewMetrics(self.simulationSize, self.focusPoint)
            if viewBounds is None:
                viewBounds = defaultBounds
            if pixelSizeAU is None:
                pixelSizeAU = defaultPixelSize
        ctx = RenderContext(
            bodies=self.listOfBodies,
            history=self._history,
            simulationSize=self.simulationSize,
            focusPoint=self.focusPoint,
            getBodyReference=self.getBodyReference,
            viewBounds=viewBounds,
            pixelSizeAU=pixelSizeAU,
            refSliceCache={} if refSliceCache is None else refSliceCache,
        )
        return self._renderer.plotBodyPoints(ax, bodyIndex, ctx)

    def tickSimulation(self):
        """Advance the simulation by one tick."""
        self.simulationTime = self._integrator.advance(
            self.listOfBodies,
            self.simulationTime,
            self.simulationTime + 1,
            self.secondsPerSimulationTick,
            self.ticksPerStorageUpdate,
            onSample=self._history.recordSampleCoords,
            onSampleArray=self._history.recordPositionsFromArray,
            resolveCollisions=self._resolveCollisions,
        )

    def runSimulation(self, setTicks):
        """Advance the simulation until targetTicks."""
        if setTicks is None:
            raise ValueError("setTicks must be an integer")
        targetTicks = round(setTicks)
        if targetTicks <= self.simulationTime:
            return

        self._history.pushSnapshot(self.simulationTime, self.listOfBodies)
        self.simulationTime = self._integrator.advance(
            self.listOfBodies,
            self.simulationTime,
            targetTicks,
            self.secondsPerSimulationTick,
            self.ticksPerStorageUpdate,
            onSample=self._history.recordSampleCoords,
            onSampleArray=self._history.recordPositionsFromArray,
            resolveCollisions=self._resolveCollisions,
        )

    def loadTemplates(self, templateNumber=0):
        """Populate engine bodies and timing parameters from SYSTEM_TEMPLATES."""
        cfg = getTemplateConfig(templateNumber)
        self.listOfBodies = cfg["bodies"]
        self.secondsPerSimulationTick = cfg["secondsPerSimulationTick"]
        self.simulationSize = cfg["simulationSize"]
        self.ticksPerStorageUpdate = cfg["ticksPerStorageUpdate"]
        self.ticksPerPageUpdate = cfg["ticksPerPageUpdate"]
        self.simulationName = cfg["simulationName"]
        self.simulationTime = 0
        self.focusBody = -1
        self.focusBodyName = "None"
        self.focusPoint = [0, 0]
        self.resetHistory()

    def rollbackSimulation(self):
        """Roll back the simulation to the most recent pre-step snapshot and rewind trail tiers."""
        restoredTime = self._history.rollback(self.listOfBodies)
        if restoredTime is not None:
            self.simulationTime = restoredTime
