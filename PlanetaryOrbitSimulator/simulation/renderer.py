"""Stateless, thread-safe Matplotlib PNG rendering for orbital simulations."""

from dataclasses import dataclass
import io
import logging

import matplotlib
matplotlib.use("agg")  # Headless backend for Django worker threads
matplotlib.rcParams["path.simplify"] = True
matplotlib.rcParams["path.simplify_threshold"] = 0.2
matplotlib.rcParams["agg.path.chunksize"] = 10000

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
import numpy as np

from .constants import AU_METERS, COLOUR, POS
from .trails import OrbitTrailExtractor

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RenderContext:
    """Bundled read-only viewport and history inputs for rendering body trails and markers."""

    bodies: list
    history: object
    simulationSize: float
    focusPoint: list
    getBodyReference: object
    viewBounds: tuple
    pixelSizeAU: float
    refSliceCache: dict


class OrbitRenderer:
    """Renders orbital states and extracted trails into PNG images via OO Matplotlib."""

    __slots__ = ("trailExtractor",)

    def __init__(self, trailExtractor=None):
        self.trailExtractor = trailExtractor if trailExtractor is not None else OrbitTrailExtractor()

    @staticmethod
    def getViewMetrics(simulationSize, focusPoint):
        """Return viewport (xmin, xmax, ymin, ymax) in AU and approximate pixel size in AU."""
        viewBounds = (
            -simulationSize + focusPoint[0],
            simulationSize + focusPoint[0],
            -simulationSize + focusPoint[1],
            simulationSize + focusPoint[1],
        )
        pixelSizeAU = (2.0 * simulationSize) / 738.0 if simulationSize > 0 else 0.0
        return viewBounds, pixelSizeAU

    def _extractBodyPlotData(self, ctx, bodyIndex):
        """Extract trail coordinates, marker coordinates, and colours for a single body."""
        body = ctx.bodies[bodyIndex]
        historyBodies = ctx.history.bodies
        bodyHist = historyBodies[bodyIndex]
        currentX = body[POS][0] / AU_METERS
        currentY = body[POS][1] / AU_METERS

        refIdx = ctx.getBodyReference(bodyIndex)
        if refIdx != -1:
            refHist = historyBodies[refIdx]
            refCurrentX = ctx.bodies[refIdx][POS][0] / AU_METERS
            refCurrentY = ctx.bodies[refIdx][POS][1] / AU_METERS
        else:
            refHist = None
            refCurrentX = refCurrentY = 0.0

        plotX, plotY = self.trailExtractor.extractTrail(
            ctx.history,
            bodyHist,
            currentX,
            currentY,
            refHist=refHist,
            refCurrentX=refCurrentX,
            refCurrentY=refCurrentY,
            viewBounds=ctx.viewBounds,
            pixelSizeAU=ctx.pixelSizeAU,
            refIdx=refIdx,
            refSliceCache=ctx.refSliceCache,
        )

        colours = body[COLOUR]
        lineColour, markerColour = colours if isinstance(colours, (list, tuple)) else (colours, colours)

        minViewX, maxViewX, minViewY, maxViewY = ctx.viewBounds
        markerMargin = 0.05 * ctx.simulationSize if ctx.simulationSize > 0 else 0.0
        markerPos = None
        if (
            minViewX - markerMargin <= currentX <= maxViewX + markerMargin
            and minViewY - markerMargin <= currentY <= maxViewY + markerMargin
        ):
            markerPos = (currentX, currentY)

        return plotX, plotY, lineColour, markerPos, markerColour

    def plotBodyPoints(self, ax, bodyIndex, ctx):
        """Plot a body's orbital trail and current marker onto ax."""
        plotX, plotY, lineColour, markerPos, markerColour = self._extractBodyPlotData(ctx, bodyIndex)

        if plotX is not None and plotX.size > 0:
            ax.plot(plotX, plotY, color=lineColour)

        if markerPos is not None:
            ax.plot(markerPos[0], markerPos[1], "o", color=markerColour)
        return ax

    def renderGraphBytes(
        self,
        bodies,
        history,
        simulationSize,
        focusPoint,
        getBodyReference,
        backgroundColour="black",
        graphColour="white",
    ):
        """Render the current orbital state and trails to PNG bytes using OO Matplotlib."""
        fig = Figure(figsize=(7.2, 7.2), dpi=125)
        FigureCanvasAgg(fig)
        fig.subplots_adjust(left=0.14, right=0.96, top=0.96, bottom=0.11)
        ax = fig.add_subplot(111)
        fig.set_facecolor(backgroundColour)
        ax.set_facecolor(backgroundColour)
        ax.set_aspect("equal", adjustable="box")

        for spine in ax.spines.values():
            spine.set_color(graphColour)
        ax.tick_params(axis="both", colors=graphColour, labelsize=11)
        ax.xaxis.label.set_color(graphColour)
        ax.yaxis.label.set_color(graphColour)

        viewBounds, pixelSizeAU = self.getViewMetrics(simulationSize, focusPoint)

        ax.set_xlim(viewBounds[0], viewBounds[1])
        ax.set_ylim(viewBounds[2], viewBounds[3])
        ax.set_xlabel("Distance (AU)", fontsize=12)
        ax.set_ylabel("Distance (AU)", fontsize=12)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.grid(True, alpha=0.35)

        ctx = RenderContext(
            bodies=bodies,
            history=history,
            simulationSize=simulationSize,
            focusPoint=focusPoint,
            getBodyReference=getBodyReference,
            viewBounds=viewBounds,
            pixelSizeAU=pixelSizeAU,
            refSliceCache={},
        )

        trailSegments = []
        trailColours = []
        markerXs = []
        markerYs = []
        markerColours = []

        for bodyIndex in range(len(bodies) - 1, -1, -1):
            try:
                plotX, plotY, lineColour, markerPos, markerColour = self._extractBodyPlotData(ctx, bodyIndex)
            except IndexError:
                logger.warning(
                    "Skipping body %d during render due to mismatched history (%d bodies, %d history entries).",
                    bodyIndex,
                    len(bodies),
                    len(history.bodies),
                )
                continue

            if plotX is not None and plotX.size >= 2:
                trailSegments.append(np.column_stack((plotX, plotY)))
                trailColours.append(lineColour)
            if markerPos is not None:
                markerXs.append(markerPos[0])
                markerYs.append(markerPos[1])
                markerColours.append(markerColour)

        if trailSegments:
            ax.add_collection(LineCollection(trailSegments, colors=trailColours, linewidths=1.5))
        if markerXs:
            ax.scatter(markerXs, markerYs, c=markerColours, s=36, zorder=3)

        buf = io.BytesIO()
        fig.savefig(buf, format="png", pil_kwargs={"compress_level": 1})
        return buf.getvalue()
