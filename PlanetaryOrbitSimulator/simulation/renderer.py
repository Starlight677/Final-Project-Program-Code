"""Stateless, thread-safe Matplotlib PNG rendering for orbital simulations."""

import io

import matplotlib
matplotlib.use("agg")  # Headless backend for Django worker threads
matplotlib.rcParams["path.simplify"] = True
matplotlib.rcParams["path.simplify_threshold"] = 0.2
matplotlib.rcParams["agg.path.chunksize"] = 10000

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from .constants import AU_METERS, COLOUR, POS
from .trails import OrbitTrailExtractor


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

    def plotBodyPoints(
        self,
        ax,
        body,
        bodyIndex,
        bodies,
        historyData,
        simulationSize,
        focusPoint,
        getBodyReference,
        viewBounds=None,
        pixelSizeAU=None,
        refSliceCache=None,
    ):
        """Plot a body's orbital trail and current marker onto ax."""
        data = historyData.data if hasattr(historyData, "data") else historyData
        if viewBounds is None or pixelSizeAU is None:
            defaultBounds, defaultPixelSize = self.getViewMetrics(simulationSize, focusPoint)
            if viewBounds is None:
                viewBounds = defaultBounds
            if pixelSizeAU is None:
                pixelSizeAU = defaultPixelSize

        bodyHist = data["bodies"][bodyIndex]
        currentX = body[POS][0] / AU_METERS
        currentY = body[POS][1] / AU_METERS

        refIdx = getBodyReference(bodyIndex)
        if refIdx != -1:
            refHist = data["bodies"][refIdx]
            refCurrentX = bodies[refIdx][POS][0] / AU_METERS
            refCurrentY = bodies[refIdx][POS][1] / AU_METERS
        else:
            refHist = None
            refCurrentX = refCurrentY = 0.0

        plotX, plotY = self.trailExtractor.extractTrail(
            data,
            bodyHist,
            currentX,
            currentY,
            refHist=refHist,
            refCurrentX=refCurrentX,
            refCurrentY=refCurrentY,
            viewBounds=viewBounds,
            pixelSizeAU=pixelSizeAU,
            refIdx=refIdx,
            refSliceCache=refSliceCache,
        )

        colours = body[COLOUR]
        lineColour, markerColour = colours if isinstance(colours, (list, tuple)) else (colours, colours)

        if plotX is not None and plotX.size > 0:
            ax.plot(plotX, plotY, color=lineColour)

        minViewX, maxViewX, minViewY, maxViewY = viewBounds
        markerMargin = 0.05 * simulationSize if simulationSize > 0 else 0.0
        if (
            minViewX - markerMargin <= currentX <= maxViewX + markerMargin
            and minViewY - markerMargin <= currentY <= maxViewY + markerMargin
        ):
            ax.plot(currentX, currentY, "o", color=markerColour)
        return ax

    def renderGraphBytes(
        self,
        bodies,
        historyData,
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

        refSliceCache = {}
        for bodyIndex in range(len(bodies) - 1, -1, -1):
            try:
                self.plotBodyPoints(
                    ax,
                    bodies[bodyIndex],
                    bodyIndex,
                    bodies,
                    historyData,
                    simulationSize,
                    focusPoint,
                    getBodyReference,
                    viewBounds=viewBounds,
                    pixelSizeAU=pixelSizeAU,
                    refSliceCache=refSliceCache,
                )
            except IndexError:
                continue

        buf = io.BytesIO()
        fig.savefig(buf, format="png", pil_kwargs={"compress_level": 1})
        return buf.getvalue()
