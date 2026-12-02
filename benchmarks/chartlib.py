"""Drawing helpers shared by the chart scripts (make_charts.py, make_apex_preview.py)."""
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path


def tag(artists, direction):
    """Marks bars whose far end gets rounded when the figure is saved: "up" for columns, "right" for horizontal bars."""
    for r in artists:
        r.set_gid(direction)


def round_bars(fig):
    """Replaces the tagged rectangles by shapes with two rounded corners at the data end; the baseline end stays square."""
    fig.canvas.draw()
    radius = 5.0 * fig.dpi / 100.0
    for ax in fig.axes:
        for r in [x for x in ax.patches if isinstance(x, Rectangle) and x.get_gid() in ("up", "right")]:
            x, y, w, h = r.get_x(), r.get_y(), r.get_width(), r.get_height()
            if w == 0 or h == 0:
                continue
            (x0, y0), (x1, y1) = ax.transData.transform([(x, y), (x + w, y + h)])
            lo_x, hi_x, lo_y, hi_y = min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)
            q = min(radius, (hi_x - lo_x) / 2, (hi_y - lo_y) / 2)
            if r.get_gid() == "up" and h > 0:
                v = [(lo_x, lo_y), (lo_x, hi_y - q), (lo_x, hi_y), (lo_x + q, hi_y), (hi_x - q, hi_y), (hi_x, hi_y), (hi_x, hi_y - q),
                     (hi_x, lo_y), (lo_x, lo_y)]
            elif r.get_gid() == "up":   # a negative column: round the bottom
                v = [(lo_x, hi_y), (lo_x, lo_y + q), (lo_x, lo_y), (lo_x + q, lo_y), (hi_x - q, lo_y), (hi_x, lo_y), (hi_x, lo_y + q),
                     (hi_x, hi_y), (lo_x, hi_y)]
            else:
                v = [(lo_x, hi_y), (hi_x - q, hi_y), (hi_x, hi_y), (hi_x, hi_y - q), (hi_x, lo_y + q), (hi_x, lo_y), (hi_x - q, lo_y),
                     (lo_x, lo_y), (lo_x, hi_y)]
            codes = [Path.MOVETO, Path.LINETO, Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CURVE3, Path.CURVE3, Path.LINETO,
                     Path.CLOSEPOLY]
            shape = PathPatch(Path(ax.transData.inverted().transform(v), codes), transform=ax.transData, facecolor=r.get_facecolor(),
                              edgecolor=r.get_edgecolor(), linewidth=r.get_linewidth(), linestyle=r.get_linestyle(), hatch=r.get_hatch(),
                              zorder=r.get_zorder())
            r.remove()
            ax.add_patch(shape)
