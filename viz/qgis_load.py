"""Open the exported layers in QGIS, styled, on satellite imagery, with live layers auto-refreshing.

Run it when QGIS starts (Windows example; use your QGIS path):
    set FLYOVER_VIZ=C:\\path\\to\\viz_out
    "C:\\Program Files\\QGIS 3.44.15\\bin\\qgis-ltr-bin.exe" --code viz\\qgis_load.py
or from an open QGIS: Plugins > Python Console > Show Editor > open this file > Run.
scripts/open_map.py does both steps for you.

FLYOVER_VIZ is the --out folder of viz/export_layers.py (it holds layers.json).
"""
import json
import os
import sys

from qgis.core import (
    QgsCategorizedSymbolRenderer,
    QgsCoordinateReferenceSystem,
    QgsCoordinateTransform,
    QgsLineSymbol,
    QgsMarkerSymbol,
    QgsPalLayerSettings,
    QgsProject,
    QgsRasterLayer,
    QgsRectangle,
    QgsReferencedRectangle,
    QgsRendererCategory,
    QgsSingleSymbolRenderer,
    QgsTextFormat,
    QgsVectorLayer,
    QgsVectorLayerSimpleLabeling,
)
from qgis.PyQt.QtGui import QColor, QFont

VIZ = os.environ.get("FLYOVER_VIZ") or os.path.join(os.path.expanduser("~"), "flyover-data", "viz", "latest")

# Basemaps. Esri World Imagery: free to view with attribution (Esri terms). OpenStreetMap: ODbL.
BASEMAPS = [
    ("Esri World Imagery",
     "type=xyz&url=https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
     "&zmax=19&zmin=0", True),
    ("OpenStreetMap", "type=xyz&url=https://tile.openstreetmap.org/{z}/{x}/{y}.png&zmax=19&zmin=0", False),
]
CLASS_COLORS = {"prop": "#ff2bd6", "rotor": "#ff9900", "unknown": "#3cff6e", "jet": "#9a9a9a"}
TOOL_COLORS = ["#ff1f1f", "#00a2ff", "#ffe600", "#ff00ff", "#00ff88", "#ffffff", "#ff8800", "#8800ff",
               "#00ffff", "#aa4400"]


def _label(layer, expr, size=9, color="#ffffff"):
    s = QgsPalLayerSettings()
    s.fieldName = expr
    s.isExpression = True
    fmt = QgsTextFormat()
    fmt.setFont(QFont())          # the system's default UI font (Helvetica is not on Windows)
    fmt.setSize(size)
    fmt.setColor(QColor(color))
    buf = fmt.buffer()
    buf.setEnabled(True)
    buf.setColor(QColor("#000000"))
    fmt.setBuffer(buf)
    s.setFormat(fmt)
    layer.setLabeling(QgsVectorLayerSimpleLabeling(s))
    layer.setLabelsEnabled(True)


def _live(layer, ms):
    """Reload data from disk every `ms` (QGIS 3.34+ API, with a fallback for older versions)."""
    layer.setAutoRefreshInterval(ms)
    try:
        from qgis.core import Qgis
        layer.setAutoRefreshMode(Qgis.AutoRefreshMode.ReloadData)
    except (AttributeError, ImportError):
        layer.setAutoRefreshEnabled(True)


def _categorized(layer, field, colors, kind, size=None, width=None):
    cats = []
    for value, color in colors.items():
        if kind == "line":
            sym = QgsLineSymbol.createSimple({"color": color, "width": str(width or 0.3)})
        else:
            sym = QgsMarkerSymbol.createSimple({"name": "circle", "color": color, "size": str(size or 2.5),
                                                "outline_color": "#000000"})
        cats.append(QgsRendererCategory(value, sym, str(value)))
    layer.setRenderer(QgsCategorizedSymbolRenderer(field, cats))


NARROWING = [
    # (title, filter expression, colour or None for class colours, line width mm, opacity)
    ("1. All aircraft that day", "", None, 0.1, 0.35),
    ("2. Not jets (prop, helicopter, unknown)", "\"class\" <> 'jet'", None, 0.2, 0.6),
    ("3. Speed fits a measured fly-over", "\"class\" <> 'jet' AND \"ev_fit\" <> ''", "#ffffff", 0.3, 0.8),
    ("4. In a tool's candidate list", "\"n_cand_tools\" > 0", "#ffe600", 0.6, 1.0),
    ("5. Used by a best answer", "\"best_tools\" <> ''", "#00ffff", 1.0, 1.0),
]


def _narrowing_group(proj, root, src):
    """The same track file five times, each with a stricter filter, in a 'Narrowing down' group.
    The legend shows each layer's count. Right-click a layer > Filter... to change or add a step."""
    group = root.insertGroup(0, "Narrowing down (tick / untick each step)")
    first = None
    for title, expr, color, width, opacity in NARROWING:
        lyr = QgsVectorLayer(src, title, "ogr")
        if expr:
            lyr.setSubsetString(expr)
        if lyr.featureCount() == 0:
            continue                                  # e.g. no fly-over speeds were given to the exporter
        if color:
            lyr.setRenderer(QgsSingleSymbolRenderer(QgsLineSymbol.createSimple({"color": color, "width": str(width)})))
        else:
            _categorized(lyr, "class", CLASS_COLORS, "line", width=width)
        lyr.setOpacity(opacity)
        proj.addMapLayer(lyr, False)
        node = group.insertLayer(0, lyr)               # stricter steps drawn on top
        node.setCustomProperty("showFeatureCount", True)
        first = first or lyr
    return first


def main():
    manifest_path = os.path.join(VIZ, "layers.json")
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(f"{manifest_path} not found - run viz/export_layers.py --out {VIZ} first "
                                f"or set FLYOVER_VIZ")
    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)
    refresh_ms = int(1000 * manifest.get("refresh_s", 5))
    proj = QgsProject.instance()
    proj.setCrs(QgsCoordinateReferenceSystem("EPSG:3857"))
    root = proj.layerTreeRoot()

    for name, uri, visible in BASEMAPS:
        lyr = QgsRasterLayer(uri, name, "wms")
        if lyr.isValid():
            proj.addMapLayer(lyr)
            root.findLayer(lyr.id()).setItemVisibilityChecked(visible)

    added, tools = {}, []
    order = ["tracks", "matched", "candidates", "best", "truth"]
    for item in sorted(manifest["layers"], key=lambda x: order.index(x["role"])):
        path = os.path.join(VIZ, item["file"])
        src = f'{path}|layername={item["layer"]}' if item.get("layer") else path
        title = {"tracks": "Flight tracks", "matched": "Matched aircraft", "candidates": "Candidates",
                 "best": "Best answer per tool", "truth": "Answer key (grading only)"}[item["role"]]
        lyr = QgsVectorLayer(src, title, "ogr")
        if not lyr.isValid():
            print(f"could not load {src}")
            continue
        role = item["role"]
        if role == "tracks" and lyr.fields().indexOf("n_cand_tools") >= 0:
            added[role] = _narrowing_group(proj, root, src)
            continue
        if role == "tracks":
            _categorized(lyr, "class", CLASS_COLORS, "line", width=0.2)
            lyr.setOpacity(0.7)
        elif role == "matched":
            lyr.setRenderer(QgsSingleSymbolRenderer(QgsLineSymbol.createSimple({"color": "#00ffff", "width": "0.8"})))
            _label(lyr, "coalesce(\"reg\", \"icao\") || ' ' || \"type\"", 9, "#00ffff")
        elif role in ("candidates", "best"):
            tools = sorted({f["tool"] for f in lyr.getFeatures()}) or tools
            colors = {t: TOOL_COLORS[i % len(TOOL_COLORS)] for i, t in enumerate(tools)}
            if role == "candidates":
                _categorized(lyr, "tool", colors, "marker", size=1.8)
            else:
                _categorized(lyr, "tool", colors, "marker", size=5.0)
                _label(lyr, "\"tool\" || coalesce(' (' || \"error_m\" || ' m)', '')", 10)
            if item.get("live"):
                _live(lyr, refresh_ms)
        elif role == "truth":
            lyr.setRenderer(QgsSingleSymbolRenderer(QgsMarkerSymbol.createSimple(
                {"name": "star", "color": "#00ff00", "size": "7", "outline_color": "#000000"})))
            _label(lyr, "'answer key'", 10, "#00ff00")
        proj.addMapLayer(lyr, False)
        root.insertLayer(0, lyr)
        root.findLayer(lyr.id()).setItemVisibilityChecked(item.get("visible", True))
        added[role] = lyr

    # Starting view: the area of the flight tracks (or the answers), in the map's Web Mercator CRS.
    target = added.get("tracks") or added.get("best") or added.get("candidates")
    view = None
    if target:
        ext = QgsRectangle(target.extent())
        if ext.width() < 0.05:
            ext.grow(0.25)
        if ext.width() > 60:                       # US-wide extracts include long-haul legs abroad
            ext = QgsRectangle(-125.0, 24.0, -66.0, 50.0)   # start on the continental US
        xf = QgsCoordinateTransform(target.crs(), proj.crs(), proj)
        view = xf.transformBoundingBox(ext)
        proj.viewSettings().setDefaultViewExtent(QgsReferencedRectangle(view, proj.crs()))
    print(f"flyover layers loaded from {VIZ}: {', '.join(added)}")
    return proj, added, view


def zoom_canvas(view):
    """In the QGIS window: switch the canvas to Web Mercator, then zoom once QGIS has settled."""
    from qgis.PyQt.QtCore import QTimer
    from qgis.utils import iface
    canvas = iface.mapCanvas()
    canvas.setDestinationCrs(QgsCoordinateReferenceSystem("EPSG:3857"))

    def go():
        canvas.setExtent(view)
        canvas.refresh()
    QTimer.singleShot(1500, go)


def render_png(view, out_png, size=(1600, 1000)):
    """Draw the loaded project to a PNG (used to check the map without opening the window)."""
    from qgis.core import QgsMapRendererParallelJob, QgsMapSettings
    from qgis.PyQt.QtCore import QEventLoop, QSize
    proj = QgsProject.instance()
    layers = [n.layer() for n in proj.layerTreeRoot().findLayers() if n.isVisible()]
    ms = QgsMapSettings()
    ms.setLayers(layers)
    ms.setDestinationCrs(proj.crs())
    ms.setOutputSize(QSize(*size))
    ms.setExtent(view)
    ms.setBackgroundColor(QColor("#000000"))
    job = QgsMapRendererParallelJob(ms)
    loop = QEventLoop()
    job.finished.connect(loop.quit)
    job.start()
    loop.exec_()
    job.renderedImage().save(out_png)
    return out_png


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] in ("--project", "--png"):
    # Headless: python-qgis(-ltr).bat viz/qgis_load.py --project OUT.qgz [--png OUT.png]
    from qgis.core import QgsApplication
    _app = QgsApplication([], False)
    _app.initQgis()
    _proj, _added, _view = main()
    args = sys.argv[1:]
    if "--project" in args:
        _proj.write(args[args.index("--project") + 1])
        print("project written:", args[args.index("--project") + 1])
    if "--png" in args and _view is not None:
        print("preview written:", render_png(_view, args[args.index("--png") + 1]))
    _app.exitQgis()
else:
    # Inside the QGIS window (qgis --code viz/qgis_load.py, or the Python console)
    _proj, added_layers, _view = main()
    try:
        if _view is not None:
            zoom_canvas(_view)
    except (ImportError, AttributeError):
        pass
