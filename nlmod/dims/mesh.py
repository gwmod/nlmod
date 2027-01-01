"""Unstructured and vertex 2D/3D mesh generators (Triangle, Voronoi, Pandamesh)."""

import logging
import os

import geopandas as gpd
import numpy as np
import shapely
from scipy.spatial import Voronoi, cKDTree
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.ops import unary_union
from shapely.strtree import STRtree

from .. import util
from .layers import remove_inactive_nodes as _remove_inactive_nodes
from .shared import get_delc, get_delr, is_rotated

logger = logging.getLogger(__name__)


def _polygon_area(x, y):
    x0 = x - x.min()
    y0 = y - y.min()
    return 0.5 * float(np.abs(np.dot(x0, np.roll(y0, 1)) - np.dot(y0, np.roll(x0, 1))))


def _ensure_clockwise(x, y, verts):
    """Ensure polygon vertex indices are ordered clockwise (MODFLOW 6 convention)."""
    x0 = x - x.min()
    y0 = y - y.min()
    signed = 0.5 * float(np.dot(x0, np.roll(y0, -1)) - np.dot(y0, np.roll(x0, -1)))
    if signed > 0:
        return list(verts)[::-1]
    return list(verts)


def _cell2d_areas(vertices, cell2d):
    """Compute area for every cell in a FloPy ``cell2d`` list."""
    xv = np.array([v[1] for v in vertices], dtype=float)
    yv = np.array([v[2] for v in vertices], dtype=float)
    areas = np.empty(len(cell2d), dtype=float)
    for i, c in enumerate(cell2d):
        idx = np.asarray(c[4:], dtype=int)
        areas[i] = _polygon_area(xv[idx], yv[idx])
    return areas


def _mesh_to_gridprops(vertices, faces):
    """Convert ``(vertices, faces)`` NumPy arrays into a 2D DISV gridprops dict."""
    vertices = np.asarray(vertices, dtype=float)
    faces = np.asarray(faces, dtype=int)
    verts_list = [[i, float(v[0]), float(v[1])] for i, v in enumerate(vertices)]

    cell2d = []
    areas = np.empty(len(faces), dtype=float)
    for face in faces:
        vidx = face[face >= 0]
        if len(vidx) < 3:
            continue
        vx = vertices[vidx, 0]
        vy = vertices[vidx, 1]
        vidx_cw = _ensure_clockwise(vx, vy, vidx)
        poly = Polygon(vertices[vidx_cw])
        pt = poly.centroid
        if not poly.contains(pt):
            pt = poly.representative_point()
        areas[len(cell2d)] = float(poly.area)
        cell2d.append([len(cell2d), float(pt.x), float(pt.y), len(vidx_cw), *vidx_cw])

    return {
        "ncpl": len(cell2d),
        "nvert": len(verts_list),
        "vertices": verts_list,
        "cell2d": cell2d,
        "area": areas[: len(cell2d)],
    }


def _points_to_voronoi_gridprops(points, boundary_poly, decimals=8):
    """Build a clipped CVFD-orthogonal Voronoi gridprops dict from generator points.

    Mirrors ``points`` across the bounding box of ``boundary_poly`` so every
    generator point has a finite Voronoi polygon in ``scipy.spatial.Voronoi``,
    then clips each polygon to ``boundary_poly`` and deduplicates shared vertices.
    """
    from .grid import _deduplicate_vertices

    pts = np.asarray(points, dtype=float)
    # Deduplicate near-coincident generator points
    rounded = np.round(pts, decimals=decimals)
    _, uniq_idx = np.unique(rounded, axis=0, return_index=True)
    pts = pts[np.sort(uniq_idx)]
    n_orig = len(pts)

    xmin, ymin, xmax, ymax = boundary_poly.bounds
    # Mirror points across the 4 bounding box edges so all original regions are bounded
    mirrored = np.vstack(
        [
            pts,
            np.column_stack([2.0 * xmin - pts[:, 0], pts[:, 1]]),
            np.column_stack([2.0 * xmax - pts[:, 0], pts[:, 1]]),
            np.column_stack([pts[:, 0], 2.0 * ymin - pts[:, 1]]),
            np.column_stack([pts[:, 0], 2.0 * ymax - pts[:, 1]]),
        ]
    )
    vor = Voronoi(mirrored)

    raw_verts = []
    cell2d = []
    areas = []
    v_counter = 0

    for i in range(n_orig):
        region_idx = vor.point_region[i]
        v_indices = vor.regions[region_idx]
        if not v_indices or -1 in v_indices:
            continue
        region_poly = Polygon(vor.vertices[v_indices])
        if not region_poly.is_valid:
            region_poly = region_poly.buffer(0)
        clipped = region_poly.intersection(boundary_poly)
        if clipped.is_empty:
            continue
        if isinstance(clipped, MultiPolygon):
            # Keep piece containing the generator point (or largest piece)
            pt_i = Point(pts[i, 0], pts[i, 1])
            containing = [g for g in clipped.geoms if g.covers(pt_i)]
            clipped = (
                containing[0]
                if containing
                else max(clipped.geoms, key=lambda g: g.area)
            )
        if not isinstance(clipped, Polygon) or clipped.area <= 0:
            continue

        coords = np.asarray(clipped.exterior.coords[:-1], dtype=float)
        if len(coords) < 3:
            continue
        vids = list(range(v_counter, v_counter + len(coords)))
        vids_cw = _ensure_clockwise(coords[:, 0], coords[:, 1], vids)
        # Reorder coords to match clockwise ids sequentially
        local_order = [v - v_counter for v in vids_cw]
        coords_cw = coords[local_order]
        cell_vids = list(range(v_counter, v_counter + len(coords_cw)))
        for vid, (vx, vy) in zip(cell_vids, coords_cw, strict=False):
            raw_verts.append([vid, float(vx), float(vy)])
        v_counter += len(coords_cw)

        # Keep generator point as cell center when inside/on clipped polygon for CVFD
        pt_i = Point(pts[i, 0], pts[i, 1])
        if clipped.covers(pt_i):
            xc, yc = float(pts[i, 0]), float(pts[i, 1])
        else:
            c = clipped.centroid
            if not clipped.contains(c):
                c = clipped.representative_point()
            xc, yc = float(c.x), float(c.y)

        cell2d.append([len(cell2d), xc, yc, len(cell_vids), *cell_vids])
        areas.append(float(clipped.area))

    verts_dedup, cell2d_dedup = _deduplicate_vertices(
        raw_verts, cell2d, decimals=decimals
    )
    return {
        "ncpl": len(cell2d_dedup),
        "nvert": len(verts_dedup),
        "vertices": verts_dedup,
        "cell2d": cell2d_dedup,
        "area": np.asarray(areas, dtype=float),
    }


def _densify_ring(coords, spacing):
    """Densify a closed polygon exterior ring so edge lengths do not exceed spacing."""
    pts = []
    for p0, p1 in zip(coords[:-1], coords[1:], strict=False):
        dx = p1[0] - p0[0]
        dy = p1[1] - p0[1]
        dist = float(np.hypot(dx, dy))
        n_seg = max(1, int(np.ceil(dist / spacing)))
        for s in range(n_seg):
            frac = s / n_seg
            pts.append((p0[0] + frac * dx, p0[1] + frac * dy))
    return pts


def _sample_points_from_geom(geom, cellsize, domain_inner):
    """Sample seed points from a Point, LineString, or Polygon at spacing cellsize."""
    pts = []
    gtype = geom.geom_type
    if gtype == "Point":
        if domain_inner.covers(geom):
            pts.append((geom.x, geom.y))
        # Add a small 6-point ring around the point so Triangle refines down to cellsize
        angles = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
        for ang in angles:
            cand = Point(
                geom.x + cellsize * np.cos(ang), geom.y + cellsize * np.sin(ang)
            )
            if domain_inner.covers(cand):
                pts.append((cand.x, cand.y))
    elif gtype == "LineString":
        length = geom.length
        n_pts = max(2, int(np.ceil(length / cellsize)) + 1)
        for d in np.linspace(0.0, length, n_pts):
            p = geom.interpolate(d)
            if domain_inner.covers(p):
                pts.append((p.x, p.y))
    elif gtype == "Polygon":
        xmin, ymin, xmax, ymax = geom.bounds
        xs = np.arange(xmin + 0.5 * cellsize, xmax, cellsize)
        ys = np.arange(ymin + 0.5 * cellsize, ymax, cellsize)
        if xs.size > 0 and ys.size > 0:
            xx, yy = np.meshgrid(xs, ys)
            cand_pts = shapely.points(xx.ravel(), yy.ravel())
            inside = shapely.contains(geom, cand_pts) & shapely.contains(
                domain_inner, cand_pts
            )
            for p in cand_pts[inside]:
                pts.append((p.x, p.y))
    return pts


def _deduplicate_seed_nodes(nodes, min_dist):
    """Remove seed points closer than ``min_dist`` using a KD-tree."""
    if not nodes:
        return None
    pts = np.asarray(nodes, dtype=float)
    if len(pts) <= 1 or min_dist <= 0:
        return pts
    tree = cKDTree(pts)
    keep = np.ones(len(pts), dtype=bool)
    for i in range(len(pts)):
        if not keep[i]:
            continue
        neighbors = tree.query_ball_point(pts[i], min_dist)
        for j in neighbors:
            if j > i:
                keep[j] = False
    return pts[keep]


def _build_2d_triangle(
    domain_poly,
    base_cellsize,
    features,
    voronoi=False,
    model_ws=".",
    exe_name=None,
    angle=20.0,
    maximum_area=None,
    **kwargs,
):
    """Generate a 2D triangular or Voronoi gridprops dict via FloPy ``Triangle``."""
    from flopy.utils.triangle import Triangle
    from flopy.utils.voronoi import VoronoiGrid

    os.makedirs(model_ws, exist_ok=True)
    if exe_name is None:
        exe_name = util.get_exe_path("triangle")

    base_area = (
        float(maximum_area) if maximum_area is not None else 0.5 * base_cellsize**2
    )
    tol_edge = 1e-3 * base_cellsize
    domain_inner = domain_poly.buffer(-tol_edge)

    interior_polygons = []  # list of (poly, area_limit)
    seed_nodes = []
    min_cs = float(base_cellsize)

    for geoms, cellsize in features:
        cs = float(cellsize)
        min_cs = min(min_cs, cs)
        area_lim = 0.5 * cs**2
        for geom in geoms:
            clipped = geom.intersection(domain_poly)
            if clipped.is_empty:
                continue
            parts = list(clipped.geoms) if hasattr(clipped, "geoms") else [clipped]
            for part in parts:
                if part.is_empty:
                    continue
                if part.geom_type == "Polygon":
                    if part.area >= 0.999 * domain_poly.area:
                        base_area = min(base_area, area_lim)
                    elif part.within(domain_inner) and all(
                        part.disjoint(existing) for existing, _ in interior_polygons
                    ):
                        interior_polygons.append((part, area_lim))
                    else:
                        seed_nodes.extend(
                            _sample_points_from_geom(part, cs, domain_inner)
                        )
                elif part.geom_type in ("LineString", "Point"):
                    seed_nodes.extend(_sample_points_from_geom(part, cs, domain_inner))

    # Filter seed nodes that sit too close to interior polygon boundaries
    if interior_polygons and seed_nodes:
        poly_bounds = unary_union([p.boundary for p, _ in interior_polygons])
        seed_nodes = [
            pt for pt in seed_nodes if Point(pt).distance(poly_bounds) > 0.25 * min_cs
        ]

    nodes_arr = _deduplicate_seed_nodes(seed_nodes, min_dist=0.25 * min_cs)

    tri = Triangle(
        model_ws=model_ws,
        exe_name=exe_name,
        maximum_area=base_area,
        angle=angle,
        nodes=nodes_arr,
        **kwargs,
    )
    dom_ring = _densify_ring(list(domain_poly.exterior.coords), base_cellsize)
    tri.add_polygon(dom_ring)

    # Find a representative point in the outer domain (outside all interior polygons)
    outer_area = domain_poly
    if interior_polygons:
        outer_area = domain_poly.difference(
            unary_union([p for p, _ in interior_polygons])
        )
    if not outer_area.is_empty:
        pt_out = outer_area.representative_point()
        tri.add_region((pt_out.x, pt_out.y), 0, maximum_area=base_area)

    for reg_idx, (poly, area_lim) in enumerate(interior_polygons, start=1):
        tri.add_polygon(list(poly.exterior.coords[:-1]))
        pt_in = poly.representative_point()
        tri.add_region((pt_in.x, pt_in.y), reg_idx, maximum_area=area_lim)

    tri.build(verbose=False)

    if voronoi:
        vor = VoronoiGrid(tri)
        gp = vor.get_disv_gridprops()
        gp["area"] = _cell2d_areas(gp["vertices"], gp["cell2d"])
        return gp

    verts = tri.get_vertices()
    cell2d = tri.get_cell2d()
    return {
        "ncpl": len(cell2d),
        "nvert": len(verts),
        "vertices": verts,
        "cell2d": cell2d,
        "area": _cell2d_areas(verts, cell2d),
    }


def _build_2d_pandamesh(
    domain_poly,
    base_cellsize,
    features,
    mesher=None,
    voronoi=False,
    preprocess=True,
    intersecting_edges="ignore",
    **kwargs,
):
    """Generate a 2D mesh via ``pandamesh`` (Gmsh or Triangle) and optional Voronoi."""
    try:
        import pandamesh as pm
    except ImportError as exc:
        raise ImportError(
            "pandamesh is required for method='pandamesh' (or backend='pandamesh'); "
            "install with `pip install pandamesh`."
        ) from exc

    rows_geom = [domain_poly]
    rows_cs = [float(base_cellsize)]
    for geoms, cellsize in features:
        cs = float(cellsize)
        for geom in geoms:
            clipped = geom.intersection(domain_poly)
            if clipped.is_empty:
                continue
            parts = list(clipped.geoms) if hasattr(clipped, "geoms") else [clipped]
            for part in parts:
                if not part.is_empty:
                    rows_geom.append(part)
                    rows_cs.append(cs)

    gdf = gpd.GeoDataFrame({"cellsize": rows_cs}, geometry=rows_geom)

    if preprocess:
        prep = pm.Preprocessor(geometry=gdf.geometry, values=gdf["cellsize"])
        gdf = (
            prep.unify_polygons()
            .merge_polygons()
            .unify_lines()
            .clip_lines()
            .clip_points()
            .to_geodataframe()
            .rename(columns={"values": "cellsize"})
        )

    if mesher is None:
        try:
            import gmsh  # noqa: F401

            mesher = "gmsh"
        except (ImportError, OSError):
            mesher = "triangle"

    if mesher == "gmsh":
        recombine = kwargs.pop("recombine", False)
        m = pm.GmshMesher(gdf, intersecting_edges=intersecting_edges, **kwargs)
        try:
            if recombine:
                m.recombine_all = True
            vertices, faces = m.generate(finalize=True)
        except Exception:
            m.finalize()
            raise
    elif mesher == "triangle":
        m = pm.TriangleMesher(gdf, intersecting_edges=intersecting_edges, **kwargs)
        vertices, faces = m.generate()
    else:
        raise ValueError(f"mesher must be 'gmsh', 'triangle', or None, got {mesher!r}")

    if voronoi:
        return _points_to_voronoi_gridprops(vertices, domain_poly)
    return _mesh_to_gridprops(vertices, faces)


def _build_2d_horizontal_edges(vertices, cell2d):
    """Build 2D horizontal cell-to-cell connectivity from shared polygon edges."""
    xv = np.array([v[1] for v in vertices], dtype=float)
    yv = np.array([v[2] for v in vertices], dtype=float)
    ncpl = len(cell2d)
    xc = np.array([c[1] for c in cell2d], dtype=float)
    yc = np.array([c[2] for c in cell2d], dtype=float)

    edge_to_cells = {}
    for cid, c in enumerate(cell2d):
        vids = c[4:]
        nv = len(vids)
        for k in range(nv):
            v1 = int(vids[k])
            v2 = int(vids[(k + 1) % nv])
            key = (v1, v2) if v1 < v2 else (v2, v1)
            edge_to_cells.setdefault(key, []).append(cid)

    r_list = []
    j_list = []
    cl12_list = []
    hwva_list = []
    ang_list = []

    for (v1, v2), cids in edge_to_cells.items():
        if len(cids) != 2:
            continue
        i, j = cids[0], cids[1]
        x1, y1 = xv[v1], yv[v1]
        x2, y2 = xv[v2], yv[v2]
        ex, ey = x2 - x1, y2 - y1
        edge_len = float(np.hypot(ex, ey))
        if edge_len <= 0.0:
            continue

        # Unit normal pointing roughly from cell i toward cell j
        nx, ny = -ey / edge_len, ex / edge_len
        if (xc[j] - xc[i]) * nx + (yc[j] - yc[i]) * ny < 0:
            nx, ny = -nx, -ny

        # Perpendicular distances from cell centers to shared face
        d_i = abs((x1 - xc[i]) * nx + (y1 - yc[i]) * ny)
        d_j = abs((x1 - xc[j]) * nx + (y1 - yc[j]) * ny)
        if d_i <= 0.0 or d_j <= 0.0:
            half_c = 0.5 * float(np.hypot(xc[j] - xc[i], yc[j] - yc[i]))
            d_i = max(d_i, half_c)
            d_j = max(d_j, half_c)

        ang_ij = float(np.degrees(np.arctan2(ny, nx)) % 360.0)
        ang_ji = float((ang_ij + 180.0) % 360.0)

        r_list.extend((i, j))
        j_list.extend((j, i))
        cl12_list.extend((d_i, d_j))
        hwva_list.extend((edge_len, edge_len))
        ang_list.extend((ang_ij, ang_ji))

    return (
        np.asarray(r_list, dtype=int),
        np.asarray(j_list, dtype=int),
        np.asarray(cl12_list, dtype=float),
        np.asarray(hwva_list, dtype=float),
        np.asarray(ang_list, dtype=float),
        ncpl,
    )


def _stack_2d_gridprops_to_disu(ds_in, layer_groups, group_gridprops):
    """Stack per-group 2D gridprops into a complete 3D DISU gridprops dict."""
    from .grid import _deduplicate_vertices

    n_groups = len(layer_groups)
    nlay = sum(len(grp) for grp in layer_groups)

    orig_to_group = np.empty(nlay, dtype=int)
    nodelay_full = np.empty(nlay, dtype=int)
    for g_idx, grp in enumerate(layer_groups):
        nc = int(group_gridprops[g_idx]["ncpl"])
        for k in grp:
            orig_to_group[k] = g_idx
            nodelay_full[k] = nc

    off_full = np.concatenate(([0], np.cumsum(nodelay_full)))
    nodes_full = int(off_full[-1])

    # Build global deduplicated vertex table across all groups
    all_verts = []
    group_cell2d = []
    v_offset = 0
    for gp in group_gridprops:
        verts_g = gp["vertices"]
        for v in verts_g:
            all_verts.append([v_offset + int(v[0]), float(v[1]), float(v[2])])
        c2d_shifted = [
            [c[0], c[1], c[2], c[3], *[v_offset + int(vid) for vid in c[4:]]]
            for c in gp["cell2d"]
        ]
        group_cell2d.append(c2d_shifted)
        v_offset += len(verts_g)

    flat_c2d = [c for grp_c in group_cell2d for c in grp_c]
    verts_dedup, flat_c2d_dedup = _deduplicate_vertices(all_verts, flat_c2d)

    # Split deduplicated cell2d back per group
    group_cell2d_dedup = []
    pos = 0
    for gp in group_gridprops:
        nc = int(gp["ncpl"])
        group_cell2d_dedup.append(flat_c2d_dedup[pos : pos + nc])
        pos += nc

    # Precompute 2D polygons and horizontal edges per group
    xv_glob = np.array([v[1] for v in verts_dedup], dtype=float)
    yv_glob = np.array([v[2] for v in verts_dedup], dtype=float)

    group_polys = []
    group_horiz = []
    for g_idx in range(n_groups):
        c2d_g = group_cell2d_dedup[g_idx]
        polys_g = [
            Polygon(np.column_stack([xv_glob[c[4:]], yv_glob[c[4:]]])) for c in c2d_g
        ]
        group_polys.append(polys_g)
        group_horiz.append(_build_2d_horizontal_edges(verts_dedup, c2d_g))

    # Precompute cross-group vertical overlaps (between group m and group m + 1)
    cross_up = {}  # (m+1) -> (r_loc, j_loc_in_m, hwva)
    cross_down = {}  # m -> (r_loc, j_loc_in_m+1, hwva)
    for m in range(n_groups - 1):
        polys_top = group_polys[m]
        polys_bot = group_polys[m + 1]
        tree_bot = STRtree(polys_bot)
        r_d, j_d, hw_d = [], [], []
        for i_top, p_top in enumerate(polys_top):
            a_top = p_top.area
            for i_bot in tree_bot.query(p_top, predicate="intersects"):
                ov = p_top.intersection(polys_bot[i_bot]).area
                if ov > 1e-9 * min(a_top, polys_bot[i_bot].area):
                    r_d.append(i_top)
                    j_d.append(int(i_bot))
                    hw_d.append(float(ov))
        r_d_arr = np.asarray(r_d, dtype=int)
        j_d_arr = np.asarray(j_d, dtype=int)
        hw_d_arr = np.asarray(hw_d, dtype=float)
        cross_down[m] = (r_d_arr, j_d_arr, hw_d_arr)
        cross_up[m + 1] = (j_d_arr, r_d_arr, hw_d_arr)

    # Resample top and botm per original layer from ds_in via parent cell edges
    nrow, ncol = ds_in.sizes["y"], ds_in.sizes["x"]
    delr = get_delr(ds_in)
    delc = get_delc(ds_in)
    extent = ds_in.extent
    x_edges = np.concatenate(([extent[0]], extent[0] + np.cumsum(delr)))
    y_edges_desc = np.concatenate(([extent[3]], extent[3] - np.cumsum(delc)))
    y_ascending = nrow > 1 and ds_in["y"].values[0] < ds_in["y"].values[-1]

    group_rc = []
    for g_idx in range(n_groups):
        c2d_g = group_cell2d_dedup[g_idx]
        xg = np.array([c[1] for c in c2d_g], dtype=float)
        yg = np.array([c[2] for c in c2d_g], dtype=float)
        col_g = np.clip(np.searchsorted(x_edges, xg, side="right") - 1, 0, ncol - 1)
        row_g = np.clip(
            np.searchsorted(-y_edges_desc, -yg, side="right") - 1, 0, nrow - 1
        )
        if y_ascending:
            row_g = nrow - 1 - row_g
        group_rc.append((row_g, col_g))

    top_arr = ds_in["top"].values
    botm_arr = ds_in["botm"].values
    top_has_layer = "layer" in ds_in["top"].dims
    botm_has_layer = "layer" in ds_in["botm"].dims

    top_full = np.empty(nodes_full, dtype=float)
    botm_full = np.empty(nodes_full, dtype=float)
    area_full = np.empty(nodes_full, dtype=float)
    cell2d_full = []

    for k in range(nlay):
        m = int(orig_to_group[k])
        k0, k1 = int(off_full[k]), int(off_full[k + 1])
        row_m, col_m = group_rc[m]

        if top_has_layer:
            top_full[k0:k1] = top_arr[k, row_m, col_m]
        elif k == 0:
            top_full[k0:k1] = top_arr[row_m, col_m]
        else:
            top_full[k0:k1] = botm_arr[k - 1, row_m, col_m]

        if botm_has_layer:
            botm_full[k0:k1] = botm_arr[k, row_m, col_m]
        else:
            botm_full[k0:k1] = botm_arr[row_m, col_m]

        area_full[k0:k1] = group_gridprops[m]["area"]
        for idx, c in enumerate(group_cell2d_dedup[m]):
            cell2d_full.append([k0 + idx, c[1], c[2], c[3], *c[4:]])

    dz_half_full = 0.5 * (top_full - botm_full)

    # Assemble CSR graph across all nlay layers
    iac_parts = []
    ja_parts = []
    ihc_parts = []
    cl12_parts = []
    hwva_parts = []
    ang_parts = []

    for k in range(nlay):
        m = int(orig_to_group[k])
        n_m = int(nodelay_full[k])
        k0 = int(off_full[k])
        dz_half_k = dz_half_full[k0 : k0 + n_m]
        area_m = group_gridprops[m]["area"]
        local_idx = np.arange(n_m, dtype=int)

        r_chunks = [local_idx]
        kind_chunks = [np.zeros(n_m, dtype=int)]
        j_chunks = [k0 + local_idx]
        ihc_chunks = [np.zeros(n_m, dtype=int)]
        cl12_chunks = [np.zeros(n_m, dtype=float)]
        hwva_chunks = [np.zeros(n_m, dtype=float)]
        ang_chunks = [np.full(n_m, 1.0e30, dtype=float)]

        # Vertical up (to layer k - 1)
        if k > 0:
            if k == layer_groups[m][0]:
                r_u, j_u, hw_u = cross_up[m]
                if len(r_u) > 0:
                    r_chunks.append(r_u)
                    kind_chunks.append(np.ones_like(r_u))
                    j_chunks.append(int(off_full[k - 1]) + j_u)
                    ihc_chunks.append(np.zeros_like(r_u))
                    cl12_chunks.append(dz_half_k[r_u])
                    hwva_chunks.append(hw_u)
                    ang_chunks.append(np.full(len(r_u), 1.0e30, dtype=float))
            else:
                r_chunks.append(local_idx)
                kind_chunks.append(np.ones(n_m, dtype=int))
                j_chunks.append(int(off_full[k - 1]) + local_idx)
                ihc_chunks.append(np.zeros(n_m, dtype=int))
                cl12_chunks.append(dz_half_k)
                hwva_chunks.append(area_m)
                ang_chunks.append(np.full(n_m, 1.0e30, dtype=float))

        # Horizontal neighbors within layer k
        r_h, j_h, cl12_h, hwva_h, ang_h, _ = group_horiz[m]
        if len(r_h) > 0:
            r_chunks.append(r_h)
            kind_chunks.append(np.full_like(r_h, 2))
            j_chunks.append(k0 + j_h)
            ihc_chunks.append(np.ones_like(r_h))
            cl12_chunks.append(cl12_h)
            hwva_chunks.append(hwva_h)
            ang_chunks.append(ang_h)

        # Vertical down (to layer k + 1)
        if k < nlay - 1:
            if k == layer_groups[m][-1]:
                r_d, j_d, hw_d = cross_down[m]
                if len(r_d) > 0:
                    r_chunks.append(r_d)
                    kind_chunks.append(np.full_like(r_d, 3))
                    j_chunks.append(int(off_full[k + 1]) + j_d)
                    ihc_chunks.append(np.zeros_like(r_d))
                    cl12_chunks.append(dz_half_k[r_d])
                    hwva_chunks.append(hw_d)
                    ang_chunks.append(np.full(len(r_d), 1.0e30, dtype=float))
            else:
                r_chunks.append(local_idx)
                kind_chunks.append(np.full(n_m, 3, dtype=int))
                j_chunks.append(int(off_full[k + 1]) + local_idx)
                ihc_chunks.append(np.zeros(n_m, dtype=int))
                cl12_chunks.append(dz_half_k)
                hwva_chunks.append(area_m)
                ang_chunks.append(np.full(n_m, 1.0e30, dtype=float))

        r_all = np.concatenate(r_chunks)
        kind_all = np.concatenate(kind_chunks)
        j_all = np.concatenate(j_chunks)
        order = np.lexsort((j_all, (kind_all != 0).astype(int), r_all))

        iac_parts.append(np.bincount(r_all, minlength=n_m))
        ja_parts.append(j_all[order])
        ihc_parts.append(np.concatenate(ihc_chunks)[order])
        cl12_parts.append(np.concatenate(cl12_chunks)[order])
        hwva_parts.append(np.concatenate(hwva_chunks)[order])
        ang_parts.append(np.concatenate(ang_chunks)[order])

    ja_full = np.concatenate(ja_parts)
    gridprops_full = {
        "nodes": nodes_full,
        "nja": len(ja_full),
        "top": top_full,
        "bot": botm_full,
        "area": area_full,
        "iac": np.concatenate(iac_parts),
        "ja": ja_full,
        "ihc": np.concatenate(ihc_parts),
        "cl12": np.concatenate(cl12_parts),
        "hwva": np.concatenate(hwva_parts),
        "angldegx": np.concatenate(ang_parts),
        "vertices": verts_dedup,
        "nvert": len(verts_dedup),
        "cell2d": cell2d_full,
    }
    return gridprops_full, nodelay_full


def _blend_voronoi_points(base_pts, fine_pts, extra_features, base_cellsize):
    """Blend locally refined Voronoi points into a shared background point set.

    Keeps ``base_pts`` outside buffered ``extra_features`` zones so cells in
    unrefined areas align 1-to-1 vertically across DISU layer groups, while
    substituting smoothly graded ``fine_pts`` inside the refinement zones.
    """
    buf_geoms = []
    for geoms, cs in extra_features:
        buf = max(1.5 * base_cellsize, 3.0 * float(cs))
        for g in geoms:
            buf_geoms.append(g.buffer(buf))
    if not buf_geoms:
        return base_pts

    zone = unary_union(buf_geoms)
    base_in = shapely.contains(zone, shapely.points(base_pts[:, 0], base_pts[:, 1]))
    fine_in = shapely.contains(zone, shapely.points(fine_pts[:, 0], fine_pts[:, 1]))
    outer_base = base_pts[~base_in]
    inner_fine = fine_pts[fine_in]
    if len(outer_base) == 0:
        return fine_pts
    if len(inner_fine) == 0:
        return base_pts

    # Estimate local spacing of outer_base points to avoid sliver cells at the seam
    if len(base_pts) >= 2:
        base_tree = cKDTree(base_pts)
        base_nn = base_tree.query(outer_base, k=2)[0][:, 1]
    else:
        base_nn = np.full(len(outer_base), float(base_cellsize))

    outer_tree = cKDTree(outer_base)
    dists, idx = outer_tree.query(inner_fine)
    keep = dists >= 0.55 * base_nn[idx]
    return np.vstack([outer_base, inner_fine[keep]])


def _extract_geoms(feat, ds, model_coordinates=False):
    """Extract a list of single-part Shapely geometries in model coordinates."""
    from .grid import affine_transform_gdf, get_affine_world_to_mod

    if isinstance(feat, (gpd.GeoDataFrame, gpd.GeoSeries)):
        gdf = (
            feat
            if isinstance(feat, gpd.GeoDataFrame)
            else gpd.GeoDataFrame(geometry=feat)
        )
        if not model_coordinates and is_rotated(ds):
            gdf = affine_transform_gdf(gdf, get_affine_world_to_mod(ds))
        geoms = list(gdf.geometry.explode(index_parts=True))
    elif isinstance(feat, (str, os.PathLike)):
        if not model_coordinates and is_rotated(ds):
            raise NotImplementedError(
                "Converting files to model coordinates is not supported"
            )
        gdf = gpd.read_file(feat)
        geoms = list(gdf.geometry.explode(index_parts=True))
    elif isinstance(feat, shapely.Geometry):
        geoms = list(feat.geoms) if hasattr(feat, "geoms") else [feat]
    else:
        geoms = []
        for item in feat:
            if isinstance(item, shapely.Geometry):
                geoms.extend(list(item.geoms) if hasattr(item, "geoms") else [item])
            else:
                # Coordinate sequence (e.g. list of (x, y) tuples)
                arr = np.asarray(item, dtype=float)
                if arr.ndim == 2 and len(arr) >= 2:
                    geoms.append(LineString(arr))
                else:
                    geoms.append(Point(arr))
    return [g for g in geoms if g is not None and not g.is_empty]


def refine_mesh(
    ds,
    method,
    parsed_features,
    gridtype,
    model_ws=None,
    exe_name=None,
    model_coordinates=False,
    version_tag=None,
    remove_inactive_nodes=True,
    **kwargs,
):
    """Build a refined vertex (DISV) or unstructured (DISU) Dataset without Gridgen.

    Supports ``method`` values ``"triangle"``, ``"voronoi"``, and ``"pandamesh"``.
    For ``method="voronoi"`` and ``method="triangle"``, pass ``backend="pandamesh"``
    to use ``pandamesh`` instead of FloPy's ``Triangle`` executable.
    """
    from .grid import ds_to_disu_gridprops, ds_to_gridprops

    domain_poly = util.extent_to_polygon(ds.extent)
    base_cellsize = float(
        kwargs.pop("cellsize", kwargs.pop("maximum_cell_size", np.mean(get_delr(ds))))
    )
    backend = kwargs.pop("backend", None)
    align_layers = bool(kwargs.pop("align_layers", True))

    if method == "pandamesh":
        use_pandamesh = True
        voronoi = bool(kwargs.pop("voronoi", False))
    elif method == "voronoi":
        use_pandamesh = backend == "pandamesh"
        voronoi = True
    elif method == "triangle":
        use_pandamesh = backend == "pandamesh"
        voronoi = False
    else:
        raise ValueError(
            f"Unsupported mesh refinement method: {method!r}. "
            "Expected 'gridgen', 'quadtree', 'voronoi', 'triangle', or 'pandamesh'."
        )

    if not use_pandamesh:
        if model_ws is None:
            model_ws = os.path.join(ds.model_ws, method)
        os.makedirs(model_ws, exist_ok=True)
        if exe_name is None:
            exe_name = util.get_exe_path(exe_name="triangle", version_tag=version_tag)
        else:
            exe_name = util.get_exe_path(exe_name=exe_name, version_tag=version_tag)

    # Convert parsed features to (geoms, cellsize, resolved_layers)
    norm_features = []
    for feat, _, cellsize, resolved_layers in parsed_features:
        geoms = _extract_geoms(feat, ds, model_coordinates=model_coordinates)
        if geoms:
            norm_features.append((geoms, float(cellsize), resolved_layers))

    def _build_one_2d(feat_list, sub_ws):
        if use_pandamesh:
            return _build_2d_pandamesh(
                domain_poly,
                base_cellsize,
                feat_list,
                voronoi=voronoi,
                **kwargs,
            )
        return _build_2d_triangle(
            domain_poly,
            base_cellsize,
            feat_list,
            voronoi=voronoi,
            model_ws=sub_ws,
            exe_name=exe_name,
            **kwargs,
        )

    if gridtype == "vertex":
        feat_2d = [(geoms, cs) for geoms, cs, _ in norm_features]
        gridprops = _build_one_2d(feat_2d, model_ws)
        return ds_to_gridprops(ds, gridprops=gridprops)

    # Unstructured (DISU): partition layers into contiguous identical-feature groups
    nlay = ds.sizes["layer"] if "layer" in ds.dims else 1
    sigs = [[] for _ in range(nlay)]
    for idx, (_, cs, resolved_layers) in enumerate(norm_features):
        target = range(nlay) if resolved_layers is None else set(resolved_layers)
        for k in target:
            sigs[k].append((idx, cs))
    sig_tuples = [tuple(s) for s in sigs]

    layer_groups = []
    start = 0
    for k in range(1, nlay):
        if sig_tuples[k] != sig_tuples[start]:
            layer_groups.append(list(range(start, k)))
            start = k
    layer_groups.append(list(range(start, nlay)))

    group_gridprops = []
    use_aligned_voronoi = voronoi and align_layers and len(layer_groups) > 1
    if use_aligned_voronoi:
        all_layers = set(range(nlay))
        common_idx = {
            idx
            for idx, (_, _, r_layers) in enumerate(norm_features)
            if r_layers is None or set(r_layers) >= all_layers
        }
        common_feat = [
            (geoms, cs)
            for idx, (geoms, cs, _) in enumerate(norm_features)
            if idx in common_idx
        ]
        base_ws = os.path.join(model_ws, "group_base") if model_ws is not None else None
        base_gp = _build_one_2d(common_feat, base_ws)
        base_pts = np.array([[c[1], c[2]] for c in base_gp["cell2d"]], dtype=float)
        base_vor_gp = _points_to_voronoi_gridprops(base_pts, domain_poly)

        for g_idx, grp in enumerate(layer_groups):
            rep_layer = grp[0]
            extra_g = [
                (geoms, cs)
                for idx, (geoms, cs, r_layers) in enumerate(norm_features)
                if idx not in common_idx and (r_layers is None or rep_layer in r_layers)
            ]
            if not extra_g:
                group_gridprops.append(base_vor_gp)
                continue
            feat_g = [
                (geoms, cs)
                for geoms, cs, r_layers in norm_features
                if r_layers is None or rep_layer in r_layers
            ]
            sub_ws = (
                os.path.join(model_ws, f"group_{g_idx}")
                if model_ws is not None
                else None
            )
            fine_gp = _build_one_2d(feat_g, sub_ws)
            fine_pts = np.array([[c[1], c[2]] for c in fine_gp["cell2d"]], dtype=float)
            pts_g = _blend_voronoi_points(base_pts, fine_pts, extra_g, base_cellsize)
            group_gridprops.append(_points_to_voronoi_gridprops(pts_g, domain_poly))
    else:
        for g_idx, grp in enumerate(layer_groups):
            rep_layer = grp[0]
            feat_g = [
                (geoms, cs)
                for geoms, cs, r_layers in norm_features
                if r_layers is None or rep_layer in r_layers
            ]
            sub_ws = (
                os.path.join(model_ws, f"group_{g_idx}")
                if model_ws is not None
                else None
            )
            group_gridprops.append(_build_one_2d(feat_g, sub_ws))

    gridprops_full, nodelay_full = _stack_2d_gridprops_to_disu(
        ds, layer_groups, group_gridprops
    )
    ds_out = ds_to_disu_gridprops(
        ds, gridprops=gridprops_full, nodelay=nodelay_full, deduplicate_vertices=False
    )
    if remove_inactive_nodes:
        ds_out = _remove_inactive_nodes(ds_out, vertical_pass_through=True)
    return ds_out
