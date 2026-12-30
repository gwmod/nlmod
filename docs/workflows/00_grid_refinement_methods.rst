=======================
Grid Refinement Methods
=======================

``nlmod.grid.refine()`` converts a structured model Dataset into a locally refined
vertex (**DISV**) or unstructured (**DISU**) model Dataset. Multiple mesh
generation methods are available through the ``method`` keyword argument:

.. code-block:: python

   # Quadtree (default, via Gridgen)
   ds_qt = nlmod.grid.refine(ds, refinement_features=[(river_gdf, 2)])

   # Voronoi (via FloPy Triangle + VoronoiGrid, no extra Python deps)
   ds_vor = nlmod.grid.refine(
       ds, refinement_features=[(river_gdf, 50.0)], method="voronoi"
   )

   # Triangular (via FloPy Triangle)
   ds_tri = nlmod.grid.refine(
       ds, refinement_features=[(river_gdf, 50.0)], method="triangle"
   )

   # Pandamesh (Gmsh or Triangle backend; optionally Voronoi or quad-dominant)
   ds_pm = nlmod.grid.refine(
       ds,
       refinement_features=[(river_gdf, 50.0)],
       method="pandamesh",
       mesher="gmsh",
       voronoi=True,
   )

Passing a ``layers`` subset in ``refinement_features`` (e.g.
``(river_gdf, 50.0, shallow_layers)``) or ``gridtype="unstructured"`` produces a
layer-dependent **DISU** grid for all methods.

Comparison Overview
-------------------

.. list-table::
   :header-rows: 1
   :widths: 16 16 14 14 16 24

   * - Method
     - Cell shape
     - Size input
     - CVFD orthogonal (no XT3D)
     - Raster resampling
     - Dependencies & license notes
   * - ``"gridgen"`` (``"quadtree"``)
     - Axis-aligned squares (1→4)
     - Subdivision ``level`` (1, 2, …)
     - No (at hanging nodes)
     - Fast per-level ``rio.reproject``
     - Built-in (``gridgen.exe``); public domain
   * - ``"voronoi"``
     - Convex Voronoi polygons
     - Target ``cellsize`` [m]
     - **Yes** (exact for isotropic K)
     - Polygon zonal stats (``exactextract`` / Shapely)
     - Built-in (``triangle.exe`` — non-commercial license) or ``backend="pandamesh"``
   * - ``"triangle"``
     - Constrained Delaunay triangles
     - Target ``cellsize`` [m]
     - No
     - Polygon zonal stats (``exactextract`` / Shapely)
     - Built-in (``triangle.exe`` — non-commercial license) or ``backend="pandamesh"``
   * - ``"pandamesh"``
     - Triangles, quad-dominant (``recombine=True``), or Voronoi (``voronoi=True``)
     - Target ``cellsize`` [m] or ``GeoDataFrame`` column
     - **Yes** with ``voronoi=True``; No for triangles/quads
     - Polygon zonal stats (``exactextract`` / Shapely)
     - Optional: ``pip install nlmod[mesh]`` (``pandamesh`` MIT, ``gmsh`` GPL-2)

Pros and Cons of Each Method
----------------------------

Quadtree (``method="gridgen"`` / ``"quadtree"``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Pros**

- **Fastest raster resampling:** ``nlmod.resample.structured_da_to_ds()`` detects
  extent-aligned quadtree grids automatically via
  ``nlmod.grid.is_aligned_quadtree(ds)`` and uses fast per-level ``rio.reproject``.
- **Exact alignment with structured data:** Refined cells nest cleanly inside
  parent cells (such as the 100 m REGIS grid).
- **Zero extra Python dependencies:** Uses ``gridgen.exe`` (downloaded
  automatically by FloPy/nlmod) with no commercial licensing restrictions.
- **Mature 3D vertical smoothing:** Gridgen automatically smooths refinement
  level transitions across adjacent layers in DISU models.

**Cons**

- **Extent and power-of-2 constraints:** The model extent must be evenly
  divisible by the coarsest cell size, and refined cell sizes are restricted to
  powers of 2 (e.g. ``200 m → 100 m → 50 m → 25 m``).
- **Non-orthogonal hanging nodes:** Cells at refinement boundaries do not
  strictly satisfy MODFLOW 6's CVFD orthogonality condition unless ``XT3D`` is
  enabled.
- **Stair-stepped geometry:** Curved rivers, canals, and irregular model
  boundaries are approximated by axis-aligned squares.
- **Slower 3D DISU grid generation:** Running Gridgen across many layers can
  take longer than generating 2D meshes per layer group.

Voronoi (``method="voronoi"``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Pros**

- **CVFD-orthogonal without XT3D:** The face between two neighboring Voronoi
  cells is the perpendicular bisector of their centers, giving accurate
  isotropic finite-volume fluxes **without** enabling ``XT3D`` (avoiding the
  large MODFLOW 6 runtime penalty of ``XT3D``).
- **Smooth radial and feature-aligned grading:** Ideal around pumping wells,
  curved waterways, and irregular domain shapes, with no power-of-2 extent
  constraints.
- **Flexible backends:** Works out of the box with FloPy's ``Triangle`` +
  ``VoronoiGrid`` (``nlmod/bin/triangle.exe``), or with ``backend="pandamesh"``
  (using ``GmshMesher`` + clipped Voronoi dual) to handle messy GeoDataFrames
  and avoid ``triangle``'s license.

**Cons**

- **Slower area-weighted raster resampling:** ``average`` / ``harmonic``
  resampling falls back to polygon zonal statistics (install ``exactextract``
  for fast C++ performance; ``nearest`` and ``linear`` remain fast).
- **Sensitivity to messy input polygons (default ``triangle`` backend):**
  Overlapping or boundary-touching vector layers may require cleaning—use
  ``backend="pandamesh"`` when passing complex GeoDataFrames such as raw BGT
  water polygons.
- **License restriction on ``triangle.exe``:** Jonathan Shewchuk's *Triangle*
  code carries a non-commercial distribution restriction; for commercial
  projects, use ``backend="pandamesh"`` with ``mesher="gmsh"``.

Triangular (``method="triangle"``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Pros**

- **Exact line conformance:** Cell edges follow interior polygons and
  breaklines directly, which can be useful along sheet piles (HFBs), dikes, or
  sharp geological boundaries.
- **Flexible sizing:** Supports arbitrary target cell sizes and smooth element
  grading without power-of-2 limits.

**Cons**

- **Not CVFD-orthogonal:** Triangular cells generally violate the CVFD
  orthogonality requirement. Strictly accurate fluxes require ``XT3D`` in
  ``NPF``, which can make MODFLOW 6 significantly slower (from several times to
  over an order of magnitude slower on complex or nonlinear models;
  ``xt3doptions="RHS"`` can reduce matrix overhead at the cost of extra outer
  iterations). Running without ``XT3D`` is a faster approximation; prefer
  ``method="voronoi"`` when orthogonality matters without ``XT3D``.
- **Higher cell count for a given vertex set:** A triangulation has roughly
  twice as many cells as its Voronoi dual.
- **Polygon-based raster resampling** and the same ``triangle`` license note as
  above unless ``backend="pandamesh"`` (``mesher="gmsh"``) is used.

Pandamesh (``method="pandamesh"``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Pros**

- **GeoDataFrame-native preprocessing:** Accepts GeoDataFrames with a
  ``"cellsize"`` column directly and runs ``pandamesh.Preprocessor`` to clean
  overlaps, intersections, and boundary clips automatically.
- **Multiple mesh types from one backend:** With ``mesher="gmsh"`` (default
  when ``gmsh`` is installed), supports triangles, quad-dominant meshes
  (``recombine=True``), and Voronoi duals (``voronoi=True``), with smooth
  distance-based size grading around lines and points.
- **No non-commercial license restriction** when using ``mesher="gmsh"``.

**Cons**

- **Optional dependencies required:** Requires installing ``pandamesh`` (and
  optionally ``gmsh`` and ``exactextract``) via ``pip install nlmod[mesh]``.
- **Polygon-based raster resampling** for area-weighted methods.

Practical Guidance
------------------

- **XT3D is never enabled automatically:** Enabling ``xt3doptions=True`` in
  ``nlmod.gwf.npf()`` improves accuracy on non-orthogonal grids (quadtree
  hanging nodes, triangles, recombined quads) but can slow MODFLOW 6
  significantly (from several times to over an order of magnitude on complex or
  nonlinear models; ``xt3doptions="RHS"`` offers a lighter middle ground). If
  you want high accuracy *and* fast solver times without ``XT3D``, prefer
  ``method="voronoi"``.
- **Automatic resampling dispatch:** ``nlmod.resample.structured_da_to_ds()``
  checks ``nlmod.grid.is_aligned_quadtree(ds)`` automatically. Quadtree grids
  use fast ``rio.reproject``, while Voronoi, triangular, and Pandamesh grids
  use exact polygon zonal statistics (``exactextract`` if installed, with a
  pure-Shapely fallback).
- **Quick rule of thumb:**

  - Use ``method="gridgen"`` for standard regional models aligned with REGIS
    where fast raster resampling and zero extra dependencies are priorities.
  - Use ``method="voronoi"`` (or ``method="pandamesh", voronoi=True``) around
    pumping wells, curved waterways, or whenever you want smooth refinement
    with exact CVFD orthogonality and no ``XT3D`` slowdown.
  - Use ``method="pandamesh"`` (with ``mesher="gmsh"``) when refining around
    complex GeoDataFrame features (such as BGT polygons/lines) or when avoiding
    ``triangle``'s non-commercial license.
