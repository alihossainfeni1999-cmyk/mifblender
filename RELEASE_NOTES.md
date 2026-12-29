MifBlender 1.5.8.

765 tools. The full test suites ran on Linux on Blender 3.6.23, 4.2.23, 5.0.1, 5.2.1 and 5.3.0, and what the last fixes reach ran again on all five. One check is red: on Linux with Blender 5.2.1 the smoke flipbook leaves a trace of smoke on the edge of its last cell, as it did in 1.5.7; Windows passes. On Windows every op was called once on six builds from 3.6.23 to 5.3.0 and its answers compared, the suites of the changed files ran on 5.2.1, and the installed package was tried on 3.6.23 and 5.2.1; the full set last ran on Windows for 1.5.7.

**One change to watch.** `bl_render_still` and `bl_render_animation` now read `region` from the top left of the frame, the
way `region_px`, the reply and every image editor count. Through 1.5.7 it was read from the bottom up. If you saved a call
that worked around that, turn its `[x0, y0, x1, y1]` into `[x0, 1 - y1, x1, 1 - y0]`. The reply says which corner it counted
from (`"origin": "top left"`). Nothing else you could call in 1.5.7 was removed or renamed.

New:

- **Every modeling reply says whether the mesh is closed.** A call that changes a mesh answers with `check`: closed or not,
  open and non-manifold edges, shells, volume and size, so a hole shows on the call that made it.
- **One recipe, many sizes.** `bl_batch` takes `variants`, a list of value sets, and builds one of each in its own collection.
  One that fails takes its objects back and the others go on.
- **Wood that holds up close.** `bl_wood_material` draws growth rings, pores and end grain, different in every board, with no
  UVs needed.
- **Rivets, bolts and beads.** `bl_fasteners` sets them along a ring, a line or an edge, each seated on the surface.
- **Fewer loops, still quads.** `bl_retopo_redirect` takes loops out on one side of a strip, or moves a pole off a bend, and
  keeps UVs, weights and shape keys.
- **Fewer UV islands.** `bl_uv_unwrap` with SMART and `join_islands` sews islands back together: 433 where SMART left 1,597,
  with 42 % less seam and no more stretch (medians of 22 test meshes). `bl_uv_pack` can put small islands into the holes of
  large ones.
- **Generated meshes, made game-ready.** `bl_recipe_game_ready` with `generated` takes a mesh from a 3D generation service, keeps
  the source, closes and reduces it, bakes its maps onto new UVs and runs the check for Unreal, Unity, Roblox, UEFN or mobile.
  Early: a mesh made of thousands of loose sheets can lose part of its outline. The reply warns when that happens.
- **Long jobs.** `bl_long_job` works on a copy in rounds, saves a numbered .blend after each, and can stop and resume.
- **Matching a picture.** `bl_fidelity_pass` runs one round against your reference pictures and says what is still off, largest
  first, and what got better.
- **Rooms that work.** `bl_building_rules_check` measures doors, stairs, handrails, ramps and headroom against the 2010 ADA
  Standards, OSHA's rules or your own table.
- **Stills in the background.** `bl_render_still` with `background` renders a copy of the session, unsaved changes included,
  while you go on working.
- **Paint a UV layout.** `bl_export_uv_layout` writes a layered .psd over your texture, and `bl_material_from_maps` takes the
  painted file back.
- **Your own ComfyUI.** 3D generation can run on a ComfyUI server on your machine: no key, no charge.

Fixed:

- **No more black GPU bakes.** On a graphics card whose driver cannot build Cycles' OptiX kernels, `bl_bake_texture` answered
  ok over an all-black image. Such a bake is now caught, baked again on the CPU, and the reply says so.
- **Viewport renders show the viewport.** `bl_render_viewport` drew plain solid shading whatever the 3D View showed.
- **LODs keep flat faces flat.** `bl_decimate_mesh` and the LOD chain keep custom normals, and long round parts keep at least
  eight sides.
- **Saving your own file** no longer needs `overwrite`. Any other existing file is still refused without it.
- **Big builds in one batch.** A `bl_batch` over the change limit that only makes new things runs in parts instead of being
  stopped. Changing many things your file already holds still asks first.
- **Clay, normals and UV checker renders with EEVEE before Blender 5.0** showed the scene's own materials. They now show
  what you asked for.
- **Camera-space normals on Blender 5.3** came out as one flat colour.
- **Error reports on Linux and macOS** mask every folder path. Paths under the usual folders (`/home`, `/Users`, `/tmp`) and your
  user name were already masked; one like `/data/client/ship.blend` could stay readable. `bl_error_report` only writes a file on
  your own disk and never sends it. If you attached one to an issue, look through it for folder names.
- **Copies on Blender 3.6** own their UV maps and colours. A change to the copy used to change the original too.
- **A headless Blender ends** when its connection closes or a service manager stops it. It could linger with the port taken.
  On Windows, Ctrl-C in `serve-headless` stops it within a second.
- **USD exports with a frame range** work; they were always refused.
- **Rendering on another machine** works from the installed package, and with a Linux or macOS machine at the other end.

For the setup: the server takes the `mcp` package 2.x as well as 1.25 and later, and the package, `setup` and the mode without
a window were run on a real Linux machine.

The full list is in CHANGELOG.md.
