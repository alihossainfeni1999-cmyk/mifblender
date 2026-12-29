# Packaging MifBlender for a distribution

You are welcome to package MifBlender for a Linux distribution or another package collection. There is no official
distribution package from us: yours is a community package, and these are the rules that keep it correct.

## What to build from

- Take the **PyPI sdist unchanged**, `mifblender_mcp-<version>.tar.gz`, and pin its sha256 as PyPI lists it. Please do not
  build from a branch or from GitHub's generated archives.
- `pkgver` follows the PyPI version. Bump `pkgrel` alone for a change that is only yours.
- The build needs `hatchling` and nothing else, and it reads nothing from the network:
  `python -m build --wheel --no-isolation`.

## Dependencies

- Python 3.10 or newer, and the `mcp` range in `pyproject.toml`'s `dependencies`. Please do not patch the range: every
  release inside it is tested, and one outside it is not. If your distribution's `python-mcp` is outside the range, install
  the package into its own virtual environment (for example `/usr/lib/mifblender-mcp`) with a compatible `mcp` beside it,
  and link the console script: `/usr/bin/mifblender-mcp` works from any path and needs no `PATH` change.
- Blender is an optional dependency. The server starts without it, and `mifblender-mcp setup` finds Blender from the
  distribution's package, Snap, Steam, a tarball or Flatpak.

## The add-on

Do not install the add-on into Blender's system folder. It is inside the Python package, and each user runs
`mifblender-mcp setup` once: that puts the add-on of the same version into the folder their Blender names, makes their private
token and enables it. `mifblender-mcp setup --dry-run` prints the plan and changes nothing.

## Licence

- The licence field is `LicenseRef-MifBlender` (Arch: `custom`). The add-on part is MIT.
- Ship all three licence files, which the sdist and the wheel both carry: `LICENSE.txt`,
  `src/mifblender_mcp/mcp-server/LICENSE` and `src/mifblender_mcp/blender-addon/MifBlender/LICENSE`.

## The description and support

- Say in the package description that it is a **community package**.
- Issues with MifBlender go to <https://github.com/mifsopo1/MifBlender/issues>. Please try the PyPI package first, so a
  packaging fault is told from one of ours. `mifblender-mcp` prints its `mcp` SDK and Python versions when it starts, and
  `bl_status` repeats them: include that line.
- Tell us in an issue when your package is up, and we can list it in the README as a community option.
