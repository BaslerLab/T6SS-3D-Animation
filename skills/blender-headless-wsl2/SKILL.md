---
name: blender-headless-wsl2
description: Build, edit, bake, and quantitatively test .blend files offline in WSL2 inside a sandbox using headless bpy 5.3, then trigger a one-shot reload and fast GPU render/viewport inspection in the live Windows Blender GUI via blender-mcp. Use for complex procedural or scientific Blender scenes on Windows + WSL2 hosts.
---

# Hybrid Headless `bpy` + Live Windows `blender-mcp` Workflow

Executing thousands of procedural Geometry Nodes links, bmesh operations, Simulation Zone bakes, or depsgraph assertions line-by-line over MCP JSON-RPC is slow (~20–50× overhead) and fragile. This skill separates **heavy scene authoring & testing** (offline in WSL2 headless `bpy` inside the standard agent sandbox) from **hardware GPU viewport inspection & animation export** (one-shot reload over `blender-mcp` in the Windows GUI).

## 1. Architecture

```text
  WSL2 Sandbox (`pixi` python 3.13 + `bpy == 5.3.0`)
     ├── build & bake scene.blend + //SimCache/<object>   [CPU, no network needed]
     └── run quantitative depsgraph assertions offline
                │
                │ shared filesystem (\\wsl.localhost\<Distro>\...)
                ▼
  Windows 11 Blender GUI + Blender Lab MCP Add-on (:9876)
     ├── one-shot open_mainfile / revert_mainfile
     ├── GPU EEVEE viewport redraw & screenshot inspection
     └── GPU render.opengl('INVOKE_DEFAULT', animation=True) -> .mp4
```

## 2. Setup (`pixi` + `blender-mcp`)

1. **Offline Headless `bpy` Environment (in WSL2):**
   ```bash
   cd <workspace>/.agents/blender-headless
   pixi install   # installs python 3.13, numpy, bpy==5.3.0 from pixi.toml
   ```
   Verify without UI or network:
   ```bash
   .pixi/envs/default/bin/python -c "import bpy; print(bpy.app.version_string)"
   ```
   *(Note: Inside a read-only-home sandbox, `bpy` may print a harmless `Extensions: writing cache failed ([Errno 30] ...)` warning while still reading/saving workspace `.blend` files with exit code `0`.)*

2. **Live Windows `blender-mcp` Bridge:**
   - Install the official [Blender MCP Add-on](https://www.blender.org/lab/mcp-server/) (`addon/blender_mcp_addon/`) inside Windows Blender 5.3 and start the listener on `localhost:9876` (with WSL2 localhost forwarding enabled, which is default on Win11).
   - Install the MCP server side in `.agents/blender-mcp/pixi.toml`:
     ```toml
     [dependencies]
     python = ">=3.11,<3.14"
     [pypi-dependencies]
     blender-mcp = { git = "https://projects.blender.org/lab/blender_mcp.git", subdirectory = "mcp" }
     polite-http = "*"
     ```
   - Point your MCP client (`mcp_config.json`) at `.pixi/envs/default/bin/blender-mcp`.

## 3. WSL2 ↔ Windows Path Mapping

Always use a raw Python string for UNC paths when calling `execute_blender_code` on the Windows Blender MCP:

| Side | Path Example |
|---|---|
| WSL2 headless `bpy` | `/home/<user>/project/Scene.blend` |
| Windows Blender GUI | `r"\\wsl.localhost\Ubuntu\home\<user>\project\Scene.blend"` |

Wait before overwriting from WSL2 if the user has unsaved interactive edits in Windows Blender: save first or write a new revision filename.

## 4. Operational Pattern

1. **Build & Verify Offline:** Run all geometry, Geometry Nodes, `Simulation Zone` baking, and `evaluated_get(depsgraph)` unit assertions offline via headless `bpy` first.
2. **One-Shot Reload & Viewport Setup (MCP):**
   - Stop playback if running (`if bpy.context.screen.is_animation_playing: bpy.ops.screen.animation_play()`).
   - Call `bpy.ops.wm.open_mainfile(filepath=r"\\wsl.localhost\...")`.
   - **Critical Pitfall:** Always re-acquire `scene`, `window`, `area`, `region`, and `space` *after* `open_mainfile()` (earlier Python references are invalidated).
   - Wrap viewport camera framing and redraws inside `temp_override`:
     ```python
     with bpy.context.temp_override(window=win, area=area, region=region):
         bpy.ops.view3d.view_center_camera()
         bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=1)
     ```
3. **Fast GPU Video Export (Avoid CPU `llvmpipe`):**
   - WSL2 `bpy` falls back to software `llvmpipe` (~minutes per EEVEE frame). Instead, trigger Windows GPU viewport rendering asynchronously:
     ```python
     res = bpy.ops.render.opengl("INVOKE_DEFAULT", animation=True, view_context=True)
     ```
   - Register `render_complete` / `render_cancel` handlers in `bpy.app.driver_namespace` and check `bpy.app.is_job_running("RENDER")`. Never overwrite the `.blend` or cache directory while a GPU render job is active.

---

Developed with Google Antigravity by Marek Basler — Biozentrum, University of Basel (https://www.biozentrum.unibas.ch/basler) · Licensed under the [MIT License](../../LICENSE).
