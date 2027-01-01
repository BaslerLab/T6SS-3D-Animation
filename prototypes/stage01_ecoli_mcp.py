# Developed with Google Antigravity by Marek Basler — Biozentrum, University of Basel (https://www.biozentrum.unibas.ch/basler)
# License: MIT (see LICENSE)
"""Day 1 Prototype (v0.1, 2026-11-18): E. coli rod + peritrichous flagella + cutaway.

Reconstructed verbatim from Windows 11 Blender MCP execute_blender_code calls:
- Step 184 (2026-11-18T13:25:36Z): build_ecoli_rod_and_flagella()
- Step 215 (2026-11-18T13:33:56Z): add_animated_cutaway_and_nucleoid()
"""

def step184_ecoli_rod_and_flagella():
    import math
    import bpy
    import bmesh
    from mathutils import Vector

    # 1. Mode & Non-destructive Cleanup
    if bpy.context.active_object and bpy.context.active_object.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")

    for default_name in ("Cube", "Light"):
        obj = bpy.data.objects.get(default_name)
        if obj is not None:
            obj.hide_viewport = True
            obj.hide_render = True


    def remove_collection_tree(col_name: str) -> None:
        root_col = bpy.data.collections.get(col_name)
        if root_col is None:
            return
        to_visit = [root_col]
        ordered = []
        while to_visit:
            c = to_visit.pop()
            ordered.append(c)
            to_visit.extend(list(c.children))
        for c in reversed(ordered):
            for o in list(c.objects):
                bpy.data.objects.remove(o, do_unlink=True)
            bpy.data.collections.remove(c)


    remove_collection_tree("Bacterial_Cell")

    for mesh_name in ("Cell_Body_Mesh", "Basal_Ring_Mesh"):
        m = bpy.data.meshes.get(mesh_name)
        if m is not None and m.users == 0:
            bpy.data.meshes.remove(m)

    for cur in list(bpy.data.curves):
        if cur.name.startswith("Flagellum_") and cur.users == 0:
            bpy.data.curves.remove(cur)

    for lgt in list(bpy.data.lights):
        if lgt.name in ("Key_Light", "Rim_Light", "Fill_Light") and lgt.users == 0:
            bpy.data.lights.remove(lgt)

    for mat_name in ("Mat_Bacterial_Envelope", "Mat_Flagellum", "Mat_Basal_Ring"):
        mt = bpy.data.materials.get(mat_name)
        if mt is not None:
            bpy.data.materials.remove(mt)

    root_col = bpy.data.collections.new("Bacterial_Cell")
    bpy.context.scene.collection.children.link(root_col)
    col_env = bpy.data.collections.new("Cell_Envelope")
    col_flag = bpy.data.collections.new("Flagella")
    col_lgt = bpy.data.collections.new("Lighting")
    root_col.children.link(col_env)
    root_col.children.link(col_flag)
    root_col.children.link(col_lgt)


    def set_input(node, name, value):
        if name in node.inputs:
            node.inputs[name].default_value = value


    # 2. PBR Materials
    def create_envelope_material():
        mat = bpy.data.materials.new("Mat_Bacterial_Envelope")
        nt = mat.node_tree
        nodes = nt.nodes
        links = nt.links
        nodes.clear()

        out = nodes.new("ShaderNodeOutputMaterial")
        out.location = (600, 0)

        bsdf = nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.location = (280, 0)
        set_input(bsdf, "Roughness", 0.30)
        set_input(bsdf, "Subsurface Weight", 0.45)
        set_input(bsdf, "Subsurface Scale", 0.12)
        set_input(bsdf, "Coat Weight", 0.40)
        set_input(bsdf, "Coat Roughness", 0.14)
        set_input(bsdf, "IOR", 1.38)
        links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

        # Color gradient via Layer Weight (Facing)
        lw = nodes.new("ShaderNodeLayerWeight")
        lw.location = (-360, 220)
        lw.inputs["Blend"].default_value = 0.35

        mix_col = nodes.new("ShaderNodeMix")
        mix_col.location = (-60, 220)
        mix_col.data_type = "RGBA"
        rgba_ins = [s for s in mix_col.inputs if s.type == "RGBA"]
        rgba_outs = [s for s in mix_col.outputs if s.type == "RGBA"]
        val_ins = [s for s in mix_col.inputs if s.type == "VALUE"]
        rgba_ins[0].default_value = (0.035, 0.24, 0.22, 1.0)
        rgba_ins[1].default_value = (0.18, 0.72, 0.58, 1.0)
        links.new(lw.outputs["Facing"], val_ins[0])
        links.new(rgba_outs[0], bsdf.inputs["Base Color"])

        # Procedural micro-rugosity (Noise + Voronoi -> Bump)
        tex_coord = nodes.new("ShaderNodeTexCoord")
        tex_coord.location = (-780, -140)

        noise = nodes.new("ShaderNodeTexNoise")
        noise.location = (-520, -40)
        set_input(noise, "Scale", 18.0)
        set_input(noise, "Detail", 8.0)
        set_input(noise, "Roughness", 0.6)
        links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])

        voronoi = nodes.new("ShaderNodeTexVoronoi")
        voronoi.location = (-520, -260)
        set_input(voronoi, "Scale", 52.0)
        links.new(tex_coord.outputs["Object"], voronoi.inputs["Vector"])

        mix_val = nodes.new("ShaderNodeMix")
        mix_val.location = (-260, -140)
        mix_val.data_type = "FLOAT"
        f_ins = [s for s in mix_val.inputs if s.type == "VALUE"]
        f_outs = [s for s in mix_val.outputs if s.type == "VALUE"]
        f_ins[0].default_value = 0.45
        links.new(noise.outputs["Fac"], f_ins[1])
        links.new(voronoi.outputs["Distance"], f_ins[2])

        bump = nodes.new("ShaderNodeBump")
        bump.location = (0, -140)
        set_input(bump, "Strength", 0.18)
        set_input(bump, "Distance", 0.02)
        links.new(f_outs[0], bump.inputs["Height"])
        links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

        return mat


    def create_flagellum_material():
        mat = bpy.data.materials.new("Mat_Flagellum")
        nt = mat.node_tree
        bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
        set_input(bsdf, "Base Color", (0.88, 0.74, 0.46, 1.0))
        set_input(bsdf, "Roughness", 0.26)
        set_input(bsdf, "Subsurface Weight", 0.30)
        set_input(bsdf, "Subsurface Scale", 0.05)
        set_input(bsdf, "Coat Weight", 0.25)
        set_input(bsdf, "Coat Roughness", 0.15)
        return mat


    def create_basal_ring_material():
        mat = bpy.data.materials.new("Mat_Basal_Ring")
        nt = mat.node_tree
        bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
        set_input(bsdf, "Base Color", (0.48, 0.34, 0.18, 1.0))
        set_input(bsdf, "Roughness", 0.24)
        set_input(bsdf, "Metallic", 0.15)
        return mat


    mat_env = create_envelope_material()
    mat_flag = create_flagellum_material()
    mat_ring = create_basal_ring_material()

    # 3. Pure-Quad Rod-Shaped Cell Body (Bacillus Capsule)
    H = 1.05
    R = 0.50
    N = 16
    M = 28
    I_MAX = 2 * N + M


    def bend_y(x: float) -> float:
        return 0.045 * math.sin(0.85 * x + 0.3)


    def bend_z(x: float) -> float:
        return 0.035 * math.cos(0.75 * x - 0.2)


    def surface_radius(x0: float, n: Vector) -> float:
        x_eff = x0 + R * n.x
        return R * (1.0 + 0.012 * math.sin(5.1 * x_eff + 3.0 * n.y) * math.cos(4.3 * n.z - 2.1 * n.y))


    def capsule_vertex_pos(i: int, j: int, k: int) -> Vector:
        if i <= N:
            xi = (i / N) - 1.0
            x0 = -H
        elif i < N + M:
            xi = 0.0
            x0 = -H + 2.0 * H * (i - N) / M
        else:
            xi = (i - (N + M)) / N
            x0 = H

        yc = -1.0 + 2.0 * j / N
        zc = -1.0 + 2.0 * k / N
        n = Vector((xi, yc, zc)).normalized()
        r_var = surface_radius(x0, n)
        pos = Vector((x0, 0.0, 0.0)) + r_var * n
        pos.y += bend_y(pos.x)
        pos.z += bend_z(pos.x)
        return pos


    bm = bmesh.new()
    verts_map = {}


    def get_vert(i: int, j: int, k: int):
        key = (i, j, k)
        v = verts_map.get(key)
        if v is None:
            v = bm.verts.new(capsule_vertex_pos(i, j, k))
            verts_map[key] = v
        return v


    def add_quad(a, b, c, d):
        bm.faces.new((get_vert(*a), get_vert(*b), get_vert(*c), get_vert(*d)))


    # Face i = 0 & i = I_MAX
    for j in range(N):
        for k in range(N):
            add_quad((0, j, k), (0, j, k + 1), (0, j + 1, k + 1), (0, j + 1, k))
            add_quad((I_MAX, j, k), (I_MAX, j + 1, k), (I_MAX, j + 1, k + 1), (I_MAX, j, k + 1))

    # Face j = 0 & j = N
    for i in range(I_MAX):
        for k in range(N):
            add_quad((i, 0, k), (i + 1, 0, k), (i + 1, 0, k + 1), (i, 0, k + 1))
            add_quad((i, N, k), (i, N, k + 1), (i + 1, N, k + 1), (i + 1, N, k))

    # Face k = 0 & k = N
    for i in range(I_MAX):
        for j in range(N):
            add_quad((i, j, 0), (i, j + 1, 0), (i + 1, j + 1, 0), (i + 1, j, 0))
            add_quad((i, j, N), (i + 1, j, N), (i + 1, j + 1, N), (i, j + 1, N))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    cell_mesh = bpy.data.meshes.new("Cell_Body_Mesh")
    bm.to_mesh(cell_mesh)
    bm.free()

    for poly in cell_mesh.polygons:
        poly.use_smooth = True

    cell_obj = bpy.data.objects.new("Cell_Body", cell_mesh)
    cell_obj.data.materials.append(mat_env)
    col_env.objects.link(cell_obj)

    subsurf = cell_obj.modifiers.new(name="Subdivision", type="SUBSURF")
    subsurf.levels = 2
    subsurf.render_levels = 2


    # 4. Basal Ring Mesh (Shared Pure-Quad Torus)
    def build_basal_ring_mesh(major_r=0.045, minor_r=0.015, maj_seg=24, min_seg=12):
        bm_r = bmesh.new()
        grid = []
        for i in range(maj_seg):
            a = 2.0 * math.pi * i / maj_seg
            ca, sa = math.cos(a), math.sin(a)
            row = []
            for j in range(min_seg):
                b = 2.0 * math.pi * j / min_seg
                r = major_r + minor_r * math.cos(b)
                z = minor_r * math.sin(b)
                row.append(bm_r.verts.new((r * ca, r * sa, z)))
            grid.append(row)
        for i in range(maj_seg):
            ni = (i + 1) % maj_seg
            for j in range(min_seg):
                nj = (j + 1) % min_seg
                bm_r.faces.new((grid[i][j], grid[ni][j], grid[ni][nj], grid[i][nj]))
        bmesh.ops.recalc_face_normals(bm_r, faces=bm_r.faces)
        mesh = bpy.data.meshes.new("Basal_Ring_Mesh")
        bm_r.to_mesh(mesh)
        bm_r.free()
        for poly in mesh.polygons:
            poly.use_smooth = True
        mesh.materials.append(mat_ring)
        return mesh


    ring_mesh = build_basal_ring_mesh()


    def smoothstep(edge0: float, edge1: float, x: float) -> float:
        t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
        return t * t * (3.0 - 2.0 * t)


    # 5. 8 Peritrichous / Trailing 3D Helical Flagella + Basal Rings
    flagella_specs = [
        (-0.96, 145, 5.4, 0.19, 3.1, 15, 0.08, 0.06),
        (-0.93, -35, 5.7, 0.20, 3.3, 140, -0.07, -0.05),
        (-0.68, 42, 5.1, 0.18, 2.9, 250, 0.12, 0.10),
        (-0.52, 195, 5.5, 0.20, 3.2, 75, -0.14, 0.04),
        (-0.10, 82, 4.9, 0.18, 2.7, 190, 0.06, 0.16),
        (0.08, -115, 5.0, 0.19, 2.8, 310, -0.12, -0.14),
        (0.52, -18, 4.6, 0.17, 2.5, 45, 0.18, -0.08),
        (0.60, 128, 4.5, 0.17, 2.4, 165, -0.10, 0.16),
    ]

    S = 160
    z_up = Vector((0.0, 0.0, 1.0))

    for idx, (u, theta_deg, length, amp, turns, phase_deg, spread_y, spread_z) in enumerate(flagella_specs, start=1):
        theta = math.radians(theta_deg)
        phase = math.radians(phase_deg)

        x_raw = u * (H + R)
        x_axis = max(-H, min(H, x_raw))
        dx = x_raw - x_axis
        r_perp = math.sqrt(max(0.0, R * R - dx * dx))
        n0 = Vector((dx, r_perp * math.cos(theta), r_perp * math.sin(theta))) / R
        n0.normalize()

        r_local = surface_radius(x_axis, n0)
        p0 = Vector((x_axis, 0.0, 0.0)) + r_local * n0
        p0.y += bend_y(p0.x)
        p0.z += bend_z(p0.x)

        # Basal ring collar
        ring_obj = bpy.data.objects.new(f"Basal_Ring_{idx:02d}", ring_mesh)
        ring_obj.location = p0 - 0.004 * n0
        ring_obj.rotation_euler = z_up.rotation_difference(n0).to_euler()
        col_flag.objects.link(ring_obj)

        # Spine integration
        flare_dir = Vector((-0.30, 0.95 * n0.y + spread_y, 0.95 * n0.z + spread_z)).normalized()
        stream_dir = Vector((-1.0, 0.28 * n0.y + spread_y, 0.28 * n0.z + spread_z)).normalized()

        ds = length / S
        spine = [p0.copy()]
        cur_pt = p0.copy()
        for step in range(1, S + 1):
            t = step / S
            w_hook = smoothstep(0.0, 0.10, t)
            w_stream = smoothstep(0.08, 0.45, t)
            mid_dir = ((1.0 - w_stream) * flare_dir + w_stream * stream_dir).normalized()
            tangent = ((1.0 - w_hook) * n0 + w_hook * mid_dir).normalized()
            cur_pt = cur_pt + tangent * ds

            # Capsule clearance enforcement against bent centerline
            cx = max(-H, min(H, cur_pt.x))
            axis_pt = Vector((cx, bend_y(cx), bend_z(cx)))
            delta = cur_pt - axis_pt
            min_clear = R * 1.015 + 0.26 * min(1.0, t / 0.14)
            if delta.length < min_clear:
                if delta.length < 1e-6:
                    delta = n0.copy()
                else:
                    delta.normalize()
                cur_pt = axis_pt + delta * min_clear
            spine.append(cur_pt.copy())

        # Parallel transport frame along spine
        tangents = []
        for k in range(S + 1):
            if k == 0:
                tvec = spine[1] - spine[0]
            elif k == S:
                tvec = spine[S] - spine[S - 1]
            else:
                tvec = spine[k + 1] - spine[k - 1]
            tangents.append(tvec.normalized())

        ref = Vector((0.0, 0.0, 1.0)) if abs(tangents[0].z) < 0.9 else Vector((0.0, 1.0, 0.0))
        u_vec = (ref - ref.dot(tangents[0]) * tangents[0]).normalized()
        v_vec = tangents[0].cross(u_vec).normalized()

        helix_pts = []
        for k in range(S + 1):
            t = k / S
            if k > 0:
                tk = tangents[k]
                u_proj = u_vec - u_vec.dot(tk) * tk
                if u_proj.length < 1e-6:
                    alt = Vector((0.0, 1.0, 0.0)) if abs(tk.y) < 0.9 else Vector((1.0, 0.0, 0.0))
                    u_proj = alt - alt.dot(tk) * tk
                u_vec = u_proj.normalized()
                v_vec = tk.cross(u_vec).normalized()

            env = amp * smoothstep(0.02, 0.16, t) * (1.0 - 0.22 * t * t)
            ang = 2.0 * math.pi * turns * t + phase
            f_pt = spine[k] + env * (math.cos(ang) * u_vec + math.sin(ang) * v_vec)
            helix_pts.append(f_pt)

        curve_data = bpy.data.curves.new(f"Flagellum_{idx:02d}_Curve", type="CURVE")
        curve_data.dimensions = "3D"
        curve_data.resolution_u = 4
        curve_data.bevel_mode = "ROUND"
        curve_data.bevel_depth = 0.017
        curve_data.bevel_resolution = 5
        curve_data.use_fill_caps = True

        spline = curve_data.splines.new("NURBS")
        spline.points.add(len(helix_pts) - 1)
        spline.use_endpoint_u = True
        spline.order_u = 4

        for k, pt_vec in enumerate(helix_pts):
            t = k / S
            p = spline.points[k]
            p.co = (pt_vec.x, pt_vec.y, pt_vec.z, 1.0)
            hook_scale = 1.0 + 0.45 * (1.0 - smoothstep(0.0, 0.05, t))
            tip_scale = 1.0 - 0.68 * smoothstep(0.72, 1.0, t)
            p.radius = hook_scale * tip_scale

        flag_obj = bpy.data.objects.new(f"Flagellum_{idx:02d}", curve_data)
        flag_obj.data.materials.append(mat_flag)
        col_flag.objects.link(flag_obj)

    # 6. World, 3-Point Microscopy Lighting, Camera & Viewport
    scene = bpy.context.scene
    if scene.world is None:
        scene.world = bpy.data.worlds.new("World")
    bg_node = scene.world.node_tree.nodes.get("Background")
    if bg_node is None:
        bg_node = scene.world.node_tree.nodes.new("ShaderNodeBackground")
    bg_node.inputs["Color"].default_value = (0.010, 0.016, 0.025, 1.0)
    bg_node.inputs["Strength"].default_value = 1.0


    def add_area_light(name, loc, target_pt, energy, size, color):
        ldata = bpy.data.lights.new(name, type="AREA")
        ldata.energy = energy
        ldata.size = size
        ldata.color = color
        lobj = bpy.data.objects.new(name, ldata)
        lobj.location = Vector(loc)
        lobj.rotation_euler = (Vector(target_pt) - lobj.location).to_track_quat("-Z", "Y").to_euler()
        col_lgt.objects.link(lobj)
        return lobj


    add_area_light("Key_Light", (2.4, -5.2, 4.6), (-1.0, 0.0, 0.0), 220.0, 4.0, (1.0, 0.97, 0.92))
    add_area_light("Rim_Light", (-2.5, 4.8, 3.4), (-1.2, 0.0, 0.0), 180.0, 3.5, (0.65, 0.92, 1.0))
    add_area_light("Fill_Light", (-4.8, -4.5, -1.8), (-1.2, 0.0, 0.0), 75.0, 5.0, (0.80, 0.88, 1.0))

    # Update dependency graph before reading bounding boxes
    bpy.context.view_layer.update()

    subject_objs = [cell_obj] + [o for o in col_flag.objects if o.name.startswith("Flagellum_")]
    depsgraph = bpy.context.evaluated_depsgraph_get()
    bmin = Vector((float("inf"), float("inf"), float("inf")))
    bmax = Vector((float("-inf"), float("-inf"), float("-inf")))
    for obj in subject_objs:
        eval_obj = obj.evaluated_get(depsgraph)
        for corner in eval_obj.bound_box:
            wc = eval_obj.matrix_world @ Vector(corner)
            bmin.x = min(bmin.x, wc.x)
            bmin.y = min(bmin.y, wc.y)
            bmin.z = min(bmin.z, wc.z)
            bmax.x = max(bmax.x, wc.x)
            bmax.y = max(bmax.y, wc.y)
            bmax.z = max(bmax.z, wc.z)

    target = 0.5 * (bmin + bmax)
    span_x = bmax.x - bmin.x
    scale_dist = max(1.0, span_x / 7.5)

    cam = scene.camera or bpy.data.objects.get("Camera")
    if cam is None:
        cdata = bpy.data.cameras.new("Camera")
        cam = bpy.data.objects.new("Camera", cdata)
        scene.collection.objects.link(cam)
    scene.camera = cam

    cam.data.lens = 50.0
    cam.location = target + Vector((3.8, -8.2, 3.4)) * scale_dist
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()

    for area in bpy.context.window.screen.areas:
        if area.type == "VIEW_3D":
            for space in area.spaces:
                if space.type == "VIEW_3D":
                    space.region_3d.view_perspective = "CAMERA"
                    space.shading.type = "RENDERED"
                    space.shading.use_scene_lights_render = True
                    space.shading.use_scene_world_render = True

    result = {
        "objects_created": [o.name for o in col_env.objects] + [o.name for o in col_flag.objects] + [o.name for o in col_lgt.objects],
        "bbox_min": [round(v, 3) for v in bmin],
        "bbox_max": [round(v, 3) for v in bmax],
        "target": [round(v, 3) for v in target],
        "camera_loc": [round(v, 3) for v in cam.location],
        "scale_dist": round(scale_dist, 3),
    }

def step215_cutaway_and_rotation():
    import math
    import random
    import bpy
    import bmesh
    from mathutils import Matrix, Quaternion, Vector

    # 1. Pause playback if active & switch to OBJECT mode
    win = bpy.context.window_manager.windows[0]
    if win.screen.is_animation_playing:
        with bpy.context.temp_override(window=win, screen=win.screen):
            bpy.ops.screen.animation_play()

    if bpy.context.active_object and bpy.context.active_object.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")

    for default_name in ("Cube", "Light"):
        obj = bpy.data.objects.get(default_name)
        if obj is not None:
            obj.hide_viewport = True
            obj.hide_render = True


    def remove_collection_tree(col_name: str) -> None:
        root_col = bpy.data.collections.get(col_name)
        if root_col is None:
            return
        to_visit = [root_col]
        ordered = []
        while to_visit:
            c = to_visit.pop()
            ordered.append(c)
            to_visit.extend(list(c.children))
        for c in reversed(ordered):
            for o in list(c.objects):
                bpy.data.objects.remove(o, do_unlink=True)
            bpy.data.collections.remove(c)


    remove_collection_tree("Bacterial_Cell")

    for m in list(bpy.data.meshes):
        if m.users == 0 and (
            m.name in ("Cell_Body_Mesh", "Plasma_Membrane_Mesh", "Basal_Ring_Mesh", "Ribosomes_Mesh")
            or m.name.startswith("Cutaway_")
        ):
            bpy.data.meshes.remove(m)

    for cur in list(bpy.data.curves):
        if cur.users == 0 and (
            cur.name.startswith("Flagellum_")
            or cur.name.startswith("Nucleoid_")
            or cur.name.startswith("Plasmid_")
        ):
            bpy.data.curves.remove(cur)

    for lgt in list(bpy.data.lights):
        if lgt.users == 0 and lgt.name in ("Key_Light", "Rim_Light", "Fill_Light", "Interior_Light"):
            bpy.data.lights.remove(lgt)

    for cam_data in list(bpy.data.cameras):
        if cam_data.users == 0 and cam_data.name == "Camera_Cutaway_CloseUp":
            bpy.data.cameras.remove(cam_data)

    for mt in list(bpy.data.materials):
        if mt.name.startswith("Mat_") and mt.users == 0:
            bpy.data.materials.remove(mt)

    root_col = bpy.data.collections.new("Bacterial_Cell")
    bpy.context.scene.collection.children.link(root_col)
    col_env = bpy.data.collections.new("Cell_Envelope")
    col_int = bpy.data.collections.new("Cell_Interior")
    col_flag = bpy.data.collections.new("Flagella")
    col_lgt = bpy.data.collections.new("Lighting")
    col_cut = bpy.data.collections.new("Cutters")
    for sub in (col_env, col_int, col_flag, col_lgt, col_cut):
        root_col.children.link(sub)


    def set_input(node, name, value):
        if name in node.inputs:
            node.inputs[name].default_value = value


    def make_principled_material(
        name: str,
        base_color,
        roughness: float = 0.35,
        metallic: float = 0.0,
        subsurface: float = 0.0,
        subsurface_scale: float = 0.05,
        coat: float = 0.0,
        coat_roughness: float = 0.15,
        emission_color=None,
        emission_strength: float = 0.0,
    ):
        mat = bpy.data.materials.new(name)
        nt = mat.node_tree
        bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
        set_input(bsdf, "Base Color", base_color)
        set_input(bsdf, "Roughness", roughness)
        set_input(bsdf, "Metallic", metallic)
        set_input(bsdf, "Subsurface Weight", subsurface)
        set_input(bsdf, "Subsurface Scale", subsurface_scale)
        set_input(bsdf, "Coat Weight", coat)
        set_input(bsdf, "Coat Roughness", coat_roughness)
        if emission_color is not None and emission_strength > 0.0:
            set_input(bsdf, "Emission Color", emission_color)
            set_input(bsdf, "Emission Strength", emission_strength)
        return mat


    def create_envelope_material():
        mat = bpy.data.materials.new("Mat_Bacterial_Envelope")
        nt = mat.node_tree
        nodes = nt.nodes
        links = nt.links
        nodes.clear()

        out = nodes.new("ShaderNodeOutputMaterial")
        out.location = (600, 0)

        bsdf = nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.location = (280, 0)
        set_input(bsdf, "Roughness", 0.30)
        set_input(bsdf, "Subsurface Weight", 0.45)
        set_input(bsdf, "Subsurface Scale", 0.12)
        set_input(bsdf, "Coat Weight", 0.40)
        set_input(bsdf, "Coat Roughness", 0.14)
        set_input(bsdf, "IOR", 1.38)
        links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

        lw = nodes.new("ShaderNodeLayerWeight")
        lw.location = (-360, 220)
        lw.inputs["Blend"].default_value = 0.35

        mix_col = nodes.new("ShaderNodeMix")
        mix_col.location = (-60, 220)
        mix_col.data_type = "RGBA"
        rgba_ins = [s for s in mix_col.inputs if s.type == "RGBA"]
        rgba_outs = [s for s in mix_col.outputs if s.type == "RGBA"]
        val_ins = [s for s in mix_col.inputs if s.type == "VALUE"]
        rgba_ins[0].default_value = (0.035, 0.24, 0.22, 1.0)
        rgba_ins[1].default_value = (0.18, 0.72, 0.58, 1.0)
        links.new(lw.outputs["Facing"], val_ins[0])
        links.new(rgba_outs[0], bsdf.inputs["Base Color"])

        tex_coord = nodes.new("ShaderNodeTexCoord")
        tex_coord.location = (-780, -140)

        noise = nodes.new("ShaderNodeTexNoise")
        noise.location = (-520, -40)
        set_input(noise, "Scale", 18.0)
        set_input(noise, "Detail", 8.0)
        set_input(noise, "Roughness", 0.6)
        links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])

        voronoi = nodes.new("ShaderNodeTexVoronoi")
        voronoi.location = (-520, -260)
        set_input(voronoi, "Scale", 52.0)
        links.new(tex_coord.outputs["Object"], voronoi.inputs["Vector"])

        mix_val = nodes.new("ShaderNodeMix")
        mix_val.location = (-260, -140)
        mix_val.data_type = "FLOAT"
        f_ins = [s for s in mix_val.inputs if s.type == "VALUE"]
        f_outs = [s for s in mix_val.outputs if s.type == "VALUE"]
        f_ins[0].default_value = 0.45
        links.new(noise.outputs["Fac"], f_ins[1])
        links.new(voronoi.outputs["Distance"], f_ins[2])

        bump = nodes.new("ShaderNodeBump")
        bump.location = (0, -140)
        set_input(bump, "Strength", 0.18)
        set_input(bump, "Distance", 0.02)
        links.new(f_outs[0], bump.inputs["Height"])
        links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
        return mat


    # 2. Materials
    mat_env = create_envelope_material()
    mat_env_inner = make_principled_material("Mat_Envelope_Inner", (0.05, 0.30, 0.27, 1.0), roughness=0.38)
    mat_env_cut = make_principled_material("Mat_Envelope_Cut_Rim", (0.34, 0.90, 0.72, 1.0), roughness=0.25)

    mat_pm = make_principled_material(
        "Mat_Plasma_Membrane", (0.86, 0.60, 0.20, 1.0), roughness=0.28, subsurface=0.35, subsurface_scale=0.06
    )
    mat_pm_inner = make_principled_material("Mat_Plasma_Inner", (0.26, 0.16, 0.07, 1.0), roughness=0.48)
    mat_pm_cut = make_principled_material("Mat_Plasma_Cut_Rim", (0.98, 0.80, 0.34, 1.0), roughness=0.22)

    mat_dna = make_principled_material(
        "Mat_Nucleoid_DNA",
        (0.94, 0.24, 0.48, 1.0),
        roughness=0.28,
        subsurface=0.35,
        emission_color=(0.94, 0.24, 0.48, 1.0),
        emission_strength=0.30,
    )
    mat_plasmid = make_principled_material(
        "Mat_Plasmid",
        (0.22, 0.84, 0.98, 1.0),
        roughness=0.22,
        emission_color=(0.22, 0.84, 0.98, 1.0),
        emission_strength=0.35,
    )
    mat_ribo = make_principled_material(
        "Mat_Ribosome", (0.95, 0.85, 0.66, 1.0), roughness=0.34, subsurface=0.30, subsurface_scale=0.03
    )
    mat_flag = make_principled_material(
        "Mat_Flagellum", (0.88, 0.74, 0.46, 1.0), roughness=0.26, subsurface=0.30, coat=0.25, coat_roughness=0.15
    )
    mat_ring = make_principled_material("Mat_Basal_Ring", (0.48, 0.34, 0.18, 1.0), roughness=0.24, metallic=0.15)


    # 3. Cutaway Boolean Cutters
    def create_box_cutter(name: str, bounds_xyz, mat):
        (x0, x1), (y0, y1), (z0, z1) = bounds_xyz
        bm_box = bmesh.new()
        bmesh.ops.create_cube(bm_box, size=1.0)
        for v in bm_box.verts:
            v.co.x = x0 if v.co.x < 0 else x1
            v.co.y = y0 if v.co.y < 0 else y1
            v.co.z = z0 if v.co.z < 0 else z1
        bmesh.ops.recalc_face_normals(bm_box, faces=bm_box.faces)
        mesh = bpy.data.meshes.new(f"{name}_Mesh")
        bm_box.to_mesh(mesh)
        bm_box.free()
        mesh.materials.append(mat)
        obj = bpy.data.objects.new(name, mesh)
        obj.display_type = "WIRE"
        obj.hide_viewport = True
        obj.hide_render = True
        col_cut.objects.link(obj)
        return obj


    cutter_outer = create_box_cutter("Cutaway_Cutter", ((-0.55, 1.08), (-1.20, 0.05), (-0.06, 1.20)), mat_env_cut)
    cutter_inner = create_box_cutter("Cutaway_Cutter_Inner", ((-0.495, 1.025), (-1.20, -0.005), (-0.005, 1.20)), mat_pm_cut)

    # 4. Stepped Two-Layer Pure-Quad Capsule Envelope
    H = 1.05
    R = 0.50
    N = 16
    M = 28


    def bend_y(x: float) -> float:
        return 0.045 * math.sin(0.85 * x + 0.3)


    def bend_z(x: float) -> float:
        return 0.035 * math.cos(0.75 * x - 0.2)


    def surface_radius(x0: float, n: Vector, base_r: float = R, mod_amp: float = 0.012) -> float:
        x_eff = x0 + base_r * n.x
        return base_r * (1.0 + mod_amp * math.sin(5.1 * x_eff + 3.0 * n.y) * math.cos(4.3 * n.z - 2.1 * n.y))


    def build_capsule_mesh(mesh_name: str, half_len: float, radius: float, mod_amp: float) -> bpy.types.Mesh:
        i_max = 2 * N + M
        bm = bmesh.new()
        verts_map = {}

        def get_v(i: int, j: int, k: int):
            key = (i, j, k)
            v = verts_map.get(key)
            if v is None:
                if i <= N:
                    xi = (i / N) - 1.0
                    x0 = -half_len
                elif i < N + M:
                    xi = 0.0
                    x0 = -half_len + 2.0 * half_len * (i - N) / M
                else:
                    xi = (i - (N + M)) / N
                    x0 = half_len
                yc = -1.0 + 2.0 * j / N
                zc = -1.0 + 2.0 * k / N
                n = Vector((xi, yc, zc)).normalized()
                r_var = surface_radius(x0, n, radius, mod_amp)
                pos = Vector((x0, 0.0, 0.0)) + r_var * n
                pos.y += bend_y(pos.x)
                pos.z += bend_z(pos.x)
                v = bm.verts.new(pos)
                verts_map[key] = v
            return v

        def quad(a, b, c, d):
            bm.faces.new((get_v(*a), get_v(*b), get_v(*c), get_v(*d)))

        for j in range(N):
            for k in range(N):
                quad((0, j, k), (0, j, k + 1), (0, j + 1, k + 1), (0, j + 1, k))
                quad((i_max, j, k), (i_max, j + 1, k), (i_max, j + 1, k + 1), (i_max, j, k + 1))

        for i in range(i_max):
            for k in range(N):
                quad((i, 0, k), (i + 1, 0, k), (i + 1, 0, k + 1), (i, 0, k + 1))
                quad((i, N, k), (i, N, k + 1), (i + 1, N, k + 1), (i + 1, N, k))

        for i in range(i_max):
            for j in range(N):
                quad((i, j, 0), (i, j + 1, 0), (i + 1, j + 1, 0), (i + 1, j, 0))
                quad((i, j, N), (i + 1, j, N), (i + 1, j + 1, N), (i, j + 1, N))

        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        mesh = bpy.data.meshes.new(mesh_name)
        bm.to_mesh(mesh)
        bm.free()
        for poly in mesh.polygons:
            poly.use_smooth = True
        return mesh


    def setup_cutaway_layer(obj_name, mesh, mats, solidify_thickness, cutter_obj):
        obj = bpy.data.objects.new(obj_name, mesh)
        for m in mats:
            obj.data.materials.append(m)
        col_env.objects.link(obj)

        sub = obj.modifiers.new("Subdivision", "SUBSURF")
        sub.levels = 2
        sub.render_levels = 2

        sol = obj.modifiers.new("Solidify", "SOLIDIFY")
        sol.thickness = solidify_thickness
        sol.offset = -1.0
        sol.material_offset = 1

        bol = obj.modifiers.new("Cutaway_Boolean", "BOOLEAN")
        bol.operation = "DIFFERENCE"
        bol.solver = "MANIFOLD"
        bol.material_mode = "TRANSFER"
        bol.object = cutter_obj

        esp = obj.modifiers.new("EdgeSplit", "EDGE_SPLIT")
        esp.split_angle = math.radians(42.0)
        esp.use_edge_angle = True
        return obj


    cell_mesh = build_capsule_mesh("Cell_Body_Mesh", 1.05, 0.50, 0.012)
    cell_obj = setup_cutaway_layer("Cell_Body", cell_mesh, [mat_env, mat_env_inner], 0.045, cutter_outer)

    pm_mesh = build_capsule_mesh("Plasma_Membrane_Mesh", 1.03, 0.435, 0.008)
    pm_obj = setup_cutaway_layer("Plasma_Membrane", pm_mesh, [mat_pm, mat_pm_inner], 0.024, cutter_inner)

    # 5. Internal Prokaryotic Structures (Nucleoid DNA, Plasmids, Ribosomes)
    S_dna = 320
    dna_curve = bpy.data.curves.new("Nucleoid_DNA_Curve", type="CURVE")
    dna_curve.dimensions = "3D"
    dna_curve.resolution_u = 4
    dna_curve.bevel_mode = "ROUND"
    dna_curve.bevel_depth = 0.017
    dna_curve.bevel_resolution = 4
    dna_spline = dna_curve.splines.new("NURBS")
    dna_spline.points.add(S_dna - 1)
    dna_spline.use_cyclic_u = True
    dna_spline.order_u = 4

    for i in range(S_dna):
        tau = 2.0 * math.pi * i / S_dna
        x = 0.08 + 0.80 * math.sin(2.0 * tau) + 0.09 * math.sin(7.0 * tau)
        r_loop = 0.16 + 0.065 * math.cos(5.0 * tau)
        y = r_loop * math.cos(9.0 * tau) + 0.035 * math.sin(23.0 * tau) + bend_y(x)
        z = r_loop * math.sin(9.0 * tau) + 0.035 * math.cos(23.0 * tau) + bend_z(x)
        dna_spline.points[i].co = (x, y, z, 1.0)

    dna_obj = bpy.data.objects.new("Nucleoid_DNA", dna_curve)
    dna_obj.data.materials.append(mat_dna)
    col_int.objects.link(dna_obj)

    plasmid_specs = [
        ((0.58, -0.17, 0.13), (0.35, -0.45, 0.25)),
        ((-0.20, -0.19, 0.12), (-0.50, 0.30, -0.40)),
        ((0.82, -0.14, 0.07), (0.25, 0.55, 0.65)),
    ]
    for idx, (center, tilt) in enumerate(plasmid_specs, start=1):
        cx, cy, cz = center
        center_vec = Vector((cx, cy + bend_y(cx), cz + bend_z(cx)))
        rot_m = Quaternion((1.0, 0.0, 0.0), tilt[0]).to_matrix() @ Quaternion((0.0, 1.0, 0.0), tilt[1]).to_matrix()
        p_curve = bpy.data.curves.new(f"Plasmid_{idx:02d}_Curve", type="CURVE")
        p_curve.dimensions = "3D"
        p_curve.resolution_u = 4
        p_curve.bevel_mode = "ROUND"
        p_curve.bevel_depth = 0.008
        p_curve.bevel_resolution = 4
        p_spl = p_curve.splines.new("NURBS")
        p_pts = 48
        p_spl.points.add(p_pts - 1)
        p_spl.use_cyclic_u = True
        p_spl.order_u = 4
        for i in range(p_pts):
            a = 2.0 * math.pi * i / p_pts
            local_p = Vector((0.062 * math.cos(a), 0.062 * math.sin(a), 0.022 * math.sin(2.0 * a)))
            wp = center_vec + rot_m @ local_p
            p_spl.points[i].co = (wp.x, wp.y, wp.z, 1.0)
        p_obj = bpy.data.objects.new(f"Plasmid_{idx:02d}", p_curve)
        p_obj.data.materials.append(mat_plasmid)
        col_int.objects.link(p_obj)

    # Ribosomes_70S (80 smooth spheres in cytoplasmic shell)
    rng = random.Random(42)
    bm_ribo = bmesh.new()
    ribo_count = 0
    while ribo_count < 80:
        rx = rng.uniform(-0.88, 0.96)
        ang = rng.uniform(0.0, 2.0 * math.pi)
        rr = rng.uniform(0.24, 0.355)
        ry = rr * math.cos(ang)
        rz = rr * math.sin(ang)
        # Keep front-most cutaway wedge slightly clearer around plasmids/nucleoid
        if -0.45 <= rx <= 0.98 and ry < -0.25 and rz > 0.16:
            continue
        pos = Vector((rx, ry + bend_y(rx), rz + bend_z(rx)))
        rad = rng.uniform(0.018, 0.023)
        bmesh.ops.create_icosphere(bm_ribo, subdivisions=2, radius=rad, matrix=Matrix.Translation(pos))
        ribo_count += 1

    ribo_mesh = bpy.data.meshes.new("Ribosomes_Mesh")
    bm_ribo.to_mesh(ribo_mesh)
    bm_ribo.free()
    for poly in ribo_mesh.polygons:
        poly.use_smooth = True
    ribo_mesh.materials.append(mat_ribo)
    ribo_obj = bpy.data.objects.new("Ribosomes_70S", ribo_mesh)
    col_int.objects.link(ribo_obj)


    # 6. Lobed Basal Motor Ring & 8 Rotating Helical Flagella
    def build_basal_ring_mesh(major_r=0.046, minor_r=0.015, maj_seg=36, min_seg=12):
        bm_r = bmesh.new()
        grid = []
        for i in range(maj_seg):
            a = 2.0 * math.pi * i / maj_seg
            ca, sa = math.cos(a), math.sin(a)
            mr = major_r * (1.0 + 0.12 * math.cos(6.0 * a))
            row = []
            for j in range(min_seg):
                b = 2.0 * math.pi * j / min_seg
                r = mr + minor_r * math.cos(b)
                z = minor_r * math.sin(b)
                row.append(bm_r.verts.new((r * ca, r * sa, z)))
            grid.append(row)
        for i in range(maj_seg):
            ni = (i + 1) % maj_seg
            for j in range(min_seg):
                nj = (j + 1) % min_seg
                bm_r.faces.new((grid[i][j], grid[ni][j], grid[ni][nj], grid[i][nj]))
        bmesh.ops.recalc_face_normals(bm_r, faces=bm_r.faces)
        mesh = bpy.data.meshes.new("Basal_Ring_Mesh")
        bm_r.to_mesh(mesh)
        bm_r.free()
        for poly in mesh.polygons:
            poly.use_smooth = True
        mesh.materials.append(mat_ring)
        return mesh


    ring_mesh = build_basal_ring_mesh()


    def smoothstep(edge0: float, edge1: float, x: float) -> float:
        t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
        return t * t * (3.0 - 2.0 * t)


    flagella_specs = [
        (-0.96, 145, 5.4, 0.19, 3.1, 15, 0.08, 0.06),
        (-0.93, -35, 5.7, 0.20, 3.3, 140, -0.07, -0.05),
        (-0.68, 42, 5.1, 0.18, 2.9, 250, 0.12, 0.10),
        (-0.52, 195, 5.5, 0.20, 3.2, 75, -0.14, 0.04),
        (-0.10, 48, 4.9, 0.18, 2.7, 190, 0.08, 0.15),
        (0.08, -118, 5.0, 0.19, 2.8, 310, -0.12, -0.14),
        (0.52, -22, 4.6, 0.17, 2.5, 45, 0.18, -0.08),
        (0.84, 138, 4.5, 0.17, 2.4, 165, -0.10, 0.16),
    ]

    scene = bpy.context.scene
    scene.render.fps = 30
    scene.frame_start = 1
    scene.frame_end = 120
    N_FRAMES = 120
    REVS = 4
    S = 160
    z_up = Vector((0.0, 0.0, 1.0))

    flagella_objs = []
    for idx, (u, theta_deg, length, amp, turns, phase_deg, spread_y, spread_z) in enumerate(flagella_specs, start=1):
        theta = math.radians(theta_deg)
        phase = math.radians(phase_deg)

        x_raw = u * (H + R)
        x_axis = max(-H, min(H, x_raw))
        dx = x_raw - x_axis
        r_perp = math.sqrt(max(0.0, R * R - dx * dx))
        n0 = Vector((dx, r_perp * math.cos(theta), r_perp * math.sin(theta))) / R
        n0.normalize()

        r_local = surface_radius(x_axis, n0)
        p0 = Vector((x_axis, 0.0, 0.0)) + r_local * n0
        p0.y += bend_y(p0.x)
        p0.z += bend_z(p0.x)

        base_quat = z_up.rotation_difference(n0)
        ring_obj = bpy.data.objects.new(f"Basal_Ring_{idx:02d}", ring_mesh)
        ring_obj.location = p0 - 0.004 * n0
        ring_obj.rotation_mode = "QUATERNION"
        ring_obj.rotation_quaternion = base_quat
        col_flag.objects.link(ring_obj)

        flare_dir = Vector((-0.30, 0.95 * n0.y + spread_y, 0.95 * n0.z + spread_z)).normalized()
        stream_dir = Vector((-1.0, 0.28 * n0.y + spread_y, 0.28 * n0.z + spread_z)).normalized()

        ds = length / S
        spine = [p0.copy()]
        cur_pt = p0.copy()
        for step in range(1, S + 1):
            t = step / S
            w_hook = smoothstep(0.0, 0.10, t)
            w_stream = smoothstep(0.08, 0.45, t)
            mid_dir = ((1.0 - w_stream) * flare_dir + w_stream * stream_dir).normalized()
            tangent = ((1.0 - w_hook) * n0 + w_hook * mid_dir).normalized()
            cur_pt = cur_pt + tangent * ds

            cx = max(-H, min(H, cur_pt.x))
            axis_pt = Vector((cx, bend_y(cx), bend_z(cx)))
            delta = cur_pt - axis_pt
            min_clear = R * 1.015 + 0.26 * min(1.0, t / 0.14)
            if delta.length < min_clear:
                delta = n0.copy() if delta.length < 1e-6 else delta.normalized()
                cur_pt = axis_pt + delta * min_clear
            spine.append(cur_pt.copy())

        tangents = []
        for k in range(S + 1):
            if k == 0:
                tvec = spine[1] - spine[0]
            elif k == S:
                tvec = spine[S] - spine[S - 1]
            else:
                tvec = spine[k + 1] - spine[k - 1]
            tangents.append(tvec.normalized())

        ref = Vector((0.0, 0.0, 1.0)) if abs(tangents[0].z) < 0.9 else Vector((0.0, 1.0, 0.0))
        u_vec = (ref - ref.dot(tangents[0]) * tangents[0]).normalized()
        v_vec = tangents[0].cross(u_vec).normalized()

        basis_pts = []
        cos_pts = []
        sin_pts = []
        radii = []
        for k in range(S + 1):
            t = k / S
            if k > 0:
                tk = tangents[k]
                u_proj = u_vec - u_vec.dot(tk) * tk
                if u_proj.length < 1e-6:
                    alt = Vector((0.0, 1.0, 0.0)) if abs(tk.y) < 0.9 else Vector((1.0, 0.0, 0.0))
                    u_proj = alt - alt.dot(tk) * tk
                u_vec = u_proj.normalized()
                v_vec = tk.cross(u_vec).normalized()

            env = amp * smoothstep(0.02, 0.16, t) * (1.0 - 0.22 * t * t)
            ang = 2.0 * math.pi * turns * t + phase
            ca, sa = math.cos(ang), math.sin(ang)
            e1 = env * (ca * u_vec + sa * v_vec)
            e2 = env * (sa * u_vec - ca * v_vec)

            c_k = spine[k]
            basis_pts.append(c_k + e1)
            cos_pts.append(c_k)
            sin_pts.append(c_k + e1 + e2)

            hook_scale = 1.0 + 0.45 * (1.0 - smoothstep(0.0, 0.05, t))
            tip_scale = 1.0 - 0.68 * smoothstep(0.72, 1.0, t)
            radii.append(hook_scale * tip_scale)

        curve_data = bpy.data.curves.new(f"Flagellum_{idx:02d}_Curve", type="CURVE")
        curve_data.dimensions = "3D"
        curve_data.resolution_u = 4
        curve_data.bevel_mode = "ROUND"
        curve_data.bevel_depth = 0.020
        curve_data.bevel_resolution = 5
        curve_data.use_fill_caps = True

        spline = curve_data.splines.new("NURBS")
        spline.points.add(len(basis_pts) - 1)
        spline.use_endpoint_u = True
        spline.order_u = 4

        for k, pt_vec in enumerate(basis_pts):
            p = spline.points[k]
            p.co = (pt_vec.x, pt_vec.y, pt_vec.z, 1.0)
            p.radius = radii[k]

        flag_obj = bpy.data.objects.new(f"Flagellum_{idx:02d}", curve_data)
        flag_obj.data.materials.append(mat_flag)
        col_flag.objects.link(flag_obj)
        flagella_objs.append(flag_obj)

        # Shape Keys for smooth corkscrew rotation
        kb_basis = flag_obj.shape_key_add(name="Basis", from_mix=False)
        flag_obj.data.shape_keys.use_relative = True
        kb_cos = flag_obj.shape_key_add(name="Rot_Cos", from_mix=False)
        kb_sin = flag_obj.shape_key_add(name="Rot_Sin", from_mix=False)

        kb_cos.slider_min = 0.0
        kb_cos.slider_max = 2.0
        kb_sin.slider_min = -1.0
        kb_sin.slider_max = 1.0

        for k in range(S + 1):
            kb_cos.data[k].co = cos_pts[k]
            kb_sin.data[k].co = sin_pts[k]

        prev_q = base_quat.copy()
        for f in range(1, N_FRAMES + 2):
            rot_ang = 2.0 * math.pi * REVS * (f - 1) / N_FRAMES
            kb_cos.value = 1.0 - math.cos(rot_ang)
            kb_sin.value = math.sin(rot_ang)
            kb_cos.keyframe_insert(data_path="value", frame=f)
            kb_sin.keyframe_insert(data_path="value", frame=f)

            if f % 2 == 1 or f == N_FRAMES + 1:
                q = base_quat @ Quaternion(z_up, -rot_ang)
                q.make_compatible(prev_q)
                ring_obj.rotation_quaternion = q
                ring_obj.keyframe_insert(data_path="rotation_quaternion", frame=f)
                prev_q = q.copy()

    # 7. World, Lighting, & Cameras
    if scene.world is None:
        scene.world = bpy.data.worlds.new("World")
    bg_node = scene.world.node_tree.nodes.get("Background")
    if bg_node is None:
        bg_node = scene.world.node_tree.nodes.new("ShaderNodeBackground")
    bg_node.inputs["Color"].default_value = (0.010, 0.016, 0.025, 1.0)
    bg_node.inputs["Strength"].default_value = 1.0


    def add_area_light(name, loc, target_pt, energy, size, color):
        ldata = bpy.data.lights.new(name, type="AREA")
        ldata.energy = energy
        ldata.size = size
        ldata.color = color
        lobj = bpy.data.objects.new(name, ldata)
        lobj.location = Vector(loc)
        lobj.rotation_euler = (Vector(target_pt) - lobj.location).to_track_quat("-Z", "Y").to_euler()
        col_lgt.objects.link(lobj)
        return lobj


    key_lgt = add_area_light("Key_Light", (2.4, -5.2, 4.6), (-1.0, 0.0, 0.0), 220.0, 4.0, (1.0, 0.97, 0.92))
    rim_lgt = add_area_light("Rim_Light", (-2.5, 4.8, 3.4), (-1.2, 0.0, 0.0), 180.0, 3.5, (0.65, 0.92, 1.0))
    fill_lgt = add_area_light("Fill_Light", (-4.8, -4.5, -1.8), (-1.2, 0.0, 0.0), 75.0, 5.0, (0.80, 0.88, 1.0))

    int_ldata = bpy.data.lights.new("Interior_Light", type="POINT")
    int_ldata.energy = 4.0
    int_ldata.shadow_soft_size = 0.35
    int_ldata.color = (1.0, 0.96, 0.90)
    int_lobj = bpy.data.objects.new("Interior_Light", int_ldata)
    int_lobj.location = Vector((0.30, -1.15, 0.75))
    col_lgt.objects.link(int_lobj)

    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()

    pts = []
    eval_cell = cell_obj.evaluated_get(depsgraph)
    for corner in eval_cell.bound_box:
        pts.append(eval_cell.matrix_world @ Vector(corner))

    for fobj in flagella_objs:
        mw = fobj.matrix_world
        for p in fobj.data.splines[0].points:
            pts.append(mw @ Vector((p.co.x, p.co.y, p.co.z)))

    bmin = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    bmax = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    target = 0.5 * (bmin + bmax)

    cam = scene.camera or bpy.data.objects.get("Camera")
    if cam is None:
        cam = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
        scene.collection.objects.link(cam)
    scene.camera = cam
    cam.data.lens = 55.0

    view_dir = Vector((4.6, -8.2, 3.6)).normalized()
    cam_rot = (-view_dir).to_track_quat("-Z", "Y").to_matrix()
    aspect = (scene.render.resolution_x * scene.render.pixel_aspect_x) / (scene.render.resolution_y * scene.render.pixel_aspect_y)
    tan_x = (cam.data.sensor_width * 0.5) / cam.data.lens
    tan_y = tan_x / aspect
    fill = 0.88

    req_d = 4.0
    for p in pts:
        loc = cam_rot.transposed() @ (p - target)
        req_d = max(req_d, loc.z + max(abs(loc.x) / (fill * tan_x), abs(loc.y) / (fill * tan_y)))

    cam.location = target + view_dir * req_d
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()

    for lgt_obj in (key_lgt, rim_lgt, fill_lgt):
        lgt_obj.rotation_euler = (target - lgt_obj.location).to_track_quat("-Z", "Y").to_euler()

    # Second selectable closeup camera for cutaway interior
    cam_close_data = bpy.data.cameras.new("Camera_Cutaway_CloseUp")
    cam_close_data.lens = 65.0
    cam_close = bpy.data.objects.new("Camera_Cutaway_CloseUp", cam_close_data)
    cam_close.location = Vector((1.35, -2.75, 1.20))
    cam_close.rotation_euler = (Vector((0.22, -0.05, 0.08)) - cam_close.location).to_track_quat("-Z", "Y").to_euler()
    col_lgt.objects.link(cam_close)

    for area in bpy.context.window.screen.areas:
        if area.type == "VIEW_3D":
            for space in area.spaces:
                if space.type == "VIEW_3D":
                    space.region_3d.view_perspective = "CAMERA"
                    space.shading.type = "RENDERED"
                    space.shading.use_scene_lights_render = True
                    space.shading.use_scene_world_render = True

    # 8. Quantitative Verification (Boolean Poly Count + Flagellum Rotation Displacement)
    scene.frame_set(1)
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()

    eval_c1 = cell_obj.evaluated_get(dg)
    m_c1 = eval_c1.to_mesh()
    cell_poly_count = len(m_c1.polygons)
    eval_c1.to_mesh_clear()

    eval_p1 = pm_obj.evaluated_get(dg)
    m_p1 = eval_p1.to_mesh()
    pm_poly_count = len(m_p1.polygons)
    eval_p1.to_mesh_clear()

    f1_obj = flagella_objs[0]
    ef1 = f1_obj.evaluated_get(dg)
    mf1 = ef1.to_mesh()
    verts_f1 = [v.co.copy() for v in mf1.vertices]
    ef1.to_mesh_clear()

    scene.frame_set(8)
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    ef8 = f1_obj.evaluated_get(dg)
    mf8 = ef8.to_mesh()
    verts_f8 = [v.co.copy() for v in mf8.vertices]
    ef8.to_mesh_clear()

    max_disp = max((b - a).length for a, b in zip(verts_f1, verts_f8)) if len(verts_f1) == len(verts_f8) and verts_f1 else 0.0

    scene.frame_set(1)
    bpy.context.view_layer.update()

    result = {
        "cell_poly_count": cell_poly_count,
        "pm_poly_count": pm_poly_count,
        "flagellum_01_vert_count": len(verts_f1),
        "flagellum_01_max_disp_f1_to_f8": round(max_disp, 4),
        "camera_distance": round(req_d, 3),
        "ribosomes_count": ribo_count,
        "created_collections": [c.name for c in root_col.children],
    }

