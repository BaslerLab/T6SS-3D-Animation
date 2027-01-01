# Developed with Google Antigravity by Marek Basler — Biozentrum, University of Basel (https://www.biozentrum.unibas.ch/basler)
# License: MIT (see LICENSE)
"""Day 1 Prototype (v0.2a, 2026-11-18): Metric 1 BU = 1 nm E. coli & first T6SS prototype.

Extracted verbatim from Blender MCP execute_blender_code steps 255 & 277.
"""

def step255_metric_ecoli_1bu_1nm():
    import math
    import random
    import bpy
    import bmesh
    from mathutils import Matrix, Quaternion, Vector

    # 1. Pause playback if active, ensure OBJECT mode, clean old Bacterial_Cell tree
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
            m.name in ("Cell_Body_Mesh", "Plasma_Membrane_Mesh", "Basal_Ring_Mesh", "Basal_Motor_Mesh", "Ribosomes_Mesh")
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

    # 2. Configure Scene Unit Settings: 1 BU = 1 nm (scale_length = 1e-9), displayed in micrometers
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1e-9
    scene.unit_settings.length_unit = "MICROMETERS"

    root_col = bpy.data.collections.new("Bacterial_Cell")
    scene.collection.children.link(root_col)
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
        subsurface_scale: float = 10.0,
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
        set_input(bsdf, "Subsurface Scale", 25.0)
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
        set_input(noise, "Scale", 0.025)
        set_input(noise, "Detail", 8.0)
        set_input(noise, "Roughness", 0.6)
        links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])

        voronoi = nodes.new("ShaderNodeTexVoronoi")
        voronoi.location = (-520, -260)
        set_input(voronoi, "Scale", 0.08)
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
        set_input(bump, "Distance", 3.5)
        links.new(f_outs[0], bump.inputs["Height"])
        links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
        return mat


    # 3. Materials (scaled for 1 BU = 1 nm)
    mat_env = create_envelope_material()
    mat_env_inner = make_principled_material("Mat_Envelope_Inner", (0.05, 0.30, 0.27, 1.0), roughness=0.38)
    mat_env_cut = make_principled_material("Mat_Envelope_Cut_Rim", (0.34, 0.90, 0.72, 1.0), roughness=0.25)

    mat_pm = make_principled_material(
        "Mat_Plasma_Membrane", (0.86, 0.60, 0.20, 1.0), roughness=0.28, subsurface=0.35, subsurface_scale=15.0
    )
    mat_pm_inner = make_principled_material("Mat_Plasma_Inner", (0.26, 0.16, 0.07, 1.0), roughness=0.48)
    mat_pm_cut = make_principled_material("Mat_Plasma_Cut_Rim", (0.98, 0.80, 0.34, 1.0), roughness=0.22)

    mat_dna = make_principled_material(
        "Mat_Nucleoid_DNA",
        (0.94, 0.24, 0.48, 1.0),
        roughness=0.28,
        subsurface=0.35,
        subsurface_scale=10.0,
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
        "Mat_Ribosome", (0.95, 0.85, 0.66, 1.0), roughness=0.34, subsurface=0.30, subsurface_scale=8.0
    )
    mat_flag = make_principled_material(
        "Mat_Flagellum",
        (0.88, 0.74, 0.46, 1.0),
        roughness=0.26,
        subsurface=0.30,
        subsurface_scale=8.0,
        coat=0.25,
        coat_roughness=0.15,
    )
    mat_ring = make_principled_material("Mat_Basal_Ring", (0.48, 0.34, 0.18, 1.0), roughness=0.24, metallic=0.15)


    # 4. Cutaway Boolean Cutters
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


    cutter_outer = create_box_cutter("Cutaway_Cutter", ((-380.0, 720.0), (-900.0, 30.0), (-40.0, 900.0)), mat_env_cut)
    cutter_inner = create_box_cutter("Cutaway_Cutter_Inner", ((-335.0, 675.0), (-900.0, -15.0), (5.0, 900.0)), mat_pm_cut)

    # 5. Pure-Quad Straight-Axis E. coli Capsule with Subsurf Shrinkage Compensation
    H_TARGET = 660.0
    R_OM_TARGET = 440.0
    R_PM_TARGET = 412.0
    N = 20
    M = 30


    def build_capsule_mesh(mesh_name: str, half_len: float, radius: float) -> bpy.types.Mesh:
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
                pos = Vector((x0, 0.0, 0.0)) + radius * n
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


    # Measure SUBSURF(2) shrinkage so evaluated Cell_Body hits exact 2200.0 x 880.0 x 880.0 nm
    probe_mesh = build_capsule_mesh("Probe_Cell_Mesh", H_TARGET, R_OM_TARGET)
    probe_obj = bpy.data.objects.new("Probe_Cell", probe_mesh)
    col_env.objects.link(probe_obj)
    probe_sub = probe_obj.modifiers.new("Subdivision", "SUBSURF")
    probe_sub.levels = 2
    probe_sub.render_levels = 2

    bpy.context.view_layer.update()
    dg_probe = bpy.context.evaluated_depsgraph_get()
    ev_probe = probe_obj.evaluated_get(dg_probe)
    corners = [Vector(c) for c in ev_probe.bound_box]
    cur_x = max(c.x for c in corners) - min(c.x for c in corners)
    cur_y = max(c.y for c in corners) - min(c.y for c in corners)
    cur_z = max(c.z for c in corners) - min(c.z for c in corners)
    cur_yz = 0.5 * (cur_y + cur_z)

    s_r = (2.0 * R_OM_TARGET) / cur_yz
    R_OM_COMP = R_OM_TARGET * s_r
    # For a capsule with H_TARGET and R_OM_TARGET, cur_x = 2*H_TARGET + 2*R_OM_TARGET*cap_shrink
    cap_x_raw = cur_x - 2.0 * H_TARGET
    cap_x_scaled = cap_x_raw * (R_OM_COMP / R_OM_TARGET)
    H_COMP = 0.5 * (2200.0 - cap_x_scaled)
    R_PM_COMP = R_PM_TARGET * s_r
    H_PM_COMP = H_COMP

    bpy.data.objects.remove(probe_obj, do_unlink=True)
    bpy.data.meshes.remove(probe_mesh)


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


    cell_mesh = build_capsule_mesh("Cell_Body_Mesh", H_COMP, R_OM_COMP)
    cell_obj = setup_cutaway_layer("Cell_Body", cell_mesh, [mat_env, mat_env_inner], 7.0, cutter_outer)

    pm_mesh = build_capsule_mesh("Plasma_Membrane_Mesh", H_PM_COMP, R_PM_COMP)
    pm_obj = setup_cutaway_layer("Plasma_Membrane", pm_mesh, [mat_pm, mat_pm_inner], 6.0, cutter_inner)

    # 6. Internal Prokaryotic Structures at True Nanometer Scale
    # Nucleoid_DNA: 16 nm strand (bevel_depth = 8.0) inside r <= 240 nm, x in [-620, +660]
    S_dna = 320
    dna_curve = bpy.data.curves.new("Nucleoid_DNA_Curve", type="CURVE")
    dna_curve.dimensions = "3D"
    dna_curve.resolution_u = 4
    dna_curve.bevel_mode = "ROUND"
    dna_curve.bevel_depth = 8.0
    dna_curve.bevel_resolution = 4
    dna_spline = dna_curve.splines.new("NURBS")
    dna_spline.points.add(S_dna - 1)
    dna_spline.use_cyclic_u = True
    dna_spline.order_u = 4

    for i in range(S_dna):
        tau = 2.0 * math.pi * i / S_dna
        x = 20.0 + 570.0 * math.sin(2.0 * tau) + 70.0 * math.sin(7.0 * tau)
        r_loop = 145.0 + 60.0 * math.cos(5.0 * tau)
        y = r_loop * math.cos(9.0 * tau) + 32.0 * math.sin(23.0 * tau)
        z = r_loop * math.sin(9.0 * tau) + 32.0 * math.cos(23.0 * tau)
        dna_spline.points[i].co = (x, y, z, 1.0)

    dna_obj = bpy.data.objects.new("Nucleoid_DNA", dna_curve)
    dna_obj.data.materials.append(mat_dna)
    col_int.objects.link(dna_obj)

    # 3 Plasmids: 120 nm diameter (r = 60.0), 6 nm strand (bevel_depth = 3.0)
    plasmid_specs = [
        ((360.0, -155.0, 125.0), (0.35, -0.45, 0.25)),
        ((-140.0, -175.0, 115.0), (-0.50, 0.30, -0.40)),
        ((530.0, -135.0, 75.0), (0.25, 0.55, 0.65)),
    ]
    for idx, (center, tilt) in enumerate(plasmid_specs, start=1):
        center_vec = Vector(center)
        rot_m = Quaternion((1.0, 0.0, 0.0), tilt[0]).to_matrix() @ Quaternion((0.0, 1.0, 0.0), tilt[1]).to_matrix()
        p_curve = bpy.data.curves.new(f"Plasmid_{idx:02d}_Curve", type="CURVE")
        p_curve.dimensions = "3D"
        p_curve.resolution_u = 4
        p_curve.bevel_mode = "ROUND"
        p_curve.bevel_depth = 3.0
        p_curve.bevel_resolution = 4
        p_spl = p_curve.splines.new("NURBS")
        p_pts = 48
        p_spl.points.add(p_pts - 1)
        p_spl.use_cyclic_u = True
        p_spl.order_u = 4
        for i in range(p_pts):
            a = 2.0 * math.pi * i / p_pts
            local_p = Vector((60.0 * math.cos(a), 60.0 * math.sin(a), 20.0 * math.sin(2.0 * a)))
            wp = center_vec + rot_m @ local_p
            p_spl.points[i].co = (wp.x, wp.y, wp.z, 1.0)
        p_obj = bpy.data.objects.new(f"Plasmid_{idx:02d}", p_curve)
        p_obj.data.materials.append(mat_plasmid)
        col_int.objects.link(p_obj)

    # Ribosomes_70S: 180 spheres of exact 21.0 nm diameter (radius = 10.5 nm)
    rng = random.Random(42)
    bm_ribo = bmesh.new()
    ribo_count = 0
    while ribo_count < 180:
        rx = rng.uniform(-720.0, 740.0)
        ang = rng.uniform(0.0, 2.0 * math.pi)
        rr = rng.uniform(205.0, 375.0)
        ry = rr * math.cos(ang)
        rz = rr * math.sin(ang)
        # Keep front cutaway wedge clear around plasmids/nucleoid
        if -330.0 <= rx <= 680.0 and ry < -215.0 and rz > 130.0:
            continue
        # Also respect inner capsule cavity at polar ends (cytoplasmic radius 406.0 - 10.5 = 395.5)
        ax = max(-H_TARGET, min(H_TARGET, rx))
        if (Vector((rx, ry, rz)) - Vector((ax, 0.0, 0.0))).length > 385.0:
            continue
        bmesh.ops.create_icosphere(bm_ribo, subdivisions=2, radius=10.5, matrix=Matrix.Translation((rx, ry, rz)))
        ribo_count += 1

    ribo_mesh = bpy.data.meshes.new("Ribosomes_Mesh")
    bm_ribo.to_mesh(ribo_mesh)
    bm_ribo.free()
    for poly in ribo_mesh.polygons:
        poly.use_smooth = True
    ribo_mesh.materials.append(mat_ribo)
    ribo_obj = bpy.data.objects.new("Ribosomes_70S", ribo_mesh)
    col_int.objects.link(ribo_obj)


    # 7. Transmembrane Basal Motor Body (L-ring 31nm, Rod 14nm, MS-ring 32nm, 12-lobed C-ring 57nm)
    def build_basal_motor_mesh(maj_seg=48):
        # Closed 2D profile (radius, z_local), z=0 at outer OM surface, z=-34..-46 in cytoplasm
        profile = [
            (8.0, 6.0),
            (11.5, 6.0),
            (11.5, 2.5),
            (15.5, 1.0),    # L-ring outer (31 nm diam)
            (15.5, -7.5),
            (7.0, -9.5),    # Periplasmic rod (14 nm diam)
            (7.0, -24.5),
            (16.0, -26.0),  # MS-ring (32 nm diam)
            (16.0, -33.5),
            (28.5, -35.0),  # C-ring (57 nm diam, 12-lobed)
            (28.5, -45.5),
            (22.0, -46.5),
            (22.0, -39.0),
            (8.0, -39.0),
        ]
        n_prof = len(profile)
        bm_m = bmesh.new()
        rings = []
        for i in range(maj_seg):
            a = 2.0 * math.pi * i / maj_seg
            ca, sa = math.cos(a), math.sin(a)
            c_lobe = 1.0 + 0.08 * math.cos(12.0 * a)
            row = []
            for idx_p, (rp, zp) in enumerate(profile):
                r_eff = rp * c_lobe if idx_p in (9, 10) else rp
                row.append(bm_m.verts.new((r_eff * ca, r_eff * sa, zp)))
            rings.append(row)

        for i in range(maj_seg):
            ni = (i + 1) % maj_seg
            for j in range(n_prof):
                nj = (j + 1) % n_prof
                bm_m.faces.new((rings[i][j], rings[ni][j], rings[ni][nj], rings[i][nj]))

        bmesh.ops.recalc_face_normals(bm_m, faces=bm_m.faces)
        mesh = bpy.data.meshes.new("Basal_Motor_Mesh")
        bm_m.to_mesh(mesh)
        bm_m.free()
        for poly in mesh.polygons:
            poly.use_smooth = True
        mesh.materials.append(mat_ring)
        return mesh


    motor_mesh = build_basal_motor_mesh()


    def smoothstep(edge0: float, edge1: float, x: float) -> float:
        t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
        return t * t * (3.0 - 2.0 * t)


    flagella_specs = [
        (-0.96, 145, 6200.0, 220.0, 2.8, 15, 0.08, 0.06),
        (-0.93, -35, 6600.0, 230.0, 3.0, 140, -0.07, -0.05),
        (-0.68, 42, 5800.0, 215.0, 2.6, 250, 0.12, 0.10),
        (-0.52, 195, 6400.0, 225.0, 2.9, 75, -0.14, 0.04),
        (-0.08, 45, 5600.0, 215.0, 2.5, 190, 0.08, 0.15),
        (0.12, -112, 5800.0, 220.0, 2.6, 310, -0.12, -0.14),
        (0.48, -20, 5400.0, 210.0, 2.45, 45, 0.18, -0.08),
        (0.82, 138, 5200.0, 205.0, 2.35, 165, -0.10, 0.16),
    ]

    scene.render.fps = 30
    scene.frame_start = 1
    scene.frame_end = 120
    N_FRAMES = 120
    REVS = 4
    S = 160
    z_up = Vector((0.0, 0.0, 1.0))

    flagella_objs = []
    motor_objs = []
    for idx, (u, theta_deg, length, amp, turns, phase_deg, spread_y, spread_z) in enumerate(flagella_specs, start=1):
        theta = math.radians(theta_deg)
        phase = math.radians(phase_deg)

        x_raw = u * (H_TARGET + R_OM_TARGET)
        x_axis = max(-H_TARGET, min(H_TARGET, x_raw))
        dx = x_raw - x_axis
        r_perp = math.sqrt(max(0.0, R_OM_TARGET * R_OM_TARGET - dx * dx))
        n0 = Vector((dx, r_perp * math.cos(theta), r_perp * math.sin(theta))) / R_OM_TARGET
        n0.normalize()

        p0 = Vector((x_axis, 0.0, 0.0)) + R_OM_TARGET * n0

        base_quat = z_up.rotation_difference(n0)
        motor_obj = bpy.data.objects.new(f"Basal_Ring_{idx:02d}", motor_mesh)
        motor_obj.location = p0
        motor_obj.rotation_mode = "QUATERNION"
        motor_obj.rotation_quaternion = base_quat
        col_flag.objects.link(motor_obj)
        motor_objs.append(motor_obj)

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

            cx = max(-H_TARGET, min(H_TARGET, cur_pt.x))
            axis_pt = Vector((cx, 0.0, 0.0))
            delta = cur_pt - axis_pt
            min_clear = R_OM_TARGET + 280.0 * min(1.0, t / 0.14)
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

            env = amp * smoothstep(0.02, 0.16, t) * (1.0 - 0.18 * t * t)
            ang = 2.0 * math.pi * turns * t + phase
            ca, sa = math.cos(ang), math.sin(ang)
            e1 = env * (ca * u_vec + sa * v_vec)
            e2 = env * (sa * u_vec - ca * v_vec)

            c_k = spine[k]
            basis_pts.append(c_k + e1)
            cos_pts.append(c_k)
            sin_pts.append(c_k + e1 + e2)

            # Constant 20 nm filament diameter (bevel_depth = 10.0), slight smooth taper only at distal 3% tip
            radii.append(1.0 - 0.5 * smoothstep(0.97, 1.0, t))

        curve_data = bpy.data.curves.new(f"Flagellum_{idx:02d}_Curve", type="CURVE")
        curve_data.dimensions = "3D"
        curve_data.resolution_u = 4
        curve_data.bevel_mode = "ROUND"
        curve_data.bevel_depth = 10.0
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

        flag_obj.shape_key_add(name="Basis", from_mix=False)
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
                motor_obj.rotation_quaternion = q
                motor_obj.keyframe_insert(data_path="rotation_quaternion", frame=f)
                prev_q = q.copy()

    # 8. World, Nanometer-Scaled Lighting, Cameras, & Viewport Clipping across ALL Workspaces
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
        ldata.shadow_buffer_clip_start = 10.0
        lobj = bpy.data.objects.new(name, ldata)
        lobj.location = Vector(loc)
        lobj.rotation_euler = (Vector(target_pt) - lobj.location).to_track_quat("-Z", "Y").to_euler()
        col_lgt.objects.link(lobj)
        return lobj


    key_lgt = add_area_light("Key_Light", (1700.0, -3700.0, 3300.0), (0.0, 0.0, 0.0), 1.1e8, 2800.0, (1.0, 0.97, 0.92))
    rim_lgt = add_area_light("Rim_Light", (-1800.0, 3400.0, 2400.0), (0.0, 0.0, 0.0), 9.0e7, 2500.0, (0.65, 0.92, 1.0))
    fill_lgt = add_area_light("Fill_Light", (-3400.0, -3200.0, -1300.0), (0.0, 0.0, 0.0), 3.8e7, 3500.0, (0.80, 0.88, 1.0))

    int_ldata = bpy.data.lights.new("Interior_Light", type="POINT")
    int_ldata.energy = 2.2e6
    int_ldata.shadow_soft_size = 250.0
    int_ldata.shadow_buffer_clip_start = 10.0
    int_ldata.color = (1.0, 0.96, 0.90)
    int_lobj = bpy.data.objects.new("Interior_Light", int_ldata)
    int_lobj.location = Vector((200.0, -820.0, 530.0))
    col_lgt.objects.link(int_lobj)

    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()

    pts = []
    ev_cell = cell_obj.evaluated_get(depsgraph)
    for corner in ev_cell.bound_box:
        pts.append(ev_cell.matrix_world @ Vector(corner))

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
    cam.data.clip_start = 1.0
    cam.data.clip_end = 100000.0

    view_dir = Vector((4.6, -8.2, 3.6)).normalized()
    cam_rot = (-view_dir).to_track_quat("-Z", "Y").to_matrix()
    aspect = (scene.render.resolution_x * scene.render.pixel_aspect_x) / (scene.render.resolution_y * scene.render.pixel_aspect_y)
    tan_x = (cam.data.sensor_width * 0.5) / cam.data.lens
    tan_y = tan_x / aspect
    fill = 0.88

    req_d = 3000.0
    for p in pts:
        loc = cam_rot.transposed() @ (p - target)
        req_d = max(req_d, loc.z + max(abs(loc.x) / (fill * tan_x), abs(loc.y) / (fill * tan_y)))

    cam.location = target + view_dir * req_d
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()

    for lgt_obj in (key_lgt, rim_lgt, fill_lgt):
        lgt_obj.rotation_euler = (target - lgt_obj.location).to_track_quat("-Z", "Y").to_euler()

    cam_close_data = bpy.data.cameras.new("Camera_Cutaway_CloseUp")
    cam_close_data.lens = 65.0
    cam_close_data.clip_start = 1.0
    cam_close_data.clip_end = 100000.0
    cam_close = bpy.data.objects.new("Camera_Cutaway_CloseUp", cam_close_data)
    cam_close.location = Vector((950.0, -1950.0, 850.0))
    cam_close.rotation_euler = (Vector((160.0, -40.0, 60.0)) - cam_close.location).to_track_quat("-Z", "Y").to_euler()
    col_lgt.objects.link(cam_close)

    # Update clipping planes & view distance across ALL VIEW_3D areas in ALL workspaces
    for ws in bpy.data.workspaces:
        for scr in ws.screens:
            for area in scr.areas:
                if area.type == "VIEW_3D":
                    for space in area.spaces:
                        if space.type == "VIEW_3D":
                            space.clip_start = 1.0
                            space.clip_end = 100000.0
                            space.region_3d.view_location = Vector((0.0, 0.0, 0.0))
                            space.region_3d.view_distance = 4500.0

    for area in bpy.context.window.screen.areas:
        if area.type == "VIEW_3D":
            for space in area.spaces:
                if space.type == "VIEW_3D":
                    space.region_3d.view_perspective = "CAMERA"
                    space.shading.type = "RENDERED"
                    space.shading.use_scene_lights_render = True
                    space.shading.use_scene_world_render = True

    # 9. Verification of Dimensions & Rotation
    scene.frame_set(1)
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()

    ev_c = cell_obj.evaluated_get(dg)
    mc = ev_c.to_mesh()
    c_verts = [v.co for v in mc.vertices]
    cell_dims_nm = [
        round(max(v.x for v in c_verts) - min(v.x for v in c_verts), 2),
        round(max(v.y for v in c_verts) - min(v.y for v in c_verts), 2),
        round(max(v.z for v in c_verts) - min(v.z for v in c_verts), 2),
    ]
    cell_poly_count = len(mc.polygons)
    ev_c.to_mesh_clear()

    ev_pm = pm_obj.evaluated_get(dg)
    mp = ev_pm.to_mesh()
    p_verts = [v.co for v in mp.vertices]
    pm_dims_nm = [
        round(max(v.x for v in p_verts) - min(v.x for v in p_verts), 2),
        round(max(v.y for v in p_verts) - min(v.y for v in p_verts), 2),
        round(max(v.z for v in p_verts) - min(v.z for v in p_verts), 2),
    ]
    pm_poly_count = len(mp.polygons)
    ev_pm.to_mesh_clear()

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

    max_disp_nm = max((b - a).length for a, b in zip(verts_f1, verts_f8)) if len(verts_f1) == len(verts_f8) and verts_f1 else 0.0

    scene.frame_set(1)
    bpy.context.view_layer.update()

    result = {
        "unit_system": scene.unit_settings.system,
        "scale_length": scene.unit_settings.scale_length,
        "length_unit": scene.unit_settings.length_unit,
        "cell_dims_nm": cell_dims_nm,
        "pm_dims_nm": pm_dims_nm,
        "cell_poly_count": cell_poly_count,
        "pm_poly_count": pm_poly_count,
        "ribosomes_count": ribo_count,
        "flagellum_01_max_disp_f1_to_f8_nm": round(max_disp_nm, 2),
        "camera_distance_nm": round(req_d, 1),
        "H_COMP": round(H_COMP, 3),
        "R_OM_COMP": round(R_OM_COMP, 3),
    }

def step277_first_t6ss_assembly_firing():
    import math
    import random
    import bpy
    import bmesh
    from mathutils import Euler, Matrix, Quaternion, Vector

    # 1. Pause playback if active & ensure OBJECT mode
    win = bpy.context.window_manager.windows[0]
    if win.screen.is_animation_playing:
        with bpy.context.temp_override(window=win, screen=win.screen):
            bpy.ops.screen.animation_play()

    if bpy.context.active_object and bpy.context.active_object.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")

    scene = bpy.context.scene


    def remove_collection_tree(col_name: str) -> None:
        col = bpy.data.collections.get(col_name)
        if col is None:
            return
        to_visit = [col]
        ordered = []
        while to_visit:
            c = to_visit.pop()
            ordered.append(c)
            to_visit.extend(list(c.children))
        for c in reversed(ordered):
            for o in list(c.objects):
                bpy.data.objects.remove(o, do_unlink=True)
            bpy.data.collections.remove(c)


    remove_collection_tree("T6SS_Apparatus")

    for m in list(bpy.data.meshes):
        if m.users == 0 and m.name.startswith("T6SS_"):
            bpy.data.meshes.remove(m)

    for mt in list(bpy.data.materials):
        if mt.users == 0 and mt.name.startswith("Mat_T6SS_"):
            bpy.data.materials.remove(mt)

    for cdata in list(bpy.data.cameras):
        if cdata.users == 0 and cdata.name == "Camera_T6SS_Action":
            bpy.data.cameras.remove(cdata)

    root_cell_col = bpy.data.collections["Bacterial_Cell"]
    col_t6 = bpy.data.collections.new("T6SS_Apparatus")
    col_t6_cut = bpy.data.collections.new("T6SS_Cutters")
    root_cell_col.children.link(col_t6)
    col_t6.children.link(col_t6_cut)

    # 2. Extend Timeline & Flagella Loop to 240 frames (8.0 s at 30 fps, 8 revolutions)
    scene.render.fps = 30
    scene.frame_start = 1
    scene.frame_end = 240
    N_FRAMES = 240
    FLAG_REVS = 8
    z_up = Vector((0.0, 0.0, 1.0))

    scene.frame_set(1)
    bpy.context.view_layer.update()

    col_flag = bpy.data.collections["Flagella"]
    for idx in range(1, 9):
        fobj = bpy.data.objects.get(f"Flagellum_{idx:02d}")
        mobj = bpy.data.objects.get(f"Basal_Ring_{idx:02d}")
        if fobj and fobj.data.shape_keys:
            sk = fobj.data.shape_keys
            sk.animation_data_clear()
            kb_cos = sk.key_blocks["Rot_Cos"]
            kb_sin = sk.key_blocks["Rot_Sin"]
            for f in range(1, N_FRAMES + 2):
                ang = 2.0 * math.pi * FLAG_REVS * (f - 1) / N_FRAMES
                kb_cos.value = 1.0 - math.cos(ang)
                kb_sin.value = math.sin(ang)
                kb_cos.keyframe_insert(data_path="value", frame=f)
                kb_sin.keyframe_insert(data_path="value", frame=f)
        if mobj:
            base_q = mobj.rotation_quaternion.copy()
            mobj.animation_data_clear()
            prev_q = base_q.copy()
            for f in range(1, N_FRAMES + 2):
                if f % 2 == 1 or f == N_FRAMES + 1:
                    ang = 2.0 * math.pi * FLAG_REVS * (f - 1) / N_FRAMES
                    q = base_q @ Quaternion(z_up, -ang)
                    q.make_compatible(prev_q)
                    mobj.rotation_quaternion = q
                    mobj.keyframe_insert(data_path="rotation_quaternion", frame=f)
                    prev_q = q.copy()

    # 3. Anchor Geometry & Steric Clearance inside Cytoplasm
    theta_anchor = math.radians(-102.0)
    R_OM = 440.0
    n_out = Vector((0.0, math.cos(theta_anchor), math.sin(theta_anchor))).normalized()
    n_in = -n_out
    P_om = Vector((260.0, R_OM * n_out.y, R_OM * n_out.z))


    def dist_point_to_t6ss_segment(pt: Vector, s0: float = 30.0, s1: float = 780.0):
        rel = pt - P_om
        s = max(s0, min(s1, rel.dot(n_in)))
        closest = P_om + s * n_in
        return (pt - closest).length, closest


    # Deflect Nucleoid_DNA points within 52 nm of T6SS shaft toward +Y (behind T6SS from camera view)
    dna_obj = bpy.data.objects.get("Nucleoid_DNA")
    if dna_obj:
        for p in dna_obj.data.splines[0].points:
            pt = Vector((p.co.x, p.co.y, p.co.z))
            d, closest = dist_point_to_t6ss_segment(pt, 30.0, 780.0)
            if d < 54.0:
                push = Vector((pt.x - closest.x, max(0.35, pt.y - closest.y + 0.5), pt.z - closest.z))
                if push.length < 1e-6:
                    push = Vector((0.0, 1.0, 0.0))
                push.normalize()
                new_pt = closest + push * 56.0
                p.co = (new_pt.x, new_pt.y, new_pt.z, 1.0)

    # Shift Plasmid_01 slightly away from x=260 corridor if needed
    p1_obj = bpy.data.objects.get("Plasmid_01")
    if p1_obj:
        p1_obj.location.x = 75.0

    # Rebuild Ribosomes_70S filtering out any sphere within 48 nm of T6SS shaft
    ribo_obj = bpy.data.objects.get("Ribosomes_70S")
    if ribo_obj:
        rng = random.Random(42)
        bm_ribo = bmesh.new()
        kept = 0
        attempts = 0
        while kept < 180 and attempts < 1000:
            attempts += 1
            rx = rng.uniform(-720.0, 740.0)
            ang = rng.uniform(0.0, 2.0 * math.pi)
            rr = rng.uniform(205.0, 375.0)
            ry = rr * math.cos(ang)
            rz = rr * math.sin(ang)
            if -330.0 <= rx <= 680.0 and ry < -215.0 and rz > 130.0:
                continue
            ax = max(-660.0, min(660.0, rx))
            pos = Vector((rx, ry, rz))
            if (pos - Vector((ax, 0.0, 0.0))).length > 385.0:
                continue
            d_t6, _ = dist_point_to_t6ss_segment(pos, 25.0, 780.0)
            if d_t6 < 48.0:
                continue
            bmesh.ops.create_icosphere(bm_ribo, subdivisions=2, radius=10.5, matrix=Matrix.Translation(pos))
            kept += 1
        bm_ribo.to_mesh(ribo_obj.data)
        bm_ribo.free()
        for poly in ribo_obj.data.polygons:
            poly.use_smooth = True


    # 4. Scientific Materials for T6SS Subcomplexes
    def set_input(node, name, value):
        if name in node.inputs:
            node.inputs[name].default_value = value


    def make_mat(name, color, roughness=0.25, metallic=0.0, subsurface=0.0, sub_scale=10.0, emit=0.0):
        mat = bpy.data.materials.new(name)
        bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        set_input(bsdf, "Base Color", color)
        set_input(bsdf, "Roughness", roughness)
        set_input(bsdf, "Metallic", metallic)
        set_input(bsdf, "Subsurface Weight", subsurface)
        set_input(bsdf, "Subsurface Scale", sub_scale)
        if emit > 0.0:
            set_input(bsdf, "Emission Color", color)
            set_input(bsdf, "Emission Strength", emit)
        return mat


    mat_tssjlm = make_mat("Mat_T6SS_TssJLM", (0.74, 0.82, 0.92, 1.0), roughness=0.24, metallic=0.30)
    mat_base = make_mat("Mat_T6SS_Baseplate", (0.32, 0.28, 0.86, 1.0), roughness=0.28, emit=0.12)
    mat_sheath = make_mat("Mat_T6SS_Sheath", (0.28, 0.96, 0.30, 1.0), roughness=0.26, subsurface=0.30, emit=0.28)
    mat_hcp = make_mat("Mat_T6SS_Hcp", (0.82, 0.96, 1.0, 1.0), roughness=0.20, emit=0.20)
    mat_spike = make_mat("Mat_T6SS_Spike", (0.98, 0.20, 0.14, 1.0), roughness=0.22, emit=0.32)
    mat_tssa = make_mat("Mat_T6SS_TssA", (1.0, 0.82, 0.10, 1.0), roughness=0.25, emit=0.28)
    mat_clpv = make_mat("Mat_T6SS_ClpV", (1.0, 0.38, 0.08, 1.0), roughness=0.24, emit=0.35)


    # 5. Geometry Builders
    def build_revolved_closed_mesh(name, profile_rz, maj_seg, mat, sym_fold=0, sym_amp=0.0, sym_r_thresh=0.0):
        n_prof = len(profile_rz)
        bm = bmesh.new()
        rings = []
        for i in range(maj_seg):
            a = 2.0 * math.pi * i / maj_seg
            ca, sa = math.cos(a), math.sin(a)
            mod = (1.0 + sym_amp * math.cos(sym_fold * a)) if sym_fold > 0 else 1.0
            row = []
            for rp, zp in profile_rz:
                r_eff = rp * mod if rp > sym_r_thresh else rp
                row.append(bm.verts.new((r_eff * ca, r_eff * sa, zp)))
            rings.append(row)
        for i in range(maj_seg):
            ni = (i + 1) % maj_seg
            for j in range(n_prof):
                nj = (j + 1) % n_prof
                bm.faces.new((rings[i][j], rings[ni][j], rings[ni][nj], rings[i][nj]))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        mesh = bpy.data.meshes.new(name)
        bm.to_mesh(mesh)
        bm.free()
        for poly in mesh.polygons:
            poly.use_smooth = True
        mesh.materials.append(mat)
        return mesh


    def build_box_cutter(name, bounds_xyz, parent_obj):
        (x0, x1), (y0, y1), (z0, z1) = bounds_xyz
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1.0)
        for v in bm.verts:
            v.co.x = x0 if v.co.x < 0 else x1
            v.co.y = y0 if v.co.y < 0 else y1
            v.co.z = z0 if v.co.z < 0 else z1
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        mesh = bpy.data.meshes.new(f"{name}_Mesh")
        bm.to_mesh(mesh)
        bm.free()
        obj = bpy.data.objects.new(name, mesh)
        obj.parent = parent_obj
        obj.display_type = "WIRE"
        obj.hide_viewport = True
        obj.hide_render = True
        col_t6_cut.objects.link(obj)
        return obj


    # Create T6SS_Root anchored on ventral-front intact OM
    t6_root = bpy.data.objects.new("T6SS_Root", None)
    t6_root.empty_display_type = "ARROWS"
    t6_root.empty_display_size = 40.0
    t6_root.location = P_om
    t6_root.rotation_mode = "QUATERNION"
    t6_root.rotation_quaternion = z_up.rotation_difference(n_in)
    col_t6.objects.link(t6_root)

    # A. TssJLM Membrane Complex (C5, 20 nm max diam x 34 nm height)
    tssjlm_profile = [
        (5.3, -1.0),
        (7.0, -1.0),
        (7.8, 3.0),
        (9.2, 8.0),
        (10.0, 15.0),
        (9.8, 25.0),
        (10.5, 31.0),
        (10.5, 34.0),
        (5.3, 34.0),
    ]
    mesh_jlm = build_revolved_closed_mesh("T6SS_TssJLM_Mesh", tssjlm_profile, 40, mat_tssjlm, sym_fold=5, sym_amp=0.08, sym_r_thresh=6.0)
    obj_jlm = bpy.data.objects.new("T6SS_Membrane_Complex_TssJLM", mesh_jlm)
    obj_jlm.parent = t6_root
    col_t6.objects.link(obj_jlm)

    # B. TssEFGK Baseplate Complex (C6, 25 nm diam x 18 nm height, z in [34, 52])
    base_profile = [
        (5.3, 34.0),
        (11.0, 34.0),
        (12.5, 40.0),
        (12.5, 48.0),
        (10.5, 52.0),
        (5.3, 52.0),
    ]
    mesh_base = build_revolved_closed_mesh("T6SS_Baseplate_Mesh", base_profile, 48, mat_base, sym_fold=6, sym_amp=0.12, sym_r_thresh=6.0)
    obj_base = bpy.data.objects.new("T6SS_Baseplate_TssEFGK", mesh_base)
    obj_base.parent = t6_root
    col_t6.objects.link(obj_base)

    # C. Contractile Sheath TssBC (Extended: 25 nm x 700 nm -> Contracted: 33 nm x 350 nm)
    N_Z = 140
    N_A = 36
    bm_sh = bmesh.new()
    inner_rings = []
    outer_rings = []
    vert_meta = []  # (is_outer, iz, ia)

    for iz in range(N_Z + 1):
        u = iz / N_Z
        z_ext = 52.0 + 700.0 * u
        in_row = []
        out_row = []
        for ia in range(N_A):
            a = 2.0 * math.pi * ia / N_A
            ca, sa = math.cos(a), math.sin(a)
            r_in = 5.0
            r_out = 11.2 + 1.3 * math.cos(12.0 * a - 28.0 * u)
            vi = bm_sh.verts.new((r_in * ca, r_in * sa, z_ext))
            in_row.append(vi)
            vert_meta.append((False, iz, ia))
            vo = bm_sh.verts.new((r_out * ca, r_out * sa, z_ext))
            out_row.append(vo)
            vert_meta.append((True, iz, ia))
        inner_rings.append(in_row)
        outer_rings.append(out_row)

    for iz in range(N_Z):
        for ia in range(N_A):
            nia = (ia + 1) % N_A
            bm_sh.faces.new((outer_rings[iz][ia], outer_rings[iz][nia], outer_rings[iz + 1][nia], outer_rings[iz + 1][ia]))
            bm_sh.faces.new((inner_rings[iz][ia], inner_rings[iz + 1][ia], inner_rings[iz + 1][nia], inner_rings[iz][nia]))

    for ia in range(N_A):
        nia = (ia + 1) % N_A
        bm_sh.faces.new((inner_rings[0][ia], inner_rings[0][nia], outer_rings[0][nia], outer_rings[0][ia]))
        bm_sh.faces.new((outer_rings[N_Z][ia], outer_rings[N_Z][nia], inner_rings[N_Z][nia], inner_rings[N_Z][ia]))

    bmesh.ops.recalc_face_normals(bm_sh, faces=bm_sh.faces)
    mesh_sh = bpy.data.meshes.new("T6SS_Sheath_Mesh")
    bm_sh.to_mesh(mesh_sh)
    bm_sh.free()
    for poly in mesh_sh.polygons:
        poly.use_smooth = True
    mesh_sh.materials.append(mat_sheath)

    obj_sheath = bpy.data.objects.new("T6SS_Sheath_TssBC", mesh_sh)
    obj_sheath.parent = t6_root
    col_t6.objects.link(obj_sheath)

    sheath_clipper = build_box_cutter("T6SS_Sheath_Clipper", ((-28.0, 28.0), (-28.0, 28.0), (0.0, 820.0)), t6_root)

    # Shape Keys for Sheath (Basis = Extended 25x700 nm, Contracted = 33x350 nm)
    obj_sheath.shape_key_add(name="Basis", from_mix=False)
    obj_sheath.data.shape_keys.use_relative = True
    kb_contracted = obj_sheath.shape_key_add(name="Contracted", from_mix=False)

    for v_idx, (is_outer, iz, ia) in enumerate(vert_meta):
        u = iz / N_Z
        a = 2.0 * math.pi * ia / N_A
        a_con = a - 1.6 * u
        z_con = 52.0 + 350.0 * u
        if is_outer:
            r_con = 14.3 + 2.2 * math.cos(12.0 * a_con - 28.0 * u)
        else:
            r_con = 6.0
        kb_contracted.data[v_idx].co = (r_con * math.cos(a_con), r_con * math.sin(a_con), z_con)

    bol_sh = obj_sheath.modifiers.new("Sheath_Clip", "BOOLEAN")
    bol_sh.operation = "DIFFERENCE"
    bol_sh.solver = "MANIFOLD"
    bol_sh.object = sheath_clipper

    esp_sh = obj_sheath.modifiers.new("EdgeSplit", "EDGE_SPLIT")
    esp_sh.split_angle = math.radians(42.0)
    esp_sh.use_edge_angle = True

    # D. Projectile (Hcp Inner Tube + VgrG/PAAR Puncturing Spike)
    proj_root = bpy.data.objects.new("T6SS_Projectile", None)
    proj_root.parent = t6_root
    proj_root.location = Vector((0.0, 0.0, 0.0))
    col_t6.objects.link(proj_root)

    # Hcp Inner Tube (9 nm OD, 4 nm lumen, 700 nm length)
    N_ZH = 48
    N_AH = 24
    bm_hcp = bmesh.new()
    h_in_rings = []
    h_out_rings = []
    for iz in range(N_ZH + 1):
        z_h = 52.0 + 700.0 * (iz / N_ZH)
        ir, or_ = [], []
        for ia in range(N_AH):
            a = 2.0 * math.pi * ia / N_AH
            ca, sa = math.cos(a), math.sin(a)
            ir.append(bm_hcp.verts.new((2.0 * ca, 2.0 * sa, z_h)))
            or_.append(bm_hcp.verts.new((4.5 * ca, 4.5 * sa, z_h)))
        h_in_rings.append(ir)
        h_out_rings.append(or_)

    for iz in range(N_ZH):
        for ia in range(N_AH):
            nia = (ia + 1) % N_AH
            bm_hcp.faces.new((h_out_rings[iz][ia], h_out_rings[iz][nia], h_out_rings[iz + 1][nia], h_out_rings[iz + 1][ia]))
            bm_hcp.faces.new((h_in_rings[iz][ia], h_in_rings[iz + 1][ia], h_in_rings[iz + 1][nia], h_in_rings[iz][nia]))
    for ia in range(N_AH):
        nia = (ia + 1) % N_AH
        bm_hcp.faces.new((h_in_rings[0][ia], h_in_rings[0][nia], h_out_rings[0][nia], h_out_rings[0][ia]))
        bm_hcp.faces.new((h_out_rings[N_ZH][ia], h_out_rings[N_ZH][nia], h_in_rings[N_ZH][nia], h_in_rings[N_ZH][ia]))

    bmesh.ops.recalc_face_normals(bm_hcp, faces=bm_hcp.faces)
    mesh_hcp = bpy.data.meshes.new("T6SS_Hcp_Mesh")
    bm_hcp.to_mesh(mesh_hcp)
    bm_hcp.free()
    for poly in mesh_hcp.polygons:
        poly.use_smooth = True
    mesh_hcp.materials.append(mat_hcp)

    obj_hcp = bpy.data.objects.new("T6SS_Hcp_Inner_Tube", mesh_hcp)
    obj_hcp.parent = proj_root
    col_t6.objects.link(obj_hcp)

    tube_clipper = build_box_cutter("T6SS_Tube_Clipper", ((-12.0, 12.0), (-12.0, 12.0), (0.0, 820.0)), proj_root)
    bol_hcp = obj_hcp.modifiers.new("Tube_Clip", "BOOLEAN")
    bol_hcp.operation = "DIFFERENCE"
    bol_hcp.solver = "MANIFOLD"
    bol_hcp.object = tube_clipper

    # VgrG-PAAR Trimeric Spike (C3, 10 nm base width x 20.5 nm length, z in [31.5, 52.0])
    spike_profile = [
        (0.15, 31.5),  # Sharp PAAR tip apex
        (1.4, 34.0),   # PAAR cone
        (1.8, 36.0),
        (2.3, 41.0),   # VgrG beta-prism needle
        (3.8, 46.5),
        (5.0, 49.0),   # VgrG gp27-like hub (10 nm width)
        (5.0, 52.0),
        (2.0, 52.0),
        (2.0, 46.0),
    ]
    mesh_spike = build_revolved_closed_mesh("T6SS_Spike_Mesh", spike_profile, 36, mat_spike, sym_fold=3, sym_amp=0.14, sym_r_thresh=1.5)
    obj_spike = bpy.data.objects.new("T6SS_Spike_VgrG_PAAR", mesh_spike)
    obj_spike.parent = proj_root
    col_t6.objects.link(obj_spike)

    # E. TssA Distal Coordinator Cap (26 nm outer star diam x 8 nm height)
    tssa_profile = [
        (5.0, -4.0),
        (13.0, -4.0),
        (13.0, 4.0),
        (5.0, 4.0),
    ]
    mesh_tssa = build_revolved_closed_mesh("T6SS_TssA_Mesh", tssa_profile, 48, mat_tssa, sym_fold=12, sym_amp=0.14, sym_r_thresh=6.0)
    obj_tssa = bpy.data.objects.new("T6SS_Cap_TssA", mesh_tssa)
    obj_tssa.parent = t6_root
    col_t6.objects.link(obj_tssa)

    # F. 5 ClpV AAA+ Hexameric Unfoldase Rings (C6, 14 nm OD x 9 nm height, 4 nm pore)
    clpv_profile = [
        (2.0, -4.5),
        (7.0, -4.5),
        (7.0, 4.5),
        (2.0, 4.5),
    ]
    mesh_clpv = build_revolved_closed_mesh("T6SS_ClpV_Mesh", clpv_profile, 36, mat_clpv, sym_fold=6, sym_amp=0.12, sym_r_thresh=3.0)
    clpv_objs = []
    for i in range(1, 6):
        c_obj = bpy.data.objects.new(f"T6SS_ClpV_{i:02d}", mesh_clpv)
        c_obj.parent = t6_root
        c_obj.rotation_mode = "QUATERNION"
        col_t6.objects.link(c_obj)
        clpv_objs.append(c_obj)

    # 6. Keyframe the 4-Stage Biophysical T6SS Cycle (Frames 1..241)
    def set_kf(obj, data_path, val, frame, interp="LINEAR"):
        setattr(obj, data_path, val)
        obj.keyframe_insert(data_path=data_path, frame=frame)


    # Stage timings:
    # f=1..20: Primed baseplate
    # f=20..125: Distal polymerization (0 -> 700 nm), dwell 125..140
    # f=140..143: Rapid ballistic contraction & firing (350 nm stroke)
    # f=144..165: ClpV recruitment; f=168..228: Sheath disassembly; f=228..241: Reset

    # Sheath Clipper Z
    for f, zc in [
        (1, 50.0), (20, 50.0), (125, 755.0), (140, 755.0),
        (143, 405.0), (168, 405.0), (228, 50.0), (241, 50.0)
    ]:
        sheath_clipper.location = Vector((0.0, 0.0, zc))
        sheath_clipper.keyframe_insert(data_path="location", frame=f)

    # Sheath Contraction Shape Key
    for f, val in [(1, 0.0), (140, 0.0), (143, 1.0), (230, 1.0), (232, 0.0), (241, 0.0)]:
        kb_contracted.value = val
        kb_contracted.keyframe_insert(data_path="value", frame=f)

    # Tube Clipper Z
    for f, zc in [
        (1, 50.0), (20, 50.0), (125, 755.0), (218, 755.0), (220, 50.0), (241, 50.0)
    ]:
        tube_clipper.location = Vector((0.0, 0.0, zc))
        tube_clipper.keyframe_insert(data_path="location", frame=f)

    # Projectile Motion (firing & post-fire dispersal/reset)
    for f, pz in [
        (1, 0.0), (140, 0.0), (143, -350.0), (165, -350.0),
        (215, -600.0), (220, 0.0), (241, 0.0)
    ]:
        proj_root.location = Vector((0.0, 0.0, pz))
        proj_root.keyframe_insert(data_path="location", frame=f)

    for f, sc in [
        (1, (1.0, 1.0, 1.0)), (202, (1.0, 1.0, 1.0)), (216, (0.001, 0.001, 0.001)),
        (230, (0.001, 0.001, 0.001)), (238, (1.0, 1.0, 1.0)), (241, (1.0, 1.0, 1.0))
    ]:
        proj_root.scale = Vector(sc)
        proj_root.keyframe_insert(data_path="scale", frame=f)

    # TssA Distal Coordinator Cap
    for f, loc, sc in [
        (1, (0.0, 0.0, 54.0), (1.0, 1.0, 1.0)),
        (20, (0.0, 0.0, 54.0), (1.0, 1.0, 1.0)),
        (125, (0.0, 0.0, 756.0), (1.0, 1.0, 1.0)),
        (140, (0.0, 0.0, 756.0), (1.0, 1.0, 1.0)),
        (155, (55.0, 25.0, 700.0), (0.85, 0.85, 0.85)),
        (168, (65.0, 35.0, 660.0), (0.001, 0.001, 0.001)),
        (232, (0.0, 0.0, 54.0), (0.001, 0.001, 0.001)),
        (238, (0.0, 0.0, 54.0), (1.0, 1.0, 1.0)),
        (241, (0.0, 0.0, 54.0), (1.0, 1.0, 1.0)),
    ]:
        obj_tssa.location = Vector(loc)
        obj_tssa.scale = Vector(sc)
        obj_tssa.keyframe_insert(data_path="location", frame=f)
        obj_tssa.keyframe_insert(data_path="scale", frame=f)

    for f, rot_z in [(1, 0.0), (20, 0.3), (125, 4.0 * math.pi), (140, 4.2 * math.pi), (232, 0.0), (241, 0.0)]:
        obj_tssa.rotation_euler = Euler((0.0, 0.0, rot_z), "XYZ")
        obj_tssa.keyframe_insert(data_path="rotation_euler", frame=f)

    # 5 ClpV Hexameric Unfoldases (docking along front-side azimuths of contracted sheath)
    z_docks = [375.0, 310.0, 245.0, 180.0, 115.0]
    phi_list = [-1.4, -0.7, -2.1, -0.3, -1.8]
    for i, c_obj in enumerate(clpv_objs):
        phi = phi_list[i]
        dir_rad = Vector((math.cos(phi), math.sin(phi), 0.0)).normalized()
        r_park = 72.0 + 10.0 * i
        z_park = 140.0 + 55.0 * i
        park_pos = dir_rad * r_park + Vector((0.0, 0.0, z_park))
        park_pos2 = dir_rad * (r_park + 8.0) + Vector((0.0, 0.0, z_park + 12.0))
        dock_pos = dir_rad * 20.5 + Vector((0.0, 0.0, z_docks[i]))

        q_dock = z_up.rotation_difference(-dir_rad)
        q_park = Quaternion((1.0, 0.3, 0.2), 0.7 * i) @ q_dock
        q_park.make_compatible(q_dock)

        # Disassembly front sweeps z_clip from 405 -> 50 over f=168..228
        # Compute exact frame when disassembly front passes z_docks[i]
        frac = (405.0 - z_docks[i]) / (405.0 - 50.0)
        f_detach = int(round(168.0 + frac * (228.0 - 168.0)))
        f_retract = min(238, f_detach + 14)

        for f, pos, q in [
            (1, park_pos, q_park),
            (70, park_pos2, q_park),
            (144, park_pos, q_park),
            (165, dock_pos, q_dock),
            (f_detach, dock_pos, q_dock),
            (f_retract, park_pos, q_park),
            (241, park_pos, q_park),
        ]:
            c_obj.location = pos
            c_obj.rotation_quaternion = q
            c_obj.keyframe_insert(data_path="location", frame=f)
            c_obj.keyframe_insert(data_path="rotation_quaternion", frame=f)

    # 7. Camera_T6SS_Action (frames full cytoplasmic assembly + extracellular fired spear)
    col_lgt = bpy.data.collections["Lighting"]
    cam_t6_data = bpy.data.cameras.new("Camera_T6SS_Action")
    cam_t6_data.lens = 58.0
    cam_t6_data.clip_start = 1.0
    cam_t6_data.clip_end = 100000.0
    cam_t6 = bpy.data.objects.new("Camera_T6SS_Action", cam_t6_data)
    cam_t6.location = Vector((1300.0, -3450.0, 380.0))
    cam_t6.rotation_euler = (Vector((240.0, -45.0, -165.0)) - cam_t6.location).to_track_quat("-Z", "Y").to_euler()
    col_lgt.objects.link(cam_t6)

    # 8. Programmatic Quantitative Verification at f=15, f=115, f=155, f=195
    dg = None


    def eval_z_span_in_t6root(obj):
        dg_local = bpy.context.evaluated_depsgraph_get()
        ev = obj.evaluated_get(dg_local)
        mesh = ev.to_mesh()
        if len(mesh.vertices) == 0:
            ev.to_mesh_clear()
            return (0, 0.0, 0.0)
        inv_root = t6_root.matrix_world.inverted()
        zs = [(inv_root @ (ev.matrix_world @ v.co)).z for v in mesh.vertices]
        n_verts = len(mesh.vertices)
        ev.to_mesh_clear()
        return (n_verts, round(min(zs), 2), round(max(zs), 2))


    stats = {}
    for f_chk in (15, 115, 155, 195):
        scene.frame_set(f_chk)
        bpy.context.view_layer.update()
        sh_n, sh_zmin, sh_zmax = eval_z_span_in_t6root(obj_sheath)
        sp_n, sp_zmin, sp_zmax = eval_z_span_in_t6root(obj_spike)
        hcp_n, hcp_zmin, hcp_zmax = eval_z_span_in_t6root(obj_hcp)
        stats[f"frame_{f_chk}"] = {
            "sheath_verts": sh_n,
            "sheath_z_len_nm": round(sh_zmax - sh_zmin, 2) if sh_n else 0.0,
            "spike_tip_z_nm": sp_zmin,
            "hcp_z_range_nm": [hcp_zmin, hcp_zmax] if hcp_n else [0.0, 0.0],
        }

    scene.frame_set(115)
    scene.camera = cam_t6
    bpy.context.view_layer.update()

    result = {
        "T6SS_Root_location_nm": [round(v, 2) for v in P_om],
        "ribosomes_kept": len(bpy.data.objects["Ribosomes_70S"].data.polygons) > 0,
        "stats": stats,
    }

