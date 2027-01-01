# Developed with Google Antigravity by Marek Basler — Biozentrum, University of Basel (https://www.biozentrum.unibas.ch/basler)
# License: MIT (see LICENSE)
"""Day 1 Prototype (v0.2b, 2026-11-18): Non-degradative ClpV + curved Vibrio cholerae.

Extracted verbatim from Blender MCP execute_blender_code steps 318 & 433.
"""

def step318_clpv_disassembly_fix():
    import math
    import random
    import bpy
    import bmesh
    from mathutils import Euler, Matrix, Quaternion, Vector

    # 1. Pause playback & ensure OBJECT mode
    win = bpy.context.window_manager.windows[0]
    if win.screen.is_animation_playing:
        with bpy.context.temp_override(window=win, screen=win.screen):
            bpy.ops.screen.animation_play()

    if bpy.context.active_object and bpy.context.active_object.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")

    scene = bpy.context.scene
    scene.frame_set(1)
    bpy.context.view_layer.update()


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

    root_cell_col = bpy.data.collections["Bacterial_Cell"]
    col_t6 = bpy.data.collections.new("T6SS_Apparatus")
    col_t6_cut = bpy.data.collections.new("T6SS_Cutters")
    root_cell_col.children.link(col_t6)
    col_t6.children.link(col_t6_cut)

    # Materials (reuse existing Mat_T6SS_* if present)
    mat_tssjlm = bpy.data.materials["Mat_T6SS_TssJLM"]
    mat_base = bpy.data.materials["Mat_T6SS_Baseplate"]
    mat_sheath = bpy.data.materials["Mat_T6SS_Sheath"]
    mat_hcp = bpy.data.materials["Mat_T6SS_Hcp"]
    mat_spike = bpy.data.materials["Mat_T6SS_Spike"]
    mat_tssa = bpy.data.materials["Mat_T6SS_TssA"]
    mat_clpv = bpy.data.materials["Mat_T6SS_ClpV"]

    z_up = Vector((0.0, 0.0, 1.0))
    theta_anchor = math.radians(-85.0)
    R_OM = 440.0
    n_out = Vector((0.0, math.cos(theta_anchor), math.sin(theta_anchor))).normalized()
    n_in = -n_out
    P_om = Vector((260.0, R_OM * n_out.y, R_OM * n_out.z))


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


    # 2. T6SS_Root
    t6_root = bpy.data.objects.new("T6SS_Root", None)
    t6_root.empty_display_type = "ARROWS"
    t6_root.empty_display_size = 40.0
    t6_root.location = P_om
    t6_root.rotation_mode = "QUATERNION"
    t6_root.rotation_quaternion = z_up.rotation_difference(n_in)
    col_t6.objects.link(t6_root)
    bpy.context.view_layer.update()
    t6_mw = t6_root.matrix_world.copy()
    t6_inv = t6_mw.inverted()

    # A. TssJLM (C5, 20 nm OD x 34 nm H)
    tssjlm_profile = [
        (5.3, -1.0), (7.0, -1.0), (7.8, 3.0), (9.2, 8.0),
        (10.0, 15.0), (9.8, 25.0), (10.5, 31.0), (10.5, 34.0), (5.3, 34.0),
    ]
    mesh_jlm = build_revolved_closed_mesh("T6SS_TssJLM_Mesh", tssjlm_profile, 40, mat_tssjlm, sym_fold=5, sym_amp=0.08, sym_r_thresh=6.0)
    obj_jlm = bpy.data.objects.new("T6SS_Membrane_Complex_TssJLM", mesh_jlm)
    obj_jlm.parent = t6_root
    col_t6.objects.link(obj_jlm)

    # B. Baseplate TssEFGK (C6, 25 nm OD x 18 nm H)
    base_profile = [
        (5.3, 34.0), (11.0, 34.0), (12.5, 40.0), (12.5, 48.0), (10.5, 52.0), (5.3, 52.0),
    ]
    mesh_base = build_revolved_closed_mesh("T6SS_Baseplate_Mesh", base_profile, 48, mat_base, sym_fold=6, sym_amp=0.12, sym_r_thresh=6.0)
    obj_base = bpy.data.objects.new("T6SS_Baseplate_TssEFGK", mesh_base)
    obj_base.parent = t6_root
    col_t6.objects.link(obj_base)

    # C. Stoichiometric Discrete-Protomer Sheath (168 rings x 6 = 1,008 TssBC heterodimers)
    bm_tpl = bmesh.new()
    bmesh.ops.create_cube(bm_tpl, size=2.0)
    bmesh.ops.subdivide_edges(bm_tpl, edges=bm_tpl.edges[:], cuts=1, use_grid_fill=True)
    for v in bm_tpl.verts:
        v.co = v.co.lerp(v.co.normalized(), 0.55)
    bm_tpl.verts.ensure_lookup_table()
    tpl_coords = [v.co.copy() for v in bm_tpl.verts]
    tpl_faces = [[v.index for v in f.verts] for f in bm_tpl.faces]
    bm_tpl.free()

    N_RINGS = 168
    N_SUB = 6
    tilt_ext = Matrix.Rotation(math.radians(18.0), 3, "X")
    tilt_con = Matrix.Rotation(math.radians(32.0), 3, "X")

    bm_sh = bmesh.new()
    proto_v_ranges = []  # (start_idx, count, ir, isub, c_con, con_local_verts)
    basis_coords_all = []
    con_coords_all = []

    for ir in range(N_RINGS):
        z_ext = 52.0 + (ir + 0.5) * (700.0 / N_RINGS)
        z_con = 52.0 + (ir + 0.5) * (350.0 / N_RINGS)
        for isub in range(N_SUB):
            a_ext = 2.0 * math.pi * isub / N_SUB + math.radians(23.4) * ir
            er_e = Vector((math.cos(a_ext), math.sin(a_ext), 0.0))
            et_e = Vector((-math.sin(a_ext), math.cos(a_ext), 0.0))
            c_ext = er_e * 8.8 + Vector((0.0, 0.0, z_ext))

            a_con = 2.0 * math.pi * isub / N_SUB + math.radians(17.5) * ir
            er_c = Vector((math.cos(a_con), math.sin(a_con), 0.0))
            et_c = Vector((-math.sin(a_con), math.cos(a_con), 0.0))
            c_con = er_c * 11.2 + Vector((0.0, 0.0, z_con))

            start_idx = len(basis_coords_all)
            new_verts = []
            con_verts_this = []
            for lc in tpl_coords:
                le = tilt_ext @ Vector((lc.x * 3.6, lc.y * 3.3, lc.z * 1.85))
                pe = c_ext + le.x * er_e + le.y * et_e + Vector((0.0, 0.0, le.z))
                v = bm_sh.verts.new(pe)
                new_verts.append(v)
                basis_coords_all.append(pe)

                lcon = tilt_con @ Vector((lc.x * 5.2, lc.y * 3.5, lc.z * 1.45))
                pc = c_con + lcon.x * er_c + lcon.y * et_c + Vector((0.0, 0.0, lcon.z))
                con_coords_all.append(pc)
                con_verts_this.append(pc)

            for f_idxs in tpl_faces:
                bm_sh.faces.new([new_verts[idx] for idx in f_idxs])

            proto_v_ranges.append((start_idx, len(tpl_coords), ir, isub, c_con, con_verts_this))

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

    # Shape Keys: Basis -> Contracted -> Disassemble_W1..W4
    obj_sheath.shape_key_add(name="Basis", from_mix=False)
    obj_sheath.data.shape_keys.use_relative = True
    kb_contracted = obj_sheath.shape_key_add(name="Contracted", from_mix=False)
    for v_idx, pc in enumerate(con_coords_all):
        kb_contracted.data[v_idx].co = pc

    kb_waves = [obj_sheath.shape_key_add(name=f"Disassemble_W{w}", from_mix=False) for w in range(1, 5)]
    for kb_w in kb_waves:
        for v_idx, pb in enumerate(basis_coords_all):
            kb_w.data[v_idx].co = pb

    # Stratified wave assignment: every block of 4 rings has exact 25% in each wave
    rng_w = random.Random(108)
    proto_waves = [0] * len(proto_v_ranges)
    for blk in range(N_RINGS // 4):
        waves_blk = [0, 1, 2, 3] * N_SUB
        rng_w.shuffle(waves_blk)
        for j in range(24):
            ir = blk * 4 + (j // N_SUB)
            isub = j % N_SUB
            proto_waves[ir * N_SUB + isub] = waves_blk[j]

    for p_idx, (start_idx, cnt, ir, isub, c_con, con_verts_this) in enumerate(proto_v_ranges):
        w_idx = proto_waves[p_idx]
        kb_w = kb_waves[w_idx]

        # Radial outward dispersal biased toward open cutaway (-Y, lateral +/-X), clamped inside cytoplasm
        ang_rad = math.atan2(c_con.y, c_con.x) + rng_w.uniform(-0.45, 0.45)
        dir_xy = Vector((math.cos(ang_rad), math.sin(ang_rad) - 0.35, 0.0)).normalized()
        c_target = c_con + dir_xy * rng_w.uniform(45.0, 95.0) + Vector((0.0, 0.0, rng_w.uniform(-16.0, 16.0)))

        # Clamp inside cytoplasmic radius 375 nm around cell X axis
        w_pos = t6_mw @ c_target
        w_rad = Vector((0.0, w_pos.y, w_pos.z))
        if w_rad.length > 375.0:
            w_rad = w_rad.normalized() * 375.0
            c_target = t6_inv @ Vector((w_pos.x, w_rad.y, w_rad.z))

        r_tumble = Euler((rng_w.uniform(0, 6.28), rng_w.uniform(0, 6.28), rng_w.uniform(0, 6.28)), "XYZ").to_matrix()
        for local_i in range(cnt):
            v_idx = start_idx + local_i
            v_con = con_verts_this[local_i]
            v_basis = basis_coords_all[v_idx]
            v_end = c_target + 0.015 * (r_tumble @ (v_con - c_con))
            # Relative shape key delta on top of Contracted=1.0
            kb_w.data[v_idx].co = v_basis + (v_end - v_con)

    bol_sh = obj_sheath.modifiers.new("Sheath_Clip", "BOOLEAN")
    bol_sh.operation = "DIFFERENCE"
    bol_sh.solver = "MANIFOLD"
    bol_sh.object = sheath_clipper

    # D. Projectile (Discrete-Ring Hcp Inner Tube + VgrG-PAAR Spike)
    proj_root = bpy.data.objects.new("T6SS_Projectile", None)
    proj_root.parent = t6_root
    proj_root.location = Vector((0.0, 0.0, 0.0))
    col_t6.objects.link(proj_root)

    N_HCP = 140
    N_AH = 12
    bm_hcp = bmesh.new()
    hcp_rings_meta = []  # (start_idx, count, c_ring, ring_coords)
    hcp_basis_all = []

    for ir in range(N_HCP):
        z0 = 52.0 + ir * 5.0
        z1 = z0 + 4.6
        zc = 0.5 * (z0 + z1)
        start_idx = len(hcp_basis_all)
        in_bot, in_top, out_bot, out_top = [], [], [], []
        ring_coords = []
        for ia in range(N_AH):
            a = 2.0 * math.pi * ia / N_AH
            ca, sa = math.cos(a), math.sin(a)
            pts4 = [
                Vector((2.0 * ca, 2.0 * sa, z0)),
                Vector((2.0 * ca, 2.0 * sa, z1)),
                Vector((4.5 * ca, 4.5 * sa, z0)),
                Vector((4.5 * ca, 4.5 * sa, z1)),
            ]
            vs = [bm_hcp.verts.new(pt) for pt in pts4]
            in_bot.append(vs[0])
            in_top.append(vs[1])
            out_bot.append(vs[2])
            out_top.append(vs[3])
            hcp_basis_all.extend(pts4)
            ring_coords.extend(pts4)

        for ia in range(N_AH):
            nia = (ia + 1) % N_AH
            bm_hcp.faces.new((out_bot[ia], out_bot[nia], out_top[nia], out_top[ia]))
            bm_hcp.faces.new((in_bot[ia], in_top[ia], in_top[nia], in_bot[nia]))
            bm_hcp.faces.new((in_bot[ia], in_bot[nia], out_bot[nia], out_bot[ia]))
            bm_hcp.faces.new((out_top[ia], out_top[nia], in_top[nia], in_top[ia]))

        hcp_rings_meta.append((start_idx, 4 * N_AH, Vector((0.0, 0.0, zc)), ring_coords))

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

    obj_hcp.shape_key_add(name="Basis", from_mix=False)
    obj_hcp.data.shape_keys.use_relative = True
    kb_hcp_dis = obj_hcp.shape_key_add(name="Dissociate_Hcp", from_mix=False)

    rng_h = random.Random(202)
    for start_idx, cnt, c_ring, ring_coords in hcp_rings_meta:
        ang_h = rng_h.uniform(0.0, 2.0 * math.pi)
        drift = Vector((math.cos(ang_h), math.sin(ang_h), 0.0)) * rng_h.uniform(20.0, 50.0) + Vector((0.0, 0.0, rng_h.uniform(-4.0, 4.0)))
        c_target = c_ring + drift
        r_tum = Euler((rng_h.uniform(0, 6.28), rng_h.uniform(0, 6.28), rng_h.uniform(0, 6.28)), "XYZ").to_matrix()
        for li in range(cnt):
            v_idx = start_idx + li
            kb_hcp_dis.data[v_idx].co = c_target + 0.02 * (r_tum @ (ring_coords[li] - c_ring))

    tube_clipper = build_box_cutter("T6SS_Tube_Clipper", ((-12.0, 12.0), (-12.0, 12.0), (0.0, 820.0)), proj_root)
    bol_hcp = obj_hcp.modifiers.new("Tube_Clip", "BOOLEAN")
    bol_hcp.operation = "DIFFERENCE"
    bol_hcp.solver = "MANIFOLD"
    bol_hcp.object = tube_clipper

    # VgrG-PAAR Spike (C3, 10 nm base width x 20.5 nm length, z in [31.5, 52.0])
    spike_profile = [
        (0.15, 31.5), (1.4, 34.0), (1.8, 36.0), (2.3, 41.0),
        (3.8, 46.5), (5.0, 49.0), (5.0, 52.0), (2.0, 52.0), (2.0, 46.0),
    ]
    mesh_spike = build_revolved_closed_mesh("T6SS_Spike_Mesh", spike_profile, 36, mat_spike, sym_fold=3, sym_amp=0.14, sym_r_thresh=1.5)
    obj_spike = bpy.data.objects.new("T6SS_Spike_VgrG_PAAR", mesh_spike)
    obj_spike.parent = proj_root
    col_t6.objects.link(obj_spike)

    # E. TssA Distal Coordinator Cap (26 nm OD x 8 nm H)
    tssa_profile = [(5.0, -4.0), (13.0, -4.0), (13.0, 4.0), (5.0, 4.0)]
    mesh_tssa = build_revolved_closed_mesh("T6SS_TssA_Mesh", tssa_profile, 48, mat_tssa, sym_fold=12, sym_amp=0.14, sym_r_thresh=6.0)
    obj_tssa = bpy.data.objects.new("T6SS_Cap_TssA", mesh_tssa)
    obj_tssa.parent = t6_root
    col_t6.objects.link(obj_tssa)

    # F. 8 ClpV AAA+ Hexameric Unfoldases Along the ENTIRE 350 nm Contracted Sheath
    clpv_profile = [(2.0, -4.5), (7.0, -4.5), (7.0, 4.5), (2.0, 4.5)]
    mesh_clpv = build_revolved_closed_mesh("T6SS_ClpV_Mesh", clpv_profile, 36, mat_clpv, sym_fold=6, sym_amp=0.12, sym_r_thresh=3.0)
    clpv_objs = []
    for i in range(1, 9):
        c_obj = bpy.data.objects.new(f"T6SS_ClpV_{i:02d}", mesh_clpv)
        c_obj.parent = t6_root
        c_obj.rotation_mode = "QUATERNION"
        col_t6.objects.link(c_obj)
        clpv_objs.append(c_obj)

    # 3. Keyframe Animation (Frames 1..241)
    # Sheath Clipper Z (assembly f=20..125 ONLY; stays at 755 after f=125 until f=234 reset)
    for f, zc in [(1, 50.0), (20, 50.0), (125, 755.0), (233, 755.0), (235, 50.0), (241, 50.0)]:
        sheath_clipper.location = Vector((0.0, 0.0, zc))
        sheath_clipper.keyframe_insert(data_path="location", frame=f)

    # Tube Clipper Z (assembly f=20..125 ONLY; resets at f=235 while hidden)
    for f, zc in [(1, 50.0), (20, 50.0), (125, 755.0), (233, 755.0), (235, 50.0), (241, 50.0)]:
        tube_clipper.location = Vector((0.0, 0.0, zc))
        tube_clipper.keyframe_insert(data_path="location", frame=f)

    # Disable clipping Booleans for f=126..235 so contracted sheath & whole-length monomer dispersal never clip
    for f, flag in [(1, True), (125, True), (126, False), (235, False), (236, True), (241, True)]:
        bol_sh.show_viewport = flag
        bol_sh.show_render = flag
        obj_sheath.keyframe_insert(data_path='modifiers["Sheath_Clip"].show_viewport', frame=f)
        obj_sheath.keyframe_insert(data_path='modifiers["Sheath_Clip"].show_render', frame=f)

        bol_hcp.show_viewport = flag
        bol_hcp.show_render = flag
        obj_hcp.keyframe_insert(data_path='modifiers["Tube_Clip"].show_viewport', frame=f)
        obj_hcp.keyframe_insert(data_path='modifiers["Tube_Clip"].show_render', frame=f)

    # Make Boolean visibility fcurves CONSTANT
    for target_obj in (obj_sheath, obj_hcp):
        if target_obj.animation_data and target_obj.animation_data.action:
            act = target_obj.animation_data.action
            fcurves = getattr(act, "fcurves", None)
            if fcurves is None and hasattr(act, "layers"):
                for layer in act.layers:
                    for strip in layer.strips:
                        if hasattr(strip, "channelbag"):
                            cb = strip.channelbag(target_obj.animation_data.action_slot)
                            if cb:
                                for fc in cb.fcurves:
                                    for kp in fc.keyframe_points:
                                        kp.interpolation = "CONSTANT"
            elif fcurves is not None:
                for fc in fcurves:
                    for kp in fc.keyframe_points:
                        kp.interpolation = "CONSTANT"

    # Contraction shape key (f=140 -> 143, resets at f=236 while clipped)
    for f, val in [(1, 0.0), (140, 0.0), (143, 1.0), (234, 1.0), (236, 0.0), (241, 0.0)]:
        kb_contracted.value = val
        kb_contracted.keyframe_insert(data_path="value", frame=f)

    # 4 Stratified Whole-Length Monomer Disassembly Waves
    wave_windows = [(162, 190), (170, 198), (178, 206), (186, 215)]
    for kb_w, (f_start, f_end) in zip(kb_waves, wave_windows):
        for f, val in [(1, 0.0), (f_start, 0.0), (f_end, 1.0), (234, 1.0), (236, 0.0), (241, 0.0)]:
            kb_w.value = val
            kb_w.keyframe_insert(data_path="value", frame=f)

    # Projectile: fires -350.0 nm at f=140..143, STRICTLY STATIONARY through f=224!
    for f, pz in [(1, 0.0), (140, 0.0), (143, -350.0), (224, -350.0), (228, 0.0), (241, 0.0)]:
        proj_root.location = Vector((0.0, 0.0, pz))
        proj_root.keyframe_insert(data_path="location", frame=f)

    # VgrG-PAAR spike scales down gently in place (f=204..222) after Hcp dissociates, resets at f=236..240
    for f, sc in [
        (1, (1.0, 1.0, 1.0)), (204, (1.0, 1.0, 1.0)), (222, (0.001, 0.001, 0.001)),
        (234, (0.001, 0.001, 0.001)), (239, (1.0, 1.0, 1.0)), (241, (1.0, 1.0, 1.0))
    ]:
        obj_spike.scale = Vector(sc)
        obj_spike.keyframe_insert(data_path="scale", frame=f)

    # Hcp radial in-place dissociation (f=198 -> 222) after sheath crumbles
    for f, val in [(1, 0.0), (198, 0.0), (222, 1.0), (234, 1.0), (236, 0.0), (241, 0.0)]:
        kb_hcp_dis.value = val
        kb_hcp_dis.keyframe_insert(data_path="value", frame=f)

    # TssA distal cap
    for f, loc, sc in [
        (1, (0.0, 0.0, 54.0), (1.0, 1.0, 1.0)),
        (20, (0.0, 0.0, 54.0), (1.0, 1.0, 1.0)),
        (125, (0.0, 0.0, 756.0), (1.0, 1.0, 1.0)),
        (140, (0.0, 0.0, 756.0), (1.0, 1.0, 1.0)),
        (155, (55.0, 25.0, 700.0), (0.85, 0.85, 0.85)),
        (168, (65.0, 35.0, 660.0), (0.001, 0.001, 0.001)),
        (234, (0.0, 0.0, 54.0), (0.001, 0.001, 0.001)),
        (239, (0.0, 0.0, 54.0), (1.0, 1.0, 1.0)),
        (241, (0.0, 0.0, 54.0), (1.0, 1.0, 1.0)),
    ]:
        obj_tssa.location = Vector(loc)
        obj_tssa.scale = Vector(sc)
        obj_tssa.keyframe_insert(data_path="location", frame=f)
        obj_tssa.keyframe_insert(data_path="scale", frame=f)

    for f, rot_z in [(1, 0.0), (20, 0.3), (125, 4.0 * math.pi), (140, 4.2 * math.pi), (234, 0.0), (241, 0.0)]:
        obj_tssa.rotation_euler = Euler((0.0, 0.0, rot_z), "XYZ")
        obj_tssa.keyframe_insert(data_path="rotation_euler", frame=f)

    # 8 ClpV Unfoldases across the ENTIRE 350 nm contracted sheath [52..402]
    z_docks = [75.0, 118.0, 160.0, 202.0, 244.0, 286.0, 328.0, 372.0]
    phi_list = [-1.5, -0.8, -2.1, -0.35, -1.75, -1.1, -2.25, -0.55]
    for i, c_obj in enumerate(clpv_objs):
        phi = phi_list[i]
        dir_rad = Vector((math.cos(phi), math.sin(phi), 0.0)).normalized()
        r_park = 68.0 + 5.5 * i
        z_park = 75.0 + 42.0 * i
        park_pos = dir_rad * r_park + Vector((0.0, 0.0, z_park))
        park_pos2 = dir_rad * (r_park + 8.0) + Vector((0.0, 0.0, z_park + 10.0))
        dock_pos = dir_rad * 20.5 + Vector((0.0, 0.0, z_docks[i]))

        q_dock = z_up.rotation_difference(-dir_rad)
        q_spin1 = q_dock @ Quaternion(z_up, 2.2)
        q_spin2 = q_dock @ Quaternion(z_up, 4.4)
        q_park = Quaternion((1.0, 0.3, 0.2), 0.65 * i) @ q_dock

        q_park.make_compatible(q_dock)
        q_spin1.make_compatible(q_dock)
        q_spin2.make_compatible(q_spin1)

        for f, pos, q in [
            (1, park_pos, q_park),
            (70, park_pos2, q_park),
            (143, park_pos, q_park),
            (160, dock_pos, q_dock),
            (184, dock_pos, q_spin1),
            (208, dock_pos, q_spin2),
            (228, park_pos, q_park),
            (241, park_pos, q_park),
        ]:
            c_obj.location = pos
            c_obj.rotation_quaternion = q
            c_obj.keyframe_insert(data_path="location", frame=f)
            c_obj.keyframe_insert(data_path="rotation_quaternion", frame=f)

    # 4. Quantitative Verification
    def eval_z_span(obj):
        dg = bpy.context.evaluated_depsgraph_get()
        ev = obj.evaluated_get(dg)
        m = ev.to_mesh()
        if len(m.vertices) == 0:
            ev.to_mesh_clear()
            return (0, 0.0, 0.0)
        zs = [(t6_inv @ (ev.matrix_world @ v.co)).z for v in m.vertices]
        n_v = len(m.vertices)
        ev.to_mesh_clear()
        return (n_v, round(min(zs), 2), round(max(zs), 2))


    proj_zs = {}
    for f_chk in (143, 165, 185, 200):
        scene.frame_set(f_chk)
        bpy.context.view_layer.update()
        proj_zs[f"f{f_chk}"] = round(proj_root.location.z, 3)

    sheath_spans = {}
    for f_chk in (155, 182, 202):
        scene.frame_set(f_chk)
        bpy.context.view_layer.update()
        sheath_spans[f"f{f_chk}"] = eval_z_span(obj_sheath)

    scene.camera = bpy.data.objects["Camera_T6SS_Action"]
    scene.frame_set(155)
    bpy.context.view_layer.update()

    result = {
        "sheath_protomers": N_RINGS * N_SUB,
        "hcp_rings": N_HCP,
        "clpv_count": len(clpv_objs),
        "projectile_z_at_f143_f165_f185_f200": proj_zs,
        "sheath_eval_span_f155_f182_f202": sheath_spans,
    }

def step433_curved_vibrio_polar_flagellum():
    import bpy
    import bmesh
    import math
    import random
    from mathutils import Vector, Matrix

    rng = random.Random(202605)

    col_t6 = bpy.data.collections["T6SS_Apparatus"]
    col_pool = bpy.data.collections["T6SS_Cytoplasmic_Pools"]
    col_env = bpy.data.collections["Cell_Envelope"]

    # --- Shared V. cholerae Spine & Corridor Guards ---
    L_ARC = 1420.0
    R_OM = 340.0
    R_CYTO = 306.0
    R_CURVE = L_ARC / math.radians(42.0)
    Z_OFFSET = 65.0
    Z_ARC_CENTER = Z_OFFSET - R_CURVE

    def spine_frame(s):
        th = s / R_CURVE
        c = Vector((R_CURVE * math.sin(th), 0.0, R_CURVE * (math.cos(th) - 1.0) + Z_OFFSET))
        T = Vector((math.cos(th), 0.0, -math.sin(th))).normalized()
        N = Vector((math.sin(th), 0.0, math.cos(th))).normalized()
        B_front = Vector((0.0, -1.0, 0.0))
        return c, T, N, B_front

    def closest_spine(pt):
        theta = math.atan2(pt.x, pt.z - Z_ARC_CENTER)
        s_raw = R_CURVE * theta
        s_cl = max(-L_ARC * 0.5, min(L_ARC * 0.5, s_raw))
        c, T, N, B_front = spine_frame(s_cl)
        return s_raw, s_cl, pt - c, c, T, N, B_front

    S_T6 = 80.0
    PSI_T6 = math.radians(-48.0)
    c_t6, T_t6, N_t6, B_t6 = spine_frame(S_T6)
    D_OUT_T6 = (math.cos(PSI_T6) * B_t6 + math.sin(PSI_T6) * N_t6).normalized()
    P_T6_OM = c_t6 + R_OM * D_OUT_T6
    U_T6_IN = -D_OUT_T6

    # Root matrix: local +Y = U_T6_IN, local +X = T_t6, local +Z = lx x ly
    lx = T_t6.normalized()
    ly = U_T6_IN.normalized()
    lz = lx.cross(ly).normalized()
    M_ROOT = Matrix.Translation(P_T6_OM) @ Matrix((
        (lx.x, ly.x, lz.x, 0.0),
        (lx.y, ly.y, lz.y, 0.0),
        (lx.z, ly.z, lz.z, 0.0),
        (0.0,  0.0,  0.0,  1.0),
    ))
    M_ROOT_INV = M_ROOT.inverted()

    t6_root = bpy.data.objects.new("T6SS_Root", None)
    t6_root.empty_display_type = 'PLAIN_AXES'
    t6_root.empty_display_size = 20.0
    t6_root.matrix_world = M_ROOT
    col_t6.objects.link(t6_root)

    PSI_MID_CUT = math.radians(39.0)
    D_MID_2D = Vector((math.cos(PSI_MID_CUT), math.sin(PSI_MID_CUT)))
    N_LIM1 = Vector((math.sin(math.radians(-22.0)), -math.cos(math.radians(-22.0))))
    N_LIM2 = Vector((-math.sin(math.radians(100.0)), math.cos(math.radians(100.0))))

    def dist_to_t6_corridor(pt):
        rel = pt - P_T6_OM
        t = rel.dot(U_T6_IN)
        if -40.0 <= t <= 660.0:
            return (rel - t * U_T6_IN).length
        return 999.0

    def inside_safe_cytoplasm(pt, margin_r=44.0, min_dist_t6=40.0, cut_margin=28.0):
        s_raw, _, vec, _, _, N, B_front = closest_spine(pt)
        if vec.length > (R_CYTO - margin_r):
            return False
        if abs(s_raw) < (525.0 + cut_margin):
            p2 = Vector((vec.dot(B_front), vec.dot(N))) - (-22.0 * D_MID_2D)
            if p2.dot(N_LIM1) < cut_margin and p2.dot(N_LIM2) < cut_margin:
                return False
        if dist_to_t6_corridor(pt) < min_dist_t6:
            return False
        return True

    def sample_cytoplasm_points(count, s_range=(-720.0, 720.0), margin_r=44.0, min_dist_t6=40.0):
        pts = []
        tries = 0
        while len(pts) < count and tries < count * 80:
            tries += 1
            s_raw = rng.uniform(s_range[0], s_range[1])
            s_cl = max(-L_ARC * 0.5, min(L_ARC * 0.5, s_raw))
            c, T, N, B_front = spine_frame(s_cl)
            if s_raw < -L_ARC * 0.5:
                c = c + (s_raw + L_ARC * 0.5) * T
            elif s_raw > L_ARC * 0.5:
                c = c + (s_raw - L_ARC * 0.5) * T
            psi = rng.uniform(0.0, 2.0 * math.pi)
            rad = (rng.uniform(0.05, 1.0) ** 0.5) * (R_CYTO - margin_r)
            pt = c + rad * (math.cos(psi) * B_front + math.sin(psi) * N)
            if inside_safe_cytoplasm(pt, margin_r=margin_r, min_dist_t6=min_dist_t6, cut_margin=28.0):
                pts.append(pt)
        return pts

    def make_pbr_mat(name, hex_rgb, roughness=0.35, metallic=0.0, subsurface=0.0, emission_strength=0.0, coat=0.0):
        mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        s_hex = hex_rgb.lstrip('#')
        r, g, b = [int(s_hex[i:i+2], 16) / 255.0 for i in (0, 2, 4)]
        def s2l(c): return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
        col = (s2l(r), s2l(g), s2l(b), 1.0)
        bsdf.inputs["Base Color"].default_value = col
        bsdf.inputs["Roughness"].default_value = roughness
        bsdf.inputs["Metallic"].default_value = metallic
        if "Subsurface Weight" in bsdf.inputs:
            bsdf.inputs["Subsurface Weight"].default_value = subsurface
        if "Coat Weight" in bsdf.inputs:
            bsdf.inputs["Coat Weight"].default_value = coat
        if "Emission Color" in bsdf.inputs and emission_strength > 0.0:
            bsdf.inputs["Emission Color"].default_value = col
            bsdf.inputs["Emission Strength"].default_value = emission_strength
        return mat

    def set_fcurve_const(obj, data_path=None):
        if not obj.animation_data or not obj.animation_data.action:
            return
        act = obj.animation_data.action
        for layer in act.layers:
            for strip in layer.strips:
                for cb in strip.channelbags:
                    for fc in cb.fcurves:
                        if data_path is None or fc.data_path == data_path:
                            for kp in fc.keyframe_points:
                                kp.interpolation = 'CONSTANT'

    def attach_pmc_meta(obj, protein, per_cell_str, scene_count, note=""):
        obj["pmc6565705_protein"] = protein
        obj["pmc6565705_copies_per_cell"] = per_cell_str
        obj["scene_complex_count"] = scene_count
        if note:
            obj["biophysical_note"] = note

    def smooth_step(t):
        t = max(0.0, min(1.0, t))
        return 0.5 - 0.5 * math.cos(math.pi * t)

    # Materials
    mat_tssjlm = make_pbr_mat("Mat_T6SS_TssJLM", "#E2E8F0", roughness=0.32, metallic=0.15, coat=0.1)
    mat_baseplate = make_pbr_mat("Mat_T6SS_Baseplate", "#D97706", roughness=0.38, subsurface=0.08)
    mat_vipab = make_pbr_mat("Mat_T6SS_Sheath_VipAB", "#2563EB", roughness=0.28, coat=0.15)
    mat_hcp = make_pbr_mat("Mat_T6SS_Hcp_Tube", "#06B6D4", roughness=0.28, coat=0.12)
    mat_spike = make_pbr_mat("Mat_T6SS_VgrG_Spike", "#EF4444", roughness=0.30, emission_strength=0.15)
    mat_tssa = make_pbr_mat("Mat_T6SS_Cap_TssA", "#84CC16", roughness=0.32, emission_strength=0.22)
    mat_clpv = make_pbr_mat("Mat_T6SS_ClpV_ATPase", "#F59E0B", roughness=0.25, metallic=0.15, emission_strength=0.35, coat=0.2)

    # --- Geometry Builders (Local Y = T6SS Firing Axis) ---
    def append_tssjlm_bm(bm, mat4=Matrix.Identity(4)):
        # 5-fold C5 trans-envelope chamber: y in [0, 34] nm, 20 nm OD
        for k in range(5):
            a = 2.0 * math.pi * k / 5.0
            px, pz = 7.8 * math.cos(a), 7.8 * math.sin(a)
            m = mat4 @ Matrix.Translation((px, 17.0, pz)) @ Matrix.Rotation(math.pi * 0.5, 4, 'X')
            bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=8, radius1=3.0, radius2=2.2, depth=34.0, matrix=m)
        # OM & IM collars
        for yy, r1 in ((3.5, 10.2), (31.0, 10.6)):
            m = mat4 @ Matrix.Translation((0.0, yy, 0.0)) @ Matrix.Rotation(math.pi * 0.5, 4, 'X')
            bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=16, radius1=r1, radius2=r1, depth=4.5, matrix=m)

    def append_baseplate_bm(bm, mat4=Matrix.Identity(4)):
        # 6-wedged TssEFGK baseplate at y in [34, 56] nm, 26 nm OD
        for k in range(6):
            a = math.pi / 6.0 + 2.0 * math.pi * k / 6.0
            px, pz = 9.5 * math.cos(a), 9.5 * math.sin(a)
            m = mat4 @ Matrix.Translation((px, 45.0, pz)) @ Matrix.Rotation(a, 4, 'Y')
            bmesh.ops.create_cube(bm, size=1.0, matrix=m @ Matrix.Diagonal((7.5, 22.0, 6.2, 1.0)))

    def append_spike_bm(bm, y_base=42.0, mat4=Matrix.Identity(4)):
        # VgrG trimeric spear + sharp PAAR tip (y = y_base .. y_base-26 toward exterior -Y)
        for k in range(3):
            a = 2.0 * math.pi * k / 3.0
            m = mat4 @ Matrix.Translation((3.8 * math.cos(a), y_base - 6.0, 3.8 * math.sin(a))) @ Matrix.Rotation(-math.pi * 0.5, 4, 'X')
            bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=8, radius1=4.2, radius2=1.8, depth=14.0, matrix=m)
        m_tip = mat4 @ Matrix.Translation((0.0, y_base - 19.0, 0.0)) @ Matrix.Rotation(-math.pi * 0.5, 4, 'X')
        bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=10, radius1=3.2, radius2=0.9, depth=14.0, matrix=m_tip)

    def append_vipab_heterodimer(bm, center, rot3):
        # 16-vert bilobed VipA+VipB heterodimer: 7.6 nm long (X), 4.0 nm tall (Y), 3.2 nm thick (Z)
        # 4 cross-sectional square diamond rings along X: x = (-3.8, -1.3, +1.3, +3.8)
        v_start = len(bm.verts)
        profile_specs = [
            (-3.8, 1.7, 1.4),
            (-1.4, 2.1, 1.7),
            ( 1.4, 2.0, 1.6),
            ( 3.8, 1.6, 1.3),
        ]
        rings = []
        for xx, ay, az in profile_specs:
            pts_local = [Vector((xx, ay, 0.0)), Vector((xx, 0.0, az)), Vector((xx, -ay, 0.0)), Vector((xx, 0.0, -az))]
            rings.append([bm.verts.new(center + (rot3 @ p)) for p in pts_local])
        bm.faces.new(rings[0][::-1])
        for i in range(3):
            ra, rb = rings[i], rings[i + 1]
            for k in range(4):
                k1 = (k + 1) % 4
                bm.faces.new((ra[k], ra[k1], rb[k1], rb[k]))
        bm.faces.new(rings[-1])
        return v_start, 16

    def append_hcp_hexamer(bm, center, rot3):
        # 24-vert hollow hexagonal ring (17.0 nm OD, 5.0 nm ID, 4.0 nm axial Y)
        v_start = len(bm.verts)
        rings = []
        for yy, rad in ((-1.9, 8.5), (1.9, 8.5), (1.9, 2.6), (-1.9, 2.6)):
            ring = []
            for k in range(6):
                a = 2.0 * math.pi * k / 6.0
                ring.append(bm.verts.new(center + (rot3 @ Vector((rad * math.cos(a), yy, rad * math.sin(a))))))
            rings.append(ring)
        for i in range(4):
            ra, rb = rings[i], rings[(i + 1) % 4]
            for k in range(6):
                k1 = (k + 1) % 6
                bm.faces.new((ra[k], rb[k], rb[k1], ra[k1]))
        return v_start, 24

    def append_clpv_hexamer(bm, center, rot3):
        # 36-vert 6-lobed AAA+ hexameric ring (14.5 nm OD, 4.0 nm pore, 9.0 nm tall along Y)
        v_start = len(bm.verts)
        rings = []
        for yy, r_o, r_i in ((-4.5, 6.2, 2.0), (0.0, 7.25, 1.9), (4.5, 6.2, 2.0)):
            r_out = []
            r_in = []
            for k in range(6):
                a = 2.0 * math.pi * k / 6.0
                r_out.append(bm.verts.new(center + (rot3 @ Vector((r_o * math.cos(a), yy, r_o * math.sin(a))))))
                r_in.append(bm.verts.new(center + (rot3 @ Vector((r_i * math.cos(a), yy, r_i * math.sin(a))))))
            rings.append((r_out, r_in))
        # Outer wall & inner lumen
        for i in range(2):
            oa, ia = rings[i]
            ob, ib = rings[i + 1]
            for k in range(6):
                k1 = (k + 1) % 6
                bm.faces.new((oa[k], ob[k], ob[k1], oa[k1]))
                bm.faces.new((ia[k1], ib[k1], ib[k], ia[k]))
        # Bottom and top faces
        o0, i0 = rings[0]
        o2, i2 = rings[2]
        for k in range(6):
            k1 = (k + 1) % 6
            bm.faces.new((i0[k], o0[k], o0[k1], i0[k1]))
            bm.faces.new((o2[k], i2[k], i2[k1], o2[k1]))
        return v_start, 36

    def make_tssa_mesh(name):
        # 28 nm OD 12-pointed star dodecamer cap with central lumen (12 spokes + hub ring)
        bm = bmesh.new()
        # Central ring
        for yy, r1, r2 in ((0.0, 8.2, 8.2),):
            m = Matrix.Rotation(math.pi * 0.5, 4, 'X')
            bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=24, radius1=8.5, radius2=8.5, depth=4.5, matrix=m)
        for k in range(12):
            a = 2.0 * math.pi * k / 12.0
            m = Matrix.Rotation(a, 4, 'Y') @ Matrix.Translation((10.2, 0.0, 0.0)) @ Matrix.Diagonal((7.5, 3.8, 3.2, 1.0))
            bmesh.ops.create_cube(bm, size=1.0, matrix=m)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        for f in bm.faces:
            f.smooth = True
        mesh = bpy.data.meshes.new(name + "_Mesh")
        bm.to_mesh(mesh)
        bm.free()
        return mesh

    # --- 5A. Hero Membrane Complex + Baseplate & 12 Additional Envelope TssJLM Complexes ---
    bm_hero_mc = bmesh.new()
    append_tssjlm_bm(bm_hero_mc)
    bmesh.ops.recalc_face_normals(bm_hero_mc, faces=bm_hero_mc.faces)
    m_mc = bpy.data.meshes.new("T6SS_Membrane_TssJLM_Mesh")
    bm_hero_mc.to_mesh(m_mc); bm_hero_mc.free()
    obj_mc = bpy.data.objects.new("T6SS_Membrane_TssJLM", m_mc)
    obj_mc.data.materials.append(mat_tssjlm)
    col_t6.objects.link(obj_mc); obj_mc.parent = t6_root
    attach_pmc_meta(obj_mc, "TssJ/TssL/TssM", "1,000-2,000 monomers/cell (~100-130 complexes)", 13)

    bm_hero_bp = bmesh.new()
    append_baseplate_bm(bm_hero_bp)
    bmesh.ops.recalc_face_normals(bm_hero_bp, faces=bm_hero_bp.faces)
    m_bp = bpy.data.meshes.new("T6SS_Baseplate_TssEFGK_Mesh")
    bm_hero_bp.to_mesh(m_bp); bm_hero_bp.free()
    obj_bp = bpy.data.objects.new("T6SS_Baseplate_TssEFGK", m_bp)
    obj_bp.data.materials.append(mat_baseplate)
    col_t6.objects.link(obj_bp); obj_bp.parent = t6_root
    attach_pmc_meta(obj_bp, "TssE/TssF/TssG/TssK", "10^2-10^3 copies/cell (TssE labile bottleneck)", 4)

    # 12 Additional TssJLM complexes distributed around curved envelope (4 right near cutaway edges!)
    env_sites = [
        (-430.0, math.radians(-30.0), True),
        (-260.0, math.radians(107.0), False),
        (-110.0, math.radians(-31.0), True),
        ( 280.0, math.radians(108.0), False),
        ( 440.0, math.radians(-30.0), True),
        (-590.0, math.radians(35.0),  False),
        ( 605.0, math.radians(25.0),  False),
        (-350.0, math.radians(-95.0), False),
        (-80.0,  math.radians(-125.0),False),
        ( 190.0, math.radians(-110.0),False),
        ( 390.0, math.radians(165.0), False),
        (-490.0, math.radians(150.0), False),
    ]
    bm_env_mcs = bmesh.new()
    bm_env_bps = bmesh.new()
    for s_val, psi_val, has_bp in env_sites:
        cs, Ts, Ns, Bs = spine_frame(s_val)
        d_out = (math.cos(psi_val) * Bs + math.sin(psi_val) * Ns).normalized()
        p_site = cs + R_OM * d_out
        loc_y = (-d_out).normalized()
        loc_x = Ts.normalized()
        loc_z = loc_x.cross(loc_y).normalized()
        msite = Matrix.Translation(p_site) @ Matrix((
            (loc_x.x, loc_y.x, loc_z.x, 0.0),
            (loc_x.y, loc_y.y, loc_z.y, 0.0),
            (loc_x.z, loc_y.z, loc_z.z, 0.0),
            (0.0,     0.0,     0.0,     1.0),
        ))
        append_tssjlm_bm(bm_env_mcs, msite)
        if has_bp:
            append_baseplate_bm(bm_env_bps, msite)

    bmesh.ops.recalc_face_normals(bm_env_mcs, faces=bm_env_mcs.faces)
    m_emcs = bpy.data.meshes.new("Envelope_TssJLM_Complexes_Mesh")
    bm_env_mcs.to_mesh(m_emcs); bm_env_mcs.free()
    o_emcs = bpy.data.objects.new("Envelope_TssJLM_Complexes", m_emcs)
    o_emcs.data.materials.append(mat_tssjlm)
    col_t6.objects.link(o_emcs)
    attach_pmc_meta(o_emcs, "TssJLM membrane anchors (dormant/pre-assembled)", "1,000-2,000 monomers/cell", 12)

    bmesh.ops.recalc_face_normals(bm_env_bps, faces=bm_env_bps.faces)
    m_ebps = bpy.data.meshes.new("Envelope_Docked_Baseplates_Mesh")
    bm_env_bps.to_mesh(m_ebps); bm_env_bps.free()
    o_ebps = bpy.data.objects.new("Envelope_Docked_Baseplates", m_ebps)
    o_ebps.data.materials.append(mat_baseplate)
    col_t6.objects.link(o_ebps)

    # --- 5B. Closed-Loop Non-Degradative T6SS_Sheath_VipAB (132 rings x 6 = 792 heterodimers) ---
    N_RINGS = 132
    N_BANDS = 10
    N_WAVES = 3

    def ring_band(r):
        return min(N_BANDS - 1, (r * N_BANDS) // N_RINGS)

    def protomer_wave(r, s):
        return (r + 2 * s) % N_WAVES

    vipab_pool_world = sample_cytoplasm_points(N_RINGS * 6, s_range=(-440.0, 500.0), margin_r=46.0, min_dist_t6=44.0)
    bm_sheath = bmesh.new()
    proto_meta = []  # (b, w, v_start, nv, v_ext_coords, v_con_coords, v_pool_coords, wig_vecs)

    # Precompute unit-template coords for fast rotation without repeated bmesh ops
    unit_pts = [
        Vector((-3.8, 1.7, 0.0)), Vector((-3.8, 0.0, 1.4)), Vector((-3.8, -1.7, 0.0)), Vector((-3.8, 0.0, -1.4)),
        Vector((-1.4, 2.1, 0.0)), Vector((-1.4, 0.0, 1.7)), Vector((-1.4, -2.1, 0.0)), Vector((-1.4, 0.0, -1.7)),
        Vector(( 1.4, 2.0, 0.0)), Vector(( 1.4, 0.0, 1.6)), Vector(( 1.4, -2.0, 0.0)), Vector(( 1.4, 0.0, -1.6)),
        Vector(( 3.8, 1.6, 0.0)), Vector(( 3.8, 0.0, 1.3)), Vector(( 3.8, -1.6, 0.0)), Vector(( 3.8, 0.0, -1.3)),
    ]

    for r in range(N_RINGS):
        b = ring_band(r)
        y_ext = 56.0 + (r + 0.5) * 4.20   # 56.0 .. 610.4 nm (554.4 nm extended)
        y_con = 56.0 + (r + 0.5) * 2.18   # 56.0 .. 343.8 nm (287.8 nm contracted)
        R_ext = 10.6
        R_con = 14.3                      # +2.2 nm half-thickness -> 33.0 nm OD!
        for s in range(6):
            p_idx = 6 * r + s
            w = protomer_wave(r, s)
            phi_ext = math.radians(s * 60.0 + r * 29.4)
            # Contracted azimuth unwrapped modulo 60 deg to stay within +-30 deg of phi_ext!
            phi_target = math.radians(20.0 * r)
            delta_phi = (phi_target - phi_ext + math.pi / 6.0) % (math.pi / 3.0) - math.pi / 6.0
            phi_con = phi_ext + delta_phi

            def make_cyl_rot(phi, helix_pitch_deg=26.0, flare_deg=0.0):
                r_dir = Vector((math.cos(phi), 0.0, math.sin(phi))).normalized()
                t_dir = Vector((-math.sin(phi), 0.0, math.cos(phi))).normalized()
                y_dir = Vector((0.0, 1.0, 0.0))
                base_m = Matrix(((t_dir.x, y_dir.x, r_dir.x), (t_dir.y, y_dir.y, r_dir.y), (t_dir.z, y_dir.z, r_dir.z)))
                return base_m @ Matrix.Rotation(math.radians(helix_pitch_deg), 3, 'Z') @ Matrix.Rotation(math.radians(flare_deg), 3, 'X')

            Rmat_ext = make_cyl_rot(phi_ext, helix_pitch_deg=26.0, flare_deg=0.0)
            c_ext = Vector((R_ext * math.cos(phi_ext), y_ext, R_ext * math.sin(phi_ext)))

            Rmat_con = make_cyl_rot(phi_con, helix_pitch_deg=32.0, flare_deg=24.0)
            c_con = Vector((R_con * math.cos(phi_con), y_con, R_con * math.sin(phi_con)))

            c_pool = M_ROOT_INV @ vipab_pool_world[p_idx]
            # Constrained random orientation <= 28 deg from Rmat_ext so linear flight stays >= 90% size!
            rand_ax = Vector((rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1))).normalized()
            Rmat_pool = Rmat_ext @ Matrix.Rotation(rng.uniform(-0.48, 0.48), 3, rand_ax)

            v0, nv = append_vipab_heterodimer(bm_sheath, c_ext, Rmat_ext)
            ext_coords = [c_ext + (Rmat_ext @ pt) for pt in unit_pts]
            con_coords = [c_con + (Rmat_con @ pt) for pt in unit_pts]
            pool_coords = [c_pool + (Rmat_pool @ pt) for pt in unit_pts]
            wig_vecs = [Vector((rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1))).normalized() * 11.5 for _ in range(3)]
            proto_meta.append((b, w, v0, nv, ext_coords, con_coords, pool_coords, wig_vecs))

    bmesh.ops.recalc_face_normals(bm_sheath, faces=bm_sheath.faces)
    for f in bm_sheath.faces:
        f.smooth = True
    m_sheath = bpy.data.meshes.new("T6SS_Sheath_VipAB_Mesh")
    bm_sheath.to_mesh(m_sheath); bm_sheath.free()

    obj_sheath = bpy.data.objects.new("T6SS_Sheath_VipAB", m_sheath)
    obj_sheath.data.materials.append(mat_vipab)
    col_t6.objects.link(obj_sheath); obj_sheath.parent = t6_root
    attach_pmc_meta(
        obj_sheath, "VipA/VipB (TssB/TssC)",
        "~25,000 VipA / ~15,500 VipB copies/cell (PMC6565705)",
        792, "Closed-loop non-degradative: 100% monomer size across assembly, firing & whole-length ClpV disassembly"
    )

    # Shape Keys on T6SS_Sheath_VipAB (Basis + 30 Con + 30 Pool + 30 Wig = 91 keys)
    obj_sheath.shape_key_add(name="Basis", from_mix=False)
    obj_sheath.data.shape_keys.use_relative = True
    con_keys = {}
    pool_keys = {}
    wig_keys = {}

    for b in range(N_BANDS):
        for w in range(N_WAVES):
            k_c = obj_sheath.shape_key_add(name=f"Con_{b}_{w}", from_mix=False)
            k_c.slider_min = 0.0; k_c.slider_max = 1.0
            con_keys[(b, w)] = k_c
            k_p = obj_sheath.shape_key_add(name=f"Pool_{b}_{w}", from_mix=False)
            k_p.slider_min = 0.0; k_p.slider_max = 1.0
            pool_keys[(b, w)] = k_p
        for m_idx in range(3):
            k_w = obj_sheath.shape_key_add(name=f"Wig{m_idx+1}_{b}", from_mix=False)
            k_w.slider_min = -1.5; k_w.slider_max = 1.5
            wig_keys[(b, m_idx)] = k_w

    for b, w, v0, nv, ext_c, con_c, pool_c, wvecs in proto_meta:
        kc = con_keys[(b, w)].data
        kp = pool_keys[(b, w)].data
        kws = [wig_keys[(b, m_idx)].data for m_idx in range(3)]
        for local_i in range(nv):
            vi = v0 + local_i
            kc[vi].co = con_c[local_i]
            kp[vi].co = pool_c[local_i]
            for m_idx in range(3):
                kws[m_idx][vi].co = ext_c[local_i] + wvecs[m_idx]

    # Keyframe Closed-Loop Schedule across f = 0..240 (step=2 + critical firing frames)
    eval_frames = sorted(set(list(range(0, 241, 2)) + [18, 130, 142, 143, 144, 145, 164, 216, 218]))
    wig_freqs = [2, 3, 5]
    wig_phases = [0.1, 1.9, 3.3]

    for f in eval_frames:
        # Contraction factor c_global: 0->1 over f=142..145, held through f=164
        if f <= 142:
            c_glob = 0.0
        elif f < 145:
            c_glob = smooth_step((f - 142.0) / 3.0)
        else:
            c_glob = 1.0

        # Wave disassembly ramp u_w: whole sheath at once, staggered waves w=0,1,2 over f=164..216
        u_waves = []
        for w in range(N_WAVES):
            w0 = 164.0 + w * 9.0
            w1 = 194.0 + w * 11.0  # w=0:164..194, w=1:173..205, w=2:182..216
            if f <= w0:
                u_waves.append(0.0)
            elif f >= w1:
                u_waves.append(1.0)
            else:
                u_waves.append(smooth_step((f - w0) / (w1 - w0)))

        for b in range(N_BANDS):
            t_a0 = 18.0 + b * 10.4
            t_a1 = t_a0 + 16.0  # b=9 finishes at 111.6 + 16 = 127.6 <= 130!
            if f <= t_a0:
                p_asm = 1.0
            elif f < t_a1:
                p_asm = 1.0 - smooth_step((f - t_a0) / (t_a1 - t_a0))
            else:
                p_asm = 0.0

            # Wiggle envelope: active in pool (p_asm), off when polymerized, returns over f=182..216!
            if f <= t_a0:
                env_w = 1.0
            elif f < t_a1:
                env_w = p_asm
            elif f < 182.0:
                env_w = 0.0
            elif f < 216.0:
                env_w = smooth_step((f - 182.0) / 34.0)
            else:
                env_w = 1.0

            for m_idx in range(3):
                kbw = wig_keys[(b, m_idx)]
                kbw.value = env_w * math.sin(2.0 * math.pi * wig_freqs[m_idx] * (f / 240.0) + wig_phases[m_idx])
                kbw.keyframe_insert(data_path="value", frame=f)

            for w in range(N_WAVES):
                if f < 142:
                    val_c = 0.0
                    val_p = p_asm
                elif f < 164:
                    val_c = c_glob
                    val_p = 0.0
                elif f < 216:
                    u = u_waves[w]
                    # EXACT MASS-CONSERVING LINEAR IDENTITY: Con + Pool == 1.0 -> (1-u)*v_con + u*v_pool!
                    val_c = 1.0 - u
                    val_p = u
                else:
                    val_c = 0.0
                    val_p = 1.0
                con_keys[(b, w)].value = val_c
                pool_keys[(b, w)].value = val_p
                con_keys[(b, w)].keyframe_insert(data_path="value", frame=f)
                pool_keys[(b, w)].keyframe_insert(data_path="value", frame=f)

    # --- 5C. Hcp Inner Tube + VgrG-PAAR Spike + Stationary Post-Firing Stroke + Shedding ---
    proj_pivot = bpy.data.objects.new("T6SS_Projectile_Assembly", None)
    proj_pivot.empty_display_type = 'PLAIN_AXES'
    proj_pivot.empty_display_size = 12.0
    col_t6.objects.link(proj_pivot); proj_pivot.parent = t6_root

    hcp_pool_world = sample_cytoplasm_points(N_RINGS, s_range=(-460.0, 500.0), margin_r=46.0, min_dist_t6=44.0)
    bm_hcp = bmesh.new()
    hcp_meta = []
    hcp_unit = []
    for yy, rad in ((-1.9, 8.5), (1.9, 8.5), (1.9, 2.6), (-1.9, 2.6)):
        for k in range(6):
            a = 2.0 * math.pi * k / 6.0
            hcp_unit.append(Vector((rad * math.cos(a), yy, rad * math.sin(a))))

    for r in range(N_RINGS):
        b = ring_band(r)
        y_ring = 56.0 + (r + 0.5) * 4.20
        rot_ring = Matrix.Rotation(r * 0.25, 3, 'Y')
        c_ext = Vector((0.0, y_ring, 0.0))
        c_pool = M_ROOT_INV @ hcp_pool_world[r]
        ax = Vector((rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1))).normalized()
        rot_pool = Matrix.Rotation(rng.uniform(-0.45, 0.45), 3, ax)
        v0, nv = append_hcp_hexamer(bm_hcp, c_ext, rot_ring)
        hcp_meta.append((
            b, v0, nv,
            [c_ext + (rot_ring @ p) for p in hcp_unit],
            [c_pool + (rot_pool @ p) for p in hcp_unit],
            [Vector((rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1))).normalized() * 11.5 for _ in range(3)],
        ))

    bmesh.ops.recalc_face_normals(bm_hcp, faces=bm_hcp.faces)
    m_hcp = bpy.data.meshes.new("T6SS_Hcp_Inner_Tube_Mesh")
    bm_hcp.to_mesh(m_hcp); bm_hcp.free()
    obj_hcp = bpy.data.objects.new("T6SS_Hcp_Inner_Tube", m_hcp)
    obj_hcp.data.materials.append(mat_hcp)
    col_t6.objects.link(obj_hcp); obj_hcp.parent = proj_pivot
    attach_pmc_meta(obj_hcp, "Hcp (TssD)", "~10^4 (tens of thousands) copies/cell (PMC6565705)", 132)

    obj_hcp.shape_key_add(name="Basis", from_mix=False)
    obj_hcp.data.shape_keys.use_relative = True
    hcp_pool_keys = {}
    hcp_wig_keys = {}
    for b in range(N_BANDS):
        kp = obj_hcp.shape_key_add(name=f"Pool_{b}", from_mix=False)
        kp.slider_min = 0.0; kp.slider_max = 1.0
        hcp_pool_keys[b] = kp
        for m_idx in range(3):
            kw = obj_hcp.shape_key_add(name=f"Wig{m_idx+1}_{b}", from_mix=False)
            kw.slider_min = -1.5; kw.slider_max = 1.5
            hcp_wig_keys[(b, m_idx)] = kw

    for b, v0, nv, ext_c, pool_c, wvecs in hcp_meta:
        kp = hcp_pool_keys[b].data
        kws = [hcp_wig_keys[(b, m_idx)].data for m_idx in range(3)]
        for li in range(nv):
            vi = v0 + li
            kp[vi].co = pool_c[li]
            for m_idx in range(3):
                kws[m_idx][vi].co = ext_c[li] + wvecs[m_idx]

    for f in eval_frames:
        for b in range(N_BANDS):
            t_a0 = 18.0 + b * 10.4
            t_a1 = t_a0 + 16.0
            if f <= t_a0:
                p_val = 1.0
            elif f < t_a1:
                p_val = 1.0 - smooth_step((f - t_a0) / (t_a1 - t_a0))
            elif f < 219:
                p_val = 0.0
            else:
                p_val = 1.0
            hcp_pool_keys[b].value = p_val
            hcp_pool_keys[b].keyframe_insert(data_path="value", frame=f)

            env = p_val
            for m_idx in range(3):
                kw = hcp_wig_keys[(b, m_idx)]
                kw.value = env * math.sin(2.0 * math.pi * wig_freqs[m_idx] * (f / 240.0) + wig_phases[m_idx])
                kw.keyframe_insert(data_path="value", frame=f)

    # T6SS_Spike_VgrG_PAAR (inside baseplate y=56, shoots -266.6 nm, stationary 145..218!)
    bm_sp = bmesh.new()
    append_spike_bm(bm_sp, y_base=60.0)
    bmesh.ops.recalc_face_normals(bm_sp, faces=bm_sp.faces)
    m_sp = bpy.data.meshes.new("T6SS_Spike_VgrG_PAAR_Mesh")
    bm_sp.to_mesh(m_sp); bm_sp.free()
    obj_sp = bpy.data.objects.new("T6SS_Spike_VgrG_PAAR", m_sp)
    obj_sp.data.materials.append(mat_spike)
    col_t6.objects.link(obj_sp); obj_sp.parent = proj_pivot
    attach_pmc_meta(obj_sp, "VgrG1/2/3 + PAAR", "Low 10^2 copies/cell (limiting initiation bottleneck)", 1)

    # Projectile axial motion (ROCK-STEADY at y=-266.6 from f=145 to f=218!)
    STROKE = -266.6
    for f, y_loc in [(0, 0.0), (142, 0.0), (145, STROKE), (218, STROKE)]:
        proj_pivot.location = (0.0, y_loc, 0.0)
        proj_pivot.keyframe_insert(data_path="location", frame=f)
    # Reset via CONSTANT at f=219 for next assembly pool
    proj_pivot.location = (0.0, STROKE, 0.0); proj_pivot.keyframe_insert(data_path="location", frame=218)
    proj_pivot.location = (0.0, 0.0, 0.0); proj_pivot.keyframe_insert(data_path="location", frame=219)
    proj_pivot.location = (0.0, 0.0, 0.0); proj_pivot.keyframe_insert(data_path="location", frame=240)
    if proj_pivot.animation_data and proj_pivot.animation_data.action:
        for layer in proj_pivot.animation_data.action.layers:
            for strip in layer.strips:
                for cb in strip.channelbags:
                    for fc in cb.fcurves:
                        for kp in fc.keyframe_points:
                            if round(kp.co.x) == 218:
                                kp.interpolation = 'CONSTANT'

    # Spike primes from cytoplasmic pool during f=219..240? Actually let Spike smoothly load 1..14, wait 14..142, fire 142..218, reload from cytoplasm 220..240
    sp_pool_local = Vector((58.0, 145.0, 22.0))
    obj_sp.location = sp_pool_local; obj_sp.keyframe_insert(data_path="location", frame=0)
    obj_sp.location = Vector((0, 0, 0)); obj_sp.keyframe_insert(data_path="location", frame=14)
    obj_sp.location = Vector((0, 0, 0)); obj_sp.keyframe_insert(data_path="location", frame=218)
    obj_sp.location = Vector((120.0, 210.0, 35.0)); obj_sp.keyframe_insert(data_path="location", frame=219)
    obj_sp.location = sp_pool_local; obj_sp.keyframe_insert(data_path="location", frame=240)
    set_fcurve_const(obj_sp)  # wait: only frame 218 should be CONSTANT, make 0..14 smooth & 219..240 smooth!
    for layer in obj_sp.animation_data.action.layers:
        for strip in layer.strips:
            for cb in strip.channelbags:
                for fc in cb.fcurves:
                    for kp in fc.keyframe_points:
                        kp.interpolation = 'CONSTANT' if round(kp.co.x) == 218 else 'BEZIER'

    # T6SS_Fired_Shed_Spear: detaches cleanly at f=219 (y=-266.6 -> extracellular drift -720 nm across f=219..239)
    bm_shed = bmesh.new()
    for r in range(64):  # distal ~268 nm Hcp rings matching exposed segment at f=218
        y_ring = 56.0 + (r + 0.5) * 4.20
        append_hcp_hexamer(bm_shed, Vector((0.0, y_ring, 0.0)), Matrix.Rotation(r * 0.25, 3, 'Y'))
    append_spike_bm(bm_shed, y_base=60.0)
    bmesh.ops.recalc_face_normals(bm_shed, faces=bm_shed.faces)
    m_shed = bpy.data.meshes.new("T6SS_Fired_Shed_Spear_Mesh")
    bm_shed.to_mesh(m_shed); bm_shed.free()
    obj_shed = bpy.data.objects.new("T6SS_Fired_Shed_Spear", m_shed)
    obj_shed.data.materials.append(mat_hcp)
    col_t6.objects.link(obj_shed); obj_shed.parent = t6_root

    obj_shed.location = (0.0, STROKE, 0.0); obj_shed.scale = (0.0001, 0.0001, 0.0001)
    obj_shed.keyframe_insert(data_path="location", frame=0); obj_shed.keyframe_insert(data_path="scale", frame=0)
    obj_shed.keyframe_insert(data_path="location", frame=218); obj_shed.keyframe_insert(data_path="scale", frame=218)
    obj_shed.location = (0.0, STROKE, 0.0); obj_shed.scale = (1.0, 1.0, 1.0)
    obj_shed.keyframe_insert(data_path="location", frame=219); obj_shed.keyframe_insert(data_path="scale", frame=219)
    obj_shed.location = (0.0, -720.0, 0.0); obj_shed.scale = (1.0, 1.0, 1.0)
    obj_shed.keyframe_insert(data_path="location", frame=237); obj_shed.keyframe_insert(data_path="scale", frame=237)
    obj_shed.location = (0.0, -780.0, 0.0); obj_shed.scale = (0.0001, 0.0001, 0.0001)
    obj_shed.keyframe_insert(data_path="location", frame=239); obj_shed.keyframe_insert(data_path="scale", frame=239)
    obj_shed.keyframe_insert(data_path="location", frame=240); obj_shed.keyframe_insert(data_path="scale", frame=240)
    for layer in obj_shed.animation_data.action.layers:
        for strip in layer.strips:
            for cb in strip.channelbags:
                for fc in cb.fcurves:
                    for kp in fc.keyframe_points:
                        if round(kp.co.x) == 218:
                            kp.interpolation = 'CONSTANT'

    # --- 5D. Non-Degradative TssA Cap (scale ALWAYS 1.0!) ---
    obj_tssa = bpy.data.objects.new("T6SS_Cap_TssA", make_tssa_mesh("T6SS_Cap_TssA"))
    obj_tssa.data.materials.append(mat_tssa)
    col_t6.objects.link(obj_tssa); obj_tssa.parent = t6_root
    attach_pmc_meta(obj_tssa, "TssA", "10^2-10^3 copies/cell (~few dodecamers)", 1, "NEVER shrinks; diffuses back to pool after firing")

    tssa_pool_pos = Vector((-95.0, 165.0, 28.0))
    tssa_keyframes = [
        (0,   tssa_pool_pos, (0.2, 0.0, 0.1)),
        (8,   Vector((-75.0, 130.0, 20.0)), (0.3, 0.5, 0.0)),
        (18,  Vector((0.0, 58.0, 0.0)), (0.0, 1.2, 0.0)),
        (130, Vector((0.0, 614.0, 0.0)), (0.0, 9.5, 0.0)),
        (142, Vector((0.0, 614.0, 0.0)), (0.0, 10.0, 0.0)),
        (158, Vector((-65.0, 490.0, 35.0)), (0.5, 11.2, -0.3)),
        (195, Vector((-115.0, 310.0, 15.0)), (0.1, 12.1, 0.2)),
        (225, Vector((-100.0, 195.0, 35.0)), (-0.1, 12.4, 0.0)),
        (240, tssa_pool_pos, (0.2, 2.0 * math.pi * 2.0, 0.1)),
    ]
    for f, pos, rot in tssa_keyframes:
        # Subtle Brownian wiggle superimposed when undocked!
        if f not in (18, 130, 142):
            w_off = Vector((7.0 * math.sin(f * 0.25), 7.0 * math.cos(f * 0.21), 6.0 * math.sin(f * 0.31))) if 0 < f < 240 else Vector((0, 0, 0))
        else:
            w_off = Vector((0, 0, 0))
        obj_tssa.location = pos + w_off
        obj_tssa.rotation_euler = rot
        obj_tssa.scale = (1.0, 1.0, 1.0)
        obj_tssa.keyframe_insert(data_path="location", frame=f)
        obj_tssa.keyframe_insert(data_path="rotation_euler", frame=f)
        obj_tssa.keyframe_insert(data_path="scale", frame=f)

    # --- 5E. 12 Active ClpV Hexamers (scale ALWAYS 1.0! Whole-length binding!) ---
    bm_clpv_proto = bmesh.new()
    append_clpv_hexamer(bm_clpv_proto, Vector((0, 0, 0)), Matrix.Identity(3))
    bmesh.ops.recalc_face_normals(bm_clpv_proto, faces=bm_clpv_proto.faces)
    for f in bm_clpv_proto.faces:
        f.smooth = True
    m_clpv_single = bpy.data.meshes.new("ClpV_Hexamer_Unit_Mesh")
    bm_clpv_proto.to_mesh(m_clpv_single); bm_clpv_proto.free()

    active_clpv_pools = sample_cytoplasm_points(12, s_range=(-260.0, 420.0), margin_r=52.0, min_dist_t6=75.0)
    # Prefer points closer to the T6SS zone (75..260 nm distance from corridor)
    active_clpv_local = []
    for i in range(12):
        ang = 2.0 * math.pi * i / 12.0 + rng.uniform(-0.2, 0.2)
        y_try = 75.0 + i * 24.0 + rng.uniform(-15.0, 15.0)
        rad_try = rng.uniform(80.0, 210.0)
        cand_local = Vector((rad_try * math.cos(ang), y_try, rad_try * math.sin(ang)))
        cand_world = M_ROOT @ cand_local
        if inside_safe_cytoplasm(cand_world, margin_r=48.0, min_dist_t6=65.0):
            active_clpv_local.append(cand_local)
        else:
            active_clpv_local.append(M_ROOT_INV @ active_clpv_pools[i])

    for i in range(12):
        cobj = bpy.data.objects.new(f"T6SS_ClpV_Active_{i+1:02d}", m_clpv_single.copy())
        cobj.data.materials.append(mat_clpv)
        col_t6.objects.link(cobj); cobj.parent = t6_root
        attach_pmc_meta(cobj, "ClpV (VasG) AAA+ Hexamer", "~3,100 monomers/cell = ~517 hexamers/cell (PMC6565705)", 54)

        y_dock = 68.0 + i * (264.0 / 11.0)  # spans ENTIRE contracted sheath 68..332 nm!
        phi_dock = math.radians(i * 105.0 + 18.0)
        r_dock = 20.5  # snugly engaging 33 nm OD contracted sheath
        dock_pos = Vector((r_dock * math.cos(phi_dock), y_dock, r_dock * math.sin(phi_dock)))
        # Orient ClpV ring axis radially inward onto contracted sheath!
        rad_dir = Vector((math.cos(phi_dock), 0.0, math.sin(phi_dock))).normalized()
        dock_quat = rad_dir.to_track_quat('Y', 'Z')
        dock_eul = dock_quat.to_euler()

        p0 = active_clpv_local[i]
        ph1, ph2, ph3 = rng.uniform(0, 6.28), rng.uniform(0, 6.28), rng.uniform(0, 6.28)
        for f in range(0, 241, 4):
            wvec = Vector((
                13.0 * math.sin(2.0 * math.pi * 3.0 * (f / 240.0) + ph1),
                13.0 * math.sin(2.0 * math.pi * 4.0 * (f / 240.0) + ph2),
                13.0 * math.sin(2.0 * math.pi * 5.0 * (f / 240.0) + ph3),
            ))
            if f <= 145:
                pos = p0 + wvec
                eul = (0.3 * math.sin(f * 0.05 + ph1), 0.3 * math.cos(f * 0.04 + ph2), 0.25 * math.sin(f * 0.06 + ph3))
            elif f < 162:
                t_in = smooth_step((f - 145.0) / 17.0)
                pos = (p0 + wvec).lerp(dock_pos, t_in)
                eul = dock_eul
            elif f <= 215:
                # ATPase remodeling subtle wiggle right on contracted sheath
                pos = dock_pos + Vector((1.8 * math.sin(f * 0.6 + i), 1.8 * math.cos(f * 0.5 + i), 1.8 * math.sin(f * 0.7 - i)))
                eul = (dock_eul.x + 0.08 * math.sin(f * 0.5), dock_eul.y + 0.3 * (f - 162), dock_eul.z)
            else:
                t_out = smooth_step((f - 215.0) / 25.0)
                pos = dock_pos.lerp(p0 + wvec, t_out)
                eul = (dock_eul.x * (1.0 - t_out), dock_eul.y * (1.0 - t_out), dock_eul.z * (1.0 - t_out))
            cobj.location = pos
            cobj.rotation_euler = eul
            cobj.scale = (1.0, 1.0, 1.0)
            cobj.keyframe_insert(data_path="location", frame=f)
            cobj.keyframe_insert(data_path="rotation_euler", frame=f)
            cobj.keyframe_insert(data_path="scale", frame=f)

    # --- 5F. Abundant Wiggling Cytoplasmic Pools (42 ClpV + 1,100 VipAB + 260 Hcp + 2 TssA + 4 Spikes) ---
    def build_wiggling_pool_mesh(name, count, append_fn, vert_per_unit, s_range, margin_r, amp, mat, pmc_info):
        pts = sample_cytoplasm_points(count, s_range=s_range, margin_r=margin_r, min_dist_t6=42.0)
        bm = bmesh.new()
        slices = []
        for pt in pts:
            ax = Vector((rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1))).normalized()
            rm = Matrix.Rotation(rng.uniform(0, 2.0 * math.pi), 3, ax)
            v0, nv = append_fn(bm, pt, rm)
            slices.append((v0, nv))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        for f in bm.faces:
            f.smooth = True
        mesh = bpy.data.meshes.new(name + "_Mesh")
        bm.to_mesh(mesh); bm.free()
        obj = bpy.data.objects.new(name, mesh)
        obj.data.materials.append(mat)
        col_pool.objects.link(obj)
        attach_pmc_meta(obj, pmc_info[0], pmc_info[1], len(pts), pmc_info[2])

        obj.shape_key_add(name="Basis", from_mix=False)
        obj.data.shape_keys.use_relative = True
        base_v = [v.co.copy() for v in obj.data.vertices]
        pfreqs = [2, 3, 5, 7]
        pphases = [rng.uniform(0, 6.28) for _ in range(4)]
        for m_idx in range(4):
            kb = obj.shape_key_add(name=f"Wiggle_{m_idx+1}", from_mix=False)
            kb.slider_min = -1.5; kb.slider_max = 1.5
            for v0, nv in slices:
                dvec = Vector((rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1))).normalized() * amp
                for vi in range(v0, v0 + nv):
                    kb.data[vi].co = base_v[vi] + dvec
            kf, ph = pfreqs[m_idx], pphases[m_idx]
            for f in range(0, 241, 4):
                kb.value = math.sin(2.0 * math.pi * kf * (f / 240.0) + ph)
                kb.keyframe_insert(data_path="value", frame=f)
        return obj

    pool_clpv = build_wiggling_pool_mesh(
        "Pool_ClpV_Hexamers", 42, append_clpv_hexamer, 36, (-700.0, 700.0), 46.0, 14.0, mat_clpv,
        ("ClpV (VasG) cytoplasmic hexamers", "~3,100 monomers/cell = ~517 hexamers/cell (PMC6565705)", "42 pool + 12 active = 54 total (~1:9.6 cell fraction)")
    )
    pool_vipab = build_wiggling_pool_mesh(
        "Pool_VipAB_Cytoplasmic", 1100, append_vipab_heterodimer, 16, (-720.0, 720.0), 42.0, 15.0, mat_vipab,
        ("VipA/VipB cytoplasmic heterodimer pool", "~25,000 VipA / ~15,500 VipB copies/cell (PMC6565705)", "1,100 pool + 792 active = 1,892 heterodimers (~12% cell fraction)")
    )
    pool_hcp = build_wiggling_pool_mesh(
        "Pool_Hcp_Cytoplasmic", 260, append_hcp_hexamer, 24, (-710.0, 710.0), 44.0, 14.0, mat_hcp,
        ("Hcp hexamer cytoplasmic pool", "~10^4 (tens of thousands) monomers/cell (PMC6565705)", "260 pool + 132 active = 392 hexamers (~2,352 monomers)")
    )

    # 2 Extra Cytoplasmic TssA Caps + 4 Pre-complex Spikes (wiggling individual objects so each preserves exact colors!)
    extra_tssa_pts = sample_cytoplasm_points(2, s_range=(-550.0, 550.0), margin_r=55.0, min_dist_t6=75.0)
    for idx, pt in enumerate(extra_tssa_pts):
        tobj = bpy.data.objects.new(f"Pool_TssA_Cap_{idx+1:02d}", make_tssa_mesh(f"Pool_TssA_Cap_{idx+1:02d}"))
        tobj.data.materials.append(mat_tssa)
        col_pool.objects.link(tobj)
        attach_pmc_meta(tobj, "TssA dodecamer", "10^2-10^3 copies/cell", 2)
        ph = [rng.uniform(0, 6.28) for _ in range(3)]
        for f in range(0, 241, 6):
            wvec = Vector((12.0*math.sin(2*math.pi*2*f/240+ph[0]), 12.0*math.sin(2*math.pi*3*f/240+ph[1]), 12.0*math.sin(2*math.pi*5*f/240+ph[2])))
            tobj.location = pt + wvec
            tobj.rotation_euler = (0.4*math.sin(2*math.pi*f/240+ph[0]), 0.5*math.cos(2*math.pi*f/240+ph[1]), 2*math.pi*f/240)
            tobj.keyframe_insert(data_path="location", frame=f)
            tobj.keyframe_insert(data_path="rotation_euler", frame=f)

    bm_ps = bmesh.new()
    sp_slices = []
    for pt in sample_cytoplasm_points(4, s_range=(-550.0, 550.0), margin_r=52.0, min_dist_t6=70.0):
        v0 = len(bm_ps.verts)
        ax = Vector((rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1))).normalized()
        rm = Matrix.Translation(pt) @ Matrix.Rotation(rng.uniform(0, 6.28), 4, ax)
        append_spike_bm(bm_ps, y_base=10.0, mat4=rm)
        sp_slices.append((v0, len(bm_ps.verts) - v0))
    bmesh.ops.recalc_face_normals(bm_ps, faces=bm_ps.faces)
    m_ps = bpy.data.meshes.new("Pool_VgrG_Spikes_Mesh")
    bm_ps.to_mesh(m_ps); bm_ps.free()
    o_ps = bpy.data.objects.new("Pool_VgrG_Spikes", m_ps)
    o_ps.data.materials.append(mat_spike)
    col_pool.objects.link(o_ps)
    attach_pmc_meta(o_ps, "VgrG/PAAR cytoplasmic spikes", "Low 10^2 copies/cell", 4)
    o_ps.shape_key_add(name="Basis", from_mix=False)
    o_ps.data.shape_keys.use_relative = True
    bv_ps = [v.co.copy() for v in o_ps.data.vertices]
    for mi in range(3):
        kb = o_ps.shape_key_add(name=f"Wiggle_{mi+1}", from_mix=False)
        kb.slider_min = -1.5; kb.slider_max = 1.5
        for v0, nv in sp_slices:
            d = Vector((rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1))).normalized() * 12.0
            for vi in range(v0, v0 + nv):
                kb.data[vi].co = bv_ps[vi] + d
        for f in range(0, 241, 6):
            kb.value = math.sin(2*math.pi*(mi+2)*f/240.0 + mi*1.4)
            kb.keyframe_insert(data_path="value", frame=f)

    print("STEP5_DONE", {
        "sheath_keys": len(obj_sheath.data.shape_keys.key_blocks),
        "hcp_keys": len(obj_hcp.data.shape_keys.key_blocks),
        "pool_clpv_count": len(pool_clpv.data.vertices) // 36,
        "active_clpv_count": 12,
        "pool_vipab_count": len(pool_vipab.data.vertices) // 16,
        "pool_hcp_count": len(pool_hcp.data.vertices) // 24,
        "tssjlm_total": 1 + 12,
        "p_t6_om": tuple(round(v, 1) for v in P_T6_OM),
    })

