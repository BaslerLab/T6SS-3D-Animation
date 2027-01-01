# Developed with Google Antigravity by Marek Basler — Biozentrum, University of Basel (https://www.biozentrum.unibas.ch/basler)
# License: MIT (see LICENSE)
"""Camera-parented 3D scientific HUD cards, open-margin banners, and unblurred microscopy overlay."""

import math
import os
import bpy
import bmesh

from gn_builders import BIO_RAMP_START, eval_bio_clock, get_or_create_bio_clock

_BUNDLED_FONT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "fonts"
)

FONT_REG_CANDIDATES = (
    os.path.join(_BUNDLED_FONT_DIR, "DejaVuSans.ttf"),
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "C:/Windows/Fonts/DejaVuSans.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/arial.ttf",
)
FONT_BLD_CANDIDATES = (
    os.path.join(_BUNDLED_FONT_DIR, "DejaVuSans-Bold.ttf"),
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "C:/Windows/Fonts/DejaVuSans-Bold.ttf",
    "C:/Windows/Fonts/segoeuib.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
)
FONT_BLD_ITALIC_CANDIDATES = (
    os.path.join(_BUNDLED_FONT_DIR, "DejaVuSans-BoldOblique.ttf"),
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-BoldOblique.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-BoldItalic.ttf",
    "C:/Windows/Fonts/DejaVuSans-BoldOblique.ttf",
    "C:/Windows/Fonts/segoeuiz.ttf",
    "C:/Windows/Fonts/arialbi.ttf",
)


def _hex_lin_rgba(hex_rgb: str, alpha: float = 1.0) -> tuple[float, float, float, float]:
    h = hex_rgb.lstrip("#")
    r, g, b = [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]

    def s2l(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    return (s2l(r), s2l(g), s2l(b), alpha)


def _load_font_first(paths):
    for p in paths:
        if os.path.exists(p):
            f = bpy.data.fonts.load(p, check_existing=True)
            try:
                f.pack()
            except RuntimeError:
                pass
            return f
    return bpy.data.fonts[0] if bpy.data.fonts else None


def resolve_hud_font_paths() -> tuple[str | None, str | None]:
    def _first(paths):
        for p in paths:
            if os.path.exists(p):
                return p
        return None
    return _first(FONT_BLD_CANDIDATES), _first(FONT_REG_CANDIDATES)


def _load_hud_fonts():
    return _load_font_first(FONT_BLD_CANDIDATES), _load_font_first(FONT_REG_CANDIDATES)


def _load_hud_italic_font():
    return _load_font_first(FONT_BLD_ITALIC_CANDIDATES) or _load_font_first(FONT_BLD_CANDIDATES)


def _make_hud_material(name: str, emit_strength: float = 1.12, base_alpha: float = 1.0) -> bpy.types.Material:
    """Create shadow-free, lighting-immune shader driven by Object.color RGB+Alpha on Camera Rays only."""
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    lp = nt.nodes.new("ShaderNodeLightPath")
    oi = nt.nodes.new("ShaderNodeObjectInfo")

    transp_noncam = nt.nodes.new("ShaderNodeBsdfTransparent")
    transp_fade = nt.nodes.new("ShaderNodeBsdfTransparent")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Strength"].default_value = emit_strength
    nt.links.new(oi.outputs["Color"], em.inputs["Color"])

    mul_a = nt.nodes.new("ShaderNodeMath")
    mul_a.operation = "MULTIPLY"
    mul_a.inputs[1].default_value = base_alpha
    nt.links.new(oi.outputs["Alpha"], mul_a.inputs[0])

    mix_fade = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(mul_a.outputs["Value"], mix_fade.inputs["Fac"])
    nt.links.new(transp_fade.outputs["BSDF"], mix_fade.inputs[1])
    nt.links.new(em.outputs["Emission"], mix_fade.inputs[2])

    mix_cam = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Camera Ray"], mix_cam.inputs["Fac"])
    nt.links.new(transp_noncam.outputs["BSDF"], mix_cam.inputs[1])
    nt.links.new(mix_fade.outputs["Shader"], mix_cam.inputs[2])
    nt.links.new(mix_cam.outputs["Shader"], out.inputs["Surface"])

    mat.surface_render_method = "BLENDED"
    return mat


def _iter_fcurves(action):
    if action is None:
        return
    if hasattr(action, "layers") and action.layers:
        for layer in action.layers:
            for strip in layer.strips:
                for cb in strip.channelbags:
                    for fc in cb.fcurves:
                        yield fc
    elif hasattr(action, "fcurves"):
        for fc in action.fcurves:
            yield fc


def _configure_hud_flags(obj: bpy.types.Object) -> None:
    obj.visible_shadow = False
    for attr in ("visible_diffuse", "visible_glossy", "visible_transmission", "visible_volume_scatter"):
        if hasattr(obj, attr):
            setattr(obj, attr, False)


def _keyframe_hud_lifecycle(
    obj: bpy.types.Object,
    rgba: tuple[float, float, float, float],
    f_in: int,
    f_out: int,
    base_y: float,
    total_frames: int = 4200,
    slide_dy: float = -0.045,
    fade_in_f: int = 12,
    fade_out_f: int = 14,
    stay_until_end: bool = False,
) -> None:
    r, g, b, _ = rgba
    tf = int(total_frames)
    f0 = int(f_in)
    f1 = int(f_in + fade_in_f)

    if stay_until_end:
        alpha_keys = ((1, 0.0), (f0, 0.0), (f1, 1.0), (tf, 1.0))
        vis_keys = ((1, True), (max(1, f0 - 2), False), (tf, False))
        pos_keys = ((f0, base_y + slide_dy), (f1, base_y), (tf, base_y))
    else:
        f2 = int(max(f1 + 1, f_out - fade_out_f))
        f3 = int(f_out)
        alpha_keys = ((1, 0.0), (f0, 0.0), (f1, 1.0), (f2, 1.0), (f3, 0.0), (tf, 0.0))
        vis_keys = ((1, True), (max(1, f0 - 2), False), (min(tf, f3 + 2), True), (tf, True))
        pos_keys = ((f0, base_y + slide_dy), (f1, base_y), (f3, base_y))

    for f, a in alpha_keys:
        obj.color = (r, g, b, a)
        obj.keyframe_insert(data_path="color", index=-1, frame=f)

    if slide_dy != 0.0:
        for f, yy in pos_keys:
            obj.location.y = yy
            obj.keyframe_insert(data_path="location", index=1, frame=f)

    for f, hide_val in vis_keys:
        obj.hide_viewport = hide_val
        obj.hide_render = hide_val
        obj.keyframe_insert(data_path="hide_viewport", frame=f)
        obj.keyframe_insert(data_path="hide_render", frame=f)

    if obj.animation_data and obj.animation_data.action:
        for fc in _iter_fcurves(obj.animation_data.action):
            is_hide = fc.data_path in ("hide_viewport", "hide_render")
            for kp in fc.keyframe_points:
                if is_hide:
                    kp.interpolation = "CONSTANT"
                else:
                    kp.interpolation = "BEZIER"
                    kp.handle_left_type = "AUTO_CLAMPED"
                    kp.handle_right_type = "AUTO_CLAMPED"
            fc.update()


def _make_rounded_rect_mesh(name: str, x0: float, x1: float, y0: float, y1: float, radius: float, segs: int = 6) -> bpy.types.Mesh:
    bm = bmesh.new()
    rad = min(radius, 0.45 * abs(x1 - x0), 0.45 * abs(y1 - y0))
    corners = [
        (x1 - rad, y1 - rad, 0.0, 0.5 * math.pi),
        (x0 + rad, y1 - rad, 0.5 * math.pi, math.pi),
        (x0 + rad, y0 + rad, math.pi, 1.5 * math.pi),
        (x1 - rad, y0 + rad, 1.5 * math.pi, 2.0 * math.pi),
    ]
    verts = []
    for cx, cy, a0, a1 in corners:
        for k in range(segs + 1):
            ang = a0 + (a1 - a0) * (k / segs)
            verts.append(bm.verts.new((cx + rad * math.cos(ang), cy + rad * math.sin(ang), 0.0)))
    bm.faces.new(verts)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name + "_Mesh")
    bm.to_mesh(me)
    bm.free()
    return me


def _make_text_obj(
    name: str,
    text: str,
    font_obj,
    size: float,
    box_w: float,
    rgba: tuple[float, float, float, float],
    mat_text: bpy.types.Material,
    col: bpy.types.Collection,
    cam_obj: bpy.types.Object,
    x: float,
    y: float,
    z: float = -8.00,
    space_line: float = 1.20,
    align_x: str = "LEFT",
    align_y: str = "TOP_BASELINE",
) -> tuple[bpy.types.Object, float, float, float, float]:
    """Create camera-parented TextCurve, measure evaluated XY bounds, and return (obj, xmin, xmax, ymin, ymax)."""
    fc = bpy.data.curves.new(name + "_Curve", type="FONT")
    if font_obj is not None:
        fc.font = font_obj
    fc.body = text
    fc.size = size
    fc.space_line = space_line
    fc.align_x = align_x
    fc.align_y = align_y
    fc.text_boxes[0].width = box_w
    fc.text_boxes[0].height = 0.0

    obj = bpy.data.objects.new(name, fc)
    col.objects.link(obj)
    obj.parent = cam_obj
    obj.location = (x, y, z)
    obj.color = rgba
    obj.data.materials.append(mat_text)
    _configure_hud_flags(obj)

    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    ev = obj.evaluated_get(dg)
    me = bpy.data.meshes.new_from_object(ev)
    if len(me.vertices) > 0:
        xs = [v.co.x for v in me.vertices]
        ys = [v.co.y for v in me.vertices]
        x_min_rel, x_max_rel = float(min(xs)), float(max(xs))
        y_min_rel, y_max_rel = float(min(ys)), float(max(ys))
    else:
        x_min_rel, x_max_rel = 0.0, size * 0.5 * len(text)
        y_min_rel, y_max_rel = -size, 0.0
    bpy.data.meshes.remove(me)
    return obj, x_min_rel, x_max_rel, y_min_rel, y_max_rel


COPYRIGHT_TEXT = "© Marek Basler · Biozentrum, University of Basel · 2026"
COPYRIGHT_X1 = 3.16
COPYRIGHT_Y0 = -1.76
COPYRIGHT_SIZE = 0.081


def _measure_text_advance(txt: str, font_obj, size: float, cam_obj, col, mat_text) -> float:
    """Measure exact cursor advance width using guarded sentinel characters."""
    sentinel = "M"
    _, xmin_s, xmax_s, _, _ = _make_text_obj(
        "_Tmp_Sent", sentinel + sentinel, font_obj, size, 0.0, (1.0, 1.0, 1.0, 1.0),
        mat_text, col, cam_obj, 0.0, 0.0, z=-8.0,
    )
    bpy.data.objects.remove(bpy.data.objects["_Tmp_Sent"], do_unlink=True)
    w_sent = xmax_s - xmin_s

    _, xmin_t, xmax_t, _, _ = _make_text_obj(
        "_Tmp_Meas", sentinel + txt + sentinel, font_obj, size, 0.0, (1.0, 1.0, 1.0, 1.0),
        mat_text, col, cam_obj, 0.0, 0.0, z=-8.0,
    )
    bpy.data.objects.remove(bpy.data.objects["_Tmp_Meas"], do_unlink=True)
    return max(0.0, float((xmax_t - xmin_t) - w_sent))


def build_copyright_badge(
    col: bpy.types.Collection,
    cam_obj: bpy.types.Object,
    font_reg,
    mat_text: bpy.types.Material,
    z_bg: float = -8.02,
    z_txt: float = -8.00,
) -> list[bpy.types.Object]:
    """Build opaque-black + crisp-white bottom-right copyright widget."""
    mat_blk = bpy.data.materials.get("Mat_HUD_OpaqueBlack")
    if mat_blk is None:
        mat_blk = _make_hud_material("Mat_HUD_OpaqueBlack", emit_strength=0.0, base_alpha=1.0)
    else:
        mat_blk.surface_render_method = "BLENDED"

    white_rgba = _hex_lin_rgba("#F8FAFC", 1.0)
    blk_rgba = (0.0, 0.0, 0.0, 1.0)

    t_o, t_xmin, t_xmax, t_ymin, t_ymax = _make_text_obj(
        "HUD_Copyright_Text",
        COPYRIGHT_TEXT,
        font_reg,
        COPYRIGHT_SIZE,
        0.0,
        white_rgba,
        mat_text,
        col,
        cam_obj,
        0.0,
        0.0,
        z=z_txt,
        space_line=1.05,
        align_x="LEFT",
        align_y="TOP_BASELINE",
    )
    pad_x = 0.048
    pad_y = 0.026
    tw = t_xmax - t_xmin
    th = t_ymax - t_ymin
    bx1 = COPYRIGHT_X1
    bx0 = bx1 - (tw + 2.0 * pad_x)
    by0 = COPYRIGHT_Y0
    by1 = by0 + th + 2.0 * pad_y

    t_o.location.x = bx0 + pad_x - t_xmin
    t_o.location.y = (by1 - pad_y) - t_ymax
    t_o.location.z = z_txt

    me_bg = _make_rounded_rect_mesh("HUD_Copyright_Bg", bx0, bx1, by0, by1, radius=0.012, segs=4)
    bg_o = bpy.data.objects.new("HUD_Copyright_Bg", me_bg)
    col.objects.link(bg_o)
    bg_o.parent = cam_obj
    bg_o.location = (0.0, 0.0, z_bg)
    bg_o.color = blk_rgba
    bg_o.data.materials.append(mat_blk)
    _configure_hud_flags(bg_o)
    return [t_o, bg_o]


def _build_live_timeclock_modifier(
    obj: bpy.types.Object,
    font_bold,
    mat_text: bpy.types.Material,
    clock_size: float = 0.172,
    fluo_t0_frame: float = BIO_RAMP_START,
) -> bpy.types.NodeTree:
    """Create native Geometry Nodes clock formatting 't = <sec> s · <mult>×' without RealizeInstances."""
    ng_name = "GN_HUD_TimeClock"
    old_ng = bpy.data.node_groups.get(ng_name)
    if old_ng is not None:
        bpy.data.node_groups.remove(old_ng)

    ng = bpy.data.node_groups.new(ng_name, "GeometryNodeTree")
    ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

    gout = ng.nodes.new("NodeGroupOutput")
    gout.location = (980, 0)

    clk = ng.nodes.new("GeometryNodeGroup")
    clk.node_tree = get_or_create_bio_clock()
    clk.location = (-720, 120)

    sub_t = ng.nodes.new("ShaderNodeMath")
    sub_t.operation = "SUBTRACT"
    sub_t.inputs[1].default_value = float(fluo_t0_frame)
    sub_t.location = (-500, 180)
    ng.links.new(clk.outputs["Bio_Frame"], sub_t.inputs[0])

    div_fps = ng.nodes.new("ShaderNodeMath")
    div_fps.operation = "DIVIDE"
    div_fps.inputs[1].default_value = 30.0
    div_fps.location = (-320, 180)
    ng.links.new(sub_t.outputs["Value"], div_fps.inputs[0])

    clamp_pos = ng.nodes.new("ShaderNodeMath")
    clamp_pos.operation = "MAXIMUM"
    clamp_pos.inputs[1].default_value = 0.0
    clamp_pos.location = (-140, 180)
    ng.links.new(div_fps.outputs["Value"], clamp_pos.inputs[0])

    v_sec = ng.nodes.new("FunctionNodeValueToString")
    v_sec.name = "TimeClock_SecStr"
    v_sec.inputs["Decimals"].default_value = 0
    v_sec.location = (220, 180)
    ng.links.new(clamp_pos.outputs["Value"], v_sec.inputs["Value"])

    v_spd = ng.nodes.new("FunctionNodeValueToString")
    v_spd.name = "TimeClock_SpdStr"
    v_spd.inputs["Decimals"].default_value = 0
    v_spd.location = (220, -40)
    ng.links.new(clk.outputs["Speed_Mult"], v_spd.inputs["Value"])

    s_mid = ng.nodes.new("FunctionNodeInputString")
    s_mid.string = " s ("
    s_mid.location = (220, 70)

    s_suf = ng.nodes.new("FunctionNodeInputString")
    s_suf.string = "×)"
    s_suf.location = (220, -170)

    jn = ng.nodes.new("GeometryNodeStringJoin")
    jn.location = (450, 90)
    # Multi-input Strings socket prepends links in reverse order -> "<sec> s (<mult>×)".
    for out_sock in (s_suf.outputs[0], v_spd.outputs[0], s_mid.outputs[0], v_sec.outputs[0]):
        ng.links.new(out_sock, jn.inputs["Strings"])

    sc = ng.nodes.new("GeometryNodeStringToCurves")
    sc.location = (630, 90)
    sc.inputs["Size"].default_value = float(clock_size)
    if font_bold is not None:
        sc.inputs["Font"].default_value = font_bold
    sc.inputs["Align X"].default_value = "Right"
    sc.inputs["Align Y"].default_value = "Top Baseline"
    ng.links.new(jn.outputs["String"], sc.inputs["String"])

    fc = ng.nodes.new("GeometryNodeFillCurve")
    fc.location = (800, 90)
    ng.links.new(sc.outputs["Curve Instances"], fc.inputs["Curve"])

    sm = ng.nodes.new("GeometryNodeSetMaterial")
    sm.location = (880, -40)
    sm.inputs["Material"].default_value = mat_text
    ng.links.new(fc.outputs["Mesh"], sm.inputs["Geometry"])
    ng.links.new(sm.outputs["Geometry"], gout.inputs["Geometry"])

    mod = obj.modifiers.new("GN_HUD_TimeClock_Mod", "NODES")
    mod.node_group = ng
    return ng


def build_hud_annotations(
    scene: bpy.types.Scene,
    cam_narrative: bpy.types.Object,
    cols: dict,
    total_frames: int = 7700,
    fluo_in_frame: int = 3930,
    fluor_view_width_nm: float = 3350.0,
    split_in_frame: int = 4305,
    variant: str = "full",
    **kwargs,
) -> list[dict]:
    """Build large, tight-wrapped corner HUD panels, Act 1 Vibrio facts, fluorescence legend & live GN timer."""
    is_short = (str(variant or "full").strip().lower() == "short")
    col_hud = cols["Annotations_HUD"]
    col_fluor_hud = cols.get("Annotations_HUD_FluorOverlay", col_hud)
    font_bold, font_reg = _load_hud_fonts()
    font_bold_italic = _load_hud_italic_font()
    mat_text = _make_hud_material("Mat_HUD_Text", emit_strength=1.18, base_alpha=1.0)
    mat_card = _make_hud_material("Mat_HUD_Card", emit_strength=1.0, base_alpha=0.95)
    mat_badge_card = _make_hud_material("Mat_HUD_Fluor_Card", emit_strength=1.0, base_alpha=0.96)

    cards_spec = [
        {
            "id": "HUD_00_Vibrio_Facts",
            "target_col": col_hud,
            "mat_card": mat_card,
            "title": "Vibrio cholerae",
            "title_italic": True,
            "subtitle": "Gram-negative pathogen",
            "accent": "#38BDF8",
            "f_in": 770 if is_short else 25,
            "f_out": 860 if is_short else 215,
            "stagger": 10 if is_short else 24,
            **({"fade_in_f": 8, "fade_out_f": 12} if is_short else {}),
            "anchor_x": "LEFT",
            "x_anchor": -3.08,
            "anchor_mode": "TOP",
            "y_anchor": 1.70,
            "title_size": 0.220,
            "sub_size": 0.136,
            "body_size": 0.156,
            "gap_after_title": 0.056,
            "gap_after_sub": 0.084,
            "gap_bullet": 0.066,
            "pad_left": 0.14,
            "pad_right": 0.13,
            "pad_top": 0.11,
            "pad_bot": 0.11,
            "bullets": (
                [
                    "• Gram-negative curved rod — 0.7–1.0 µm wide, 1.8–3.0 µm long.",
                    "• Type VI Secretion System (T6SS) injects toxins into bacteria & eukaryotes.",
                ]
                if is_short
                else [
                    "• Gram-negative rod — 0.7–1.0 µm wide, 1.8–3.0 µm long.",
                    "• Single polar sheathed flagellum.",
                    "• Type VI Secretion System injects toxins into bacteria & eukaryotes.",
                ]
            ),
        },
        {
            "id": "HUD_01_Flagellum",
            "target_col": col_hud,
            "mat_card": mat_card,
            "title": "Polar Flagellum",
            "subtitle": "Na⁺-Driven Sheathed Rotary Motor",
            "accent": "#38BDF8",
            "f_in": 480,
            "f_out": 735,
            "stagger": 22,
            "anchor_x": "LEFT",
            "x_anchor": -3.08,
            "anchor_mode": "TOP",
            "y_anchor": 1.71,
            "title_size": 0.220,
            "sub_size": 0.136,
            "body_size": 0.158,
            "gap_after_title": 0.056,
            "gap_after_sub": 0.084,
            "gap_bullet": 0.068,
            "pad_left": 0.14,
            "pad_right": 0.13,
            "pad_top": 0.11,
            "pad_bot": 0.11,
            "bullets": [
                "• Rotates up to 1,700 Hz (102,000 rpm) via Na⁺ influx.",
                "• Run–reverse–flick: CW reversal buckles hook ~90°.",
                "• OM LPS sheath anchored by Vibrio O-, H-, & T-rings.",
                "• 13 PomA₅B₂ stators; shown at 0.2 Hz (~7,500× slowed).",
            ],
        },
        {
            "id": "HUD_SlowMo_Flagellum",
            "target_col": col_hud,
            "mat_card": mat_card,
            "title": "5× SLOW MOTION",
            "subtitle": "Motor 0.2 Hz (~7,500×) · Diffusion 500× slowed",
            "accent": "#F59E0B",
            "title_hex": "#FDE68A",
            "sub_hex": "#E2E8F0",
            "f_in": 458,
            "f_out": 758,
            "stagger": 0,
            "anchor_x": "RIGHT",
            "x_anchor": 3.08,
            "anchor_mode": "TOP",
            "y_anchor": 1.71,
            "title_size": 0.175,
            "sub_size": 0.126,
            "body_size": 0.126,
            "gap_after_title": 0.044,
            "gap_after_sub": 0.0,
            "gap_bullet": 0.0,
            "pad_left": 0.12,
            "pad_right": 0.12,
            "pad_top": 0.09,
            "pad_bot": 0.09,
            "bullets": [],
        },
        {
            "id": "HUD_02A_Protein_Diffusion",
            "target_col": col_hud,
            "mat_card": mat_card,
            "title": "Protein Diffusion & Cellular Crowding",
            "subtitle": "Cytoplasmic & Membrane Mobility Scales",
            "accent": "#38BDF8",
            "f_in": 905 if is_short else 805,
            "f_out": 1085,
            "stagger": 20,
            "anchor_x": "RIGHT",
            "x_anchor": 3.08,
            "anchor_mode": "TOP",
            "y_anchor": 1.71,
            "title_size": 0.220,
            "sub_size": 0.136,
            "body_size": 0.158,
            "gap_after_title": 0.056,
            "gap_after_sub": 0.084,
            "gap_bullet": 0.068,
            "pad_left": 0.14,
            "pad_right": 0.13,
            "pad_top": 0.11,
            "pad_bot": 0.11,
            "bullets": [
                "• Totals: 15,500 TssBC, 2,320 Hcp₆, 527 ClpV₆, 1,800 70S.",
                "• ~1,905 TssM, OmpU, & IM complexes diffuse in 2D.",
                "• Motion slowed 100× (10,000× in D); tumbling slowed 1,000×.",
            ],
        },
        {
            "id": "HUD_02B_T6SS_Action",
            "target_col": col_hud,
            "mat_card": mat_card,
            "title": "T6SS Assembly & Mode of Action",
            "subtitle": "Stepwise Contractile Nanomachine Timeline",
            "accent": "#4ADE80",
            "f_in": 1125,
            "f_out": 1405,
            "stagger": 20,
            "anchor_x": "LEFT",
            "x_anchor": -3.08,
            "anchor_mode": "TOP",
            "y_anchor": 1.71,
            "title_size": 0.220,
            "sub_size": 0.136,
            "body_size": 0.158,
            "gap_after_title": 0.056,
            "gap_after_sub": 0.084,
            "gap_bullet": 0.068,
            "pad_left": 0.14,
            "pad_right": 0.13,
            "pad_top": 0.11,
            "pad_bot": 0.11,
            "bullets": [
                "• Nucleation: TssJLM bridges OM–IM; docks baseplate & VgrG.",
                "• Assembly: TssA₁₂ cap guides ~23 s tube & sheath growth.",
                "• Firing: 0.5 s punch (1,000× slowed) shoots ~315 nm out.",
                "• Recycling: ClpV₆ unfolds contracted TssBC sheath in ~19 s.",
            ],
        },
        {
            "id": "HUD_03_Basal_Nucleation",
            "target_col": col_hud,
            "mat_card": mat_card,
            "title": "T6SS Assembly Initiation",
            "subtitle": "PG Cleavage, Envelope Anchor & Polymerization",
            "accent": "#FACC15",
            "f_in": 1465,
            "f_out": 1835,
            "stagger": 22,
            "anchor_x": "LEFT",
            "x_anchor": -3.08,
            "anchor_mode": "TOP",
            "y_anchor": 1.70,
            "title_size": 0.204,
            "sub_size": 0.128,
            "body_size": 0.152,
            "gap_after_title": 0.052,
            "gap_after_sub": 0.078,
            "gap_bullet": 0.062,
            "pad_left": 0.14,
            "pad_right": 0.13,
            "pad_top": 0.10,
            "pad_bot": 0.10,
            "bullets": [
                "• TagX-like hydrolase cleaves ~34 nm hole in tight PG mesh.",
                "• TssJ₁₅L₁₀M₁₀ spans OM–PG–IM; docks baseplate & VgrG₃–PAAR.",
                "• Distal TssA₁₂ cap guides Hcp₆ tube & TssBC sheath growth.",
                "• Extended 6-start helix stores contractile elastic energy.",
            ],
        },
        {
            "id": "HUD_04_Contraction_ClpV",
            "target_col": col_hud,
            "mat_card": mat_card,
            "title": "Sheath Contraction & Recycling",
            "subtitle": "Tube and Needle Ejection & ClpV₆ Disassembly",
            "accent": "#F87171",
            "f_in": 2075,
            "f_out": 2885,
            "stagger": 22,
            "anchor_x": "RIGHT",
            "x_anchor": 3.08,
            "anchor_mode": "BOTTOM",
            "y_anchor": -1.50,
            "title_size": 0.206,
            "sub_size": 0.130,
            "body_size": 0.154,
            "gap_after_title": 0.054,
            "gap_after_sub": 0.080,
            "gap_bullet": 0.064,
            "pad_left": 0.14,
            "pad_right": 0.13,
            "pad_top": 0.11,
            "pad_bot": 0.11,
            "bullets": [
                "• Sheath contraction wave starts from baseplate.",
                "• Sheath shrinks to 57% in less than 1 ms.",
                "• ClpV hexamers bind TssC & unfold sheath (~19 s).",
                "• Membrane complex & baseplate disperse rapidly.",
            ],
        },
        {
            "id": "HUD_SlowMo_Contraction",
            "target_col": col_hud,
            "mat_card": mat_card,
            "title": "5× SLOW MOTION",
            "subtitle": "Contraction 5,000× slowed · Diffusion 500× slowed",
            "accent": "#F59E0B",
            "title_hex": "#FDE68A",
            "sub_hex": "#E2E8F0",
            "f_in": 2090,
            "f_out": 2215,
            "stagger": 0,
            "anchor_x": "RIGHT",
            "x_anchor": 3.08,
            "anchor_mode": "TOP",
            "y_anchor": 1.71,
            "title_size": 0.175,
            "sub_size": 0.126,
            "body_size": 0.126,
            "gap_after_title": 0.044,
            "gap_after_sub": 0.0,
            "gap_bullet": 0.0,
            "pad_left": 0.12,
            "pad_right": 0.12,
            "pad_top": 0.09,
            "pad_bot": 0.09,
            "bullets": [],
        },
        {
            "id": "HUD_05A_Fluor_Method",
            "target_col": col_fluor_hud,
            "mat_card": mat_badge_card,
            "title": "5-Channel Live-Cell Fluorescence Imaging",
            "subtitle": "Based on protein abundance, T6SS structure, diffusion in cytoplasm or membranes",
            "accent": "#28FF58",
            "title_hex": "#F8FAFC",
            "sub_hex": "#CBD5E1",
            "f_in": 3320,
            "f_out": 3920,
            "stagger": 16,
            "anchor_x": "LEFT",
            "x_anchor": -3.08,
            "anchor_mode": "TOP",
            "y_anchor": 1.71,
            "title_size": 0.214,
            "sub_size": 0.128,
            "body_size": 0.152,
            "gap_after_title": 0.054,
            "gap_after_sub": 0.080,
            "gap_bullet": 0.064,
            "pad_left": 0.14,
            "pad_right": 0.13,
            "pad_top": 0.11,
            "pad_bot": 0.11,
            "bullets": [
                [
                    ("• ", "#CBD5E1", False),
                    ("TssB", "#4ADE80", True),
                    (": 25,318", "#EAF2FF", False),
                    (" · ", "#CBD5E1", False),
                    ("ClpV", "#FF6B7B", True),
                    (": 3,164 monomers/cell.", "#EAF2FF", False),
                ],
                [
                    ("• ", "#CBD5E1", False),
                    ("TssG₆", "#94A3B8", True),
                    (": 154", "#EAF2FF", False),
                    (" · ", "#CBD5E1", False),
                    ("TssM₁₀", "#F064FF", True),
                    (": 1,905", "#EAF2FF", False),
                    (" · ", "#CBD5E1", False),
                    ("TssA₁₂", "#67E8F9", True),
                    (": 455 monomers/cell.", "#EAF2FF", False),
                ],
                ("• Equal photon yield/FP + 3D PSF, motion blur & sCMOS noise.", "#EAF2FF"),
            ],
        },
        {
            "id": "HUD_05_Fluorescence",
            "target_col": col_fluor_hud,
            "mat_card": mat_badge_card,
            "title": "Live Fluorescence · 100× / 1.45 NA",
            "subtitle": "",
            "sub_spans": [
                ("TssB", "#28FF58"),
                (" · ", "#CBD5E1"),
                ("ClpV", "#FF5468"),
                (" · ", "#CBD5E1"),
                ("TssM", "#F064FF"),
                (" · ", "#CBD5E1"),
                ("TssA", "#00E5FF"),
            ],
            "accent": "#28FF58",
            "title_hex": "#F8FAFC",
            "f_in": int(fluo_in_frame),
            "f_out": int(split_in_frame - 1),
            "stay_until_end": False,
            "fade_out_f": 6,
            "stagger": 16,
            "anchor_x": "LEFT",
            "x_anchor": -3.08,
            "anchor_mode": "TOP",
            "y_anchor": 1.71,
            "title_size": 0.202,
            "sub_size": 0.132,
            "body_size": 0.132,
            "gap_after_title": 0.064,
            "gap_after_sub": 0.0,
            "gap_bullet": 0.0,
            "pad_left": 0.14,
            "pad_right": 0.13,
            "pad_top": 0.10,
            "pad_bot": 0.10,
            "bullets": [],
        },
    ]

    if is_short:
        cards_spec = [c for c in cards_spec if c["id"] not in ("HUD_01_Flagellum", "HUD_SlowMo_Flagellum")]

    built_cards = []
    for spec in cards_spec:
        cid = spec["id"]
        target_col = spec["target_col"]
        f_in = spec["f_in"]
        f_out = spec["f_out"]
        stay_end = bool(spec.get("stay_until_end", False))
        fade_in_f = int(spec.get("fade_in_f", 12))
        fade_out_f = int(spec.get("fade_out_f", 14))
        pad_left = spec["pad_left"]
        pad_right = spec["pad_right"]
        pad_top = spec["pad_top"]
        pad_bot = spec["pad_bot"]

        accent_rgba = _hex_lin_rgba(spec["accent"], 1.0)
        title_rgba = _hex_lin_rgba(spec.get("title_hex", spec["accent"]), 1.0)
        sub_rgba = _hex_lin_rgba(spec.get("sub_hex", "#94A3B8"), 1.0)
        default_body_hex = "#EAF2FF"
        panel_rgba = _hex_lin_rgba("#070D19", 1.0)

        placed = []  # (obj, rgba, f_start, slide_dy, x_rel, y_rel, xmin_l, xmax_l, ymin_l, ymax_l)

        t_font = font_bold_italic if spec.get("title_italic") else font_bold
        t_obj, t_xmin, t_xmax, t_ymin, t_ymax = _make_text_obj(
            f"{cid}_Title", spec["title"], t_font, spec["title_size"], 0.0,
            title_rgba, mat_text, target_col, cam_narrative, 0.0, 0.0, space_line=1.12,
        )
        placed.append((t_obj, title_rgba, f_in, 0.0, 0.0, 0.0, t_xmin, t_xmax, t_ymin, t_ymax))
        prev_bot = t_ymin

        if spec.get("sub_spans"):
            x_cur = 0.0
            span_recs = []
            for s_idx, (sp_txt, sp_hex) in enumerate(spec["sub_spans"]):
                sp_rgba = _hex_lin_rgba(sp_hex, 1.0)
                sp_obj, sp_xmin, sp_xmax, sp_ymin, sp_ymax = _make_text_obj(
                    f"{cid}_SubSpan_{s_idx+1}", sp_txt, font_bold, spec["sub_size"], 0.0,
                    sp_rgba, mat_text, target_col, cam_narrative, x_cur, 0.0, space_line=1.10,
                )
                span_recs.append((sp_obj, sp_rgba, x_cur, sp_xmin, sp_xmax, sp_ymin, sp_ymax))
                adv = max(0.015, sp_xmax - max(0.0, sp_xmin))
                if sp_txt.startswith(" "):
                    adv += 0.042
                if sp_txt.endswith(" "):
                    adv += 0.042
                x_cur += adv
            row_ymax = max(r[6] for r in span_recs)
            row_ymin = min(r[5] for r in span_recs)
            row_y = prev_bot - spec["gap_after_title"] - row_ymax
            for sp_obj, sp_rgba, xr, sxmn, sxmx, symn, symx in span_recs:
                sp_obj.location.y = row_y
                placed.append((sp_obj, sp_rgba, f_in + 6, 0.0, xr, row_y, sxmn, sxmx, symn, symx))
            prev_bot = row_y + row_ymin
        elif spec.get("subtitle"):
            s_obj, s_xmin, s_xmax, s_ymin, s_ymax = _make_text_obj(
                f"{cid}_Subtitle", spec["subtitle"], font_reg, spec["sub_size"], 0.0,
                sub_rgba, mat_text, target_col, cam_narrative, 0.0, 0.0, space_line=1.12,
            )
            sub_y = prev_bot - spec["gap_after_title"] - s_ymax
            s_obj.location.y = sub_y
            placed.append((s_obj, sub_rgba, f_in + 6, 0.0, 0.0, sub_y, s_xmin, s_xmax, s_ymin, s_ymax))
            prev_bot = sub_y + s_ymin

        ref_by0, ref_by1 = None, None
        if any(isinstance(b_it, list) for b_it in spec["bullets"]):
            ref_b, _, _, ref_by0, ref_by1 = _make_text_obj(
                f"{cid}_RefB", "Mgy()", font_reg, spec["body_size"], 0.0,
                (1.0, 1.0, 1.0, 1.0), mat_text, target_col, cam_narrative, 0.0, 0.0, space_line=1.16,
            )
            bpy.data.objects.remove(ref_b, do_unlink=True)

        for b_idx, b_item in enumerate(spec["bullets"]):
            gap = spec["gap_after_sub"] if b_idx == 0 else spec["gap_bullet"]
            f_start_b = f_in + 14 + b_idx * spec["stagger"]
            if isinstance(b_item, list):
                assert ref_by1 is not None and ref_by0 is not None
                b_y = prev_bot - gap - ref_by1
                x_cur = 0.0
                span_y0s = []
                for s_idx, sp in enumerate(b_item):
                    sp_txt, sp_hex = sp[0], sp[1]
                    sp_font = font_bold if (len(sp) > 2 and sp[2]) else font_reg
                    sp_rgba = _hex_lin_rgba(sp_hex, 1.0)
                    sp_obj, sx0, sx1, sy0, sy1 = _make_text_obj(
                        f"{cid}_B{b_idx+1}_S{s_idx+1}", sp_txt, sp_font, spec["body_size"], 0.0,
                        sp_rgba, mat_text, target_col, cam_narrative, x_cur, b_y, space_line=1.16,
                    )
                    placed.append((sp_obj, sp_rgba, f_start_b, -0.025, x_cur, b_y, sx0, sx1, sy0, sy1))
                    x_cur += _measure_text_advance(sp_txt, sp_font, spec["body_size"], cam_narrative, target_col, mat_text)
                    span_y0s.append(sy0)
                prev_bot = b_y + min(min(span_y0s), ref_by0)
            else:
                if isinstance(b_item, tuple):
                    b_text, b_hex = b_item
                else:
                    b_text, b_hex = b_item, default_body_hex
                b_rgba = _hex_lin_rgba(b_hex, 1.0)
                b_obj, b_xmin, b_xmax, b_ymin, b_ymax = _make_text_obj(
                    f"{cid}_B{b_idx+1}", b_text, font_reg, spec["body_size"], 0.0,
                    b_rgba, mat_text, target_col, cam_narrative, 0.0, 0.0, space_line=1.16,
                )
                b_y = prev_bot - gap - b_ymax
                b_obj.location.y = b_y
                placed.append((b_obj, b_rgba, f_start_b, -0.025, 0.0, b_y, b_xmin, b_xmax, b_ymin, b_ymax))
                prev_bot = b_y + b_ymin

        content_w = max(item[4] + item[7] for item in placed)
        card_w = content_w + pad_left + pad_right
        anchor_x = spec.get("anchor_x", "LEFT")
        x_anc = float(spec["x_anchor"])
        if anchor_x == "RIGHT":
            card_x1 = x_anc
            card_x0 = card_x1 - card_w
        elif anchor_x == "CENTER":
            card_x0 = x_anc - 0.5 * card_w
            card_x1 = x_anc + 0.5 * card_w
        else:
            card_x0 = x_anc
            card_x1 = card_x0 + card_w

        top_world = max(item[5] + item[9] for item in placed)
        bot_world = min(item[5] + item[8] for item in placed)
        content_h = top_world - bot_world
        card_h = content_h + pad_top + pad_bot

        mode = spec["anchor_mode"]
        y_anc = float(spec["y_anchor"])
        if mode == "TOP":
            card_y1 = y_anc
            card_y0 = card_y1 - card_h
        elif mode == "BOTTOM":
            card_y0 = y_anc
            card_y1 = card_y0 + card_h
        else:
            card_y1 = y_anc + 0.5 * card_h
            card_y0 = card_y1 - card_h

        shift_x = card_x0 + pad_left
        shift_y = (card_y1 - pad_top) - top_world

        for obj, rgba, fi, sdy, x_rel, y0, _, _, _, _ in placed:
            obj.location.x = x_rel + shift_x
            obj.location.y = y0 + shift_y
            _keyframe_hud_lifecycle(
                obj, rgba, fi, f_out, base_y=y0 + shift_y, total_frames=total_frames,
                slide_dy=sdy, fade_in_f=fade_in_f, fade_out_f=fade_out_f, stay_until_end=stay_end,
            )

        me_bg = _make_rounded_rect_mesh(f"{cid}_Panel", card_x0, card_x1, card_y0, card_y1, radius=0.052, segs=6)
        bg_obj = bpy.data.objects.new(f"{cid}_Panel", me_bg)
        target_col.objects.link(bg_obj)
        bg_obj.parent = cam_narrative
        bg_obj.location = (0.0, 0.0, -8.02)
        bg_obj.data.materials.append(spec["mat_card"])
        _configure_hud_flags(bg_obj)
        _keyframe_hud_lifecycle(
            bg_obj, panel_rgba, f_in, f_out, base_y=0.0, total_frames=total_frames,
            slide_dy=0.0, fade_in_f=fade_in_f, fade_out_f=fade_out_f, stay_until_end=stay_end,
        )

        me_bar = _make_rounded_rect_mesh(f"{cid}_AccentBar", card_x0, card_x0 + 0.032, card_y0, card_y1, radius=0.016, segs=4)
        bar_obj = bpy.data.objects.new(f"{cid}_AccentBar", me_bar)
        target_col.objects.link(bar_obj)
        bar_obj.parent = cam_narrative
        bar_obj.location = (0.0, 0.0, -8.01)
        bar_obj.data.materials.append(mat_text)
        _configure_hud_flags(bar_obj)
        _keyframe_hud_lifecycle(
            bar_obj, accent_rgba, f_in, f_out, base_y=0.0, total_frames=total_frames,
            slide_dy=0.0, fade_in_f=fade_in_f, fade_out_f=fade_out_f, stay_until_end=stay_end,
        )

        assert -3.15 <= card_x0 < card_x1 <= 3.15, f"{cid} horizontal overflow: {(card_x0, card_x1)}"
        assert -1.75 <= card_y0 < card_y1 <= 1.75, f"{cid} vertical overflow: {(card_y0, card_y1)}"

        built_cards.append({
            "id": cid,
            "f_in": f_in,
            "f_out": f_out,
            "card_bounds_y": (round(card_y0, 3), round(card_y1, 3)),
            "card_bounds_x": (round(card_x0, 3), round(card_x1, 3)),
            "body_size": spec["body_size"],
            "n_bullets": len(spec["bullets"]),
            "objects": [bg_obj.name, bar_obj.name] + [p[0].name for p in placed],
        })

    # Top-right native Geometry Nodes live biological time & speed text (integer seconds, hidden by split_in_frame)
    clock_size = 0.156
    clock_rgba = _hex_lin_rgba("#F8FAFC", 1.0)
    tmp_obj, tmp_xmin, tmp_xmax, tmp_ymin, tmp_ymax = _make_text_obj(
        "_Tmp_Clock_Measure", "540 s (5×)", font_bold, clock_size, 0.0,
        clock_rgba, mat_text, col_fluor_hud, cam_narrative, 0.0, 0.0,
        space_line=1.10, align_x="RIGHT", align_y="TOP_BASELINE",
    )
    clk_w = max(0.50, float(tmp_xmax - tmp_xmin))
    clk_h = max(0.08, float(tmp_ymax - tmp_ymin))
    bpy.data.objects.remove(tmp_obj, do_unlink=True)

    clk_text_x = 3.08
    clk_x0 = clk_text_x - clk_w
    clk_y1 = 1.66
    clk_y0 = clk_y1 - clk_h
    clk_text_y = clk_y1 - tmp_ymax

    clk_obj = bpy.data.objects.new("HUD_05_TimeClock", bpy.data.meshes.new("HUD_05_TimeClock_Mesh"))
    col_fluor_hud.objects.link(clk_obj)
    clk_obj.parent = cam_narrative
    clk_obj.location = (clk_text_x, clk_text_y, -8.00)
    clk_obj.color = clock_rgba
    clk_obj.data.materials.append(mat_text)
    _configure_hud_flags(clk_obj)
    _build_live_timeclock_modifier(
        clk_obj,
        font_bold,
        mat_text,
        clock_size=clock_size,
        fluo_t0_frame=float(eval_bio_clock(BIO_RAMP_START)[0]),
    )
    _keyframe_hud_lifecycle(
        clk_obj, clock_rgba, int(fluo_in_frame), int(split_in_frame - 1), base_y=clk_text_y,
        total_frames=total_frames, slide_dy=0.0, fade_out_f=4, stay_until_end=False,
    )

    hud_00 = next(c for c in built_cards if c["id"] == "HUD_00_Vibrio_Facts")
    assert hud_00["card_bounds_x"][1] < 0.80

    hud_01 = next(c for c in built_cards if c["id"] == "HUD_01_Flagellum")
    slow_flag = next(c for c in built_cards if c["id"] == "HUD_SlowMo_Flagellum")
    assert hud_01["card_bounds_x"][1] + 0.10 < slow_flag["card_bounds_x"][0], (
        f"HUD_SlowMo_Flagellum overlaps HUD_01_Flagellum: {hud_01['card_bounds_x']} vs {slow_flag['card_bounds_x']}"
    )

    fluor_card = next(c for c in built_cards if c["id"] == "HUD_05_Fluorescence")
    assert fluor_card["card_bounds_x"][1] + 0.12 < clk_x0, (
        f"HUD_05_Fluorescence overlaps TimeClock: {fluor_card['card_bounds_x']} vs {(clk_x0, clk_text_x)}"
    )

    built_cards.append({
        "id": "HUD_05_TimeClock",
        "f_in": int(fluo_in_frame),
        "f_out": int(split_in_frame - 1),
        "card_bounds_y": (round(clk_y0, 3), round(clk_y1, 3)),
        "card_bounds_x": (round(clk_x0, 3), round(clk_text_x, 3)),
        "body_size": clock_size,
        "n_bullets": 0,
        "objects": [clk_obj.name],
    })

    # Bottom-right calibrated 200 nm scale bar for full-cell Act 9 (split_in_frame+ swaps to 3x2 200 nm bar)
    sb_len = (200.0 / float(fluor_view_width_nm)) * 6.40
    sb_x1 = 3.04
    sb_x0 = sb_x1 - sb_len
    sb_y0, sb_y1 = -1.46, -1.412
    sb_rgba = _hex_lin_rgba("#F8FAFC", 1.0)
    me_sb = _make_rounded_rect_mesh("HUD_05_ScaleBar_200nm", sb_x0, sb_x1, sb_y0, sb_y1, radius=0.014, segs=4)
    sb_obj = bpy.data.objects.new("HUD_05_ScaleBar_200nm", me_sb)
    col_fluor_hud.objects.link(sb_obj)
    sb_obj.parent = cam_narrative
    sb_obj.location = (0.0, 0.0, -8.00)
    sb_obj.data.materials.append(mat_text)
    _configure_hud_flags(sb_obj)
    _keyframe_hud_lifecycle(
        sb_obj, sb_rgba, int(fluo_in_frame), int(split_in_frame - 1), base_y=0.0,
        total_frames=total_frames, slide_dy=0.0, fade_out_f=6, stay_until_end=False,
    )

    sb_txt_x = 0.5 * (sb_x0 + sb_x1)
    sb_txt_y = -1.375
    sb_lbl, _, _, _, _ = _make_text_obj(
        "HUD_05_ScaleBar_Label", "200 nm", font_bold, 0.134, 0.0,
        sb_rgba, mat_text, col_fluor_hud, cam_narrative, sb_txt_x, sb_txt_y,
        space_line=1.10, align_x="CENTER", align_y="BOTTOM",
    )
    _keyframe_hud_lifecycle(
        sb_lbl, sb_rgba, int(fluo_in_frame), int(split_in_frame - 1), base_y=sb_txt_y,
        total_frames=total_frames, slide_dy=0.0, fade_out_f=6, stay_until_end=False,
    )

    built_cards.append({
        "id": "HUD_05_ScaleBar_200nm",
        "f_in": int(fluo_in_frame),
        "f_out": int(split_in_frame - 1),
        "card_bounds_y": (round(sb_y0, 3), round(sb_txt_y + 0.14, 3)),
        "card_bounds_x": (round(sb_x0, 4), round(sb_x1, 4)),
        "n_bullets": 0,
        "objects": [sb_obj.name, sb_lbl.name],
    })

    copy_objs = build_copyright_badge(col_fluor_hud, cam_narrative, font_reg, mat_text)
    built_cards.append({
        "id": "HUD_Copyright",
        "f_in": 1,
        "f_out": int(total_frames),
        "card_bounds_y": (COPYRIGHT_Y0, round(COPYRIGHT_Y0 + 0.12, 3)),
        "card_bounds_x": (round(COPYRIGHT_X1 - 1.5, 3), COPYRIGHT_X1),
        "n_bullets": 0,
        "objects": [o.name for o in copy_objs],
    })

    return built_cards
