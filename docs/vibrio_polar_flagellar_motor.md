# *Vibrio cholerae* Na⁺-Driven Sheathed Polar Flagellar Motor

> [!NOTE]
> All dimensions below follow our animation scale (**`1 BU = 1 nm`**) relative to the polar outer membrane surface (`d_inward = 0 nm` at OM outer leaflet, `+15.4–19.8 nm` at peptidoglycan, `+28–34 nm` at inner membrane). Structures synthesize high-resolution cryo-EM (`PDB 8Z60`, `8Z5N`, `8Z5V`, `8UOX`, `8UMD`, `8BRD`, `8ZYV`, `7AMY`, `9N8M`, `9GO6`) and *in situ* *Vibrio* cryo-ET (`EMD-8802`, `EMD-7924`, `EMD-21027`).

---

## 1. Rotary Torque Generation & "Run–Reverse–Flick" Mechanism

```mermaid
flowchart LR
    SMF["Peri. Na+ Gradient (Δμ_Na+)"] -->|"Na+ enters PomA5-PomB2 D24"| STAT["13x PomA5 Stators (r=24.15 nm)<br/>Always spin CW (view from outside)"]
    PG["PG Wall + MotX (T-ring 39 nm)<br/>+ FliL10 Cuff"] -->|"Unplugs PomB2 head"| STAT
    STAT -->|"34:5 (1:6.8) Inner Track (CCW Push)"| C_CCW["C-Ring FliG34 (46.2 nm OD)<br/>Spins CCW -> Forward Run"]
    STAT -->|"CheY-P Expands FliG to 49.0 nm (CW)"| C_CW["C-Ring FliG34 (49.0 nm OD)<br/>Spins CW -> Pulls Back + Flicks"]
    C_CCW --> AXLE["FliF34 MS-Ring + FlrP5 Prox. Rod<br/>-> FlgG27 Distal Rod inside C26 LPHT"]
    AXLE -->|"Universal Joint"| HOOK["55 nm Curved FlgE Hook (18 nm OD)<br/>inside OM Basal Sheath Bulge + O-Ring"]
    HOOK --> FIL["FlgK11L11 -> 16 nm L-Handed FlaA-E Filament<br/>inside Fluid 27 nm LPS-Coated OM Sheath"]
```

### How It Works Step by Step
1. **Stator Recruitment & Plug Release (`PomA₅PomB₂` + `FliL₁₀` + `MotXY`):**
   - Free `PomA₅PomB₂` stators diffusing in the inner membrane (IM) keep their `PomB` plug helices closed over the Na⁺ half-channels (`PDB 8BRD`, `8ZYV`).
   - Upon docking around the basal body at **`r = 24.15 nm`** (**`13` stator complexes**, `C₁₃`, `27.69°` spacing), each `PomB₂` C-terminal OmpA domain (**`PomB_C`**, `PDB 3WPW`) extends ~`14 nm` across the periplasm to anchor into **peptidoglycan (PG)** and clasp the outer SEL1-repeat **`MotX` arms of the T-ring** (`OD = 39.0 nm`, `PDB 8Z5N`). This opens the Na⁺ path.
   - A **decameric periplasmic `FliL₁₀` ring** (`OD = 10.6 nm`, `PDB 6AHQ`) wraps each `PomB₂` stalk right above the IM, stabilizing stators under viscous load (e.g., host intestinal mucus).
2. **Unidirectional Stator Stepping (`PomA₅` Always Spins Clockwise):**
   - Driven by an inward Na⁺ electrochemical potential (`~-130 to -180 mV`), Na⁺ binding/release at the invariant **`PomB Asp24`** site steps the intramembrane **`PomA₅` pentamer (`7.6 nm` IM waist → `9.2 nm` cytoplasmic torque bell)** **exclusively clockwise (CW viewed from outside)** at **1,000–1,700 Hz** (`~2,000–3,800 pN·nm` torque).
3. **Planetary Gear Switching (`FliG₃₄` C-Ring):**
   - **Forward Push (`CCW` rotor, default):** Without `CheY-P`, the top `FliG₃₄` ring sits at **`46.2 nm` OD (`r = 23.1 nm`)** *inside* the stator circle (`24.15 nm`). External planetary gearing from CW `PomA₅` drives the `34`-tooth C-ring **counter-clockwise (`+ω`)** at a `34 : 5` (`6.8×`) gear ratio, sending backward waves down the **left-handed (`L-type`)** helical filament to push *Vibrio* forward.
   - **Backward Pull & Buckling Flick (`CW` rotor, `CheY-P` bound):** `CheY-P` binding at `FliM/FliN` flips `FliG_MC`, expanding the C-ring top outward to **`49.0 nm` OD (`r = 24.5 nm`)** on the *outer* track of `PomA₅` so the same CW-spinning stators now drive the C-ring **CW**, pulling *Vibrio* backward. On switching back to CCW forward push, sudden compression **buckles the `55 nm` `FlgE` hook by ~90° ("flick")** to reorient the cell.
4. **Co-Rotating Core vs. Static Bushing & Fluid OM Sheath:**
   - The **fT3SS export apparatus** (`FliP₅Q₄R₁–FlhB₁` dome inside the MS-ring, `FlhA₉` nonamer ring, central `FliJ₁` stalk, `FliI₆` ATPase hexamer tethered by `6 × FliH₂` radial spokes to `FliN`) **co-rotates rigidly** with the `C₃₄` `FliF` MS-ring and C-ring.
   - **Proximal rod** (`FliE₆–FlgB₅–FlgC₆–FlgF₅`, reinforced by **5 `FlrP` LRR subunits**) transitions into the smooth **`13.0 nm` `FlgG₂₇` distal rod** spinning through the **static `C₂₆` LPHT bushing** (`FlgHI` + 3-tier sub-OM **`FlgO₂₆–FlgP₂₆–FlgT₂₆` H-ring** + **`MotXY` T-ring**).
   - Exiting past the extracellular **`O-ring` (`33 nm` OD)**, the **`18.0 nm` `FlgE` hook** bends inside a **fluid hollow bilayer basal bulge (`31 nm` OD)** continuous with the outer membrane, narrowing through **`FlgK₁₁–FlgL₁₁`** into the **`16.0 nm` `FlaA–E` filament** enclosed inside a non-spinning, LPS-coated **`27.0 nm` OM sheath**.

---

## 2. Quantitative Structural Reference Table (`1 BU = 1 nm`)

| Subassembly | Proteins & Stoichiometry | Axial Depth (`d_inward`, nm) | `ID / OD` (nm) | Kinematics | PDB / EMDB |
|---|---|---|---|---|---|
| **OM Sheath + LPS** | Outer LPS + inner phospholipid bilayer | `-4800 .. 0.0` (continuous w/ OM) | Bulge: `18.6 / 31.0`; Shaft: `16.6 / 27.0` | Non-spinning fluid wave | `EMD-8802`, `EMD-49128` |
| **O-Ring** | Exterior sheath-base OM cuff | `-4.5 .. 0.0` | `26.0 / 33.0` | Static | `EMD-8802` |
| **Core Filament** | `FlaA–E` (11-start L-helix) | `-4800 .. -68.0` | `2.0 / 16.0` | Rotor (`+ω`, CCW) | `9N8M`, `9X3V` |
| **Junction & Hook** | `FlgK₁₁L₁₁` + `FlgE` (55 nm) | `-68.0 .. -1.5` | `2.0 / 18.0 → 16.0` | Rotor (`+ω`) | `9GO6`, `8Z60`, `8Z5Y` |
| **H-Ring (3 Tiers)** | `FlgO₂₆` (outer) / `FlgP₂₆` / `FlgT₂₆` | `+6.6 .. +14.8` (sub-OM) | `21.2..38.4 / 30.4..48.4` | Static | `8Z5N`, `EMD-7924` |
| **L & P Rings** | `FlgH₂₆` (OM) + `FlgI₂₆` (PG) | `+0.5 .. +21.0` | `13.4 / 21.6` | Static | `8Z5N`, `8Z60` |
| **T-Ring** | `MotY₂₆` + `MotX₂₆` (`C₁₃` arm pairs) | `+12.5 .. +20.5` | `21.2 / 39.0` | Static | `8Z5N`, `2ZF8` |
| **Drive Rod + `FlrP₅`** | `FlgG₂₇` (dist.) + `FliE–FlgF` + `FlrP₅` | `-1.5 .. +30.5` | Distal `13.0`; Proximal `10.2` | Rotor (`+ω`) | `8Z60`, `8Z5W` |
| **MS-Ring** | `FliF₃₄` (`β-collar` + RBM1–3 + TM) | `+20.0 .. +34.8` | Collar `10.5/13.6`; RBM3 `23.4` | Rotor (`+ω`) | `8Z5V`, `8Z5X` |
| **13× Stator Unit** | `PomA₅` + `PomB₂` + `FliL₁₀` cuff | `PomA`: `+28.2..+38.8`; `FliL`: `+22.4..+28.2`; `PomB_C`: `+14.8..+20.2` | `PomA`: `7.6 / 9.2`; `FliL`: `7.8 / 10.6` (`r_stator = 24.15`) | `PomA₅` **CW (`-6.8 ω`)**; `PomB₂/FliL` static | `8BRD`, `8ZYV`, `6AHQ`, `3WPW` |
| **C-Ring** | `FliG₃₄` + `FliM₃₄` + `FliN₁₀₂` | `+34.5 .. +51.8` | CCW Top `38.4 / 46.2`; Bot `49.0` | Rotor (`+ω`) | `8UOX`, `8UMD` |
| **fT3SS Export Hub** | `FliP₅Q₄R₁B₁` + `FlhA₉` + `FliI₆J₁H₁₂` | `+28.0 .. +55.2` | `FliPQR`: `8.8`; `FlhA`: `16.2`; `FliI₆`: `10.2` | **Co-rotates (`+ω`)** | `6S3L`, `7AMY`, `2DPY`, `5B0O` |

---

Developed with Google Antigravity by Marek Basler — Biozentrum, University of Basel (https://www.biozentrum.unibas.ch/basler) · Licensed under the [MIT License](../LICENSE).
