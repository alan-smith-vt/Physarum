# Pi box (lidar rig): handoff, 2026-10-14 (evening), for the core reprint

The decision history lives in the Notes vault (`Reference/lidar-photo-rig-cage-handoff.md`), but **the desktop
doesn't have the vault**. Everything needed for the reprint is repeated here.

## Drop protection + bumper crush coupon (2026-10-26, not printed yet)
**Next step:** print `out/bumper_coupon.goo` (67 MB, already exported; ~40–45 min, 240 × 0.05 mm layers, 2.6 s,
usual fast/Tenacious blend). The printer didn't answer `sdcp.py status` on 2026-10-26; the user deferred the print.
Upload only stores the file: ask before `sdcp.py print`.
- **Goal (user):** best practice against minor bumps/drops, not 100 %. A Pelican-style case is the fully safe option.
  Nothing mounts above the core; the aluminium cage stays bare; a lidar-first fall from 4 ft is accepted. The core and
  battery are expendable (resin spares). What matters is the shock reaching the lidar.
- **Mid-360S specs (looked up):** no published shock or drop rating. Random vibration to ISO 16750-3 §4.1.2.4, IP67,
  −20 to 55 °C, 265 g, IMU ICM-40609 (±32 g max range from memory, unchecked; it clips in a hard drop). Ask Livox
  support for an internal shock level if a number is needed.
- **Physics used:** a 4 ft drop hits at ~4.9 m/s. Stroke for a peak of a g = h/(a/g) for a constant-force crusher, 2h/(a/g)
  for a linear spring. A rigid print on concrete gives several hundred g; 10 mm of bumper gives ~60 g for a 1 ft drop.
  Don't soft-mount the lidar: the lidar–core–GoPro chain must stay rigid for calibration. Pad the outside instead.
  Bottom-first is the best case (long, damped path through the core); a bottom pad is the most useful single bumper.
- **Decision:** a resin gyroid is far too stiff to act as a reusable spring (0.1–0.6 J elastic per cell vs 6 J for a
  2 kg rig dropped 1 ft), so use **sacrificial crush pads** that get reprinted after a hit. Sorbothane hemisphere feet
  (Isolate It, Amazon: 1" 70 duro 4-pack $18.95, 0.75" 70 duro 16-pack $32.95) remain the option for everyday
  set-downs. Rig mass isn't weighed yet: ~2 kg was assumed. Weigh it, and use 50 duro if it's under ~1.5 kg.
- **Coupon:** `designs/bumper_coupon.py` (viewer `/bumper`, generated at PREVIEW_SCALE 8). Sketch:
  `sketches/lattice_coupon_sketch.png`. The user approved only its red block, so the blue support block is not printed.
  - 12 cells, 20 × 20 × 12: 0.6 foot, uniform gyroid, 0.10 mm gap, 1 mm cap with ID dots (column count along −Z,
    row count along −X).
  - Columns: sheet 0.2 / 0.3 / 0.4 / 0.5 mm. Rows: period 4 / 5 / 6 mm.
  - The sheet uses a first-order distance (g/|∇g|), so t is in real mm at every period.
- **Tests (by feel, no scale hooks):**
  1. Snap each cap off: judge ease of removal and the underside finish. This doubles as the gyroid-support interface
     test, with one gap of 0.10 mm. Change `GAP` if the caps weld on or fall off.
  2. Lay the cap back on its block and press, stand on it, or drop a weight onto it. Note the crush load, cracks,
     and whether it crumples evenly or snaps.
- **Expected crush per cell** (Gibson–Ashby with a guessed blend Es ≈ 1 GPa, σy ≈ 35 MPa, so ±2–3×). Each entry is
  the crush force, then the g on a 2 kg rig if one pad takes the whole hit:

  | Period \ t | 0.2 | 0.3 | 0.4 | 0.5 |
  |---|---|---|---|---|
  | 6 | 230 N, 12 g | 435 N, 22 g | 675 N, 34 g | 915 N, 47 g |
  | 5 | 315 N, 16 g | 565 N, 29 g | 850 N, 43 g | 1170 N, 60 g |
  | 4 | 400 N, 20 g | 725 N, 37 g | 1090 N, 55 g | 1480 N, 75 g |

  Crushing 5 mm absorbs ~1–7 J. Mid-band (period 5, t 0.3–0.4): two pads take a 1 ft drop at ~30–45 g. The blend may
  crack rather than crumple; an optional plate of the same coupon in **pure Tenacious** would crumple more evenly
  (the user says pure Tenacious fights very thin features).
- **After the test:** pick the cell, then sketch a crush-pad cap for the core's bottom corners and vertical edges for
  approval (hard rule) before modelling.
- **Min feature (user):** 0.7 mm for mechanical features on a main print; sacrificial or decorative lattice can go to
  ~0.2 mm.
- **Service-print notes (same day):** for a farm print, MJF PA12 is preferred. `RESIN_HOLE_COMP` 0.35 is tuned to
  this printer, so MJF wants ~0.15–0.2 and a fit strip first. Rough per-rig cost: Craftcloud US $120–250 (7–12 days),
  Xometry/Protolabs $250–400 (3–7 business days). The gyroid walls trap powder or resin: make them solid or add drains.

## Stick collar: printing with printed hardware (2026-10-17)
`designs/stick_collar.py` (+ `stick_collar_check.py`, viewer /collar). Split cone collar on the Ø29.3 stick, seated
in the Ø43 floor hole. Shoulder hole stays Ø4.5 (user). Bore Ø29.0 + 1.0 split: the halves can't close on the stick
(~1.4 mm gap left per side), so the screws keep clamping. User: "exactly how I wanted it".
- **Brass inserts and M4s were at the office**, so `PRINTED_NUTS = True`: hex pockets in the insert half, and
  `stick_collar_hardware.py` prints 8 screws (custom Ø4.2 × 1.2 pitch thread, not M4: a 0.7 pitch tooth is under
  the min feature) and 16 hex nuts (7.7 AF × 6) in sets A–D = 0.10/0.20/0.30/0.40 radial clearance (tag holes
  1–4). All on one plate with the collar, 2.3 s, started 2026-10-17 ~14:20. Day-use only; zip ties are the backup.
  Start with set B. Set `PRINTED_NUTS = False` for the brass-insert version.
- Result not yet reported: ask which nut set fits and whether the collar holds.

## Power board: ordered from JLC (2026-10-17)
- `power_board/` (46 × 60, 4-layer), 5 assembled (Economic, top side), "Confirm Parts Placement" ON: **the user
  must approve JLC's placement preview within 72 h**; check U4 (TPS26631: the viewer's model looked rotated
  against the pin-1 dot). ~$206 incl. ~$48 US duty (DDP); UPS Express Saver.
- `make_bom.py` writes `fab/power_board_bom_jlc.csv` + `_cpl_jlc.csv`. All 12 "from memory" LCSC codes matched
  correctly. Fixed: through-hole J3/J4/J5 were placed by pin 1 (KiCad anchor); now shifted to the pin-row centre
  (`CENTRE` in make_bom.py), and JLC's viewer then lined them up.
- Mating parts on Amazon (user checking out): 3.5 mm 2-pin plugs (J3), XH pre-crimped kit (J4), PH 2.0
  pre-crimped kit with a 10P housing (J5). J5 → Pi: PH wires spliced to cut female–female Duponts (user has them).
  Pins 1–7 needed (3V3, GND, SDA, SCL, LIDAR_EN, SW_SENSE, KEEP_ALIVE); 8–10 (LIDAR_FLT, PD_PG, BUCK_PG) optional.
  The Pi GPIO mapping is not decided yet (do it with the Pi-side software).
- **v3 assumes the board works:** one 46 × 60 board replaces the PD trigger, buck, WAGOs and slack; three cables
  (bank USB-C in, Pi USB-C out, lidar terminal) + the J4 button lead + the J5 Pi lead. Bring it up on v2 first;
  keep room in v3 to fall back to modules if it fails. A Pi HAT version is a possible rev B once the circuit is
  proven (no Pi USB-C plug = no right-angle clash), not now.
- Resistor swap to Basic parts (R9–R12, eFuse window/limit) was considered and skipped: ~$12 saving.

## v3 layout, first modelling pass (2026-10-17)
Approved sketches: `sketches/pi_box_v3_layout_sketch.py`, `_back_panel_sketch.py`, `_trunk_sketch.py` (.png beside).
- **Modelled in `pi_box_bat_core_v3.py`:** `CAMERAS = False` (no cartridge openings / screws / pads). Power board
  `BRD` on the **-X wall** (Yr -55.5..-9.5, d 80..140, back face X -43.5 on two 2.5 mm standoffs with 45°
  undersides, parts facing +X, USB-Cs on the top edge so the cables leave upward; `brd_pt()` maps board coords).
  Not under the Pi: the Pi's port mouths are at d 102 and rigid plugs reach ~d 127 (USB-A) / 132 (RJ45 + boot)
  [MEASURE], overlay `pi_plugs`. **Power switch moved** to d 168, Yr -38 (was d 155, Yr -40.1) so the board's
  bottom-edge plugs clear it. Overlays: board + parts/mating-plug envelope, Pi plugs, UE300, M12 trunk, bank socket
  placeholder; stale trigger/buck/WAGO/camera overlays dropped. `pi_box_check` clean except the known flat-seat
  contact; sampled gaps: parts↔Pi 13, ↔Pi plugs 7, ↔switch 20, ↔trunk 15, J3 plug clears the tube.
- **Panel edge: L-hook approved** (`sketches/pi_box_v3_panel_edge_sketch.py`): neck 1.0, hook 1.6 × 2.0 turned
  inward (only 1.5 mm of wall outside the panel), 0.375/side clearance incl. comp, channel open at the floor end
  with a 45° flare, ~1.0 mm skin left outside the channel. **Modelled:** core channels (`_channel`) plus a 1 mm
  `HOOK_RIB` inside each corner (the strip holding the hook was only 0.6 mm), and `pi_box_bat_panel_v3.py` (front
  panel, gyroid fill; `panel_mask()` for the back panel later). Part check: 0 at nominal; only the anti-rattle bumps
  (d ~38) touch when grown.
- **Sliding floor reverted (user, 2026-10-17):** keep the v2 floor (`pi_box_bat_lids`) for its alignment features.
  `SLIDING_FLOOR = False`: walls end at DEPTH, glued M3 inserts in the boss cones, the three nub sockets (PINS) back,
  and the webs now notched for the floor collar (v2's 10.8 mm² clash that was filed by hand). Floor part check 0 at
  nominal (v2: 10.8). Quick-release still wanted: latches go on this floor instead of the 4 screws (sketch next).
- **Floor updates (user, 2026-10-17):** `ETH_CRADLE = True` (UE300 cradle + RJ45 opening on the v2 floor) and the
  core's UE300 seat ledge is back from v2 (holds it down with the rig inverted). Bank port window `PORT_WINDOW`
  widened 10 mm each end lengthwise: X ±32 (was ±22). Both are shared with v2's files.
- **Floor: fixed part + battery door (user's sketch, 2026-10-17; supersedes the 2-latch/pins version):** floor
  (`pi_box_bat_lids`, `FLOOR_SPLIT`) splits at the battery rib (`SPLIT_Y` 30.5). Fixed part keeps the stick hole,
  collar, rails, nubs and UE300 cradle; 4 M3 screws into glued inserts at `FLOOR_BOSSES` (Pi-side pair at Yr -51.5 +
  a new pair on the rib's -Y side at Yr 24, X ±44). Its top half laps 2 mm over the door edge so the door closes
  flush. Door = the strip under the bank (Yr 30.9..62, holds the widened port window): hinged on the +X wall
  (placeholder 25 mm butt hinge, knuckle at the bottom outer corner; 2 M3 inserts in the wall, 2 M2 pilots in the
  door), one draw latch on the -X wall (body pad + 2 M3 inserts at d 145/157; catch on the door's ear). Two print
  pieces. M12 trunk loops shortened to d 166 to clear the new bosses' cones: ~87 cm of 95 (backup: core channels).
  Bank socket placeholder moved to fixed structure by the rib. [MEASURE] hinge + latch models.
- **Back panel built:** `pi_box_bat_back_panel_v3.py` (viewer /v3back; front panel /v3panel): L-hook edges, 5 mm
  frame, Ø59 disc with a Ø46–56 × 0.8 MagSafe recess in the outer face (prints on the plate side), 4 mm braces,
  braced window X -40..12, d 142..175 over the button [MEASURE display]. Max layer ~7,400 mm². In the part check.
- **Decided, not modelled yet:** warm swap (switch off → swap); bank USB-C via a panel-mount socket at the chamber's
  floor end (position [MEASURE]: the bank cord leaves at its top end, length unknown); M12 trunk (~95 cm, Ø10,
  25 mm U tested OK) as full-height ellipses in the side bays, 2 turns +X, 1 turn -X; breakout leads + slack on the
  -Y board side; backup = channels through the core between bays for bigger loops, maybe floor holes for outside
  routing. Back (+Y) panel: open frame like the v3 floor, Ø56 MagSafe ring recess centred, phone portrait (covers the
  window, comes off to read the battery), braces framing a display + button window (display position [MEASURE]).
- **Next:** pick the hinge + latch and set their holes; resolve the
  battery-seat clash; floor RJ45 cutout for the UE300; trunk vs battery stop ribs (touching).
- **[MEASURE] at the office:** M12 split point + splitter size, bank cord length/exit, bank display position, phone
  model, plus the caliper list below.

## Printer camera
`python sdcp.py camera` works at full rate. ffmpeg log level is now `fatal`: the "non-existing PPS / no frame!"
lines while it waits for the first keyframe are normal and hidden.

## 2026-10-16: fit problems, part-vs-part check, calipers, v2 as built
- **Printed v2 floor clashed with core v2:** the collar ring (r 23.8–25.6) runs through both webs at X ±24
  (10.8 mm² at nominal). The user filed it to fit; no floor change. **Cause:** `pi_box_check` only tested bought-part
  overlays against the core; no printed part was ever tested against another. **Fixed:** `part_check()` in
  `pi_box_check.py` now tests the floor (lids or v3) and both panels against the core at nominal size and with both
  sides grown 0.175 / 0.35 per side. Add every new printed part to `_parts()`.
- **Panels didn't slide** (the user sanded bevels on): grooves were sized for 1/8" sheet, the bumps reach 0.3 into
  the slot, there was no lead-in, and the panels bow. Modelled (awaiting the user's look in the viewer):
  `PANEL_BEVEL` 0.8 on the long edges, `PANEL_LEAD` 1.2 on the top edge and corners (`pi_box_bat_lids.panel`);
  v3 floor `TONGUE_BEVEL` 0.5, `TONGUE_LEAD` 2.0, `FRONT_LEAD` 0.8; core v3 `GROOVE_FLARE` 1.5 at the floor
  grooves' -Y mouth.
- **Calipers (user):** recorded in `MEASURED` in `pi_box_bat_rig.py`: PD trigger 55 × 30 (thickness not yet),
  20 mm rigid cord each end; buck 46 × 32 × 18 + 260 mm USB-C lead; 2 × WAGO 221-415 (5-way) 29.8 × 18.3 × 8.5,
  1 × inline 35 × 8 × 8; switch 40 deep incl. plug (Ø16 hole perfect); UE300 71 × 26 × 16, 35 flex cord,
  32 rigid USB-A head. Overlays resized round their OLD centres only; they don't show the as-built layout yet.
- **v2 as built (PD trigger and buck glued in, user 2026-10-16):** buck roughly where the UE300 was planned
  (+X, Pi side of the web, on the floor); PD trigger on the other side, behind the battery near the top of the core;
  all WAGOs below the PD trigger; most cable slack bundled on the far side of the battery chamber. **v3 is free
  to differ.** Still to do: move the overlays to these positions (confirm with the user) and route the cables.

- **Lens shrouds must stand slightly proud of the lens front** (user, 2026-10-16): cam 0's lens (the one facing
  the desk in the first live view) got scratched on the bench. v3 / any reprint: guard ring past the lens tip,
  still outside the 160° view.
- **cam0's lens sits skewed in its cartridge** (Kalibr, 2026-10-16: optical centre ~53 px below the image centre,
  repeatable), and the **shroud blocks part of the right side of its view**. cam1 is centred and clear. v3: hold
  the lens square in the cartridge, and check the shroud clears the full 160° cone from the real optical axis. The
  user plans new cameras for v3.
- **Camera orientation:** with the rig upright both images are landscape and need **no rotation** (raw frames).

## v3 requirements from the field (user, 2026-10-17)
- **Panels: T-shaped edge in a matching T-channel in the core,** replacing the planned chamfer-into-slot. With the chamfer, the panel flexes and pops out of the slot too easily. A T-edge is captured in both directions and can only slide in and out lengthwise. Keep the lead-in bevels on the sliding end (`PANEL_LEAD`), and size the T clearance with the part-vs-part check plus print oversize.
- **Floor: quick release for hot-swapping battery packs in the field,** instead of 4 screws. Use an **off-the-shelf latch** (e.g. draw/toggle latches, or quarter-turn fasteners), not a printed compliant snap: it has to hold the battery's weight under impact (a dropped or knocked rig). Keep the floor's sliding tongues for location, and let the latches take the load.
- Both: sketch for approval first (hard rule). Both affect `pi_box_bat_core_v3.py`, `pi_box_bat_floor_v3.py` and the panel.
- **Tracking cameras: drop them from v3 (user decision, 2026-10-17),** unless a test on the v2 rig before v3 is built shows they measurably improve accuracy.
  - **Evidence so far:**
    - Camera-fused odometry gave no measurable gain on the office walk (one camera made a storey worse).
    - Lidar + IMU alone held through a spiral staircase.
    - Blur prediction now uses the GoPro's own EXIF exposure.
  - **The only open case:** featureless spaces (plain corridors, garages, tunnels). Test there on v2 with lidar-only vs lidar + camera.
  - **What dropping them removes:** both camera boards, ribbons and cartridges (`pi_box_cam_cartridge.py`), the lens shrouds, the Kalibr calibration, and ~1.9 GB of data per 18-minute walk.
  - **Before modelling v3 around them,** check the decision hasn't been reversed. AprilTag loop closure would move to GoPro photos or retroreflective tags in the lidar intensity.
- **GoPro mount: Arca-Swiss quick release (decided 2026-10-17).** The GoPro must come off for storage and go back in the same orientation, because the GoPro↔lidar calibration depends on it. GoPro-style buckles attach through the pivot fingers, so they're out.
  - **Parts:** a 50 mm Arca screw-knob clamp plus its all-metal plate (e.g. Fotasy CL50_PU50).
  - **The plate stays on the camera permanently;** the clamp is the quick release.
  - **Camera ↔ plate:** the 1/4" screw tightened firmly, plus a paint-marker witness line across the camera and plate.
  - **Clamp ↔ aluminium cross plate:** the cross plate's 1/4" hole, with medium (blue) threadlocker on the screw and a thin layer of two-part epoxy between the faces (scuff the anodising first). Rigid on purpose: no rubber, cork or VHB, because compliance would let the camera move off its calibration. Also a witness line across the clamp and the cross plate.
  - **Upgrade only if a witness line shows movement:** steel dowel pins, never printed ones.
    - For the clamp: pins in the cross plate engaging the clamp base's anti-twist slot beside the screw. Measure the slot width and its offset from the screw centre with calipers.
    - For the camera: pins in the plate engaging the GoPro's two alignment holes beside its 1/4" thread.
- **Proposed, not decided: tilt the lidar 45° on the stick so its axis points forward (user proposal, 2026-10-17).** The stick is carried at ~45°; the tilt makes the lidar's axis horizontal and pointing in the walking direction.
  - **Why:** the Mid-360 sees a band from −7° to +52° off its equator, all the way round. Pointing the axis forward turns that into a ring 38°–97° off the forward direction: floor, ceiling and both walls in every direction, and **nothing behind**: the operator, stick and arm fall outside it.
  - **The problem it fixes:** walk 3 (2026-10-17, attic down 3 floors and back) showed the operator inside the field of view at a steady 0.7–0.8 m (azimuth 50°–100°, 60–80% of returns there). FAST-LIVO2 lost the climb back up in 2 of 5 identical runs. Masking the operator in software made it worse, so removing them optically is the cleaner fix.
  - **Costs to check:** a 38° blind cone straight ahead (facing a wall on a landing or a dead end loses the frontal constraint); the GoPro's view and where the cage posts fall in it change with the mount; any v3 cage geometry follows from the angle.
  - **Target environments (user, 2026-10-17):** mostly industrial and outdoor; tight stairwells are an outlier. **Basement corridors with pipes are the priority test:** long corridors are where lidar odometry drifts along their length, and the forward-axis ring sees the walls, floor and ceiling close as you pass (pipes, hangers, doorways), with its blind cone pointing down the corridor where there is little to see anyway. A third carry to test alongside: **overhead** (stick up, rig above the head at 30–45° forward tilt, GoPro clear of faces), which hides the operator in the lower blind cone but loses the nearby floor (weaker outdoors) and risks clearance on low pipes. The same corridor walks are also the featureless-space test for the tracking-camera decision above (the v2 cameras record anyway).
  - **Gate before modelling:** walks on v2 holding the stick level (axis forward) versus the normal carry (and overhead), in a basement corridor first, then a stairwell and outdoors. Compare how many operator returns are in view (`near_map.py` pattern, Notes `Reference/Lidar Rig Session Processing Handoff 2026-10-17`) and whether FAST-LIVO2 holds the climb across repeat runs (`rig/fusion/sweep_fastlivo2.sh` in PSViewer). Sketch for approval after that (hard rule).
- **Future maybe for v3: phoneless mode (user, 2026-10-18; concept only, nothing modelled).** A backup display for
  sites where the phone can't come in. **Depends on the tracking-camera decision:** a rig with cameras permanently
  in the case can't go onto those secure sites anyway, which removes most of the reason for this mode.
  - **Display:** 2.42" SSD1309 128×64 OLED (I2C 0x3C, no clash with the INA226 at 0x40; 3V3 only, because the
    module's pull-ups would put 5 V on the Pi's SDA/SCL). Shares J5's SDA/SCL wires. Shows "lost tracking" plus a
    very reduced coverage map. A beeper was rejected (can't be heard on industrial sites, annoys people in offices),
    and so was vibration (it would add noise to the lidar IMU's data).
  - **Back panel split in two** (`sketches/pi_box_v3_back_panel_split_sketch.png`): both pieces slide up the same
    L-hook channels.
    - **Top piece, d 14..66:** carries the module, which goes in from OUTSIDE because there's only ~1.2 mm between
      the panel and the bank. The PCB sits in a ~1.6 mm pocket held by 4 M2 self-tappers, the glass stands ~2 mm
      proud, and the board's back parts go through cuts into the gap. Wires run over the bank top (d 14..22,
      beside its cord) to the upper web slot (|X| 30..41, d 24..34) and on to the Pi.
    - **Lower piece:** the MagSafe ring as high as it goes (centre d ~100.5, disc d 71..130, raised 2.5 mm so the
      phone clears the glass) and the bank window (d 142..), which is now clear of the disc.
    - **Phone:** portrait, d 38..186, ~2 mm past the floor. It covers the display, and the phone replaces the
      display whenever it's fitted.
    - [MEASURE]: the module (PCB, glass, holes, height of the back parts), the bank display, the phone.
  - **Switch scheme (software only).** The board reports switch position on SW_SENSE, and the Pi holds power via
    KEEP_ALIVE, so the Pi decides what each switch action means:
    | | Idle | Recording |
    |---|---|---|
    | switch off and held (>~2 s) | shut down | end run cleanly (stop, LIDAR_EN low, flush, metadata), shut down |
    | quick off→on (~1.5 s) | start a phoneless run | future: "mark this spot" event (loop-closure hint) |
    The button LED is wired to SW_ON, so it can't show the Pi's acknowledgement; use the display.
  - **Normal boot expects the phone and waits indefinitely.** A phoneless run needs the explicit gesture: no timeout,
    and no accidental run because the phone was slow to connect or left in the car. "Phone present" means the app
    is connected, not just a DHCP lease.
  - **LIDAR_EN:** R13 holds it low, so the lidar stays unpowered until a run starts. Drop it at run stop, not only at
    shutdown. Phoneless start on the display: "Lidar starting…", then "Hold still" (IMU init), then "Recording ✓".
    Time the Mid-360's power-on-to-first-points on v2. The GoPro keeps its own controls; maybe sync its clock
    over BT at boot, in parallel, and flag a failure on the display.
  - **Hard reset:** a frozen Pi holds KEEP_ALIVE high, so the switch can't cut power. Pull the bank cord, which
    comes out of the floor for warm swaps. Enable the Pi 5 hardware watchdog. Record in a format that survives a
    power cut: rosbag2 MCAP with chunked writes, run metadata written at start, and a check at the next boot that
    reports "last run ended by power loss".

## ⚠ BUG THE USER FIRST: caliper session before any more v3 work (user request, 2026-10-15)
Ask them to grab calipers and measure the misc components, so v3's cable routing is designed ahead of time
instead of cable-management Tetris at assembly. Every `[MEASURE]` in `pi_box_bat_rig.py` / `pi_box_bat_core_v3.py`
/ `pi_box_cam_cartridge.py`, roughly in order of how much they drive routing:
- buck (36 × 10 × 45 guessed) and its in/out leads; both WAGO 221-413s with wires in; PD trigger + its plug/coupler
- power switch body length and thread (with the soldered leads), LED/pigtail exit
- the right-angle USB-C plug (and adapter) that clashed in v2: length from the Pi edge, height, cable exit
- camera ribbons (length; fold allowance), M12 plug length and lidar cable Ø; lidar RJ45 + boot and ferrite
- Active Cooler height; battery bank height (`BAT_H_MARGIN`) and its built-in cord exit
- inserts: M2 (`CAM_INSERT_D/L`), M2.5 (`PI_INSERT_D`), M4 (`M4_INSERT_D/L`); screw lengths on hand (M2×5/6/8,
  M4×16/18); M4 truss head Ø (`HEAD_D`); lens holder size (`CAM_WINDOW`)
Then turn the measured parts into overlay boxes and route every cable in the model before printing v3.

## How the user wants you to work (hard rules)
- **Show a design change visually before modelling it.** Use a dimensioned sketch, section or figure, then wait
  for approval. If a fix has more than one plausible shape, approval covers only the direction, so sketch the
  concrete geometry first.
- **After modelling, show it in the viewer first** (`python generate.py pi_box_bat_core`, then open
  http://localhost:5555/battery). Run the clash check, path checks, area scans or exports only after the user
  has looked at it.
- **No extra pieces unless asked.** For example, a separate camera cartridge or plug was rejected outright.
- Commit and push as you go. Push with `git -c sendpack.sideband=false push`.

## Assembly paused 2026-10-15 evening: the user is printing the last bits at home
- **Wiring done**, including the power switch (Gebildet 16 mm latching, 5-wire pigtail, colours confirmed with a
  meter): **green = C** (from the PD trigger +15 V, via an inline WAGO), **yellow = NO** (to the + WAGO with lidar +,
  buck + and red), **white = NC** (unused, insulated), **red = LED +** (on the NO side, so the ring means "powered"),
  **black = LED −** (ground WAGO). Ground never goes through the switch.
- **Cameras verified in the box** over SSH (guest Wi-Fi, `lidarpi` at 172.16.25.240): both OV9281s are listed
  (index 0 = CAM0 `i2c@88000`, index 1 = CAM1 `i2c@80000`), both stream 1280×800, sharp, focus held after
  the filed seats. `throttled=0x0` with the switch in the loop. Which camera is −X / +X is **not** mapped yet
  (cover one lens and re-grab).
  - **Gotcha:** `rpicam-still` JPEGs come out solid black (every pixel 1) on these mono sensors. Use
    `rpicam-vid --codec yuv420` (or raw) frames; they're fine.
- **Inserts:** M3 Ø4 × 4 in the floor bosses; M2.5 in the Pi posts at d 75.5 (×2) and in the flip adapter at
  d 133.5 (×2, set before gluing the adapter), none in the unused d 17.5 posts; M2 × 8 in the camera bosses.
- **Cross:** the user is flying the hand-countersunk 4.76 cross on Monday with a ≥1 mm ¼" washer under the CAMVATE
  mount (otherwise the 13.6 mm screw bottoms out ~0.2 mm before clamping), red Loctite and a witness mark. That
  supersedes "Don't fly it" below. `cage_v4.py` (hub 8.0, csk from the lidar face) is modelled and was shown in the
  viewer; it's the spare / long-term part. Layer-area check and `.goo` not run yet.
- **Not modelled yet:** the Pi flip **post + arch adapter** (d 133.5, X ±24.5). Sketch it for the user first
  (hard rule), then viewer, then checks. Its M2.5 bores: caliper the inserts first (`PI_INSERT_D` is [MEASURE]).

## Next session (2026-10-16): assembly
- Camera inserts: baking powder + CA experiment (see "Camera M2 inserts" below): dry run first, light powder, CA in
  last, one press with the board as the jig, pull straight out if it binds, lens capped, soda collars after.
- Cable routing by hand in v2 (and take notes / photos for the v3 routing). Then the caliper session (top).
- v3 renders: `PI_BOX_V3=1 python -m designs.pi_box_export`, then Blender with `PI_BOX_V3=1` and an ABSOLUTE
  output dir (relative paths silently go elsewhere). Smoky-black material is a placeholder: revisit once the
  75 % Fast smoky black + 25 % Tenacious clear blend is actually printed. Turquoise matches the clear-blue print.

## 2026-10-15 night: new resin, panels + floor printed
- **Exposure 2.3 s** for ELEGOO ABS-like clear blue + Siraya Tenacious clear 75/25. `exposure_test` (2.5 s, gray
  100–50 %): row 1 (100/90/80 %) all pins, 70 % lost pins, 50 % printed only the base; 90 % best. **The vat ran
  unheated (~22→25 °C, heater not on, not deliberate).** Keep the heater off or re-check exposure if it's turned on.
  Set in `pi_box_bat_lids.py` and `pi_box_bat_panel.py`.
- **Panels (2×) printed** at 2.3 s, 16 min each. **They bow ~3 mm (edges up)** after washing. Fix: tape flat over a
  ~1–1.5 mm centre shim and cure each side 3 min. Post-cure for clear: 2 × 3 min (old blend was 2 × 4).
- **Floor reworked and printed** (`pi_box_bat_lids.py`):
  - Plate is a sheet gyroid (`FILL_T` 0.27, walls' 12 mm period) outside `_floor_keep()` (the flange recipe):
    peak 10,057 → 6,840 mm². Still a sharp step at the plate top (6,497 → 397). If it delaminates, add a 1 mm fillet.
  - **M4 through-holes** (`SCREW_CLEAR` 4.5) in place of the M3 counterbores. The plan: pull the loose M3 inserts,
    drill the core bosses through, counterbore from the top inside the box and seat an M4 insert against the shoulder
    (screw pulls it into resin, no glue in the load path). Use M4×16 (tip flush with the boss cone) or M4×18;
    M4×10 would need ~12 mm of counterbore. **Need:** M4 insert OD and length.
  - **Alignment nubs** Ø3 × 3, 0.6 chamfer, in place of the dowel holes (the dowels were loose in the core).
  - **UE300 cradle off** (`ETH_CRADLE = False`, also the RJ45 opening). The full rail is restored there. Space in
    the core is short; where the adapter goes is undecided.
- **Camera M2 inserts pull out** (putting lens caps on pops all four). Monday fix (user): baking powder light coat +
  CA, board pre-assembled on the screws as the jig, one press, soda collars afterwards. Tape the lens (CA fumes frost
  optics). v3: cameras as separate panel inserts screwed from outside.
- **v3: remove all the cable clips** (`CLIP_RIB_DS` clips, big and small). User, 2026-10-15: not helpful, and the
  core is too short on space to work around them. Supersedes "tighten the small clips" under core v2 results.
- **v3 concept modelled (not checked):** `pi_box_bat_core_v3.py` + `pi_box_cam_cartridge.py` (viewer /v3, /v3cam).
  Cameras back at Yr −16.5 as cartridges inserted from outside (pointed-top wall opening, flange with 3 × M2
  self-tapping); board held by M2 screws from outside into an M2 insert used as a nut behind the board
  (M2×8 [MEASURE]). Pi +6 X → 24 mm for the right-angle USB-C + adapter. Clips, camera ribs, UE300 seat removed.
  Open: counterbore-to-window wall in the cartridge is only ~0.4 mm.
  **Ribbons (decided, user 2026-10-15): both camera connectors stay DOWN** (identical cartridges). The ribbons
  run flat, parallel to the panels, with flat folds: the far (+X) camera needs one 45° fold to run behind the
  Pi; the near (−X) camera takes three folds, which leave slack free. A sideways exit would save a fold but
  need an exact length or bulge against the panel. Fold each crease once, ≥5 mm from the stiffened ends, tape it.
- **v3 sliding floor modelled (not checked):** `pi_box_bat_floor_v3.py` (viewer /v3floor) + core v3 grooves.
  Floor between the camera walls, slides in from −Y, 1.5 mm edge tongues in inner-face grooves (stop near +Y);
  walls run 5 mm past the interior bottom (d 180 unchanged), the 2 mm ledge under each groove is the safety net.
  M4s are primary: through the floor into M4 inserts seated on a shoulder from the top of each boss
  (`M4_INSERT_D/L` [MEASURE], M4×16). No collar, rails, nubs or dowels. Panels go in first, stand on the floor.
- Tool bugs: `to_goo.py`/`sdcp.py` need `PYTHONIOENCODING=utf-8` (→ in prints); `to_goo --gpu` fails on a
  constant `lambda: True` piece (`exposure_test`); use CPU for that one.

## Status
- **Core v2 printed clean (2026-10-15).** See "Print results: core v2". It's in use. The camera seats were filed
  to fit.
- **No core v3 (user decision, 2026-10-15).** The "v3 fix" notes below are a record only. The right-angle USB-C plug
  hits the −X camera board, so the plan is to **flip the Pi 180° in its plane** (USB-C to the +X edge, d ~126).
  Its port-end holes reuse the existing lower posts (d 75.5). The two free-end holes (d 133.5, X ±24.5) get a
  printed **post + arch adapter glued to the inner core**. If the existing posts don't work out, print a second
  adapter and glue both. Overlay study: `PI_FLIP=1 python generate.py pi_box_bat_core`. The user is mocking up the
  cable routing with two screws first.
- **UE300 after the flip: its cord doesn't reach.** The port moves to X −12, d 48 and faces the flange. That leaves
  93 mm in a straight line from the plug top to the cord exit, plus a U-turn, against 38 mm of cord (½" rigid plug).
  **Not needed for Monday:** it's the office link, there to save wear on the M12 plug. Plan: a "uni" USB 3 gigabit
  adapter (body 53 × 24 mm, thickness [MEASURE]; 142 mm cord, plug excluded), which reaches from the floor cradle
  with ~15–30 mm of slack. It's smaller than the UE300 cradle, so glue it to the cradle's sidewalls. Reprint the
  floor later only if needed.
- Core reprint started 2026-10-14 night from the commit after `e572396` (flat seat; cord and lidar cable re-routed
  inboard over it, |X| < 22; clash check clean apart from the bank's intended contact at d 22). Layer areas, read
  from the .goo: peak 7,117 mm² (flange, 0–4 mm), a single −25% step to 5,319 at 4.00 mm (plate top, the fillet
  ramps it after that), and 950–1,800 above 25 mm. 3,600 layers at 2.6 s. Check on it with `python sdcp.py status`.
- **First core printed 2026-10-13/14** (Physarum `1b3f47e`). It stays as the mock-up. Problems found:
  1. The flange delaminated ~5 mm up.
  2. The inset camera seats can't be assembled.
  3. The Al spacers just barely don't fit.
- **Reprint planned for tonight (2026-10-14)**, but there is a blocker (see "Uncommitted / open" below).
- The floor and panels aren't printed yet. Panels come last, after everything else works.

## Changes since the first print (committed, on main)
- `32d5072` **Spacer bores Ø8.6:** `SPACER_FIT = 0.25` on top of `RESIN_HOLE_COMP` 0.35, for both plate and boss bores.
- `fa95b66` **Cameras moved to the −Y corners**, over the corner M4s:
  - `CAM_YR ≈ −40.1`, `CAM_D = 30`. The board's −Yr edge sits on the panel-slot solid band.
  - `CAM_RIB_Y = CAM_YR + 14`. Ribs are unclipped; the +X rib stops above the UE300.
  - Ø `HEAD_D` vertical bores run through the camera blocks over the M4s.
  - `CLIP_RIB_DS = (55, 80, 104)`. Clips and the USB-C/ribbon routes were re-routed.
  - Assembly order: box on, corner M4s up through the bores, then cameras, then the Pi. To take the box off,
    the cameras come out first.
- `d5e86cb` / `89bbec6` **Power switch** at y = `CAM_YR`, with a square solid pad (`SWITCH_PAD_R = 12.5`).
- `3a24da0` **Open flange**, the fix for the delamination:
  - The plate keeps only what the body hangs off: walls, rims, bosses, webs, tube and camera blocks, plus rings
    round the M3 recesses, a 3 mm perimeter band, a ring round the well, panel-midpoint spokes to the tube, and a
    diamond between the edge midpoints.
  - Organic windows (`_flange_field`: gaussian blur + EDT at 0.1 mm), plus a 3 mm quarter-round fillet into the body.
  - The plate went from ~9,700 to ~6,400 mm² per layer. The suction vents were dropped.

## Uncommitted / open in this working tree (committed with this handoff, read carefully)
1. **Tube bore Ø52 → Ø43 (`WELL_R` 26 → 21.5, `TUBE_T` 2 unchanged). APPROVED; the user inspected it in the viewer.**
   - The tube is a safety grip over the monopod's hard ring (~Ø42, 10 mm below the top); the foam grip below it
     gets padded.
   - Webs, Pi standoffs, flange ring and spokes, and the floor collar all follow `WELL_R` automatically.
   - The monopod stand-in in the rig overlay has its ring set to Ø42. It's a clash-check reference only.
2. **Flat battery seat. BLOCKER, NOT RESOLVED. Don't print it as it is.**
   - Problem: the bank sits 5–10 mm lower than designed. Its rounded corners slide past the 45° shoulders.
   - The user decided on a flat seat (no 45° slope) reaching 10 mm further in. The current code does that:
     - `BAT_SHOULDER_X = 23.5` (was 33.5)
     - `_rail()` uses `Half(0, 0, 1, BAT['d0'])`, i.e. solid for all d ≤ d0 = 22
   - **The clash check fails:** the PD trigger (d 14–18) and the lidar cable (d 11.7–19.6) run through the new
     solid, and the bank touches the seat at d 22 as intended.
   - The user said "not fixing it right now". Before printing, **sketch the options for the user**. For example:
     - a thin flat ledge at d0 with a 45° taper back up to the wall, kept out of the cable/trigger paths
     - a flat seat only on the rail band that's clear of the cables
     - revert to the 45° shoulders and pad the bank instead
   - Don't pick one yourself.
   - Bank facts (user, 2026-10-14):
     - The bank's **ports are on the bottom** (floor end).
     - A single permanent built-in cable leaves the **top**. It can fold 180° in the worst case.
     - The bank is 74 wide (|X| ≤ 37) and spans Yr 30.8–55.8.
3. **The layer-area scan hasn't been run on the new geometry** (see the printing rules below).

## Checks
- Clash check: `python -m designs.pi_box_check pi_box_bat_core`. It was clean before the seat change.
- Path check: a scratch script on the laptop checked the camera insertion path, the key path and the Ø9.8 head
  path. It isn't in the repo. Re-derive it if needed, or ask the user.

## Resin printing rules (Saturn 4 Ultra 16K)
- **Current blend (from 2026-10-15):** 75% ELEGOO ABS-like clear blue + 25% Siraya Tech Tenacious clear.
  Being calibrated now (`exposure_test`), so the numbers below are for the **previous** blend
  (Siraya Tech Fast gray + Tenacious Lava black, 75/25) until re-measured.
- **Exposure:** 2.4–2.6 s, with 20 s bottom layers. The core printed at 2.6 s.
- **Printable area:** the LCD image is 211.7 × 118.4 mm. `to_goo` refuses anything larger.
- **Keep every layer under ~8,000 mm².** Two prints split near that size: the v2 base plate (~8,000) and the
  first core (~9,700 solid flange, split ~5 mm up). Check the per-layer area before printing.
- **No sharp jumps in layer area.** The core split where it dropped from 9,700 to 3,800 mm². Ramp changes over a
  few mm with fillets, chamfers or tapers.
- **Holes:** vertical holes get +0.35 on the diameter (`RESIN_HOLE_COMP`). Horizontal holes get an extra +0.2 in
  height (`HORIZ_HOLE_EXTRA`).
- **Holes near the build plate need ~+0.25 more** (elephant's foot from the burn-in layers):
  - Spacer bores starting in the flange: Ø8.0 + 0.35 was just too tight, so they're now Ø8.6 (not yet test-fitted).
  - M3 insert holes at the far end: Ø4.0 + 0.35 is slightly loose (~0.1–0.2), which is good for glued inserts.
  - The allowance may scale with hole size; there's not enough data yet.
  - A small chamfer at the hole mouth on the plate face is an alternative.
- **Resin change (done 2026-10-15):** now ELEGOO ABS-like clear blue + Siraya Tech Tenacious clear (see top). Clear cures deeper and bleeds more than black, so redo the
  exposure test and one hole-fit print (spacer bore, insert hole) first. Expect a shorter exposure and different
  hole allowances. Print the coupons in the new blend too.
- Glue inserts with CA (superglue), not threadlocker. Wash and fully post-cure before gluing.

## Print results: core v2 (reprint of 2026-10-14 night, checked 2026-10-15)
- **Clean print.** The open flange held, with no delamination at the flange or at the 4 mm step.
- **Minor delamination under the floor screw seats on the Pi side.** The battery-side seats line up with a rib and
  printed clean. If there's a v3, give the Pi-side seats a rib or web underneath, or ramp them in.
- **Surface:** no terracing on the flange fillet or chamfers, so Z-AA isn't needed (see Modelling notes).
- **Spacers:** fit the Ø8.6 bores. The plate-face allowance is confirmed.
- **Cable clips:** the big clips are exactly right for the M12. The small clips are a little too big to clip onto
  the smaller cords. Tighten them for v3.
- **Battery:** fits on the flat seat with ~1 mm vertical and ~2 mm horizontal clearance (totals, not per side).
  The plan is to pad the bank's edges for a snug fit. No geometry change.
- **Camera seats: the only major issue.** Each camera board has two small nubs, one on either side, where the lens
  screws attach to the PCB. They hold the board ~4 mm off its seat. The user filed the seats down to fit this
  print. **v3 fix:** two horizontal bores in each camera seat, centred vertically between the screw holes, for
  clearance.
- **Not checked yet:** the thread inserts haven't arrived (`PI_INSERT_D` / `CAM_INSERT_D` are still [MEASURE]).

## Test-fit results on the first core (2026-10-14)
- **Pi:** standoff alignment passes with the real board. The insert bores take an M3, so they're ≥ Ø3.0. The deeper
  clearance section is about Ø3 (an M3 would thread it, as expected).
- **Camera bosses:** M2 passes. Hole alignment is **not** checked, because removing the lens would lose its
  focus. The user is gambling on it.
- **Lidar:** the M3 head recesses line up. The printed base plate still uses the lidar's own M3 screws, whose
  heads drop through the recess area. On the metal plate, M3 button heads will sit on top and use the recesses.
- **M3 floor inserts (Ø4):** slightly loose in their holes. Good as it is.
- **Arriving Friday:**
  - power switch: test the hole and pad
  - UE300: test the cradle and jack opening (a floor part)
  - M2.5 / M2 inserts: caliper their OD, then set `PI_INSERT_D` / `CAM_INSERT_D`, which are still [MEASURE]

## Other to-dos (not for tonight's core)
- **Reprint the cross top: a STRUCTURAL requirement for Monday, not a convenience.** It needs a **countersunk ¼"
  head** on one side, and it must be **thickened**.
  - On Monday the ¼" screw through the resin is the only load path holding the GoPro.
  - The existing crosses are 4.76 mm thick. Sinking a ¼" flat head flush (82°, ~12.7 mm head, ~3.6 mm deep)
    leaves only ~1.1 mm of plate under the cone.
  - The user is drilling one of the two existing crosses for **practice and fit only**. Don't fly it.
  - Print the thickened version in the calibrated black blend before Monday.
  - The GoPro mount isn't a fixed orientation; it gets calibrated as-is for that one day. The cross is in
    `CAGE_HANDOFF.md`'s scope.
- **Regenerate the floor and the panels before printing them.** Any outputs from before 2026-10-14 are stale:
  - The floor's collar follows `WELL_R` (now 21.5 for the Ø43 tube).
  - The panel print file is now the gyroid panel.
  - Re-run `generate.py` and `to_goo.py` for `pi_box_bat_lids` and `pi_box_bat_panel` from current main, and check
    their layer areas.
- **Battery fit fallback.** If the bank doesn't quite fit under the new flat seat (the floor won't close, or it
  pinches), cut a **slight recess into the floor** under the bank. That's the agreed fallback; don't re-slope
  the seat. `BAT_H_MARGIN` is +1 mm on an unmeasured bank height, so caliper the bank first.
- **Panels:** don't print them yet. The print file (`pi_box_bat_panel.py`) currently makes a 12 mm gyroid panel
  with a 6 mm solid frame (max layer 6,628 mm²). A plain panel printed flat would be ~16,000 mm² per layer, which
  is too much, but the user prefers the plain look. Run the coupon tests below first. If a gyroid raft with a fine
  lattice interface leaves an acceptable face, print the plain panel on one. Otherwise keep the gyroid panel (or
  print it on edge).

- **Monday site visit with the plastic cage:** the ¼" screw through the resin flange is the only load path. The
  smaller tube is the backup. Also suggested: a tether from the cage to the pole below the coupler.

## Printer network: slow uploads (test when no print is running)
- Measured 2026-10-14 over the same link:
  - Ping: 0 % loss, ~5 ms.
  - Download from the printer (a timelapse): **3.3 MB/s**.
  - Upload of a 241 MB .goo: **0.28 MB/s** (~15 min). That's ~3.7 s per 1 MB chunk, against ~0.3 s for the bytes.
  - So the time goes to the printer's per-chunk handling, not to the network.
- `sdcp.py upload` now prints per-chunk time and rate, and takes `chunk=` / `check=` options for testing.
- Tests (with a ~20 MB .goo, printer idle):
  1. Default upload. Is chunk time constant, or does it grow with offset? Growth means the whole file is
     re-hashed per chunk.
  2. `check=0`.
  3. `chunk=4194304`, then `chunk=8388608`, if the printer accepts them.
  4. Send the same file from ELEGOO's software and time it, to see whether it's just as slow (firmware).
  Keep whatever is fastest and still verifies (the file prints).
- Also found: **telnet (port 23) is open** with a Linux `login:` prompt. The board runs embedded Linux
  (RTSP server "ireader/media-server"). Not logged into; see the firmware discussion with the user before
  trying anything.

## Flood-fill gyroid support: coupon tests (2026-10-14, before the panels)
Background (patterns, mechanics, support and infill trade-offs): [`../TPMS_NOTES.md`](../TPMS_NOTES.md).
Goal (user): supports as a brute-force flood fill that needs no judgement, unlike trees.
- The pipeline: encase the part in gyroid, cull to the part's "shadow" (columns under downward-facing surfaces),
  clear by distance from the part, then grade sparse→dense toward the interface.
- The interface is a **fine-lattice band** only where the surface faces down past ~45°. Every other surface gets an
  air gap.
- Drop lattice islands that don't reach the plate. Leave out the insides of closed cavities. Run the layer-area
  check, then print.
- Tips/cones were rejected: if we wanted tips we'd use trees.

Start from [`tpms_coupon.py`](tpms_coupon.py) (2026-10-11, never printed; not in the printer history):
- 4×4 cells, each a TPMS block with a solid cap floating above it.
- Rows: solid fraction 15–40 %. Columns: cap gap 0.10–0.50 mm.
- ID holes are punched in the caps.

Extend it so each cell is a **graded gyroid block → fine-lattice interface band → flat cap** (the cap stands in
for the part's down-facing face). Variables:
- fine-lattice period and sheet thickness
- interface band height
- the air gap between band and cap (the cap only holds if the gap is under the cure depth, so the gap is part of
  what's being tested)

**Measure two things per cell:**
1. **Finish:** how rough the cap's underside is. Compare it to the plate-side face and to a tree-supported face.
2. **Break-off force per mm² of interface:** a spring scale or weights, until the cap comes off. Also time how long
   cleanup takes.

Pick gap and lattice settings once from these and reuse them.
- Break-off force should become an automatic check: the interface must let go at less force than the part's
  weakest feature (its cross-section × resin strength), so freeing a thin arm doesn't snap it.
- Also try one cell with an enclosed pocket (a lattice-filled gap like between an arm and a torso). It shows
  whether fine lattice can be picked out of confined spaces.
- Show the coupon layout to the user before modelling (hard rule).

## Other context (Pi system, done on the laptop today; no action here)
- Power: Anker 20K bank → PD trigger at 15 V → two WAGO 221-413 → lidar, and → buck → Pi. On 22 AWG solid the Pi
  reads 5.20 V with throttled 0x0.
- Pi host `lidarpi`, user `lidar`, key-only SSH.
- Lidar: Mid-360 at 192.168.1.171, Pi eth0 at 192.168.1.50. The lidar is **right side up** in the rig. The bench
  test read z ≈ −1 g only because it sat upside down on the bench (coupler nut), so the extrinsic needs no flip.
- Livox-SDK2 receives nothing yet (raw UDP works).
- Both OV9281 cameras work (dtoverlay ov9281 cam0 and cam1) and are focused.

## Modelling notes
- `pi_box_bat_core.py` is an SDF tree (`slicer_preview/sdf.py`: Box / Cyl / Half / Fn, union / inter / sub,
  smooth ops). `Half(nx, ny, nd, c)` is the half-space nx·X + ny·Y + nd·d ≤ c.
- Rig constants are in `pi_box_bat_rig.py`. Lines marked BATTERY are overrides. The core imports them with `*`.
- `PI_BOX_AA=1` turns on grayscale edges. It's off by default, because gray pixels cure less and shift fits.
  - **Verdict (2026-10-14): in-plane AA isn't needed at 16K.** The first core's tube bore came out "smooth as
    glass". The pixels are 14 × 19 µm, and light bleed already softens the steps.
  - Leave it off. It isn't part of the restock calibration.
- **Z anti-aliasing (potential, not built):** the visible artefact left at 16K is **layer terracing on shallow
  slopes** (fillets, chamfers, domes): 50 µm steps. In-plane AA can't fix it.
  - The fix would be greyscale blending between layers: each edge pixel's grey set by where the surface crosses
    the layer, from the SDF.
  - `sdf.py` already has the distance it needs.
  - Look at the reprinted core's flange fillet and chamfers first. Only pursue this if the terracing there
    matters.
  - It needs its own exposure calibration (grey → cure-depth curve), like any greyscale.
- Floor and panels are still mask functions (`implicit_piece`).
- Preview resolution is 16× coarser than the print: 224×304 µm pixels and 160 µm layers, against 14×19 µm and 50 µm.

## Commands (run from `slicer_preview/`)
- Viewer: `python generate.py pi_box_bat_core` (also `pi_box_bat_lids`, `pi_box_bat_panel`), then
  `python server.py` → http://localhost:5555/battery (core), /batteryFloor, /batteryPanel. The server picks up
  regenerated files without a restart.
- Clash check: `python -m designs.pi_box_check pi_box_bat_core`. Overhangs: `python -m designs.pi_box_overhangs`.
- Print file: `python to_goo.py pi_box_bat_core` (`--gpu` is faster) → `out/pi_box_bat_core.goo`.
- Printer camera: `python sdcp.py camera` (live; quit with q) / `snapshot` / `timelapse [N]`. The camera allows 2
  viewers, and killed sessions lock it until a power-cycle: see the notes at the top of `sdcp.py`.
- Printer: `python sdcp.py status` / `watch` / `history`. The printer is at 192.168.0.4 (found by discovery).
  A start right after an upload can return `Ack 1`; just retry.
- Meshes: `python -m designs.pi_box_export > log 2>&1`, then check the log for `Traceback`.
  Use `PI_BOX_EXPORT_ONLY=core` for the core alone.
- Render: `"C:/Program Files/Blender Foundation/Blender 5.2/blender.exe" -b -t 4 -P designs/pi_box_render.py -- <outdir> [views] --samples 96 --res 1600 1200`.

## Gotchas
- Never render the web viewer headless: the CPU fallback maxes out the machine.
- Don't edit `pi_box_bat_rig.py` with PowerShell Get/Set-Content. It re-encodes the UTF-8 (Ø × °).
- Print frame: print x = Yr, y = d, z = −X (`to_print` / `from_print`). Viewer "up" is rig depth (the floor end).
- The core prints upright, flange down. d = 0 is the plate face, and d = 180 is the floor end.
