# Omni light: LED, driver and cooling. Handoff, updated 2026-12-20

Started as a planning note (2026-11-11/12); the sections further down are the history, newest additions at the
end of "Mockup on the AXP90 cooler". This status block is current. Numbers marked **(est.)** are estimates.

## Status 2026-12-21 (end of session)

**Printed and in hand:**
- **Optic v1 in Siraya Ultra-Clear** (2.5 s, bottom 15 s): works, looks better than the blue one; feet without
  the nut sleeve (needle supports), elephant's-foot bevel, ±39 screws. No mylar yet (A/B test below).
- **Fan clips v2** (blue): 1 mm longer, rib-side edge of the tab thinned, full ring round the screw. Fit not yet
  reported.
- **GNSS shell v3** (blue, `designs/gnss_shell.py`): v1 printed mirrored (plate handedness, fixed), nut pockets now
  +0.4 width / +0.6 build-direction thickness, the tongue + hood removed (failed): one M2.5 x 6 screw foot only.
  Fit of v3 not yet reported. GNSS board drawing: `sketches/gnss_board_sketch.py` (SparkFun's).
- **Figure-8 spacers x4** (blue, `designs/figure8_spacer.py`): replace the 6 mm cage spacers; the LED posts move to
  the fan pattern turned **11 deg** about the rig axis (hole spacing 11.15), so the LED head sits turned 11 deg vs
  the cage. Only fit where the cage screw comes out (one corner is seized). Next batch: fold the second hole into
  the SendCutSend cross plate instead (radial spokes, not a ring: lidar cost ~0.7 % of its field per post,
  `sketches/lidar_cage_fov_sketch.py`).

**Designed, not printed:** SMA dust cap (`designs/sma_cap.py`, 1/4"-36 right-hand, 3 fits +0.30/+0.45/+0.60 marked
1-3 dots; keep the one that spins on cleanly and make it the default).

**Decided:** head stays on ~100 mm posts for now (200 mm = 2x less GoPro sky blocked, est., but awkward); wire
bundle = own silicone wires (LED+/LED- 18 AWG, +12 V, shared GND for fan + DIM-, DIM+; **LED- never shared**) in
1/4" PET expandable braid, connectors crimped after sleeving; the light only lights the scene for the GoPro (sleeve
hot spots are cosmetic).

**Ultra-Clear calibration** (`designs/ultraclear_calibration.py` = 6 x Siraya V5 test model by pixel gray +
texture coupons; STL in out/ref_siraya, re-download from siraya.tech if lost): results under Next 1 below.

**Tool notes learned this session:**
- `to_goo.py --gpu` ignores per-piece gray (`apply_grayscale`): dose ladders must be exported on the CPU.
- In GPU mode the design's `np` can be CuPy: keep scalar maths in plain Python (np.clip on a float failed).
- Part -> plate mappings must be proper rotations of (x, y up, z) or the print is mirrored.
- Siraya's STL is 92 overlapping shells: slice per shell and OR (`siraya_exposure_test.py`), or overlaps print as holes.
- `sdcp.py print` right after an upload returns Ack 1 once: retry.

## Status 2026-12-20

**Working prototype.** CXB3590 on the AXP90-X36 cooler (backplate + 50 mm glass + wire spacers), LDH-65-1750W
driver, optic v1 printed in clear-blue resin (`designs/light_optic_v1.py`, single print upside down, mylar on the
cone underside, helix boss with the SMA bulkhead). The user calls it a tentative success. The first print's feet
were drilled out: the CPU-plate screws are ~78 mm c-c (80 outer-to-outer); the model now uses ±39.

**Bench results that close the open questions:**
- DIM- to Vin- inside the driver: ~6 Ω both ways; shared ground confirmed powered (no OVP latch). The 12 V buck
  feeds the pot directly.
- Dimming works at 21 V input (fresh DeWalt pack range): the 17.7 V datasheet limit is not a problem in practice.
- GNSS (separate note, `power_board/docs/GNSS_TESTS.md`): the board must not sit inside the case next to the Pi /
  power board; outside the case it fixes on Pi power. It gets its own printed shell on the side of the rig.

**Production wiring (decided):** belt/backpack case with DeWalt pack -> adapter (switch + fuse, 10 A blade) ->
low-voltage cutoff (~15 V off / ~16.5 V on) -> driver + LM2596 buck set to 12.0 V (trimmer glued) -> fan and pot
(2.2 k above a 10 k pot, low end on common ground). XT30 on the battery lead. A 6-wire bundle up the stick:
LED+/LED- (18 AWG silicone), fan +12/GND, DIM+/DIM- (thin). No connector between driver and LED. Thermal switch
KSD9700 75 °C normally open on the copper base beside the LED ceramic, under the glass on a 0.5 mm thermal pad,
across DIM+/DIM- at the head (never in series with the LED: OVP latch + hot-plug).

**Power wiring bench session (2026-12-24, in progress; overrides the 12.0 V / 2.2 k and 15 / 16.5 V values elsewhere):**
- Buck (D-SUN LM2596 board): set to **9.5 V**, not 12.0, for a quieter fan. Pot feed resistor becomes **470 ohm (1/2 W)**
  or the nearest available (max DIM ~9.1 V, ~91 %; 1 k gives ~8.6 V). Never omit it: the thermal switch would short
  the buck with the pot at maximum. As shipped the output sat at 19.4 V from 20 V in and needs many trimmer turns.
- Cutoff board: arrived at 18 V off, 2 V gap. Now **15.0 V off, 1.5 V gap (back on at 16.5 V)**, checked
  on the bench. 2.5 V was tried first, but the board also stays off at power-up below the reconnect point (confirmed at
  16.5 V in), so a part-used pack would not restart. If a nearly empty pack cycles the light, try 2.0 V. Buttons: tap left = show cutoff, tap right =
  show gap, **double-tap = edit**, hold left = display calibration (keep it matching a meter), hold right = unknown,
  leave at 0.
- **Whole chain works on the bench (user):** supply -> cutoff -> driver + buck -> LED, fan, pot. Buck 9.5 V; 470 ohm (reads
  460) + 10 k pot gives DIM 0-9.2 V; **3.4 A total at 20 V in, max brightness (68 W)**. Bleed resistor is 47 k (not 22 k)
  across the driver output, driver side of the XT30. LED leads: existing 22 AWG runs to the XT30 at the head, 18 AWG
  from there down. Set the bench limit to 5 A before turning the LED on (at 0.5 A the supply collapses).
- **No XT30 on the battery lead (user, 2026-12-24; replaces the earlier plan):** adapter and electronics share one rigid box,
  the adapter's switch turns it off and the pack comes out for transport. The adapter's 12 AWG leads don't fit the
  cutoff's screw terminals: splice to short 16 AWG tails, 10 A fuse in the adapter. The only XT30 is at the LED head.
- **Runs on DeWalt packs through the adapter (user, 2026-12-24):** full 8 Ah (a little above 20 V), under-half 8 Ah (17.6 V
  light off, 17.2 V at max brightness, so ~0.4 V sag) and an old full 4 Ah (stiff in the adapter, probably dirty
  contacts). Adapter leads were spliced to 18 AWG, not 16.
- **Confirmed (user, 2026-12-28):** repeated fan starts at 9.5 V; blue-white short (DIM+ to DIM-) behaves as intended; the thermal switch does the
  same when heated in hot water, and the light came back ~5-10 s after taking it out.
- To do (user: later): full-power run at 9.5 V fan, lids on; run a pack down to the cutoff (watch for on/off cycling).

**Power box, CURRENT (2026-12-25): one piece, printed standing, `designs/light_power_box_mono.py` + `light_power_box_stand.py`.** The tray
print was cancelled at layer 51 and the flat two-part box dropped (user). What the flat box taught (user), and the change in the one-piece:
- Driver measures 22.3 (model 22.5: fine). Clamp frame too tight sideways and riding high: gaps were 0.31 (slope) / 0.42; now 0.7 / 1.4
  (box 1 mm wider, X1 140.5). The printed green plates v4 stay as they are (small one: two corners sanded).
- **None of the box's nut pockets took a nut** (drawn 5.7 x 2.8). They lay flat there. Standing, width and
  thickness are in the layer plane, as in the fan clip (+0.3, perfect fit, blue): now 5.9 x 2.8, and 6.3 along the build with 0.6 of
  that as sag room at the upper (bridged) edge (user). Loose is fine, it only must not turn. Test
  first with `light_power_box_nut_coupon` (~35 min).
- **The inline fuse is not removable from the red wire**: 85 mm of 12 AWG before it, 130 after (12 -> 18 AWG splice ~3/4 along). It now
  drops into the wire bay from above, cap out through a cutout in the bay lid; only the loose wire end passes the wall. Bay widened to x -12.5.
- Pot fits; all wires fit in the box. Pry tab (12 x 18 x 3) on the plate, cable side.
- **Printed** 2026-12-25 01:52 to 11:26 (light_power_box_stand.goo, 3,257 layers, no printer errors). **Everything fits** (user, 2026-12-27),
  so the standing nut pockets (5.9 x 2.8, 6.3 along the build) are good in smoky.
- **Clear lids** (`light_power_box_lids.py`, plate `light_power_box_lid_plate`, Ultra-Clear 2.5 / 15 s): two flat 2.5 mm sheets on one plate, no
  notches, no pry tabs, no fuse cutout (user). Bumps 0.4 high / 0.8 pitch on the outer face; the main lid has a smooth window 34 x 42 (display
  + 10 all round), to be brushed with resin on both faces. 12,770 mm2 per layer (over the 8,000 rule, nothing prints above). **Printed 2026-12-27, turned
  out fine** (user), window clear-coated. The plate's texture leaves scratches on the plate-side face; the coat mitigates them. For a perfectly
  clear window, print it vertical (user).
- **If this box is ever reprinted, two changes at the wire outlet** (user had to file both; `EXIT_*` in `light_power_box.py`, not changed yet):
  1. **Hole for the 6-pin panel plug** (looks like a GX16-6; seller figures for its hole: 15.5 or 16 mm): ~15.5 needed (user, filed).
     Its shoulder ring is 17.5, so the hole must stay well under that. Aim for 15.8 finished = draw ~16.15 (holes print ~0.35 under). Was 9.35.
  2. **Room to turn its hex nut**, 18.5 across flats = 21.4 across corners: it hit the main lid's corner screw post (nut pocket block,
     z 44.5 up, tapering from y 129.8). Lower the hole's centre from z 41 to z <= 32.8 (y 125 can stay; the frame post ends at y 112.1),
     and drop the two zip-tie slots at +-8, which fall under the nut.
- Display, measured by the user through the open box (2026-12-27), from the box's outer faces: 53.5 from the pot end, 22.5 wide, 87.5 to
  the fuse end; 15.8 from the battery side, 14 high, 34.3 to the cable side. So x 92.4..106.3, y 41.0..63.2 (model said 94.3..108.3, 43.3..66.3).
- Checks: `python -m designs.light_power_box_mono_check`, `python trees_check.py light_power_box_stand`.

**Earlier, flat version (2026-12-24, `designs/light_power_box*.py`; viewer /powerasm, /powerbox, /powertray, /powercovers, /greenplates):**
tray (DeWalt adapter, rocker finger slot, wire bay) + box (driver, cutoff, buck, fuse, pot) + clamp frame + buck bracket +
2 clear covers, all printed flat. Joint: the box's 7 mm ribs cross its edge, the tray's five middle
fingers are full depth with a short tapered tip under the box's skin (tray slides in sideways, before the adapter). Solid load paths,
the core's gyroid elsewhere; pot face, battery-side wall and the area round the cable exit are solid (user).
- **Prints (smoky, 2.8 s):** green plates v1 (nuts didn't fit, M3x6 too short), **v4 good** (`light_power_box_small`). Box
  (`light_power_box_plate_box`, sent as light_power_box_v4.goo) **printed fine** 2026-12-24 20:57 to 00:17. Next: tray (`light_power_box_plate_tray`,
  light_power_tray_v3.goo), then the covers (`light_power_box_plate_covers`, Ultra-Clear, 2.5 s; not exported yet).
  Files: `python to_goo.py <design> --gpu`; then `python goo_islands.py out/<file>.goo`.
- **Layer area gamble: it held.** Box v4 peaks at 12,600 mm2 and drops to 1,700 (limit ~8,000); no mark at the 7 mm drop (user).
  **But it was a nightmare to get off the plate:** half of one joint finger broke; a bigger finger used as a wedge got the scraper
  started. Rule (user): a plate footprint over ~8,000 mm2 gets a protruding lever / wedge tab to start the scraper under.
  Not needed now, for a reprint:
  (a) `light_power_box_plate_box` as it is now (light_power_box_v8.goo): peak 7,800, tapered floor, same tray and green plates;
  (b) `light_power_box_stand` (/powerstand): ONE piece standing on the pot face, no joint, tree supports from `trees.py`, peak
  ~4,400 mm2, ~185 ml with supports, ~10 h (est.); not exported. The box as printed is commit e9092a0.
- **Assembly:** the buck's two upper right wires must bend toward the fuse within ~3 mm of the board (frame arm); the red 12 AWG is
  cut once to pass the fuse holder.
- **M3 captive nut pockets open on the build plate** (user): v1 drawn 5.6 x 5.6 printed 5.0 x 5.2, 5.6 x 7.6 printed 5.3 x 7.0;
  v4 drawn 6.2 x 6.2 printed **5.8 x 5.8 (frame), 5.8 x 6.0 (bracket)**. Specific to recesses on the plate face: horizontal nut
  recesses in later layers need less padding (box / tray side pockets: 5.7).
- Screws: 10 x M3x6 (joint, cutoff, buck), 8 x M3x10 (frame 2, covers 6), 18 M3 square nuts 5.3 x 2.2. Adapter M4s pass 7 mm of floor.
- **v4 fit accepted (user, 2026-12-24):** nuts go in, buck level on its 4 supports, M3x6 thread 3/4 to 7/8 through the nut with the boards on
  (0.6 past it on paper).
- Checks: `python -m designs.light_power_box_check` (collisions, hole alignment, overhangs), `designs/light_power_box_screws.py`,
  `designs/light_power_box_strength.py` (bending along the joint: tray 310, box 680 mm3; a flat 3 mm flange is 194). Green plates v4: 2.7 thick in the file, **printed 2.5-2.6**
  (user): no z growth in smoky at 2.8 s, so the box and tray have no trim, and the box is fitted to those thinner plates (LOSS, WEDGE).

**Ordered 2026-12-20 (Amazon):** DeWalt 20V 2 × 8 Ah + charger; 2-pack DeWalt 20V adapter with switch + fuse
(12 AWG; swap its fuse for a 10 A blade, standard ATO size, from the roommate's car kit); 12-36 V low-voltage
cutoff 2-pack (XH-M609 type); Amass XT30 pigtails (16 AWG, 6); 18 AWG silicone hook-up wire, 6 colours;
uxcell KSD9700 75 °C N.O. (5); Amazon Basics double-sided tape 1/2" (for the mylar); blue painter's tape;
**Siraya Tech Craft Ultra-Clear resin** (1 kg) for the production optic. Already owned: LM2596 bucks, 10 k pot.
Not ordered: a spare LDH-65-1750W (Mouser 709-LDH-65-1750W; next batch was due 2027-01-29).

**Head connector AS BUILT (user, 2026-12-27): one 6-pin "P6" connector, everything wired and working.** Replaces the XT30 + JST-XH
plan below; its rules still hold (switch off before unplugging the head; bleed resistor across the driver output).

| Pin | Wire |
|---|---|
| 1 | LED+ |
| 2 | LED- |
| 3 | blue (DIM+) |
| 4 | fan - ("12 V -") |
| 5 | fan + ("12 V +"; the buck is set to 9.5 V) |
| 6 | white (DIM-) |

**Head quick-release (decided 2026-12-20, superseded by the 6-pin above):** split the 6-wire bundle at the head into an **XT30** (LED+/LED-, the
Amass pigtails; Dupont is too weak and JST crimps don't take 18 AWG) and a **4-pin JST-XH** (fan +12/GND, DIM+/DIM-),
with strain relief on the stick side. This relaxes the old "no connector between driver and LED" rule, with two
conditions: **switch off at the battery adapter before unplugging the head**, and a **22 kΩ ≥ 1/4 W bleed resistor
across the driver output** at the belt (≈0.06 W at 36 V) so a live unplug (OVP latch) leaves no 30-60 V charge on
the output cap for the next plug-in.

**Mount to the rig (decided 2026-12-20): "totem pole", permanent.** Four ~100 mm spacers from the cage's aluminium
cross plate (M4 pads on the 80 × 80 c-c pattern, `designs/cage_v2.py` STANDOFF = 40) up to the AXP90 fan (holes
82.5 mm c-c standard, ~82 measured), set screws / threaded spacers, as a second "lidar cage" box. The 80 -> 82.5
mismatch is 1.25 mm per side: a ~0.7° lean over 100 mm, or a printed adapter plate. The cold-shoe / thumb-screw
quick mount on the GoPro case is shelved (too risky for a ~400-500 g head on a lever); revisit if the permanent
mount becomes a pain point. To check while designing: the four posts sit ~57 mm from the GoPro's centre, close to
both 360 lenses: keep them thin and on the lens stitch line if possible, and look at them in a camera render.

**GoPro obstruction (photos 2026-12-20, user + review):** in the 360 frames the fan/cooler fills everything above
~30-40° elevation (~20 % of the sphere, est.; fan underside ~30-35 mm above the lenses, from the frames, unmeasured),
and the posts (3 on the prototype: one cage screw is seized, round standoffs give no grip) cut full-height stripes
mid-lens. Raising the head ~100 mm more (est.) moves the fan edge to ~65-70° (~4-5 % blocked); turning the GoPro 45°
puts half the posts on the stitch line. Plan (user): keep today's ~100 mm totem pole first, then decide whether a
quick release or a taller / post-less mount is worth the work. Costs of going 200 mm: a more awkward stack, the 2 ft
SMA cable instead of the 1 ft one, and permanently worse GoPro shots when the light / GNSS aren't needed (posts are
not quick release). If extended: one ~200 mm M4 threaded rod through both standoffs (confirmed threaded all the
way through), nutted at both ends, not a short coupler. First alternative to the permanent posts (user): a quick
release at the base of the posts; it puts a printed part in the primary load path (risk + complexity), so it may
be machined later. **Chosen (user, 2026-12-20): figure-8 spacers** replacing the aluminium spacers under the cage
cross plate, two offset holes, both screws clamping through it into standoffs (no threads in the part): the cage
keeps its own screws and the LED stack comes off with 4 M4 screws (today the LED set screws replace the cross-plate
screws, so changing the LED means taking the lidar/GoPro stack apart). Printed resin first (it will creep), then
6061 ~4-6 mm from SendCutSend, ~40 at once for the scale-up (one tabbed sheet, or loose parts if they meet the
minimum size). The offset can put the LED posts on the GoPro stitch line / the 82.5 mm fan pattern.

**Optic foot change for the reprint (user, 2026-12-20):** the stud hex nuts are **7.1 mm across flats** and hit the
inner wall of the foot's nut recess (the 45° roof / sleeve around it). Partly the ~1.5 mm hole-spacing error (holes
drilled out; model now ±39), but the nuts are easier to fit with **no resin sleeve around them**: drop the recess
walls and print the pad cantilevered with needle supports (the sleeve existed only to give the foot a 45° print path).

**Fan clip (2026-12-20):** the fan's screw holes now carry the LED posts, so the cooler's wire clips can't be used.
`designs/fan_clip.py` (drawing `sketches/fan_clip_sketch.py`): 4 clips (2 + 2 mirrored) from the open CPU-plate
arm holes (M3 × 6 down into a captive 5.3 square nut under the arm) to a tab in the fan's 8.4 mm flange gap, which
the post screw passes through. Arm hole y position is eyeballed (~3 mm outside the fan hole): first print is a fit check.
v1 fitted (user, same day): square nuts fit perfectly; ~1 mm short; the tab's fan-centre side hit the fan's rib
(runs from the screw boss inward, starting a little under 2.5 mm from the screw); top holes off 1-2 mm with no
pattern (bend to fit, left as is). **v2 (locked in):** 1 mm longer (pad top to tab centre 33.0), tab's fan-centre
side thinned to 1.6 mm beyond the hole with a straight edge (no rib slot: the clip must still pivot about the
screw), full ring kept round the screw. Drawing: `sketches/fan_clip_corner_sketch.py`.

**Tomorrow (2026-12-21), with the user:** (a) the GNSS housing on the lidar rig, outside the Pi / power-board side:
an attachment glued to the back wall by the battery, or a reprint of that wall; (b) the totem-pole mount above.

**Mylar A/B (planned 2026-12-22, when the double-sided tape arrives):** the Ultra-Clear optic printed 2026-12-21
looks better with no mylar (no LED reflection hot spot). Sim (`light_user_cone_sweep.py`, new frosted-cone mode,
Lambertian guess T 0.85 / R 0.10): no mylar is CV 0.30 vs 0.15, up-light 1.40x vs 1.02x of the mean, horizon
(80-100 deg) 0.79x vs 1.01x, 45 % vs 53 % out: the walls get ~20 % less. Real penalty likely smaller (the ridged
clear resin scatters less than Lambertian). Test: same GoPro shots, locked exposure, before and after the mylar.

**Next:**
1. **Exposure test for the Siraya Ultra-Clear** before printing the optic: the 2.3 s in `light_optic_v1.py` is
   for the clear-blue + Tenacious 75/25 blend, not this resin. Then reprint the optic (±39 screws) in it.
   **Bottom exposure (user, 2026-12-20):** the first optic welded to the plate at 20 s and the scraper scratched the
   top face. A short Ø70 disc test gives a lower bound only (a 38 mm part levers the base harder), so use that
   bound plus a safety factor, and refine on the real part rather than a tall proxy. Lever off at the new 0.5 mm
   edge bevel (elephant's-foot compensation, added 2026-12-20), before wash and cure; don't scrape across the face.
   **Calibrated 2026-12-20** (`ultraclear_calibration`: 6 Siraya V5 test models by pixel gray, whole copy incl.
   its 49 x 34 mm base card at that dose, bottom 15 s, normal 2.5 s): A 2.5 s best, B 2.25 s equal, C 2.0 s
   worse but complete, D 1.75 s peel failures / no cube, E 1.5 s base card + inset features only, F 1.25 s
   nothing. So **normal 2.5 s** (top of the ladder: nothing above it was tested). Bottom: E's card held at ~60 %
   of 15 s (~9 s), F's at ~7.5 s didn't stick -> **bottom 15 s** (~1.7x the lower bound) for the optic. Gray to
   dose isn't exactly linear on the LCD. Texture coupons (user, 2026-12-21, blur test: an M2.5 nut 1-2 cm behind
   each coupon, looking straight through): A (today's 0.15 ridges, both sides) blurs at ~4-5 mm and loses the nut at
   ~8 mm; E (bumps both sides) blurs at 4 mm, gone at 8 mm, and is blurrier off-axis; F (smooth) blurs at ~8 mm,
   gone at 15-20 mm. So A is 2-3x the diffusion of a plain clear wall and close to E: **keep A**; E is the upgrade if
   photos ever show banding. Both show some periodic, angle-dependent diffusion (regular pitch).
2. Mylar on the reprint: discharge the film, tack one edge, roll on, then glue/tape the rest (see the note below);
   double-sided tape instead of CA (CA fumes bloom on mylar and clear resin).
3. Set the bucks to 12.0 V and lock the trimmers; set the cutoff; wire the belt case and the 6-wire bundle.
4. Long full-power run (20-30 min, fan on): IR-read the copper base beside the LED and the backplate tabs under
   the resin feet. 75 °C trip vs base temperature margin; resin feet should stay under ~55-60 °C.
5. Design: driver/belt case, the mount from the head to the rig (fan holes or another CPU-plate pattern), the
   GNSS shell. Then verification renders of the three test sites if wanted (`sketches/light_test_cases_sketch.py`).

## Parts chosen (2026-11 plan; see Status above for what was ordered)

| Part | Choice | Source | Notes |
|---|---|---|---|
| LED | Cree CXB3590-0000-000N0HCD50E (36 V, 5000K, CRI 80, bin CD = 12,000 lm min at 2.4 A / 85 °C) | Mouser 941-CXB35900NHCD50E, $39.76 | 34.85 mm square, 30 mm emitting disc, pads on the front, flat ceramic back |
| Driver | Mean Well LDH-65-1750W (boost, constant current, lead-wire style) | Mouser 709-LDH-65-1750W | 8 in stock on 2026-11-11, next batch 2027-01-29: a spare was suggested |
| Bench supply | Jesverty SPS-3010, 30 V / 10 A | Amazon, $47.99 | Stands in for the battery |
| Pump | HiLetgo 2-pack, 12 V, 240 L/h, 3 m head, 4.2 W, brushless (DC30A-1230 class) | Amazon, $13.69 | 8 mm barbs; not self-priming; rated water temperature unchecked |
| Heatsink | 69 × 69 × 36 mm aluminium, 27 fins | Amazon, $7.99 | Bench mount for the LED now, cold end of the loop later |
| Blowers | 5015, 12 V, dual ball bearing, 2-pack, 5 CFM each | Amazon, $16.99 | Watch for 24 V lookalikes |
| LED plate | PATIKIL 6061 aluminium, 4 × 3 × 1/8 inch (3 mm), 3 pieces | Amazon, $8.79 | Chosen over 1.5 mm for flatness and tappable thread |
| Thermal paste | Arctic MX-4, 4 g | Amazon, ~$5 | Not electrically conductive |
| Tubing | Silicone, 6 mm bore / 9 mm outside | not picked | Stretches over the 8 mm pump barbs |

Datasheets are in `C:\Users\Alan\Downloads\`: `XLamp_CXB3590.pdf` and `LDH-65-spec.pdf`.

## LED and driver pairing (from the datasheets)
- LED voltage at 1.75 A, typical part: ~35.5 V at 25 °C case, ~35.1 V at 55 °C. LED power ~62 W.
- Light: ~9,700 lm minimum (est.: 12,000 lm bin × ~81% at 1.75 A and ~40 °C case, read off the relative-flux curve).
- Heat into the plate: ~40 W (est.).
- Battery draw: ~3.7 A at 18 V, ~4.4 A at 15 V (driver efficiency 92.5-96%).
- Driver: input 9.5-32 V, output 12.5-37 V at 1.75 A, 64.75 W, 75 × 53 × 22.7 mm, 159 g. Full load to 50 °C
  ambient at 12-18 V input, 60 °C at 18-32 V.

**Risks found in the datasheets**
1. **Dimming is only specified when output >= 2 × input** (driver note 2). With the LED at ~35.4 V the input must be
   below ~17.7 V. A fresh DeWalt 20V pack is 18-20.5 V, so dimming is out of spec on a fresh pack. Full brightness is
   unaffected. Fallbacks: run at full brightness only, or the 72 V CXB3590 with the LDH-65-700 (~48 W).
2. **37 V output ceiling.** A typical LED clears it by ~1.5 V. Cree allows up to +3 V on forward voltage, so a
   worst-case part (~38.5 V) reaches the driver's over-voltage trip (38-60 V). The trip latches until power is
   cycled; nothing is damaged, but that LED would not run on this driver.
3. **An output short destroys the driver** (datasheet). Running with no LED trips the over-voltage latch. Connect the
   LED before powering, never hot-plug it, and keep no unpluggable connector between driver and LED.

**Dimming input**
- 0-10 V DC or 10 V PWM at 1-3 kHz across DIM+ (blue) and DIM- (white). Open = 100%. Minimum ~8%.
- No resistance mode: a pot works only as a voltage divider from a supply.
- At 0 V the output falls to the input voltage, which is below this LED's turn-on, so the LED goes dark.
- Datasheet: do not connect DIM- to Vo-. It does not say whether DIM- may share a ground with Vin-.
- **Measured 2026-12-20 (user): DIM- (white) to Vin- (black) = ~6 Ω, the same both ways** (driver unpowered): a plain
  low-resistance internal connection, so DIM- effectively *is* input ground and the non-isolated 12 V buck can feed
  the pot. User recalls (unverified, ~Oct-Nov) an over-voltage trip when a shared ground was tried; an OVP trip needs
  the LED side open, so a loose LED lead or DIM- touching Vo- is the likelier cause. **Confirmed 2026-12-20:**
  9 V battery + pot with its negative / DIM- tied to the supply and driver input black (5-way WAGO, jumper to the
  supply's clip), 15 V / 5 A limit, pot swept full range: smooth dimming, no latch-off. The shared ground works
  (the remembered trip was something else), so the 12 V buck can feed the pot directly.
- **Dimming above 17.7 V confirmed fine at 21 V input (user, 2026-12-20)**, i.e. a fresh DeWalt pack: the datasheet's
  "output >= 2 x input" condition is not a problem with this LED in practice. Risk 1 above is closed.
- Production wiring (user, 2026-12-20): driver, buck, cutoff and fuse in a belt/backpack case; a 6-wire bundle up
  the stick: LED+/LED- (18 AWG), fan +12/GND, DIM+/DIM- (thin). Thermal switch (KSD9700, normally open, 75 °C) on
  the copper base beside the LED ceramic, under the glass on a 0.5 mm thermal pad (2.4 mm switch in the 2.8 mm gap),
  wired across DIM+/DIM- at the head. Not in series with the LED: opening the LED line latches the driver's OVP and
  re-closing hot-plugs the LED onto the charged output cap.

## Electrical layout (rig)
Along the positive wire: DeWalt 20V adapter -> fuse (~10 A, at the adapter) -> pole cord (~18 AWG) -> main switch
-> low-voltage cutoff (~15 V, 10 A, with hysteresis) -> split:
1. driver input -> driver output -> LED;
2. 12 V buck converter (fixed output, ~2-3 A) -> pump, blowers, and the dimming pot through a series resistor
   (about 2.2k above a 10k pot, so the top of the range is ~10 V).

- Over-temperature shutoff: a thermal switch on the plate beside the LED that closes at 60-70 °C and shorts DIM+ to
  DIM-. The LED goes dark and the pump keeps running.
- If DIM- must not share the input ground, feed the pot from a small isolated DC-DC module instead.
- Not chosen yet: buck converter, cutoff module, fuse holder, switch, connectors, thermal switch, pot.
- A custom carrier PCB (JLC) for the small parts is worth doing only after the bench test, and mainly if the light
  goes on several rigs. The Mean Well driver stays a bought module.

## Bench test
- Power: bench supply -> driver input (red/black) -> driver output -> LED. Set the current limit to ~5 A.
- Control: 9 V battery across a 10k pot; wiper to DIM+, battery negative to DIM-. Start with the pot at the low end.
- LED mounted with paste in the middle of the 69 mm heatsink base, held by a clamp on its white border (never on the
  yellow surface). The heatsink can be drilled and tapped M3. A fan is required: without one the heatsink overheats
  within minutes at full power. Expected case temperature with a fan: 55-65 °C (est.).
- Wires soldered to the two front pads (tin pads and wire first, ~20 AWG silicone wire, solder before mounting).
- Measure the input voltage at the driver's wires with a multimeter, not from the supply's display.
- To find out: dimming behaviour from 15 V up to 21 V input; the voltage across DIM+ and DIM- as the pot turns
  (loading); whether DIM- can be tied to Vin-; the input voltage where the output sags.
- Safety: ~10,000 lm from a 30 mm disc. Point it at a wall or into a box.

## First bench run: full brightness, no dimming (plan, 2026-11-16)
In hand: bench supply, driver, LED, 69 mm heatsink, paste. Missing: 9 V battery, 10k pot, a standalone fan (the
5015 blowers can't run: the supply's single output feeds the driver). So this run is full brightness only; the
dimming questions wait for the pot and battery.

**Prep at home (night of 2026-11-16)**
- Solder ~22 AWG stranded leads (enough to keep the driver off to the side) to the LED's two front pads. Tin pads and
  wire first. Stranded, not solid: solid levers on the joints and can lift a pad or crack the ceramic.
- Mark the LED+ lead (red tape or a knot).
- No alligator clips on the LED pads: a slip can short the driver output (destroys it) or hot-plug the LED onto up
  to 60 V; the teeth also sit next to the yellow emitter. The bench supply can't drive the LED directly either
  (30 V max, LED needs ~35.5 V).

**Assembly at the office**
- LED on the heatsink with MX-4, clamped on the white border only. Tape the leads to the heatsink so pulls land on
  the tape, not the pads.
- LED leads to the driver output with WAGO 221 levers (22 AWG is in range; strip ~11 mm, tug test). Red driver
  lead to LED+, black to LED-. Keep the WAGOs off the heatsink. **Make or break a WAGO only with the supply output
  off, and measure the driver output first.** After an over-voltage trip (e.g. powering with no LED) the output cap
  holds up to 60 V and does not drain on its own (seen 2026-12-19: the LED flashed when touched to the output with
  the supply off). Bleed it with a 10k ½ W+ resistor until the meter reads ~0 V, then connect.
- DIM+ (blue) and DIM- (white) left open = 100 %. Insulate their ends separately.
- Supply to the driver input (red/black) with alligator clips: fine there.

**Setting the supply's current limit** (the A display shows actual draw, so it reads 0 with no load)
1. Nothing connected; voltage ~1-2 V, current knob at minimum.
2. Clip the supply's red and black leads together, output on: CC lights and the A display shows the limit.
3. Turn the current knob to 5.0 A. Output off, unclip, set 15.0 V.
Only short the supply's own leads, never the driver output.

**Eye safety:** ~10,000 lm from a 30 mm disc; never look straight at it (sunglasses don't make staring safe).
Point it at a wall or ceiling ~1 m+ away, or face down onto a light surface ~15 cm+ below with the fins up (good
for convection; don't rest it on the fins). Cardboard shield between you and the emitter, kept ~15-20 cm+ from the
LED face (~20 W of light heats whatever is close). Bounce light is safe. To check it's lit, look at the bounce or
through a phone camera.

**Run**
1. Output off; connect everything; 15.0 V, 5 A limit.
2. Output on. Expect CV mode, ~4.4 A. CC lit means the driver wants more than 5 A: output off and check.
3. Record with a multimeter: input voltage at the driver's wires (not the supply display), input current
   (supply), LED voltage at the pads (~35.5 V expected).
4. **No fan, so bursts of ~30-60 s.** Stop at ~70 °C heatsink base (IR thermometer), or when a finger can't stay
   on the fin edge for 2-3 s. Any desk/USB fan across the fins allows longer runs. Never leave it unattended.
5. Optional: step the input down from 15 V to find where the output sags (raise the limit to ~7 A below 13 V, or
   the supply's own limit will look like a driver sag).

## Mockup on the AXP90 cooler (2026-12-19, user reports it works)
- Cooler: Thermalright AXP90 X36 Black (low profile, 36 mm tall, 92 mm TL-9015B slim PWM fan, heat pipes).
- Stack, bottom to top: cooler base -> thermal paste -> LED -> silicone wire as spacers/gaskets (the two soldered
  leads plus two cut snips on the empty corners, so the glass sits level) -> 50 × 50 × 1 mm borosilicate glass ->
  the cooler's own AM4 CPU frame, screwed to the cooler at the 4 corners.
- Clamp load path: frame -> glass -> wire insulation -> LED substrate corners. The air gap over the emitter is
  set by the wire's outer diameter.
- Earlier bench, same day: the no-LED dimming check matched (DIM 0-9 V across the pot; output ~Vin at pot low,
  trips over-voltage at pot up). Over-voltage left ~27 V+ on the output cap with the supply off.
- **The cooler replaces the water loop** (user, 2026-12-19); the loop below is dead, kept only as a record.
- Bench fan: a USB desk fan powered from the bench supply's USB port (the cooler's own 12 V fan isn't wired yet).
- Full power, ~1 min: the metal frame over the LED was warm, not too hot to touch; the light on the fingers was
  more uncomfortable than any exposed metal. No thermometer to hand; the LED itself can't be reached any more.
- Over-temperature: a thermal switch at one corner of the LED square is still planned (see "Electrical layout").
- Next (2026-12-19): finalize the lens design and print prototypes.
- Blender model of this stack: `sketches/light_head_stack_render.py` (cooler from Thermalright's blueprint and spec
  page; backplate outline from product photos). Measured by the user: backplate window **25 × 30 mm**, body 2.5 mm
  including its clear insulation pad (kept as a soft contact on the glass), arms jogged up so arm top to body bottom
  is 4.0 mm. Stack heights: LED top 1.2, glass 2.8-3.8, backplate 3.8-6.3, arm tops 7.8 (mm above the copper face).
- Kept on purpose (user): a metal + glass primary stack is worth the lost light; printed parts go around it.
- Window loss (Monte Carlo, Lambertian 30 mm disc, glass refraction, no Fresnel; est.): **~73 % of the light gets
  out** (~67 % after ~8 % glass reflection). By angle from the axis: 0-30° 89 % passes, 30-50° 82 %, 50-60° 73 %,
  60-70° 60 %, 70-90° 27 %. So almost nothing reaches the horizon directly: the optic has to redirect the ±60° beam.
  The blocked ~27 % (~5 W of light) lands on the pad and plate around the window; watch the pad edge for
  browning.
- October mirror cone over this head (`light_head_stack_render.py --cone`, cone.json unchanged: 78°, hole Ø28 at
  12 mm, rim Ø100 at 19.7 mm above the LED). Light split (Monte Carlo, est.): through the window 73 % -> into the
  hole/diffuser 42 %, onto the mirror 28 %, out under the rim 3 %. October's bare-LED assumption was 42 / 44 / 14 %.
  So the window mostly takes from the mirror and the under-rim band (the horizon): the cone needs re-optimising for
  the window as the source before it is printed.
- Cone sizing sweep over this head (`sketches/light_cone_head_sweep.py`, 2026-12-19; window source, cooler as a
  95 × 94.5 blocker, October tunnel score, lamp vertical; quick estimate):
  - The October cone loses 16 % of the LED flux onto the cooler (user's objection confirmed): tunnel CV 0.92, 43 % out.
  - A mirror cone of half-angle α reflects a ray tilted θ off the axis to elevation ≈ 90° − 2α + θ, so only flat
    cones (α ~ 75-85°) send light down; tall narrow cones send it all upward. Downward light then clears the
    cooler only if the mirror is lifted and about as wide as the cooler.
  - Best region: α ≈ 80°, tip 25-30 mm above the emitter (~20-25 mm above the backplate), hole Ø40-48,
    rim Ø100-120, top ~30-36 mm: CV 0.74-0.78, ~56-59 % of the LED flux out, ~1-2 % lost on the cooler.
    Lifting the tip to 40+ mm gives more downlight but scores worse.
  - All candidates leave a dark band from about −10° to +10° elevation (the near walls): the window cuts the
    grazing light and a flat mirror sends it down. A second, steeper mirror band or a diffusing skirt is the next
    thing to try.
- **Target pattern instead of omni (user, 2026-12-19):** even intensity from the lamp axis out to 125° off it, dark
  past 140°. The operator's eyes sit 149-161° off the axis at all three carry angles (vertical, 45°, horizontal;
  `sketches/light_test_cases_sketch.py`), so one pattern covers every carry; hard hats cover the vertical case.
  Test sites sketched for the later renders: tunnel, garage (theoretical), track pit (horizontal carry only,
  walking beside one wall, scoring that overhang's underside).
- **Cylinder (HALO-style) optic sized to it** (`sketches/light_cylinder_sweep.py`; window source, cooler blocker,
  multi-bounce: opal T 0.65 / back-scatter 0.30, mirror 0.90, all guesses). Recommended:
  - mirror-lined riser tube, inner Ø ~52 (anything Ø40-58 scores the same; Ø40 is the window-corner limit),
    from the backplate up to ~25 mm above the emitter;
  - opal tube, same Ø, ~40 mm tall (25 → 65 mm above the emitter);
  - opal cap with a 45° mirror cone hanging under its centre, base Ø ~36 (≈ 0.7 × tube Ø).
  - Result (est.): intensity within ±15 % (CV 0.11) from 0 to ~120°, 1 % of the output past 140°, 53 % of the LED
    flux out. No skirt needed: the cooler does the cut-off. Without the riser the CV rises to 0.16; without the
    hanging cone it is about the same (0.11) but needs a 50 mm tube.
  - Opal acrylic tubes turned out to have no US distributor (user); opal *sheet* is easy to get.
- **User's design swept** (`sketches/light_user_cone_sweep.py`): Ø80 mirror cone (mylar both sides) with a bottom
  hole, Ø27 shadow cone hanging from the cap centre with the helix on its base (above all the mylar, since mylar
  blocks GNSS), diffuser cap annulus. The hole sets the forward light: forward (0-30°) / mean = 0.11 at Ø12,
  0.45 at Ø18, 0.72 at Ø24, ~1.0 at Ø30-36, 1.2-1.5 at Ø42-50.
  - As planned (open sides): CV 0.38-0.51; specular peaks ~2× near 60-70° and dips near 80°, roll-off by ~115°;
    nothing past 140°; 41-54 % out. Hole Ø30 (cone 68°, tip 18 mm, shadow cone 45°, rim ~28 mm above the
    emitter) gives forward = sideways; Ø42 (cone 82°, tip 18, rim ~21) is the most even but forward-heavy.
  - With a diffusing sleeve from the cone tip to the rim (printed white, or diffuser film on a clear print):
    CV 0.16-0.22 with a small hole (Ø12-18, cone 50°, tip 8-12 mm, rim ~37-40 mm), ~1 % past 140°, 40-46 % out.
  - Helix size is a guess (Ø25 × 60).
  - **Chosen for the first single-piece print (2026-12-19), in clear-blue resin:** sleeve version with hole Ø18.
    Heights above the emitter surface (backplate top = 5.2): big cone 50° off the axis, hole Ø18 at 12, rim Ø80
    at 38; sleeve Ø80 from 12 to 38; cap annulus Ø27-Ø80 at 38; shadow cone base Ø27 at 38, 60°, apex at ~30.
    Est. CV 0.18-0.21, ~1.5 % past 140°, 40-46 % out. It holds up without mylar inside the sealed chamber
    (CV 0.18, forward drops from 1.18 to 0.85 of the mean): mylar goes on the cone's underside through the open
    bottom (it also mirrors from inside, through the clear wall) and inside the hollow shadow cone from the top.
    Sleeve bottom clears the backplate's raised tabs by ~5 mm (the tip-8 variant would clear by only ~1.3 mm).
    Diffusion: printed ring ridges (lenticular) on sleeve and cap, to be checked; then optically clear or white
    resin, or bought tube / diffuser wrap / cap if the print fails.
  - **Shadow cone dropped (user, same day: hard to mount the helix, inner mylar hard to reach).** Without it the
    results are the same or slightly better: hole Ø18, cone 45°, tip 12 mm, rim Ø80 at 43 mm above the emitter,
    sleeve 12 → 43: CV 0.15-0.16, ~2 % past 140°, 42-46 % out, forward 0.86-1.03 of the mean, whether or not the
    cone's top side is mirrored. The helix (Ø25 × 60, base Ø27.5, user) sits on a thickened solid boss at the cap
    centre, with a small hole for its SMA cable; the boss is modelled as absorbing.
  - **Helix mount and cable (user, 2026-12-19):** RG316 cable, SMA female bulkhead one end, SMA male the other
    (Amazon 2-pack, 60 cm). Bulkhead flange inside the chamber, 1/4"-36 thread up through the cap boss, helix
    screws onto it. ~5 mm of thread is left with the helix fully seated. **Chosen (user):** the cable's own nut,
    flat washer and spring washer clamp the bulkhead from the top, so the helix comes on and off without
    disturbing the wiring. Measured (user): thread 11 mm + 2 mm fixed hex; nut + flat + spring washer 3.3 mm
    compressed; 5 mm of thread free with the helix seated -> boss floor 1.7 mm, counterbore 3.3 deep (nut flush with
    the flat top), 6 mm of thread above the top for the helix. The hex, rear body and crimp ferrule (~19 mm) hang
    into the chamber; the cable leaves the ferrule at ~21 mm and goes sideways through the cone slot by the hole.
    Boss Ø35 × 5 mm with a ~Ø12 counterbore down to that floor, ribs into the cap underneath.
    Hole ~Ø6.85 in the model (vertical holes print ~0.35 under).
    Cable route (user, superseding the under-the-mylar route): a straight run from the bulkhead across the
    chamber, through the cone wall at r ~20 (slot open to the Ø18 hole so the cable lays in sideways; mylar patched
    around it), across under the cone, out under the sleeve's bottom edge (~6.8 mm gap) and down the side of the
    cooler, on an azimuth clear of the backplate arms and the feet (e.g. along ±x). Shades ~1.3 % (chamber run) +
    ~0.5 % (under the cone) of the LED's rays on their first pass (est.).
    Structure (2026-12-19): print upside down, cap flat on the plate; boss, ribs and thickening on the cap's
    underside; cap ridges inside. Rim ring = structural hub; cone 2.5-3 mm (behind mylar, thickness free); sleeve
    ~2 mm (≤1-1.5 if white resin later); four ~4 mm pillars in the sleeve at the stud angles carry the feet.
    Cone's chamber face is a 45° unsupported overhang when inverted: test strip first. Vent hole near the rim.
    Corner (user): 45° outer chamfer, 7 mm, cap → sleeve, with the 2 mm wall following it (flat top Ø70, sleeve
    Ø84 outside / Ø80 inside). No solid rim block: a thick clear corner would act as a light guide and glow as a
    ring. The cone keeps an even wall and joins the inner chamfer face (r ~37, z ~40); light from the chamber does
    pass through the clear cone to the mylar's back, so thick cone sections near the rim could glow too. Ribs run
    out to the chamfer. Supersedes the "rim ring" hub above.
    **Print model: `designs/light_optic_v1.py`** (implicit, GPU-exportable; `python generate.py light_optic_v1`,
    `python to_goo.py light_optic_v1 --gpu`). Upside down, no supports: each foot is a 45° buttress from its pillar
    to the pad, the pad's nut recess has a 45° roof and opens on the lamp-top side; only the pad touches the tab
    (the buttress underside is lifted 1 mm). Vents at 0/120/240° (clear of the slot at -x and the ribs at
    30+60k°). No ridges on the chamfer (it faces down in print). Clear blue + Tenacious, 2.3 s / 20 s bottom.
    Light render (`sketches/light_optic_render.py`, mesh from `python -m designs.light_optic_export`; Cycles, LED
    disc as the only light, rings as bump), 2026-12-19, findings:
    - the four pillars are clear windows (no texture): the LED / mylar shows straight through them as hot spots;
    - the Ø35 boss is clear: the LED shows through the ring between the helix base (Ø27.5) and the boss edge;
    - ribs read as lines with bright edges (clear resin guiding light), minor;
    - the sleeve's rings spread light only up/down, so the sleeve shows a bright vertical stripe facing the viewer
      rather than an even glow (far field is still axisymmetric); vertical flutes on the sleeve's inside would add
      the sideways spread;
    - fine vertical streaks are partly the 0.2 mm marching-cubes mesh, not the part.
    Fixed (user, same day) and re-rendered: boss Ø27 (under the helix base), vertical flutes inside the sleeve
    (628 round, 0.4 mm), rings on the pillar and buttress faces. Result: no LED crescent around the helix, no clear
    windows at the pillars (they read as slightly brighter textured strips), the sleeve glows evenly all round.
    Left: the chamfer is still a clear band (no texture: its outside faces down in print; its inside faces up in
    print, so rings there would print); the rib pointing at the viewer reads as a bright line (light guide).
    Mount (user): feet from the four sleeve pillars to the cooler's CPU-plate screws (80 mm square, at ±40, ±40);
    each Ø12 × 3 mm foot pad sits on the backplate tab under the same nut, so the lamp + helix stay one unit with
    the cooler. Screws are M2.5 (user) with 5.5 mm clear above today's nuts: pad 3 + nut 2 leaves 2.5 mm. Pad hole
    Ø3.25 in the model (Ø2.9 + print allowance).
    **Correction (user, 2026-12-20): the screws are 80 mm outer-to-outer, ~78 mm centre-to-centre** (the first print's
    pads at ±40 were drilled out to fit). Model, sketch and render now use ±39.
    Mylar on the first print (user): it jumped onto the cone from ~1 cm away while the CA was wet (static on the PET
    film, not the glue), so it went on with wrinkles; still reflects. Next time: discharge the film (damp cloth / touch
    grounded metal), tack one straight edge, roll it on, then glue the rest; or pre-form the cone with the glue tab
    off the part and fit it as one piece. CA fumes can frost (bloom) the film and clear resin: thin double-sided tape
    or low-bloom CA. The rig connection comes
    later through a separate load path (fan holes or another CPU-plate pattern). Sketch: sketches/lamp_optic_v1_sketch.py.
    Keep the driver and LED leads away from the helix and the coax (switching noise); light itself does not affect the signal.

## Water loop (DROPPED 2026-12-19: replaced by the AXP90 cooler; design intent, nothing modelled)
Loop order: pump -> LED block -> heatsink block -> reservoir -> pump. Expected flow 1.2-1.5 L/min (est., from a
straight-line pump curve with 6 mm bore tubing).

**LED block (head)**
- Stack, top to bottom: clamp frame on the LED border -> LED (soldered leads) -> 3 mm aluminium plate with paste ->
  O-ring -> printed block. Screws pass through frame and plate, outside the O-ring, into brass inserts in the block.
- Single centre jet aimed at the plate behind the LED: 3 mm bore, 5 mm or longer, chamfered entry, 6-9 mm from the
  plate. ~3 m/s, turbulent, under 0.1 bar across the nozzle (est.). The chamber is flooded.
- Outlet high on the chamber so air is carried out. No bleed port on the block to start with; add a bleed screw
  opposite the outlet only if the bench shows trapped air (the rig works tilted 30-45°).
- Printed barbs: ~8 mm outside, 5 mm bore, filleted root. Clamp frame should be low; metal tabs are safer than resin
  next to the emitter.
- Plate above water: ~6 K (est.). Water warms under 1 K per pass.

**Cold end (on the Pi box +Y face)**
- No separate radiator. The 69 mm heatsink's flat base is the plate; a printed block seals to it with an O-ring.
- Not a jet here: a 5 mm centre inlet feeding a 1-1.5 mm flooded gap over the whole base, with printed bumps to hold
  the gap and a perimeter groove to the outlet.
- The same print carries the reservoir (fill plug with O-ring at the top, small air pocket, return entering near the
  top) and the pump mount (pump at the bottom, below the reservoir, always flooded).
- Air: two 5015 blowers side by side at one end, a short tapered duct to the 69 × 36 mm fin opening, and a cover over
  the fin tips. Leave the blower intakes and the far-end exhaust clear.
- Expected water temperature: ~30 K above ambient at full brightness (est.; ~5 CFM delivered through the fins).
- Fallback if too hot: a 70 mm axial fan on the fin tips (~20 K above ambient, est.; adds ~15 mm depth), or dim.

**Rig envelope (from the render script; box extents approximate)**
- Pi box +Y face ~92 mm square. Total ~305 mm from box bottom to LED.
- Nothing may rise above the box top on that face: the lidar sees from 7° below to 52° above horizontal.

## Considered and dropped
- Chip-Lok COB holders (Ideal 50-2303CR, 65 mm; 50-2300AN, 50 mm): wider than the 39 mm head, and they still need
  something to screw into. Soldering was chosen.
- CPU tower cooler for the bench: replaced by the 69 mm heatsink, which can be drilled.
- 120 mm radiator (about 120 × 155 × 27 mm): overhangs the 92 mm face; 80/92 mm radiators would fit but need an air
  gap behind them. The heatsink and printed block were chosen for a flat fit.
- Ready-made aluminium water blocks (40 × 40 × 12 mm under the LED, 40 × 120 × 12 mm at the cold end): the user
  prefers printing the blocks.
- 70 mm axial fan on the fin tips: more airflow, but the blower layout was chosen for the footprint.
- Alphacool DC-LT 2600 pump: 0.6 m head, too weak for the jet.
- 1.5 mm plate: bows more easily and holds only ~3 turns of M3 thread.

## Open items
- Run the bench test and settle the dimming question.
- Choose the remaining electrical parts (buck converter, cutoff, fuse, switch, connectors, thermal switch, pot).
- Update the render script's cooling module (it still shows a water-cooled head, a 60 mm radiator, a copper plate
  and a 28 mm driver column, all superseded by the AXP90 cooler).
- CXB3590 mechanical (datasheet p.17, read 2026-12-19): 34.85 ± 0.2 mm square, 1.15 ± 0.15 thick; yellow LES
  Ø30.00, white dam ring Ø32.00; the two solder pads are 4 × 4 mm triangles in opposite corners (top-left and
  bottom-right in the drawing); Tc point Ø1.3 near the top-right corner. Band from the dam to each flat edge is only
  ~1.4 mm, so a ring seal around the dam doesn't fit: seal outside the LED square instead (gasket under the glass).
- ~~Shadows from the light in the tracking cameras' view~~: closed (user, 2026-12-20). The tracking cameras were
  abandoned for the lidar rig; the light exists only to light the environment for the GoPro photos. Shadows are
  minimal anyway (near-point source next to the camera). So the visible hot spot on the sleeve (the LED's
  reflection in the mylar cone, follows the viewer) is cosmetic: the far-field pattern is what counts. Don't trade
  light output for a more even-looking sleeve.
