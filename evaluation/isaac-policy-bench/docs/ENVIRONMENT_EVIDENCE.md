# Evidence for the real-life environment parameters

Every number in `configs/environment.yaml` is tagged there as one of:

* **SOURCED**: taken from a document I opened.
* **ANCHORED**: chosen inside a range a source gives; the source says what the range means, the exact value is mine.
* **COMPUTED**: calculated from this project's own robot model.
* **ASSUMPTION**: my estimate. No source was found or opened. These are placeholders to calibrate against your robot and your pitch.

Most of the numbers are assumptions. That is stated here rather than hidden: the physics (what depends on what, and in which
direction) is standard, but the magnitudes for grass, mud, battery and motor heating are not backed by a measurement.

## Sources I opened (2026-12-02)

| # | Source | What I took from it |
|---|---|---|
| 1 | FIFA, *Natural-Pitch Rating System*, v1.0, May 2022. <https://digitalhub.fifa.com/m/58aa765dd3e85f26/original/FIFA-natural-pitch-rating-system_EN.pdf> (read the PDF text) | **Evenness** is tested with a three-metre straightedge: "No deformation > 10 mm" scores 10 points, "> 20 mm" 5 points, "> 30 mm" 1 point (table row "Evenness (10mm)"). Also lists "Vertical deformation": 4.0-11.0 mm is the top band for natural turf, with 3.0 mm to 14.0 mm as the limits of acceptable; its test load is defined in the FIFA test manual, which was not in the document. Lists rotational resistance 25-50 Nm as the top band, and surface hardness 70-85 CIV. |
| 2 | Pytka, Laskowski, Tarkowski, *A new method for testing and evaluating grassy airfields*, Scientific Journals of Silesian University of Technology, Transport 95 (2017), doi 10.20858/sjsutst.2017.95.16. <https://sjsutst.polsl.pl/archives/2017/vol95/171_SJSUTST95_2017_PytkaLaskowskiTarkowski.pdf> (read the PDF text) | **Qualitative only.** Moisture is the most important factor for wheel performance on grass; wet grass lowers the braking-friction coefficient, and in moist soil wheel sinkage and rolling resistance increase. It quotes one number from Kanafojski: grass-on-steel friction rises from 0.15 to 0.30 over 10-300 mm/s (steel, not rubber). It cites Stinton for rolling-resistance values of short/long, dry/wet grass but the values are not in this paper. |
| 3 | arXiv 2104.11976, *Aerodynamic effects and performance improvements of running in drafting formations* (search result; I did not open the PDF itself) | A cube's drag coefficient is 1.05 experimentally (Hoerner 1951) at Re about 1.5-1.6e5, and 1.06 in the paper's own simulation; sharp-edged bodies are insensitive to Reynolds number. |
| 4 | MDPI *Coatings* 15(4):375 (2025), rubber-soil adhesion (search result; I did not open the PDF itself) | **Qualitative only.** Soil adhesion to rubber increases with moisture, peaking near the liquid limit, and with clay content; there is no uniform test standard. No kPa values were available to me. |
| 5 | Standard air density at sea level, 1.225 kg/m3 (International Standard Atmosphere) | Used for the drag law. Well-known constant; I did not open a document for it in this session. |

## What I looked for and did not find

* Bekker pressure-sinkage constants for turf / grass. The one table I found (a 2025 arXiv path-planning paper) lists n = 9.0 and
  inconsistent units for "moist grass", which I did not trust. **The sinkage constants are assumptions.**
* A rolling-resistance coefficient for a rubber wheel on grass. Engineering ToolBox has no grass row in what I saw, and the Pytka
  paper cites Stinton without quoting the values. **The rolling-resistance values are assumptions.**
* Measured mud adhesion stress for rubber (kPa), mud pickup rates, motor winding thermal constants, pack internal resistance for
  this robot. **All assumptions.**

## Parameter by parameter

| Group | Parameter | Value | Status | Basis |
|---|---|---|---|---|
| Terrain | swell, bumps, divots, crown | rms 15 mm / 6 mm, divots 1-4 cm deep, crown 5 cm | **ANCHORED** | Source 1 sets the scale: an excellent pitch has no deviation over 10 mm under a 3 m straightedge, the worst FIFA band is over 30 mm. The generated pitch has a median straightedge deviation of about 10 mm and a 95th percentile of about 20 mm, with worst cases near 35-40 mm, so it is a rough non-professional pitch. The exact amplitudes, wavelengths and divot counts are my choice. |
| Terrain | grid 0.25 m | | design | shortest wavelength is 1 m (4 samples per wave) |
| Surface | mu on dry grass 0.65, noise 10 %, correlation length 3 m | | **ASSUMPTION** | same dry-grass value the earlier `grass_dry` material used; the spatial statistics are mine |
| Surface | moisture lowers mu (35 % at full), raises rolling resistance (x1.6) and sinkage | | direction **SOURCED** (source 2), size **ASSUMPTION** | |
| Surface | rolling resistance 0.0043 m dry, 0.0172 m mud | | **ASSUMPTION** | MuJoCo-convention metres; unitless = metres / 0.086 |
| Surface | contact stiffness 28 / 7 / 2.2 kN/m (dry / wet / mud) | | **ANCHORED** | gives a static sinkage of one 56 N wheel of 2 / 8 / 25 mm, the same order as the 4-11 mm "vertical deformation" band in source 1; FIFA's test load differs, so this is the right order of magnitude, not a calibration |
| Surface | damping ratio 0.3 | | **ASSUMPTION** | |
| Surface | sinkage constants, patches | | **ASSUMPTION** | |
| Mud | drag 20 N s/m, suction 25 N, pickup 0.02 kg/m, max 0.25 kg per wheel, shed rate | | **ASSUMPTION** | only the direction (adhesion rises with moisture) is from source 4 |
| Mud | drag capped at 0.3 x the wheel's load | | **ANCHORED** | rolling-resistance coefficients of 0.2-0.4 are quoted for a car tyre on loose sand (Engineering ToolBox rolling-resistance table, seen only as a search result, not opened). Mud is not sand: an order of magnitude, not a measurement. |
| Air | density 1.225, Cd 1.05 | | **SOURCED** (3, 5) | cube value; the robot is a bluff body, so the same order, not its measured Cd |
| Air | frontal area 0.087 m2 | | **COMPUTED** | `scripts/frontal_area.py`: projection of the collision geoms onto the y-z plane in the standing pose, overlaps removed; 0.449 m wide, 0.497 m high, bounding rectangle 0.223 m2 |
| Air | wind 0-3 m/s mean, gusts sigma 1 m/s, tau 3 s | | **ASSUMPTION** | |
| Slip friction | sliding ratio 0.85, slip scale 0.15 | | **ASSUMPTION** | |
| Battery | 4 % per kW, 300 Wh, 12 % open-circuit drop | | **ASSUMPTION** | the robot's pack is not documented in the files I have |
| Thermal | 60 J/K, 3 K/W, derate 100-150 C | | **ASSUMPTION** | |

## What is a model, and what is a simplification

* **Terrain** is a rigid height grid. Exact in geometry (the MuJoCo height field matches `Terrain.height` to 0.6 mm; the USD mesh vertices sit exactly on it; tested).
* **Soft ground** is a spring-damper contact (PhysX compliant contact / MuJoCo `solref`) plus an explicit compaction-resistance force. PhysX has no soil. The wheel leaves no rut.
* **Mud sticking** is an explicit force-and-weight model. It is not a granular or fluid simulation.
* **Slip-dependent friction** is applied by changing the wheel material's friction once per policy step (20 ms). Real tyre friction responds faster.
* **Battery and thermal** feed back only through the torque limit.
* **Seeds**: terrain, friction field and patches are fixed per run (one physical pitch, set by `terrain.seed` and `surface.seed`); wind, battery, heat and mud start fresh each episode.

## Not modelled

Grass blades interacting with legs or the body; painted lines being slippery; wheel wear; vibration of the IMU from rough ground
(the terrain does shake it, but there is no separate vibration model); rain falling; ball or people; a deformable rut left behind;
temperature effects on rubber friction; per-wheel tyre pressure.

## Correction: the first "falls in mud" result was caused by two bugs of mine

The first mud runs (MuJoCo and Isaac, ideal profile) made the robot fall at the first mud patch. That was not a result about the policy:

1. The mud drag was uncapped (20 N s/m): 180 N per wheel at 9 m/s, three times the robot's weight. It is now capped at 0.3 x the wheel's load.
2. In MuJoCo the cap treated a load of exactly 0 (a wheel in the air during the running gait) as "no cap", so airborne wheels got the full drag. A cap of 0 now means zero force.
3. The MuJoCo backend reported each wheel's velocity relative to the robot's centre of mass (it included spin x lever arm: 5.5, -0.3, 15.9 m/s for a wheel really moving at 2.95, 0.0, 0.06). It now uses the wheel's own velocity (tested against finite differences). The Isaac backend was not affected.

After the fixes, no single mud effect makes the robot fall in MuJoCo (ideal profile, 2 seeds, 100 m dash): low friction (even 0.25), extra rolling
resistance, suction, carried mud and the capped drag are each harmless alone; soft contact slows the dash from 12.8 s to 16.0 s;
all mud effects together slow it to 17.0 s. The Isaac wet-pitch dash has NOT been re-run with these fixes.
