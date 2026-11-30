<p align="center">
  <img src="docs/media/logo.png" width="88" alt="MetaTraffic logo"/>
</p>

<h1 align="center">MetaTraffic</h1>

<p align="center">
  <b>Procedural 3D cities as reinforcement-learning environments for autonomous driving and multi-agent traffic.</b>
</p>

<p align="center">
  <a href="https://github.com/YangLiu68/MetaTraffic/actions/workflows/tests.yml"><img src="https://github.com/YangLiu68/MetaTraffic/actions/workflows/tests.yml/badge.svg" alt="tests"/></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-blue" alt="Python 3.10+"/>
  <img src="https://img.shields.io/badge/physics-MuJoCo%203-orange" alt="MuJoCo 3"/>
  <img src="https://img.shields.io/badge/export-Isaac%20Sim%20(USD)-76b900" alt="Isaac Sim USD"/>
  <img src="https://img.shields.io/badge/API-Gymnasium%20%7C%20PettingZoo--style-lightgrey" alt="Gymnasium and PettingZoo-style APIs"/>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT%20%2B%20LGPL--3.0-green" alt="License"/></a>
</p>

<p align="center">
  <img src="docs/media/right_turn.gif" width="760" alt="An agent turning right at a junction in a generated city"/>
  <br/>
  <sub>A camera-only agent turning right in a generated city. Top row and bottom left: the onboard cameras that form
  the observation. Bottom middle: a chase view for humans. Bottom right: the live HUD with the route command,
  the agent's controls and the traffic-rule monitor.</sub>
</p>

MetaTraffic grows a complete city from a single integer seed (terrain, coastline and rivers, a
lane-level road network with junction control, districts, thousands of buildings, bridges and
an optional elevated highway) and fills it with a traffic and pedestrian microsimulation,
incidents and weather. On top of that world it exposes two reinforcement-learning environments:

* **`DrivingEnv`**, a single-agent, [Gymnasium](https://gymnasium.farama.org/)-compatible
  self-driving environment. A physically simulated car (engine, gearbox, brakes, Ackermann
  steering, tyre contacts) sees the city only through onboard cameras and is controlled with raw
  steer, throttle, brake and gear. A traffic-rule monitor scores every step.
* **`TaxiEnv`**, a multi-agent ride-hailing environment with a
  [PettingZoo](https://pettingzoo.farama.org/)-style parallel API, in which a fleet of taxis
  compete for passengers in the same simulated traffic.

The world is rendered and simulated in **MuJoCo** and can be exported to **NVIDIA Isaac Sim**
as USD. Every city, episode, route, traffic pattern, incident and weather condition is
reproducible from seeds, which makes held-out evaluation on unseen cities a one-line change.

---

## Contents

- [Highlights](#highlights)
- [Demos](#demos)
- [Gallery](#gallery)
- [Quick start](#quick-start)
- [Architecture](#architecture)
- [World generation](#world-generation)
- [Traffic, pedestrians and incidents](#traffic-pedestrians-and-incidents)
- [The driving environment (`DrivingEnv`)](#the-driving-environment-drivingenv)
- [The camera-only agent (DriveFormer)](#the-camera-only-agent-driveformer)
- [The multi-agent taxi environment (`TaxiEnv`)](#the-multi-agent-taxi-environment-taxienv)
- [Simulator backends](#simulator-backends)
- [Scale and performance](#scale-and-performance)
- [Reproducibility and testing](#reproducibility-and-testing)
- [Command-line reference](#command-line-reference)
- [Repository layout](#repository-layout)
- [The original 2D environment](#the-original-2d-environment)
- [Limitations and roadmap](#limitations-and-roadmap)
- [Acknowledgements and license](#acknowledgements-and-license)

---

## Highlights

| | |
|---|---|
| **Seeded cities** | One seed fixes the whole city. A sampled *profile* gives every city its own character (terrain, water, district mix, traffic and pedestrian density, highway); any factor can be pinned. A typical city covers about 3.5 x 2.2 km with ~125 km of roads. |
| **Lane-level road network** | 8-lane arterials with medians, turn bays and dual left-turn lanes; 4-lane side streets with kerb parking; ~3,000 driving lanes, ~7,600 junction turn paths with conflict sets and ~26,000 parking spots per city. |
| **Junction control** | Fixed-time traffic lights (with yellow and all-red), two-way and all-way stops, signal outages. As the US MUTCD asks, each signalled approach has a near-side head and (where the far corner has room, 95% of approaches) a far-side head across the junction, so a car waiting at the stop line still sees its own light; the flat lenses sit under visors, so a light shows its colour only to the approach it controls. |
| **Microsimulation** | IDM car-following, an intersection manager, discretionary and mandatory lane changes, kerb parking, congestion-aware routing, 14 vehicle types, pedestrians who cross on zebras and sometimes jaywalk. |
| **Incidents and weather** | Construction zones and closures, breakdowns, crashes, emergency vehicles, red-light runners, aggressive cut-ins, double parking; clear, overcast, dusk, night, rain (lower road friction) and fog; in rain, flooded streets with deep lanes and manhole fountains. |
| **Physical ego car** | MuJoCo multibody car with an engine torque curve, 5-speed gearbox and reverse, brakes, rate-limited Ackermann steering and four tyre contacts; it climbs and descends real terrain. |
| **Sensors** | A Tesla-style rig of 8 cameras (main, wide, narrow, two pillars, two repeaters, rear); any subset at any resolution. |
| **Rule monitor** | Collisions, red lights, stop signs, wrong way, off-road, speeding and route deviation, logged as timestamped events and used in the reward and the evaluation metrics. |
| **Two RL interfaces** | Gymnasium spaces for single-agent driving, a PettingZoo-style parallel API for the taxi fleet. |
| **Tooling** | Privileged autopilot for demonstrations and baselines, demonstration recorder, closed-loop evaluation harness, multi-camera video recorder, MJCF and USD export. |

---

## Demos

All clips run in generated cities with live traffic, pedestrians and weather. The HUD shows speed,
gear, the route command, route progress, the controls and the rule monitor.

<table>
  <tr>
    <td width="50%"><img src="docs/media/left_turn_fog.gif" alt="Left turn in fog"/></td>
    <td width="50%"><img src="docs/media/stop_sign_right_turn.gif" alt="Right turn at a stop sign"/></td>
  </tr>
  <tr>
    <td><sub><b>Left turn in fog</b> on a green light: the agent follows the route command
    <code>left</code> through a signalised arterial junction.</sub></td>
    <td><sub><b>Right turn at a stop sign</b>: the agent stops at the line, then turns into a
    residential street.</sub></td>
  </tr>
  <tr>
    <td><img src="docs/media/flood_fountains.gif" alt="Flooded street with manhole fountains"/></td>
    <td><sub><b>Flooded street with manhole fountains</b> (the Oak Street scenario): the
    autopilot sees low boils of foam ahead in the kerb lane, keeps to the shallow lane next to
    the centre line and wades through at 13 km/h, pushing a bow wave. The HUD's last line shows
    the water depth, the distance to the nearest fountain and the seconds spent blocking.</sub></td>
  </tr>
  <tr>
    <td colspan="2"><img src="docs/media/camera_rig_rain.gif" alt="Eight-camera rig in rain on a hilly city"/></td>
  </tr>
  <tr>
    <td colspan="2"><sub><b>The full 8-camera rig</b> around a chase view, driven by the built-in
    autopilot through a hilly city in rain.</sub></td>
  </tr>
</table>

Full-length videos (MP4, from the [v0.3.0 release](https://github.com/YangLiu68/MetaTraffic/releases/tag/v0.3.0)):

| Video | City | Length | What happens |
|---|---|---|---|
| [Two right turns](https://github.com/YangLiu68/MetaTraffic/releases/download/v0.3.0/agent_city6_two_right_turns.mp4) | 6, clear | 100 s | Right turn at 0:36, right turn at a stop sign at 1:31 |
| [Left turn in fog](https://github.com/YangLiu68/MetaTraffic/releases/download/v0.3.0/agent_city2_left_turn_fog.mp4) | 2, fog | 45 s | Signalised left turn at 0:25 |
| [Full route, city 6](https://github.com/YangLiu68/MetaTraffic/releases/download/v0.3.0/agent_city6_full_route_150s.mp4) | 6, clear | 150 s | Straight crossings and a left turn at 1:16 |
| [Full route, city 2](https://github.com/YangLiu68/MetaTraffic/releases/download/v0.3.0/agent_city2_full_route_150s.mp4) | 2, clear | 150 s | Dense arterial traffic |
| [8-camera rig, rain](https://github.com/YangLiu68/MetaTraffic/releases/download/v0.3.0/camera_rig_city7_hilly_rain.mp4) | 7, hilly, rain | 75 s | Autopilot, all eight cameras |
| [8-camera rig, clear](https://github.com/YangLiu68/MetaTraffic/releases/download/v0.3.0/camera_rig_city4_clear.mp4) | 4, clear | 60 s | Autopilot, all eight cameras |

The flood scenario, driven by the trained agent (the 71% row in the [results](#the-camera-only-agent-driveformer),
from the [v0.4.0-preview release](https://github.com/YangLiu68/MetaTraffic/releases/tag/v0.4.0-preview)). It
touches a fountain in both recordings:

| Video | City | Length | What happens |
|---|---|---|---|
| [Past the fountains](https://github.com/YangLiu68/MetaTraffic/releases/download/v0.4.0-preview/agent_flood_fountains_40s.mp4) | 6, flood | 40 s | 0:10 to 0:30 of the two recordings below |
| [Flood, route 0](https://github.com/YangLiu68/MetaTraffic/releases/download/v0.4.0-preview/agent_flood_city6_route0_150s.mp4) | 6, flood | 150 s | Moves right late, catches the spray and is over the wading speed (0:15 to 0:19), speeds once later; 71% of the route when the time is up |
| [Flood, route 2](https://github.com/YangLiu68/MetaTraffic/releases/download/v0.4.0-preview/agent_flood_city6_route2_129s.mp4) | 6, flood | 129 s | Passes a fountain by the kerb and clips its edge (0:15 to 0:17), then drives to the destination. In the evaluation this route had no fountain hit |

---

## Gallery

<p align="center">
  <img src="docs/images/cities.jpg" width="900" alt="Four generated cities"/>
  <br/><sub>Four seeds, four cities: hills, coastlines, rivers, parks, a downtown of towers fading into
  residential blocks, and (seeds 5 and 13) an elevated highway.</sub>
</p>

<p align="center">
  <img src="docs/images/weather.jpg" width="900" alt="The same street in six weathers"/>
  <br/><sub>One street through the main camera in all six weather and lighting conditions.</sub>
</p>

<table>
  <tr>
    <td width="50%"><img src="docs/images/highway.jpg" alt="Elevated highway"/></td>
    <td width="50%"><img src="docs/images/demo_multicam.jpg" alt="Multi-camera view"/></td>
  </tr>
  <tr>
    <td><sub>The experimental elevated highway: a 2+2-lane viaduct above an arterial, with piers,
    barriers and median ramps.</sub></td>
    <td><sub>The eight-camera rig with the HUD; each tile is one camera.</sub></td>
  </tr>
</table>

---

## Quick start

```bash
git clone https://github.com/YangLiu68/MetaTraffic.git && cd MetaTraffic
pip install -e ".[mujoco,assets]"            # numpy, shapely, pillow, mujoco, gymnasium, trimesh
python -m metatraffic3d assets fetch          # optional: 44 Poly Pizza models (12 MB); procedural fallbacks otherwise
```

Build a city, look at it, drive in it:

```bash
python -m metatraffic3d build --seed 4 --png map.png                      # city summary + top-down map
python -m metatraffic3d mjcf --seed 4 --out scenes/seed4                  # MuJoCo scene
python -m mujoco.viewer --mjcf scenes/seed4/scene.xml                     # fly around it
python -m metatraffic3d drive-demo --seed 7 --weather rain --seconds 60 --out demo.mp4   # 8-camera video
python -m metatraffic3d usd --seed 4 --out city.usd                       # Isaac Sim (needs usd-core)
```

Use the driving environment from Python:

```python
from metatraffic3d.config import SimConfig
from metatraffic3d.driving.env import DrivingEnv

cfg = SimConfig()
cfg.map.seed = 4                                  # the city
env = DrivingEnv(cfg, image_size=(160, 96))       # 4 cameras by default

obs, info = env.reset(seed=0)                     # the episode: route, traffic, weather, incidents
while True:
    action = env.expert_action()                  # or your agent: {"control": [steer, throttle, brake], "gear": g}
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        print(info["reason"], info["privileged"]["infractions"])
        break
```

And the multi-agent taxi environment:

```python
from metatraffic3d.marl.taxi_env import TaxiEnv

env = TaxiEnv(cfg, seed=0)
obs, infos = env.reset(seed=0)
while env.agents:
    actions = {a: int(obs[a]["mask"].argmax()) for a in env.agents}   # first legal option
    obs, rewards, terminations, truncations, infos = env.step(actions)
```

---

## Architecture

```mermaid
flowchart LR
    seed([seed]) --> profile[City profile<br/>terrain, water, districts,<br/>traffic level, highway]
    profile --> mapgen[Road generator<br/>tensor-field streamlines<br/><code>mapgen/</code>]
    mapgen --> lanes[Lane network<br/>lanes, junctions, turn paths,<br/>parking, bridges<br/><code>roads.py</code>]
    lanes --> world[World<br/>terrain, zoning, buildings,<br/>water, props, signals<br/><code>world.py</code>]
    world --> mj[MuJoCo model<br/><code>backends/mujoco</code>]
    world --> usd[USD stage<br/><code>backends/isaac</code>]
    lanes --> sim[Traffic microsimulation<br/>IDM, intersections, pedestrians,<br/>incidents, weather<br/><code>traffic/</code>]
    sim --> denv[DrivingEnv<br/>ego car, cameras,<br/>rule monitor, reward]
    mj --> denv
    sim --> tenv[TaxiEnv<br/>fleet, demand,<br/>dispatch and routing]
    denv --> tools[Autopilot, recorder,<br/>evaluation harness, video]
```

The road network, traffic simulation and taxi environment are pure Python (numpy + shapely);
MuJoCo is only needed for physics and rendering, and the USD export only needs `usd-core`.

---

## World generation

Everything is drawn from the seed; nothing is placed by hand. `profile.py` samples the global
character of each city, and any factor can be pinned through `SimConfig().profile`:

| Factor | Distribution |
|---|---|
| Terrain | flat 35%, rolling 30%, hilly 25%, steep 10% (hills fade near water; grades capped near 25%) |
| Water | coastline 60%, river 65% (independent) |
| Districts | Dirichlet mix of CBD, commercial, residential and industrial |
| Traffic / pedestrian density | 0.6-1.4x / 0.5-1.5x |
| Elevated highway (experimental) | 30% |

The pipeline:

1. **Road graph.** `mapgen/` is a Python port of
   [ProbableTrain/MapGenerator](https://github.com/ProbableTrain/MapGenerator): roads are
   streamlines of a tensor field built from grid and radial basis fields, traced at four levels
   (main, major, minor roads and park paths), with coastline and river polygons. Output is the
   original generator's SVG format, so 2D and 3D use the same maps.
2. **Lane network** (`roads.py`). Graph edges become directed road segments with real lanes.
   Main roads have **4 driving lanes per direction**, a median, a right-turn lane and dual
   left-turn lanes; side streets have one driving lane and one kerb parking lane per direction.
   Every junction gets turn paths (connectors) with geometric conflict sets; every lane is
   guaranteed a way out; kerbs are filled to at most 80% so there is always space to pull in.
3. **Districts** (`zoning.py`) come from smooth fields (distance to downtown, main-road frontage,
   waterfront, outskirts, plus seeded noise) and decide building types and junction control.
4. **Buildings** (`heights.py`): detached houses with pitched roofs, apartment blocks, shops with
   glass ground floors and awnings, offices, towers with podiums rising toward downtown,
   warehouses. Poly Pizza models replace procedural ones where they fit.
5. **Junction control** (`traffic/control.py`): lights where arterials cross (fixed-time, two
   phases, yellow and all-red), two-way stops where a side street meets an arterial, all-way
   stops in residential streets, some lights downtown.
6. **Terrain and water** (`terrain.py`): a seeded height field that carries the cars in physics;
   sea with a beach strip, a recessed river channel with embankment walls, bridges with decks,
   railings and piers.
7. **Elevated highway** (experimental): when the profile has one, a 2+2-lane 80 km/h viaduct
   runs above the longest straight arterial, grade-separated, with median ramps at both ends.
   It is part of routing, physics and rendering.

A typical city (seed 4, as built by `python -m metatraffic3d build --seed 4`):

| Quantity | Value |
|---|---|
| Extent | 3.5 x 2.2 km |
| Road length | 125 km (2.6 highway, 9.3 main, 25.6 major, 87.4 minor) |
| Graph | 702 junctions, 1,235 road segments |
| Lanes | 2,994 driving lanes, 2,294 parking lanes, 7,625 junction turn paths |
| Parking | 26,278 kerb spots |
| Structures | 7 bridges, 1,371 signal heads (710 signalled approaches), 4,597 street props |
| Build time | 5.6 s (9.0 s for a hilly city), single core |

---

## Traffic, pedestrians and incidents

`traffic/` is a pure-Python microsimulation on the lane network, stepped together with the
physics.

* **Car-following**: the Intelligent Driver Model (max acceleration 1.5 m/s², comfortable
  deceleration 2.5 m/s², time headway 1.2 s, minimum gap 2 m), scaled per vehicle type and by
  weather; turn speeds follow a lateral-acceleration limit.
* **Intersections**: vehicles request a turn path ~35 m before a junction; the manager grants
  it when no conflicting path is occupied, keeps the box clear, gives main roads priority,
  obeys lights and stop signs, and stops starvation (a request waiting 25 s blocks newer
  conflicting ones).
* **Lane changes and parking**: mandatory lane changes for turns, discretionary ones for speed,
  kerb pull-in and pull-out with gap checks.
* **Routing**: shortest paths with congestion-aware edge costs (exponential moving average of
  observed travel times); trip ends weighted by floor area, so downtown attracts traffic.
* **Vehicle types (14)**: sedan, SUV, hatchback, pickup, van, taxi, sports car, police car,
  delivery van, truck, bus, garbage truck, ambulance and fire truck, each with its own size and
  performance.
* **Pedestrians** walk sidewalks, turn corners and cross on zebras (on red at lights, when clear
  at stops); a share jaywalk, and some of those step out without looking.
* **Incidents** at seeded rates: construction (lane closure with a cone taper and barriers,
  kerb lane coned off, or a full street closure), broken-down cars, crashes, emergency vehicles
  on a siren run (others pull aside; priority at junctions), signal outages (the junction
  becomes an all-way stop), hard braking, red-light runners, aggressive cut-ins and delivery
  double-parking.
* **Floods** (rain only, `traffic/flood.py`): storm drains back up on multi-lane streets, low
  ones first. Water stands over 28-60 m of every lane, deeper at the kerb than at the crown
  (sometimes the other way round), and 1-3 lifted manholes throw up pulsing fountains. Lanes
  deeper than 25 cm and the lane around each fountain are closed to traffic, every vehicle
  (ambulances included) slows to wading speed (15 km/h) before the water and keeps it until its
  rear is out, and at least one lane in each direction is always shallow and free of fountains
  and works. Floods draw from their own random stream (layout and duration), so episodes keep
  exactly the other incidents they had before floods existed.
* **Weather and lighting**: clear, overcast, dusk, night (dim, street-lit), rain (road friction
  0.65) and fog; drivers keep longer gaps and slow down in bad conditions.

---

## The driving environment (`DrivingEnv`)

`metatraffic3d.driving.env.DrivingEnv` follows the Gymnasium API (`reset(seed, options)` ->
`(obs, info)`, `step(action)` -> `(obs, reward, terminated, truncated, info)`) and declares
`observation_space` and `action_space`.

### Ego vehicle

| | |
|---|---|
| Body | 1.3 t chassis, four tyres with contact physics, rear-wheel drive |
| Suspension | a spring and damper at each wheel (1.7 Hz, 10 cm of travel each way); a rigid car rests on three of its four wheels wherever the ground twists, and on the hilly test cities one tyre carried no load in 50-75% of the autopilot's steps (with springs: under 1%), so grip, braking and hill starts depended on which wheel it was |
| Powertrain | engine torque curve peaking at 330 N m, 5-speed gearbox + reverse + neutral, final drive 3.9 |
| Steering | Ackermann geometry, rate-limited |
| Measured | 0-100 km/h in 10.7 s, 50-0 km/h in 10.6 m, slows on a 12% grade |
| Timing | control at 10 Hz (`dt = 0.1 s`), physics at 500 Hz (50 substeps) |
| Grip | road friction follows the weather (rain 0.65, fog 0.85, night 0.95), set on the tyres and the road together |
| Traction control | a driven wheel spinning more than 0.5 m/s faster than the ground is braked, so a wheel that loses its load (a crest, a kerb) cannot spin the engine to the rev limiter and leave the car rolling back down a wet hill |

### Observation

| Key | Shape | Content |
|---|---|---|
| `images` | `(n_cams, H, W, 3)` uint8 | camera images; default 4 cameras (main, both pillars, rear) at 160x96 |
| `state` | `(12,)` float32 | speed, engine rpm, gear one-hot (R, N, 1-5), steering angle, road pitch, gear-shift flag |
| `command` | `(21,)` float32 | route command one-hot (follow, left, right, straight, U-turn, arrive), the distance to the next junction, and the route preview: the planned path 2-40 m ahead in the car's frame, as a sat-nav draws it (7 points, including the move to the lane the next turn needs) |
| `lanes` | `(2,)` float32 | 1 where the street has a lane in the car's direction to the left / right of its own, as a lane-level sat-nav knows it (`lanes_beside`) |

The camera rig (`cameras.py`) mirrors a production layout; any subset can be selected with
`cameras=(...)` and any resolution with `image_size=(W, H)`:

| Camera | Mount | Yaw | Horizontal FOV |
|---|---|---|---|
| `front_main` | windscreen | 0° | 50° |
| `front_wide` | windscreen | 0° | 120° |
| `front_narrow` | windscreen | 0° | 35° |
| `pillar_left` / `pillar_right` | B-pillars | ±60° | 90° |
| `repeater_left` / `repeater_right` | front fenders, facing back | ±140° | 75° |
| `rear` | tailgate | 180° | 120° |

### Action

```python
{"control": Box(low=[-1, 0, 0], high=[1, 1, 1]),   # steer, throttle, brake
 "gear":    Discrete(7)}                            # R, N, 1, 2, 3, 4, 5
```

Direct actuation, no speed or waypoint set-points: the agent has to manage the gearbox, hold
the car on slopes and modulate the brake itself.

### Reward

| Term | Value |
|---|---|
| Route progress | +0.1 per metre of route distance gained; a wrong turn that lengthens the route costs the full detour (up to 100 m per step) |
| Comfort | -0.001 x \|longitudinal acceleration\| - 0.002 x \|yaw rate\| per step |
| Collision | -20 per contact (vehicle, pedestrian, parked car or construction object) |
| Red light | -10 |
| Stop sign (no full stop) | -5 |
| Wrong way / route deviation | -0.5 each |
| Off-road / speeding | -0.3 / -0.05 per event |
| Manhole fountain | -10 per contact |
| Deep water (25 cm or more) | -3 per entry; -20 and the episode ends if the engine drowns (35 cm or more) |
| Wading speed | above 18 km/h in standing water: -0.02 per step and m/s over 15 km/h |
| Blocking | -1 per 5 s stopped without a reason (see below) |
| Arrival | +10 |

Each rule penalty is set above the time that breaking the rule saves (a full stop at a stop
sign delays about 3 reward units of progress, waiting out a red light up to about 9, creeping
through a flood instead of racing up to about 3 at `gamma = 0.99`; going around a fountain costs
nothing), so ignoring the rules never pays.

### Episode structure

| | |
|---|---|
| Start | a random driving lane, with a gap check against parked and moving traffic |
| Goal | a random kerb point 500-1,400 m away (configurable `route_m`), reached via the planned route |
| Randomised per episode | route, traffic and pedestrian state (20 s warm-up), incidents, weather (clear 40%, overcast 15%, night 13%, dusk 12%, rain 12%, fog 8%) |
| Terminated | arrival; collision with a vehicle, pedestrian or parked car; 2 s off the road; drowned engine (`flooded`) |
| Truncated | 60 s without moving; time limit (default 240 s) |

### Rule monitor

`ego.py` projects the car onto the lane or turn path it physically occupies every step and
logs infractions as `{"kind", "t", ...}` events in `info["privileged"]["infractions"]`:

| Infraction | Definition |
|---|---|
| `collision` | contact with another vehicle, a pedestrian, a parked car or a construction object (once per contact) |
| `red_light` | entering a signalised junction on red |
| `stop_sign` | entering a stop-controlled junction without stopping at the line |
| `wrong_way` | heading more than ~125° off the lane direction while moving |
| `off_road` | leaving the paved area, or more than 3 m from any lane |
| `speeding` | more than 15% (+1 m/s) over the lane's speed limit |
| `route_deviation` | ending up on a different road segment than the planned route |
| `geyser` | the car's footprint within 1.5 m of a manhole fountain (once per contact) |
| `deep_water` | driving into water 25 cm deep or more |
| `water_speed` | more than 18 km/h in standing water |
| `blocking` | stopped for more than 5 s with nothing in the way: in a flood with no car and no closure within 12 m ahead, or anywhere the traffic model would already be driving on (a green light, a granted turn, a free lane) |

`info["privileged"]` also carries the autopilot's action for the current state, the remaining
route length, the pose, speed, weather and time, the water depth under the car, the seconds
spent blocking and the delay that blocking caused to cars queued behind it: useful for imitation labels,
reward shaping or debugging, and never part of the observation.

### Floods and manhole fountains

In November 2026 a cloudburst flooded Oak Street in San Francisco; manholes turned into
fountains, and a robotaxi stopped in the shallowest of the flooded lanes, the one everyone else
needed, while traffic squeezed around it through deeper water. MetaTraffic turns that into a
scenario an agent can learn from cameras alone:

* **What the agent sees**: muddy standing water over the lanes (darker where it is deeper) with
  silt and foam streaks drawn out along the street, low white boils of foam where manholes
  erupt, bow waves pushed ahead of cars driving through the water, and the other cars slowing
  down and changing lanes around the fountains.
* **What happens to the car**: water drags on the tyres and, above the 15 cm ground clearance,
  on the body (`F = 1/2 rho Cd A v^2` on the wetted frontal area) and lifts it (buoyancy
  `rho g f A_footprint h_submerged`, `f = 0.65` because cars are not watertight: a foot of water
  takes about half the weight off the tyres, and at ~40 cm the car floats, so grip goes with
  depth); above 29 km/h in water the tyres aquaplane (grip falls to as little as 30%); a fountain
  lifts the car with the jet's momentum flux and shoves it sideways; water at the air intake
  (35 cm) kills the engine.
* **How a fountain is modelled** (`Geyser` in `traffic/flood.py`): the surcharged sewer holds a
  pressure head `H` above the street, so water leaves the manhole at `v0 = sqrt(2 g H)` and rises
  about `H`. In a city cloudburst `H` is small: the Oak Street fountains boil 0.3-1 m out of the
  water as wide churning mounds, not tall jets, so `H` is drawn from 0.3-1.2 m. The head breathes
  every 2.5-4.5 s and jumps when air trapped in the pipe escapes (seeded surges), so a fountain is
  30-160% of its nominal height from moment to moment. The force on a car over the manhole is
  `rho A v0^2 = 2 rho g A H` (about 3 kN for a 0.75 m boil, a fifth of the car's weight).
  Everything is a pure function of time, so replays and evaluation routes see exactly the same
  water.
* **How a fountain is drawn** (MuJoCo, `backends/mujoco/runtime.py`), checked frame by frame
  against the Oak Street videos: a low mound of matte, speckled foam lumps over the manhole (2-3x
  as wide as it is tall) whose centre rises and falls with the jet while the others churn on
  their own beat; ragged white water around it and a plume carried downhill along the lane;
  ripples running outward; the lifted lid rocking beside the hole; ballistic spray (each blob
  slot relaunches every flight time at the exit speed of its launch moment with a hashed
  elevation and azimuth, follows `z = vz t - g t^2 / 2`, breaks up and fades); and foam lumps
  carried away on the surface, bobbing as they go. Foam is matte with a little emission (aerated
  water scatters light; a smooth glossy white reads as cotton wool or soap bubbles). The water is
  one tiling texture of silt and foam streaks along the lane, made periodic by filtering noise
  with an anisotropic Gaussian in Fourier space, tinted per lane piece by depth. Fountains
  farther than 35 m drop their spray, surface foam, ripples and lid (under a pixel at 160x96).
  Measured on the test city: the flood adds about 5.5 ms to a 160x96 camera image (water 3.5 ms,
  fountains 2 ms).
* **What is rewarded**: going around fountains and through the shallowest lane at wading speed,
  and not stopping where others need to pass (`blocking`, above).
* **Teacher**: the autopilot weighs every lane of the street for closures (works, fountains,
  deep water) and water depth over the next 30 m, about as far as the 160x96 cameras make a
  fountain out. An earlier version looked 75 m ahead and changed lanes for fountains that were
  one or two white pixels away; agents imitating it saw it change lanes for no visible reason,
  learned to ignore it, drove straight on and stopped in front of the fountain (in 7 of 10
  held-out flood routes), much like the robotaxi in the video. A teacher must act only on what
  its camera-only student can see. It changes one lane at a time toward the best, spreading each change
  over 15-20 m even when pulling away from a standstill (at the short look-ahead of a slow car
  it would steer at nearly full lock and counter-steer at once; an agent imitating that copies
  the lock, misses the counter-steer and turns off the road), takes its speed from the lane it
  is moving into while changing, and keeps rolling at wading speed. The same logic lets it drive around road works instead of waiting behind them.
* **Using it**: `DrivingEnv(..., flood_share=0.3)` makes 30% of episodes rainy with a flood on
  the route (the episode starts on a street that floods, ahead of the car);
  `reset(options={"flood": True})` forces one; `collect --flood-share`, `rl --flood-share`,
  `evaluate --scenario flood` and `drive-demo --flood` expose the same switch.

### Autopilot, data collection and evaluation

* **Autopilot** (`expert.py`): a privileged rule-based driver in the style of the CARLA autopilot
  used by LBC, Roach and TransFuser: pure pursuit on the planned lane path, lane changes for
  turns, speed from the simulator's own car-following advice (lights, stop signs, pedestrians,
  closures and the car ahead) and an automatic gear schedule. It outputs exactly the
  environment's action format.
* **Demonstration recorder** (`collect`): records episodes (JPEG camera frames, state, command,
  action labels). It supports DART-style action noise (the executed action is perturbed, the
  label stays clean) and mixed-control rollouts in which an external agent and the autopilot
  hand over control at random intervals, so the data covers the states an agent actually reaches.
* **Closed-loop evaluation** (`evaluate`): fixed route seeds per city (`900000 + city * 100 +
  episode`), so any agent can be compared on identical routes. Metrics: arrival rate, route
  completion (1 - remaining / initial route length), distance, speed, and every infraction per
  kilometre. Reference on the standard protocol (cities 6 and 2, 5 routes each of 300-800 m,
  150 s limit): the privileged autopilot completes 82% of the route on average with zero
  collisions. `--scenario flood` puts a flooded street on every route and adds fountain hits,
  deep-water entries, drowned engines, seconds spent blocking and the delay caused to others;
  on it the autopilot completes 83% of the route (3 of 10 routes to the end) with no collision,
  fountain hit, deep-water entry or wading-speed violation and no blocking.
  `--scenario rain` makes every route rainy without forcing a flood onto it, to separate what
  the rain costs from what the water costs; the autopilot completes 79% there. Every route it
  leaves unfinished runs out of time; none ends early in a mistake (all three measured at commit
  7406127, sprung wheels and the 30 m look-ahead).
* **Video** (`drive-demo`): renders the 8-camera mosaic with a chase view and HUD; with
  `--policy` it replays any evaluation route with an agent checkpoint instead of the autopilot.

## The camera-only agent (DriveFormer)

`driving/transformer.py`, trained by `driving/train_bc.py`, run by `driving/policy.load_policy`.
It drives from the four 160x96 cameras, its own dashboard (speed, rpm, gear, wheel angle, slope)
and the route as a sat-nav shows it, with which sides of its lane have another lane in its
direction. It gets no lane graph of the junction, no other road users and no water or fountain
positions: those it has to see.

**Model.** Every camera frame goes once through a frozen ImageNet ResNet-18, whose 3x5 feature grid
(compressed to 64 dimensions) keeps *where* things are. The last four frames of every camera, 0.2 s
apart, become tokens with a Fourier embedding of their age, next to one state token per frame, one
route token and three query tokens (the action now, the next second of actions, a value for RL). A
traffic light 40 m away is a 2-pixel lamp that the ResNet features lose (a linear probe read red vs
not red at chance, 57-63%), so each image token also carries the strongest red, green and amber of
its 2x2 sub-cells, taken from the raw frame before JPEG blurs the lamp away (`colour_tokens`, 91%
on the same probe), and a small light reader turns them into what the next junction asks for
(nothing, green, yellow, red, stop sign).

**How it drives.**

* *Steering*: the autopilot's own pure pursuit on the route preview plus a learned correction,
  `steer = tanh(atanh(pursuit) + correction)`. The preview (`env.route_preview`) is the planned
  path 2-40 m ahead, including the move to the lane the next turn needs
  (`EgoTracker.guided_path`). Steering outright, the policy turned half as far as the autopilot on
  bends (0.24 vs 0.49 of full lock in turns) and clipped parked cars; pure pursuit on the preview
  matches the autopilot's steering to 0.016 on held-out recordings. With `evaluate --guide-look`
  (the last two rows of the results), where the preview runs in the next lane over (a move the route
  needs, `obs["guided"]`), pure pursuit looks at least 12 m ahead, as the autopilot does when it
  changes lanes.
* *Lane decision* (`train_bc --lane-shift`): keep the preview's lane or move one lane to the left
  or right, learned from the path the autopilot steered by; pure pursuit then follows the preview
  moved over a lane. It moves when the likelier side reaches 0.6, or with `evaluate --lane-move 0.3`
  (the last three rows of the results) when the sides the map has a lane on reach 0.3 together,
  counted beside the lane the preview runs in, and only at 0.8 m/s or faster; a move under way goes
  on while left and right together hold half that. Never within 15 m of a junction. With
  `--map-side 5` (the last row), after 5 s without a move, a wish for a side with no lane counts
  too, and the car moves to the side the map has.
* *Speed*: a target speed for the autopilot's cruise control and gearbox (`control.py`). Cloned
  pedals fail in closed loop: too little throttle on a slope, the same camera frame again, too
  little throttle again, and the car never moves. The target is learned as an acceleration
  (learned as a speed, it copied the speedometer). Below 2 m/s a yes/no output decides between
  holding and moving off; a regressed target lands within its error of the 0.2 m/s hold band, and
  it crept over stop lines.
* *Rules on top of the outputs* (`control.StopSign`, `control.FullStop`, `control.Unfreeze`): come
  to a full stop at a stop sign (the light reader says "stop sign", the route command gives the
  distance to the line), then go; stop at the destination; after standing still for 5 s more than
  20 m from a junction, with no red, amber or stop sign read ahead, crawl on at 1 m/s or more for
  8 s whatever the stop output says; with `evaluate --junction-wait 20` (the last two rows) the same
  nearer the junction, after 20 s standing with the light reader sure of a green light or none all
  the while.

**Training.** Behaviour cloning on autopilot demonstrations, then rounds of DAgger: the agent
drives, the autopilot takes over for a few seconds at random (30% of the time), and every frame is
labelled with what the autopilot would do there; half of the episodes are flooded. Against the
copycat problem of cloning from histories it up-weights the rare decisions (gear changes,
braking, pulling away), hides the past states of half the samples (ChauffeurNet's past motion
dropout) and hides the steering-wheel angle (the policy copied it instead of reading the road).
Evaluation always uses two cities that no training episode came from.

**Results** (`evaluate`, 10 held-out routes per scenario; route completion, which varies by about
8 points from one set of routes to another):

| Agent | Flood | Standard | Rain |
|---|---|---|---|
| Autopilot (privileged: lanes, traffic, fountain positions) | 83% | 82% | 79% |
| DriveFormer, learned steering and target speed, light reader | 30% | 24% | 27% |
| + the route preview as an input | 32% | 26% | 37% |
| + route steering (pure pursuit + correction) | 59% | 51% | 58% |
| + full stops at stop signs and the destination | 60% | 80% | 74% |
| + anti-lock brakes on the car (same weights) | 66% | 75% | 71% |
| Lane decision, more rounds of DAgger and flood recordings (new weights) | 50% | 77% | 77% |
| + crawl on after 5 s standing mid-block, move over sooner, only into lanes the map has | 64% | **77%** | **77%** |
| + finish a move begun, start one only when moving | **67%** | 77% | **77%** |
| + creep on after 20 s standing at a green, look further ahead on a lane change | 67% | **79%** | **77%** |
| + after 5 s without a move, a wish for a side with no lane moves the car to the other side | **71%** | **79%** | **77%** |

The hand-written rules of the last four rows were worked out on traces of these same ten routes per
scenario, and kept when they scored better on them, so those rows are on the optimistic side.

Route steering keeps the car on the road (0 per km in all three scenarios, against 1.8 per km in
the flood without it). The same weights scored 22% and 25% (flood, standard) before the preview
showed the lane change a turn needs and before a junction entry without right of way kept its
planned turn (it was matched to the best-fitting turn path, the wrong one 31% of the time, and the
route then followed the wrong turn). The full-stop rule (same weights again) cuts the stop signs
rolled through from 1.3-2.6 to 0.2 per km, and the standard routes no longer end waiting at one.
Per km that row still hits 1.1 fountains in the flood, runs 0.4-0.5 red lights and collides
0.4 times in the flood, 0.2 times on the standard routes and never in the rain.

The anti-lock row is the same weights once more, after the car got anti-lock brakes. Most flood
collisions had been the agent braking hard on a wet road: the wheels locked and the car slid
sideways into a parked car. With them it collides 0.16 times per km in the flood (0.38 before),
never on the standard routes (0.16) and 0.19 times in the rain (never); the autopilot's numbers
did not move. The 5 and 3 points lost on the standard and rainy routes are within the spread
between evaluations.

The last five rows are a second checkpoint, trained with the lane decision. In the flood it had
learned to freeze, much like the robotaxi: on three of the ten flood routes it stopped early on,
once 3 m short of a fountain, and stood there to the end of the episode, its stop output at +2 to
+4 while the autopilot in its place would crawl on at 0.7 m/s. Part of that was copied: where a
fountain closes the only lane of a flooded street the autopilot waits to the end of the episode,
and those standstills are no longer training labels. The autopilot otherwise never stands for more
than 6 s mid-block with no light or sign ahead (150 recorded episodes), so a rule now does the same
for the agent (`control.Unfreeze`, flood 50% to 57%). The first checkpoint never froze, and the
rule changes none of its routes. The lane decision itself came late. With a fountain dead ahead it
gave the left lane 0.26 at 26 m and decided only 4-6 m short of it, where the geyser already pushes
a slow car back; the autopilot changes lanes from 35 m. Deciding as soon as left and right together
reach 0.3 took the car round that fountain (the route went from 13% to the destination), and in the
other test city drove off the road within 40 m on four flood routes: standing at the start the
decision is unsure, and it picked a side with no lane. The map now names the sides that have one
(`obs["lanes"]`), and only those count.

That mask then broke moves off halfway. Moving left out of the rightmost lane, the decision splits
as the car crosses the line (left 0.13, right 0.04 on one flood route); only the left counted
towards staying with the move, under the 0.15 needed, so the car swerved back beside the fountain
and stood there (32% of that route). A move under way now goes on while left and right together hold
0.15 (that route: 100%). Letting the map pick the side outright did worse: after a move into the
leftmost lane the decision still says "left" for a while, and the car went right instead, into deep
water (flood 60%). So a move starts only towards a side with a lane, and only at 0.8 m/s or faster:
the autopilot starts 1 of about 150 recorded moves below 1 m/s, and standing at the start of a route
the decision is unsure. The map's lanes are counted beside the lane the preview runs in, since the
decision's "left" and "right" are relative to it, and the preview runs one lane over where the next
turn needs a move. None of this changed a standard or rainy route. Like the full stops, these are
hand-written rules on top of the learned outputs. Per km that row never collides (0.17 in the
flood one row up) and hits 0.65 fountains in the flood (0.84 one row up, 1.0 for the first
checkpoint), but runs 0.16 red lights there (none). On the standard routes it runs fewer red lights
than the first checkpoint (0.35 against 0.66) but rolls through more stop signs (0.7 against none),
and it stands in the way of other cars longer (3.7-5.7 s per route against about 2 s). One flood
route did worse than one row up (41% to none). There the car stalls in deep water beside a fountain
with its stop output flickering on and off: it inches 2 m in 27 s, too fast to count as standing
still, then creeps through a red light. The autopilot's own target flickers there too (its fountain
check is off below 0.3 m/s), but it inches on at 0.2-0.3 m/s. Counting inching below 0.5 m/s as
standing (`evaluate --creep`) took that route to 41% without the red light (flood 68%, standard and
rain unchanged), but another route went from 46% to a collision: moving off a little sooner, the car
reached a later left turn on a green at another moment, did not wait where the autopilot would (no
right of way) and collided with a car in the junction. With as many collisions and under a point
gained, that rule is not in the table; unprotected left turns are the weak spot it exposed.

The second-to-last row adds two more hand-written rules. On one standard route the car stopped 2.4 m before
the line of a left turn on a red; the light turned green and the stop output held for the remaining
40 s of the episode, where the autopilot would creep on. Once the light is green or there is none,
the autopilot stands more than 20 s within 20 m of a junction 2 times in 206 (150 episodes), so the
agent now creeps on after 20 s standing there with the light reader sure of a green light or none
(`control.Unfreeze`, `--junction-wait 20`): that route went from 18% to 40%, still losing the 20 s.
The longer look-ahead on a lane change (`--guide-look`) is there because at a crawl the usual 5 m
look-ahead turned the wheel to full lock towards the next lane; it moved no route by more than 2
points, but the flood route that scored nothing now also ends in a collision (0.17 per km in the
flood, none one row up). Every other route of the three scenarios ended as one row up.

The last row is one more hand-written rule. On a flood route the lane decision wished for the left
lane (0.24, 13 m out) with a fountain dead ahead, where the map has a lane only on the right, and the
car drove over the fountain at 4 m/s. Letting the map pick the side outright had taken that route
from 53% to 71%, but right after a move into the outer lane the leftover wish sent the car straight
back, into deep water on one route (flood 60%). So a wish for a side with no lane now counts only
after 5 s without a move (`--map-side 5`). On that route the car starts moving right 13 m short of
the fountain, still catches its spray in passing, and reaches 71% (the autopilot's score); another
flood route went from 57% to 78%, one from 51% to 54%, one lost a point to a new fountain hit, and
no standard or rainy route changed. Per km in the flood it hits 0.77 fountains (0.67 one row up, over
more distance), collides 0.15 times (the same route as one row up) and blocks other cars 1.1 s per
route (5.4 s).

**Next.** The learned correction stays close to zero (0.0278 vs 0.0277 for pure pursuit alone): the
autopilot leaves the preview on a few per cent of the steps, to go round a fountain, a closure or
deep water, and an L1 loss settles on the typical value, zero. Weighing those steps 5x
(`train_bc --focus`) made the correction beat pure pursuit on them (0.19 vs 0.26) without moving the
route completion. In the flood the agent's steering with the autopilot's pedals completes 52%, the
autopilot's steering with the agent's pedals 70%: the agent drives at a fountain where the autopilot
changes lanes. Hence the lane decision, a choice rather than a correction, learned from the path the
autopilot steered by, which recordings now keep (its head trains at 10x the rate of the rest of the
model; at the same rate it learned nothing). It is still unsure: on held-out recordings it gives the
left lane 0.40 on average where the autopilot moved left, and the right lane 0.12 where it moved
right. A DAgger round with the 64% row driving, four in five episodes flooded, gave the best flood
score yet under those rules (67%) but cost 21 points on the standard routes: the stop output learned
to hold at the line of a left turn, for two minutes once, where the autopilot creeps forward. A
second round with the 71% row driving, two in five episodes flooded, scored 67% in the flood and 69%
on the standard routes under the same rules (71% and 79% for the 71% row; the rain was not measured).
Two standard routes fell from 100% to 47% and from 99% to 50%, one flood route from 78% to 17%, standing
in the way of other cars for 20 s, and it ran four red lights against three, two of them on routes
where the 71% row ran none. It gained on two flood routes: the one that ends in a collision (none to
68%, no collision, but into deep water) and one from 78% to 82%. Neither round's weights are in the
table: so far each DAgger round has traded some routes for others. Two failures are not about water: an unprotected left turn
taken at 5 m/s where the autopilot yields, and rolled stop signs. PPO fine-tuning (`driving/rl.py`)
has so far made earlier checkpoints worse.

```bash
python -m metatraffic3d.driving.collect --driver expert --noise 0.3 --flood-share 0.5 --seeds 3 4 5 --out runs/data/demos
python -m metatraffic3d.driving.train_bc --data runs/data/demos --arch transformer --detail --route-steer --out runs/bc
python -m metatraffic3d.driving.collect --driver policy --checkpoint runs/bc/policy.pt --beta 0.3 --flood-share 0.5 --out runs/data/dagger1
python -m metatraffic3d evaluate --drivers expert runs/bc/policy.pt --seeds 6 2 --episodes 5 --scenario flood
```

---

## The multi-agent taxi environment (`TaxiEnv`)

`metatraffic3d.marl.taxi_env.TaxiEnv` implements the PettingZoo `ParallelEnv` interface (no
PettingZoo dependency): `reset(seed)` -> `(obs, infos)`, `step(actions)` ->
`(obs, rewards, terminations, truncations, infos)` over agents `taxi_0 ... taxi_{n-1}`, with
Gymnasium spaces per agent.

Taxis drive in the same microsimulation as the background traffic. Passengers appear at kerbs
(more often near tall buildings), each with a patience of 4-10 minutes. Agents act only when a
decision is due:

* **dispatch**: an idle taxi picks one of the nearest open requests, or waits;
* **routing**: approaching a junction with several sensible ways on, the taxi picks the next
  street (options within 1.5x of the best ETA).

All other agents receive a single "continue" option for that step, so episodes run at
simulation speed while decisions stay sparse.

| | |
|---|---|
| Observation | `options` (k x 23 feature rows, one per choice), `mask` (legal options), `self` (14 features), `kind` (none / dispatch / route) |
| Action | `Discrete(k)`: the index of an option (k = 7) |
| Reward | fare on delivery (1 + 0.5 per km), minus driving time, minus passenger waiting at pickup, penalties for abandoned pickups and for double-parking when no kerb spot is free |
| Defaults | 5 taxis, 30-minute episodes, 2 requests per minute, 120 background cars, 150 pedestrians |

Because both decision kinds are option lists, a single scoring network can serve dispatch and
routing; the environment works with independent learners, parameter sharing or a centralised
critic. Heuristic baselines in `marl/baselines.py`, on city 4 over 20 held-out demand seeds
(`python -m metatraffic3d eval-taxi`):

| Baseline | Deliveries / taxi-hour | Abandoned pickups / episode | Earnings / episode |
|---|---|---|---|
| random | 0 | 28.0 | 0 |
| greedy (nearest passenger, live ETAs) | 4.54 | 6.9 | 19.6 |
| greedy (free-flow ETAs) | 4.64 | 7.1 | 19.7 |
| greedy-feasible (skips passengers it cannot reach in time) | 4.70 | 4.9 | 20.1 |

---

## Simulator backends

**MuJoCo** (`backends/mujoco/`, fully tested). One compiled model per city. Static geometry
is visual only, while a plane or height field carries the cars. Traffic and pedestrians are
pooled mocap bodies, and unused ones are not drawn. Meshes are merged per material with a colour-palette
texture, traffic-light lamps are lit through materials, and fog, skybox and shadows follow the
weather. `mjcf` writes a standalone scene that opens in `python -m mujoco.viewer`.

**NVIDIA Isaac Sim** (`backends/isaac/`). USD export with instancing, materials, lamps, vehicle
and pedestrian prototypes, the camera rig and a physics ground, verified with `usd-core`; a
runner script for Isaac Sim 4.x/5.x streams the traffic simulation into the stage (it needs an
NVIDIA GPU and has not been run in this repository's CI). See
[`backends/isaac/README.md`](metatraffic3d/backends/isaac/README.md).

**Assets.** Vehicles, people, street furniture, construction props and some buildings are
[Poly Pizza](https://poly.pizza) models (32 CC0, 12 CC-BY 3.0), downloaded on demand into
`~/.cache/metatraffic3d/polypizza` and credited in [`CREDITS.md`](CREDITS.md). Every asset has a
procedural fallback, so the simulator runs without any download.

---

## Scale and performance

Measured on an Apple M4 (16 GB), city seed 4:

| | |
|---|---|
| City build (road network, zoning, meshes) | 5.6 s |
| `DrivingEnv` construction (MuJoCo compile) | 3.0 s |
| MuJoCo model | 1,016 bodies, 2,595 geoms, 117 meshes, 8 cameras |
| Population | 120 background vehicles, 150 pedestrians, plus incidents |
| Camera rendering | ~22 ms per 160x96 image (no shadows) |
| `DrivingEnv.step` with 4 cameras | ~88 ms (~11 steps/s); rendering is almost all of it |
| `TaxiEnv` | no rendering; runs at microsimulation speed |

Rendering dominates, so camera count and resolution set the throughput; fewer or smaller
cameras scale it up accordingly, and environments are independent processes, so they run in
parallel.

---

## Reproducibility and testing

* **Same seed, same city.** `SimConfig().map.seed` fixes the city; `env.reset(seed=...)` fixes
  traffic, pedestrians, passengers, incidents, weather and the route. Exact replay assumes the
  same library versions (shapely/GEOS, numpy, MuJoCo).
* **Tests** (`pytest -m "not slow"`, run by CI on every push) cover world determinism and
  geometry, lane-network invariants, intersection safety, the vehicle physics (acceleration,
  braking, slopes), incidents, both environments, the USD export and the map generator. Tests
  that need MuJoCo rendering are marked `slow` (`pytest -m slow`).

---

## Command-line reference

```text
python -m metatraffic3d build      --seed N [--terrain flat|rolling|hilly|steep] [--png map.png]
python -m metatraffic3d mjcf       --seed N --out DIR                 # MuJoCo scene (open with mujoco.viewer)
python -m metatraffic3d usd        --seed N --out city.usd            # Isaac Sim stage
python -m metatraffic3d drive-demo --seed N --weather W --seconds S --out demo.mp4 [--policy CKPT --episode E] [--flood]
python -m metatraffic3d collect    --seeds 4 7 9 --episodes 10 --noise 0.3 --out data/demos [--flood-share 0.3]
python -m metatraffic3d evaluate   --drivers expert [CKPT ...] --seeds 6 2 --episodes 5 [--scenario flood]
python -m metatraffic3d eval-taxi                                     # taxi baselines on held-out demand seeds
python -m metatraffic3d assets fetch | credits                        # Poly Pizza models
python -m mapgen --seed 7 -o map.svg --png map.png                    # 2D road map only
```

---

## Repository layout

```text
metatraffic3d/              the 3D simulator and environments
  config.py, profile.py     simulation config and per-city profile sampling
  roads.py                  lane-level road network, junctions, turn paths, parking
  world.py, zoning.py,      city assembly: districts, buildings, terrain, water, bridges, props
  heights.py, terrain.py,
  meshes.py
  traffic/                  microsimulation: sim, router, control, vehicles, pedestrians, events, demand
  driving/                  DrivingEnv, ego car tracking and rule monitor, camera rig, autopilot,
                            recorder, evaluation harness, video tools
  marl/                     TaxiEnv and heuristic baselines
  backends/mujoco/          MJCF builder, vehicle model, runtime and rendering
  backends/isaac/           USD export and Isaac Sim runner
  assets/                   Poly Pizza manifest and loader
mapgen/                     Python port of ProbableTrain/MapGenerator (LGPL-3.0)
tests/                      test suite
docs/                       images and media used in this README
legacy2d/                   the original 2D environment (pygame, browser viewer)
third_party/MapGenerator/   the original TypeScript MapGenerator (LGPL-3.0), for reference
```

---

## The original 2D environment

MetaTraffic started as a lightweight 2D multi-agent driving environment, kept in
[`legacy2d/`](legacy2d/):

<p align="center"><img src="docs/media/legacy2d_demo.gif" width="560" alt="The original 2D environment"/></p>

* `legacy2d/rl/`: a top-down environment on MapGenerator SVG maps. Each agent observes a 32x32
  local road mask (an occupancy-grid-like view), its normalised velocity, heading and the
  offset to its goal; rewards combine potential-based progress, collision and off-road penalties
  and stuck detection; training uses a DDPG-style actor-critic with parallel rollouts.
* `legacy2d/play/`: the same world as a manual-driving pygame app.
* `legacy2d/web/`: a browser visualiser sharing the geometry and road-mask code
  (`cd legacy2d/web && sh run.sh`).

The 3D simulator keeps the same maps (`mapgen` writes the original SVG format), so 2D and 3D
experiments can share cities.

---

## Limitations and roadmap

* **Rendering realism.** MuJoCo renders with simple lighting and flat colours; sim-to-real
  transfer would need domain randomisation or the Isaac Sim (RTX) backend.
* **Floods in Isaac Sim.** Water and fountains are drawn in MuJoCo only; the Isaac runner keeps
  floods off so no invisible lanes close.
* **Isaac Sim runtime.** The USD export is tested; the Isaac runner script has not been run
  on an NVIDIA machine yet.
* **Traffic model.** The microsimulation is lane-based: vehicles do not overtake through the
  oncoming lane, so a double-parked van on a one-lane street holds traffic until it leaves.
* **One ego vehicle.** `DrivingEnv` controls a single physical car; multiple physical egos in one
  city are a planned extension (the taxi fleet is multi-agent at the decision level).
* **Highway.** Experimental: one viaduct per city, with ramps at its two ends.
* **Throughput.** Camera rendering bounds the step rate; batched or GPU rendering (MuJoCo MJX /
  Madrona-style) is a natural next step.

---

## Acknowledgements and license

* Road-network generation is ported from
  [ProbableTrain/MapGenerator](https://github.com/ProbableTrain/MapGenerator) (LGPL-3.0).
* 3D models from [Poly Pizza](https://poly.pizza) by Quaternius, Kenney, Kay Lousberg and
  others; full credits in [`CREDITS.md`](CREDITS.md).
* Physics and rendering by [MuJoCo](https://mujoco.org/); USD export for
  [NVIDIA Isaac Sim](https://developer.nvidia.com/isaac/sim).

MetaTraffic is released under the [MIT License](LICENSE), except `mapgen/` and
`third_party/MapGenerator/`, which are under the GNU LGPL v3.0 (see the `COPYING` files there).
