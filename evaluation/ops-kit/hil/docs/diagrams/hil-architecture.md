# HIL architecture

The Pi is the robot's onboard computer. The Mac is the body and the world. They exchange the newest UDP packet and do not wait on each other.

```mermaid
flowchart TB
  subgraph MAC["Mac — body and world"]
    direction TB
    W["world<br/>s2r_hil / body / official"]
    G["ground · surfaces.py"]
    P["physics · MuJoCo · 0.5 ms"]
    M["motors · latch on the 5 ms frame<br/>+ 2 ms CAN write"]
    S["sensors · noise, 4 ms age, HardwareIO"]
    R["radio · rclink.py · every 20 ms"]
    W --> G --> P
    P --> M
    P --> S
    P --> R
  end

  subgraph LINK["UDP v4 · newest packet only · nothing queued"]
    direction LR
    IN[":47010 sensors + radio"]
    OUT[":47011 targets"]
  end

  subgraph PI["Pi 4 — onboard computer · own 50 Hz clock · 20 ms budget"]
    direction TB
    OB["onboard.py"]
    CT["controller.py<br/>obs + history → final.pt → 16 targets"]
    HW["hwload.py · motor/IMU 200 Hz · RC 50 Hz"]
    SF["watchdogs<br/>0.1 s no sensors · 0.5 s no command → ACT_DAMP"]
    OB --> CT
    HW --- CT
    OB --- SF
  end

  S --> IN --> OB
  R --> IN
  CT --> OUT --> M
```

One control period is 20 ms. Sensors leave every 5 ms. The Pi replies every 20 ms. Targets latch on the next 5 ms motor frame, or the motors keep the previous command.

```text
0 ms        5 ms        10 ms       15 ms       20 ms
|-----------|-----------|-----------|-----------|
sensors     ^           ^           ^           ^
motor frame o           o           o           o
Pi tick     [compute][reply]
                        ● latched on the next 5 ms frame
```

Applied delay is **REAL + MODEL**. RIG is measured and kept off the simulated robot.

| Part | What it is | On the robot |
|---|---|---|
| **REAL** | Pi policy compute, plus wake-up and I/O | Measured on the Pi |
| **MODEL** | CAN write 2 ms, controller lag, wait for the 5 ms frame, sensor age | Assumed until calibrated |
| **RIG** | Ethernet hop and Mac scheduling | This bench only |

Default `--delay-from pi`: `max(dwell, compute) + bus_delay`, plus actuation lag when the eval stack is on.

The scored bench is three copies of that lane, then one merged verdict.

```mermaid
flowchart TB
  GATE["stage-1 smoke once, on lane 0"]
  GATE --> LA["hil.py shard 0/3 · listens :47011"]
  GATE --> LB["hil.py shard 1/3 · listens :47021"]
  GATE --> LC["hil.py shard 2/3 · listens :47031"]
  LA <-->|"UDP"| A["Pi A · 8 GB · :47010"]
  LB <-->|"UDP"| B["Pi B · 8 GB · :47010"]
  LC <-->|"UDP"| C["Pi C · 4 GB · :47010"]
  A --> MERGE["hil.py merge → one verdict"]
  B --> MERGE
  C --> MERGE
```
