# Medicine Check

A robot arm that double-checks dispensed medicine. It picks up each packet, shows both
sides to a camera, has an OpenAI vision model compare the **dispensing label** with the
**product actually in the packet**, and sorts the packet into a MATCH tray or sets it
aside for a pharmacist.

Built in one day at the Physical AI Hackathon (Hebbian Robotics and OpenAI), Singapore,
20 December 2026, with the [Hebbian RUA SDK](https://github.com/Hebbian-Robotics/rua)
and OpenAI GPT-6.3 Astra.

## Why

Pharmacy staff verify dispensed medicine by hand and under time pressure. Singapore's
public pharmacies already use robots to pick and pack medicines (the Outpatient Pharmacy
Automation System), and healthcare is one of the four national AI Missions named in the
May 2026 update to the National AI Strategy. Medicine Check explores the step after
that: an independent check, at the last step of dispensing, that the product in the
packet is the one its label says.

This is an independent hackathon project. It is not affiliated with or endorsed by any
government agency, and it is not a medical device.

## How it works

| Stage | What happens | Code |
|---|---|---|
| Teach | A person moves the arm by hand to 10 poses; each is saved as joint angles. | `teach.py`, `poses.json` |
| Pick | The arm replays the poses. The gripper closes until its fingers stall on the packet, and the grip is re-checked after the lift. | `skills.py` |
| Capture | The arm shows the front and back of the packet to a camera; one photo of each. | `skills.py`, `agent.py` |
| Verify | The model first turns both photos upright, then reads the label and the product and compares five fields (name, strength, dose form, variant, quantity). The answer is strict JSON. | `vision.py` |
| Sort | A fixed rule, not the model, chooses the tray. | `vision.py` (`choose_tray`) |

No model plans any motion: the arm only replays taught poses, so it moves the same way
every time. The model is called while the arm is already moving to its waiting pose.

### The sorting rule fails safe

A packet goes to the MATCH tray only if all of these hold:

- the dispensing label is readable
- the product is identified
- the model's verdict is a match and no compared field disagrees
- the model's confidence is at least 0.70

Anything else is set aside for a pharmacist.

## Result of the recorded demo run

Two packets, 1 min 43 s in total, no faults.

| Packet | Dispensing label read | Product read | Verdict | Confidence | Model time |
|---|---|---|---|---|---|
| 1 | Difflam 3 mg lozenge (mint), 16 lozenges | Difflam lozenges 3.0 mg, mint, 16 | match | 0.98 | 10.9 s |
| 2 | Serratiopeptidase 5 mg tablet, 30 | Panadol with Optizorb, 20 caplets | mismatch | 0.99 | 13.5 s |

The model's full output for both packets is in [`examples/`](examples/).

## Hardware

- One SO-101 arm with a wrist camera, driven through RUA Cloud
- A phone on a stand as the verification camera, joined with `rua camera invite phone`
- Two pickup slots marked with tape, and two trays

## Run it

Requires [uv](https://docs.astral.sh/uv/), Python 3.14 and the `rua` CLI (0.3.0).

```bash
uv sync
cp .env.example .env        # then put your OpenAI API key in .env
rua auth login
```

Try the verification alone, with no robot:

```bash
uv run vision.py front.jpg back.jpg
uv run vision.py --rule
```

Teach the poses (this only reads the joints; the motors stay off), then check that every
pose can be replayed without moving anything:

```bash
uv run teach.py --slots 2
uv run teach.py --check
```

Rehearse the motion without the model, then run the real thing:

```bash
uv run agent.py --real --slots 2 --judge alternate
uv run agent.py --real --slots 2 --record
```

`--record` also downloads the camera videos of the session and writes the steps and the
model's reasoning as timed captions. Add `--sim` instead of `--real` to use a local RUA
simulator (`uv run sim_poses.py` makes practice poses for it).

## Safety

- The real arm moves only after someone standing at it has said "clear".
- Moves are capped at 0.5 rad/s unless `--fast` is given.
- The scripts refuse to start if the arm is not near its home pose or the camera is not
  streaming.
- `poses.json` holds the poses for our table. Teach your own before running on another arm.

## Limits

- Tested on two packets in one session; the pass rule is deliberately strict.
- Small print is borderline at 720p when the sticker sits at the edge of the frame; an
  unreadable label is set aside rather than guessed.
- The gripper has no force control, so the grip relies on where the fingers stall.
