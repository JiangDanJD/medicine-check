"""Sort medicine packets: pick, show both sides to the webcam, judge, place.

The arm only replays taught poses. OpenAI is called once per packet, while the
arm is already moving to the decide pose.

    uv run agent.py --sim  --slots 1 --judge alternate    dry run on the simulator
    uv run agent.py --real --slots 1 --judge alternate   motion rehearsal, no model
    uv run agent.py --real --slots 1                      one packet, careful speed
    uv run agent.py --real --slots 3 --fast               the demo
    uv run agent.py --real --slots 2 --record             also save camera videos and captions

--judge openai (default) asks the model; ask lets a person type the verdict;
alternate needs no key and is for testing motion. Run --real only after someone
at the arm has said "clear".
"""

import argparse
import asyncio
import json
import time
from datetime import datetime

from recording import Timeline, fetch_videos
from robot import HERE, choose, load_poses
from skills import SkillFailed, Skills, add_target_flags, camera_for
from vision import check_packet, explain, typed_verdict


async def judge(mode: str, slot: int, front: bytes, back: bytes | None) -> dict:
    """The verdict for one packet, with the tray already chosen by vision.choose_tray()."""
    if mode == "openai":
        return await check_packet(front, back)
    if mode == "ask":
        answer = await asyncio.to_thread(input, f"  slot {slot}: does it match? y/n > ")
        return typed_verdict(answer.strip().lower() == "y", "typed by a person")
    return typed_verdict(slot % 2 == 1, "alternating test verdict, no model")


async def sort_slot(skills: Skills, slot: int, mode: str, run_dir, skip_empty: bool, timeline: Timeline) -> str:
    started = time.monotonic()
    print(f"[slot {slot}] pick: above the slot, down to the grasp, close, lift")
    timeline.mark("pick", f"Packet {slot}: picking it up from its slot", slot=slot)
    held = await skills.pick(slot)
    grip = skills.last_grip
    timeline.mark("grip", f"Grip check: fingers stopped at {grip['stalled']:.0%} open, {grip['lifted']:.0%} after the lift "
                          f"(empty reads {grip['empty']:.0%}): " + ("holding the packet" if held else "nothing held"),
                  slot=slot, after=-2.5, **grip)  # shown while the arm is still lifting
    if not held:
        if skip_empty:
            print(f"[slot {slot}] nothing picked up, skipping this slot")
            return "empty"
        # By default every pose still runs, so a missed pick never hides the rest of the loop.
        print(f"[slot {slot}] WARNING: the fingers closed on nothing. Carrying on through every pose anyway.")
    print(f"[slot {slot}] show: front, then back, one photo at each")
    timeline.mark("show_front", f"Packet {slot}: showing the first side to the camera", slot=slot)
    front = await skills.show("front")
    (run_dir / f"slot{slot}_front.jpg").write_bytes(front)
    back = None
    if "show_back" in skills.poses:
        timeline.mark("show_back", f"Packet {slot}: turning it to show the other side", slot=slot)
        back = await skills.show("back")
        (run_dir / f"slot{slot}_back.jpg").write_bytes(back)

    # DECIDE. The model verifies the contents against the label while the arm moves to
    # the decide pose, and the arm waits there until the verdict is in. The model only
    # reports what it read and saw; vision.choose_tray() applies the sorting rule.
    print(f"[slot {slot}] decide: verifying contents against the label")
    timeline.mark("decide", "Asking the model: does the product match the dispensing label?", slot=slot)
    verdict_task = asyncio.create_task(judge(mode, slot, front, back))
    if "decide" in skills.poses:
        await skills.go("decide")
    verdict = await verdict_task
    print(explain(verdict, indent="    "))
    timeline.verdict(slot, verdict)

    print(f"[slot {slot}] place: {verdict['tray'].upper()} tray, release, back to decide")
    await skills.place(verdict["tray"])
    timeline.spread(3, until=time.time())
    verdict |= {"slot": slot, "total_seconds": round(time.monotonic() - started, 1)}
    (run_dir / f"slot{slot}_verdict.json").write_text(json.dumps(verdict, indent=2) + "\n")
    print(f"[slot {slot}] placed in {verdict['tray'].upper()} "
          f"(model {verdict['seconds']} s, whole slot {verdict['total_seconds']} s)")
    return verdict["tray"]


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    add_target_flags(parser)
    parser.add_argument("--slots", type=int, default=1)
    parser.add_argument("--judge", choices=["openai", "ask", "alternate"], default="openai")
    parser.add_argument("--skip-empty", action="store_true",
                        help="skip a slot when the fingers closed on nothing, instead of running every pose")
    parser.add_argument("--dry", action="store_true", help=argparse.SUPPRESS)  # old name for the default
    parser.add_argument("--record", action="store_true",
                        help="afterwards download the session's camera videos and time the captions to them")
    args = parser.parse_args()
    target = choose(args.sim)
    run_dir = HERE / "runs" / datetime.now().strftime("%H%M%S")
    run_dir.mkdir(parents=True)
    print(f"{target.label}  <-  {target.poses_file.name}   saving to {run_dir.relative_to(HERE)}")

    async with target.client() as server, server.session(record=args.real):
        skills = Skills(
            server, await server.resolve_arm_name(None), load_poses(target),
            fast=args.fast, camera=camera_for(target, args.camera),
        )
        started = time.monotonic()
        results = []
        timeline = Timeline()
        try:
            await skills.frame()  # before any motion: the photos depend on this camera
        except SkillFailed as problem:
            raise SystemExit(f"NOT STARTED: {problem}\nNothing has moved. Start the camera or pass --camera.") from None
        try:
            timeline.mark("start", f"Medicine check: {args.slots} packet(s) to verify")
            await skills.start()
            for slot in range(1, args.slots + 1):
                results.append(await sort_slot(skills, slot, args.judge, run_dir, args.skip_empty, timeline))
            timeline.mark("home", "All packets checked. Returning home.")
            await skills.finish()
        except SkillFailed as problem:
            timeline.mark("stopped", f"Stopped: {problem}")
            timeline.save(run_dir)
            raise SystemExit(
                f"STOPPED: {problem}\nThe arm is holding where it stopped. Stop: rua stop {skills.arm_name}"
            ) from None
        tally = {name: results.count(name) for name in ("match", "unmatch", "empty")}
        print(f"done {len(results)}/{args.slots} in {time.monotonic() - started:.0f} s: {tally}")
        timeline.mark("done", f"Result: {tally['match']} MATCH, {tally['unmatch']} UNMATCH")
        timeline.save(run_dir)

    # The session has ended here, which is when RUA finishes its recording of it.
    if args.record:
        print("fetching the camera videos of this session")
        first, last = timeline.events[0]["time_unix"], timeline.events[-1]["time_unix"]
        timeline.save(run_dir, await fetch_videos(target, run_dir, first, last))
    print(f"saved in {run_dir.relative_to(HERE)}: " + ", ".join(sorted(item.name for item in run_dir.iterdir())))


if __name__ == "__main__":
    asyncio.run(main())
