"""Save named poses by moving the arm to each one and pressing Enter.

This script only reads the arm's joints. It never switches the motors on and
never moves anything, so it is safe to leave running while hands are on the arm.

    uv run teach.py                  walk through every pose for one pickup slot
    uv run teach.py --slots 3        the same, with three pickup slots
    uv run teach.py show_front       teach or re-teach just the poses you name
    uv run teach.py --list           show what is saved
    uv run teach.py --peek           print where the arm is now, save nothing
    uv run teach.py --check          test every saved pose can be replayed; moves nothing
    add --sim to use the simulator and its separate pose file
"""

import argparse
import asyncio
import math
from datetime import datetime

from robot import choose, live_state, load_poses, replay_problem, save_poses

AIR = "hold the arm; it drops when you let go"
HINTS = {
    "home": "resting pose the arm starts from and returns to. It must stay put with motors off",
    "show_front": f"packet in front of the webcam, label facing it. Wrist near -90 deg. ({AIR})",
    "show_back": f"same spot, wrist turned so the back faces the webcam. ({AIR})",
    "decide": f"a clear pose between the trays, to wait in while the model answers. ({AIR})",
    "tray_match": "over the MATCH tray, low enough to let go of the packet",
    "tray_unmatch": "over the UNMATCH tray, low enough to let go of the packet",
}


def stations(slots: int) -> list[str]:
    names = ["home"]
    for slot in range(1, slots + 1):
        names += [f"slot{slot}_above", f"slot{slot}_grasp"]
    return [*names, "show_front", "show_back", "decide", "tray_match", "tray_unmatch"]


def hint(name: str) -> str:
    if name.endswith("_above"):
        return "open gripper about 5 cm straight above the packet, clear of everything"
    if name.endswith("_grasp"):
        return "fingers around the packet exactly where they should close"
    return HINTS.get(name, "any pose you want to replay later")


def describe(state) -> str:
    position = [round(value * 1000) for value in state.tool.position]
    joints = [round(math.degrees(value), 1) for value in state.measured_joints]
    opening = round((state.gripper_opening or 0.0) * 100)
    return f"position {position} mm, joints {joints} deg, gripper {opening}% open"


def moved_degrees(a: list[float], b: list[float]) -> float:
    return max(abs(math.degrees(x - y)) for x, y in zip(a, b, strict=True))


def print_saved(poses: dict[str, dict], wanted: list[str]) -> None:
    for name in wanted:
        saved = poses.get(name)
        print(f"  {name:14} " + (f"{saved['position_mm']} mm" if saved else "not taught"))
    for name in sorted(set(poses) - set(wanted)):
        print(f"  {name:14} {poses[name]['position_mm']} mm  (extra)")


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("names", nargs="*", help="poses to teach; default is the whole list")
    parser.add_argument("--slots", type=int, default=1)
    parser.add_argument("--sim", action="store_true")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--peek", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    target = choose(args.sim)
    poses = load_poses(target)
    wanted = args.names or stations(args.slots)
    print(f"{target.label}  ->  {target.poses_file.name}")
    if args.list:
        print_saved(poses, stations(args.slots))
        return

    async with target.client() as server:
        arm_name = await server.resolve_arm_name(None)
        state = await live_state(server, arm_name)
        print(f"Arm {arm_name} is {state.mode.value}: {describe(state)}")
        if args.peek:
            return
        if args.check:
            for name, saved in poses.items():
                if name == "home":  # reached by switching the motors off, never replayed
                    print(f"  {name:14} ok (the arm returns here when switched off)")
                    continue
                problem = await replay_problem(server, arm_name, saved["joints"])
                print(f"  {name:14} " + (f"CANNOT REPLAY: {problem}" if problem else "ok"))
            return
        if state.mode.value != "disabled":
            print("NOTE: the motors are ON. Jog with Skyfall or the viewer; do not push the arm by hand.")
        print("For each pose: move the arm there, then press Enter. s = skip, q = quit.\n")

        previous: list[float] | None = None
        for name in wanted:
            status = "re-teach" if name in poses else "new"
            answer = await asyncio.to_thread(input, f"[{name}] ({status}) {hint(name)}\n  Enter / s / q > ")
            choice = answer.strip().lower()
            if choice == "q":
                break
            if choice == "s":
                continue
            state = await live_state(server, arm_name)
            joints = list(state.measured_joints)
            if previous is not None and moved_degrees(joints, previous) < 1.0:
                print("  WARNING: the arm has not moved since the last pose you saved.")
            poses[name] = {
                "joints": joints,
                "position_mm": [round(value * 1000, 1) for value in state.tool.position],
                "gripper_opening": round(state.gripper_opening or 0.0, 3),
                "taught": datetime.now().isoformat(timespec="seconds"),
            }
            save_poses(target, poses)
            previous = joints
            print(f"  saved {name}: {describe(state)}")
            problem = None if name == "home" else await replay_problem(server, arm_name, joints)
            if problem:
                print(f"  WARNING: this pose cannot be replayed: {problem}\n"
                      "  A joint is against its end stop. Back it off a little and teach it again.")
            print()

    print("Saved poses:")
    print_saved(poses, stations(args.slots))


if __name__ == "__main__":
    asyncio.run(main())
