"""Replay taught poses: go, pick, show, place.

No model is involved here. Every move is a joint target read from the pose file,
so it runs the same way every time.

    uv run skills.py --sim  go slot1_above       one pose
    uv run skills.py --real pick 1               above -> grasp -> firm close -> lift
    uv run skills.py --real show front           move, then save a webcam frame to runs/
    uv run skills.py --real place match          go to the tray, let go, back to decide
    uv run skills.py --real putback 1            set the packet back on its slot and let go
    uv run skills.py --real open | close         gripper only
    uv run skills.py --real home                 back to home, motors off
    uv run skills.py --real rehearse             every pose in order, pausing at each, then home

You must say --sim or --real. Moves are capped at a careful 0.5 rad/s until you
add --fast. Run --real commands only when someone at the arm has said "clear".
"""

import argparse
import asyncio
import math
import os
import time
from pathlib import Path

from hebbian_rua import HttpError
from hebbian_rua.client.contract.server_api import (
    ArmMode,
    JobGripper,
    JobJointsGoal,
    JobMove,
    JobRunCompleted,
)
from hebbian_rua.client.rua_client import JointSpeedRadiansPerSecond
from hebbian_rua.client.server_types import CameraUnavailable

from robot import HERE, Target, choose, live_state, load_poses

FAST, NEAR = 1.8, 0.8  # rad/s through free air and into a grasp; the SO-101 limit is 2.5
CAREFUL = 0.5  # cap on every move until the poses have been replayed once
# RUA lets a client set the gripper's opening, not its force. The fingers push harder the
# further their target lies past the point where they touch the packet, so commanding
# fully shut gives the hardest squeeze the motor is allowed, whatever the thickness.
FULL_CLOSE = 0.0
# "Holding" is judged against where these fingers stop with nothing in them, measured at
# the start of each run, so it adapts to the packet instead of assuming one thickness.
EMPTY_CLOSED_DEFAULT = 0.04  # used only when the empty reading was not measured this run
HOLD_MARGIN = 0.025  # a packet must keep the fingers this far above the empty reading
# At a tray the fingers open only this far, so the packet falls freely without the
# moving finger swinging right out to the side.
RELEASE_OPEN = 0.6
HOME_TOLERANCE_DEGREES = 20.0
RUNS = HERE / "runs"


class SkillFailed(RuntimeError):
    """A job did not complete. The arm is holding where it stopped."""


class Skills:
    def __init__(self, server, arm_name: str, poses: dict, *, fast: bool, camera: str) -> None:
        self.server = server
        self.arm_name = arm_name
        self.arm = server.arm(arm_name)
        self.poses = poses
        self.fast = fast
        self.camera = camera
        self.empty_closed: float | None = None  # measured in start()
        self.last_grip: dict = {}  # readings from the most recent pick

    def to(self, name: str, speed: float = FAST, gripper: float | None = None) -> JobMove:
        if name not in self.poses:
            raise SkillFailed(f"Pose {name!r} is not taught. Run: uv run teach.py {name}")
        limit = speed if self.fast else min(speed, CAREFUL)
        return JobMove(
            goal=JobJointsGoal(joints=self.poses[name]["joints"]),
            max_joint_speed=JointSpeedRadiansPerSecond(limit),
            gripper_opening=gripper,
        )

    async def run(self, steps: list, purpose: str, *, must_complete: bool = True) -> bool:
        """Run one job. Taught joint targets are absolute, so a job that was cut short
        while moving (a tracking trip or a feedback gap) can simply run again. A job
        refused before moving is not retried: the target itself is the problem."""
        failure = None
        for attempt in range(1, 4):
            await live_state(self.server, self.arm_name)
            try:
                result = await self.arm.run_job(steps, purpose=purpose)
            except HttpError as refused:  # for example a joint target past its limit
                raise SkillFailed(f"{purpose}: {refused}") from None
            if isinstance(result.phase, JobRunCompleted):
                return True
            if not must_complete:
                return False
            failure = getattr(result.phase, "failure", None) or result.phase
            if getattr(failure, "stage", None) != "execution":
                break
            print(f"  retry {attempt}/3 {purpose}: {getattr(failure, 'detail', failure)}")
        raise SkillFailed(f"{purpose}: {getattr(failure, 'detail', failure)}")

    async def start(self) -> None:
        """Switch the motors on. The pose the arm is in becomes its rest pose, so it
        has to be at home first."""
        state = await live_state(self.server, self.arm_name)
        if state.mode is ArmMode.holding:
            return
        home = self.poses.get("home")
        if home is None:
            raise SkillFailed("Teach home first: uv run teach.py home")
        off_by = max(
            abs(math.degrees(now - taught))
            for now, taught in zip(state.measured_joints, home["joints"], strict=True)
        )
        if off_by > HOME_TOLERANCE_DEGREES:
            raise SkillFailed(
                f"The arm is {off_by:.0f} degrees away from home. With the motors off, "
                "put it back in its home pose by hand, then start again."
            )
        enabled = await self.arm.enable()
        if not enabled.completed:
            raise SkillFailed(f"Could not switch the motors on: {enabled}")
        # The fingers are empty at home: close them fully and note where they stop.
        measured = await self.grip(FULL_CLOSE)
        if measured > 0.10:  # something stopped the fingers closing, so this is not their empty reading
            print(f"  empty gripper stopped at {measured:.2f}, which is not fully closed; using {EMPTY_CLOSED_DEFAULT:.2f}")
            measured = EMPTY_CLOSED_DEFAULT
        self.empty_closed = measured
        print(f"  empty gripper closes to {self.empty_closed:.2f}")

    async def go(self, name: str, speed: float = FAST) -> None:
        if name == "home":
            raise SkillFailed("Use the home command: the server returns the arm to home itself.")
        await self.run([self.to(name, speed)], f"go to {name}")

    async def gripper_reading(self) -> float:
        """The gripper's opening once two readings in a row agree. A gripper job can
        return while the jaws are still travelling."""
        previous = -1.0
        for _ in range(12):
            reading = (await live_state(self.server, self.arm_name)).gripper_opening or 0.0
            if abs(reading - previous) < 0.01:
                return reading
            previous = reading
            await asyncio.sleep(0.3)
        return previous

    async def grip(self, opening: float) -> float:
        """Set the gripper and return where it actually stopped."""
        await self.run([JobGripper(gripper_opening=opening)], f"gripper to {opening}", must_complete=False)
        return await self.gripper_reading()

    async def pick(self, slot: int) -> bool:
        """Open on the way in, close as hard as allowed, lift, and check the packet came up.

        Adapts to the packet: holding means the fingers stopped clearly above their own
        empty-closed reading, both right after closing and again after the lift. If the
        fingers closed on nothing or the packet slipped out during the lift, it tries once more.
        """
        above, grasp = f"slot{slot}_above", f"slot{slot}_grasp"
        # Approach with the opening recorded at the above pose, if the gripper was open then.
        approach = self.poses[above].get("gripper_opening", 1.0)
        approach = approach if approach > 0.5 else 1.0
        empty = self.empty_closed if self.empty_closed is not None else EMPTY_CLOSED_DEFAULT
        hold_above = empty + HOLD_MARGIN
        for attempt in (1, 2):
            await self.run([self.to(above, gripper=approach), self.to(grasp, NEAR)], f"reach slot {slot}")
            stalled = await self.grip(FULL_CLOSE)
            await self.run([self.to(above, NEAR)], f"lift from slot {slot}")
            lifted = await self.gripper_reading()
            gripped, kept = stalled > hold_above, lifted > hold_above
            outcome = "holding" if kept else ("slipped out during the lift" if gripped else "nothing in the fingers")
            print(f"  grip attempt {attempt}: fingers stalled at {stalled:.2f}, after the lift {lifted:.2f}, "
                  f"empty reads {empty:.2f}, holding above {hold_above:.2f}: {outcome}")
            self.last_grip = {"stalled": round(stalled, 3), "lifted": round(lifted, 3), "empty": round(empty, 3),
                              "attempts": attempt}
            if kept:
                return True
        return False

    async def frame(self, not_before_ns: int | None = None) -> bytes:
        """One frame from the chosen camera. A short stream hiccup is retried. When the
        camera reports capture times, a frame captured before not_before_ns is skipped,
        so a photo of the previous pose is never used."""
        newest, problem = None, None
        for _ in range(6):
            try:
                newest = await self.server.camera_jpeg(self.camera)
            except CameraUnavailable as unavailable:
                problem = unavailable
                await asyncio.sleep(0.5)
                continue
            captured = newest.captured_at_unix_ns
            if not_before_ns is None or captured is None or int(captured) >= not_before_ns:
                return newest.jpeg
            await asyncio.sleep(0.3)
        if newest is not None:
            return newest.jpeg  # capture clock disagrees with this computer's; use the newest
        raise SkillFailed(f"Camera {self.camera!r} is not streaming: {problem}")

    async def show(self, side: str) -> bytes:
        """Move to the show pose and return one frame taken after the arm arrived."""
        await self.go(f"show_{side}")
        arrived = time.time_ns()
        await asyncio.sleep(0.5)  # the camera stream lags the arm slightly
        return await self.frame(not_before_ns=arrived)

    async def putback(self, slot: int) -> None:
        """The reverse of pick: lower the packet onto its slot, let go, rise clear."""
        above, grasp = f"slot{slot}_above", f"slot{slot}_grasp"
        await self.run(
            [self.to(above), self.to(grasp, NEAR), JobGripper(gripper_opening=RELEASE_OPEN), self.to(above, NEAR)],
            f"put back on slot {slot}",
        )

    async def place(self, tray: str) -> None:
        steps = [self.to(f"tray_{tray}"), JobGripper(gripper_opening=RELEASE_OPEN)]
        if "decide" in self.poses:
            steps.append(self.to("decide"))
        await self.run(steps, f"place in {tray} tray")

    async def rehearse(self, pause: float = 2.0) -> None:
        """Visit every taught pose in working order, stopping at each so people can look.
        Run it with no packet on the table. Reports how close the arm got to each pose."""
        slots = sorted(name[:-6] for name in self.poses if name.endswith("_above"))
        route = []
        for slot in slots:
            route += [f"{slot}_above", f"{slot}_grasp", f"{slot}_above"]
        route += ["show_front", "show_back", "decide", "tray_match", "decide", "tray_unmatch", "decide"]
        opened = False
        for name in (name for name in route if name in self.poses):
            # Open on the first move, as a real pick does, so the finger sweep is the real one.
            await self.run([self.to(name, gripper=None if opened else 1.0)], f"rehearse {name}")
            opened = True
            reached = (await live_state(self.server, self.arm_name)).tool.position
            taught = self.poses[name]["position_mm"]
            miss = math.dist([value * 1000 for value in reached], taught)
            print(f"  {name:14} reached, {miss:.0f} mm from where it was taught")
            await asyncio.sleep(pause)

    async def finish(self) -> None:
        """Back to home, then motors off.

        Disabling makes the server return the arm to the pose it was switched on in,
        which start() made sure was home. A resting pose usually sits on a joint's end
        stop, slightly past the limit, so it cannot be sent as an ordinary target.
        """
        if "decide" in self.poses:
            await self.go("decide", NEAR)
        released = await self.arm.disable()
        print("Home, motors off" if released.completed else f"Could not switch off: {released}")


def add_target_flags(parser: argparse.ArgumentParser) -> None:
    where = parser.add_mutually_exclusive_group(required=True)
    where.add_argument("--sim", action="store_true", help="the local simulator")
    where.add_argument("--real", action="store_true", help="the real arm: someone must have said clear")
    parser.add_argument("--fast", action="store_true", help="full speeds instead of the careful cap")
    parser.add_argument("--camera", help="camera to take frames from")


def camera_for(target: Target, chosen: str | None) -> str:
    if chosen:
        return chosen
    if target.api_url.startswith("http://127.0.0.1"):
        return "sim_overview"
    return os.environ.get("CAMERA", "webcam")  # set CAMERA in .env to the invite's label


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    add_target_flags(parser)
    parser.add_argument("skill", choices=["go", "pick", "show", "place", "putback", "open", "close", "home", "rehearse"])
    parser.add_argument("argument", nargs="?", help="pose name, slot number, front/back or match/unmatch")
    args = parser.parse_args()
    target = choose(args.sim)
    print(f"{target.label}  <-  {target.poses_file.name}")

    async with target.client() as server, server.session(record=args.real):
        skills = Skills(
            server, await server.resolve_arm_name(None), load_poses(target),
            fast=args.fast, camera=camera_for(target, args.camera),
        )
        started = time.monotonic()
        if args.skill == "show":
            try:
                await skills.frame()  # before any motion: is the camera there at all?
            except SkillFailed as problem:
                raise SystemExit(f"NOT STARTED: {problem}\nNothing has moved.") from None
        try:
            await skills.start()
            match args.skill:
                case "go":
                    await skills.go(args.argument or "home")
                case "pick":
                    await skills.pick(int(args.argument or 1))
                case "show":
                    side = args.argument or "front"
                    RUNS.mkdir(exist_ok=True)
                    frame: Path = RUNS / f"show_{side}.jpg"
                    frame.write_bytes(await skills.show(side))
                    print(f"  frame saved to {frame}")
                case "place":
                    await skills.place(args.argument or "match")
                case "putback":
                    await skills.putback(int(args.argument or 1))
                case "open":
                    print(f"  gripper at {await skills.grip(1.0):.2f}")
                case "close":
                    print(f"  gripper stopped at {await skills.grip(FULL_CLOSE):.2f}")
                case "home":
                    await skills.finish()
                case "rehearse":
                    await skills.rehearse()
                    await skills.finish()
        except SkillFailed as problem:
            raise SystemExit(f"STOPPED: {problem}\nThe arm is holding. Stop: rua stop {skills.arm_name}") from None
        print(f"{args.skill} done in {time.monotonic() - started:.1f} s")
        if args.skill not in ("home", "rehearse"):
            print("The motors are still on. When finished: uv run skills.py ... home")


if __name__ == "__main__":
    asyncio.run(main())
