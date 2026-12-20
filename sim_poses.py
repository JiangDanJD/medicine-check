"""Simulator only: make practice poses in poses.sim.json by driving the simulated arm.

The simulated arm cannot be moved by hand, so this stands in for teach.py when
testing skills.py and agent.py without the real arm.

    uv run sim_poses.py
"""

import asyncio

from hebbian_rua import angular_radians, position_metres
from hebbian_rua.client.contract.server_api import (
    GraspOrientation,
    JobMove,
    JobPoseGoal,
    JobRunCompleted,
    NamedApproach,
)

from robot import choose, live_state, save_poses

# name: (position in mm, jaw yaw in degrees), all gripper-down and inside the simulator's reach
PRACTICE = {
    "slot1_above": ([200, 0, 60], 90), "slot1_grasp": ([200, 0, 20], 90),
    "slot2_above": ([200, 60, 60], 90), "slot2_grasp": ([200, 60, 20], 90),
    "show_front": ([170, -110, 60], 90), "show_back": ([170, -110, 60], 200),
    "decide": ([150, 0, 60], 90),
    "tray_match": ([180, 150, 40], 90), "tray_unmatch": ([130, 150, 40], 90),
}


def snapshot(state) -> dict:
    return {
        "joints": list(state.measured_joints),
        "position_mm": [round(value * 1000, 1) for value in state.tool.position],
        "gripper_opening": round(state.gripper_opening or 0.0, 3),
        "taught": "simulator",
    }


async def main() -> None:
    target = choose(sim=True)
    poses: dict[str, dict] = {}
    async with target.client() as server, server.session(record=False):
        arm_name = await server.resolve_arm_name(None)
        arm = server.arm(arm_name)
        state = await live_state(server, arm_name)
        if state.mode.value != "disabled":
            raise SystemExit("Start with the simulated arm disabled, so its rest pose becomes home.")
        poses["home"] = snapshot(state)
        await arm.enable()
        for name, (millimetres, yaw) in PRACTICE.items():
            goal = JobPoseGoal(
                position=position_metres(millimetres, unit="mm"),
                orientation=GraspOrientation(
                    approach=NamedApproach.down, jaw_yaw_radians=angular_radians(yaw, unit="deg")
                ),
            )
            for _ in range(3):  # the simulated arm often trips once when leaving its rest pose
                result = await arm.run_job([JobMove(goal=goal)], purpose=f"practice pose {name}")
                if isinstance(result.phase, JobRunCompleted):
                    poses[name] = snapshot(await live_state(server, arm_name))
                    print(f"  {name:13} {poses[name]['position_mm']} mm")
                    break
            else:
                print(f"  {name:13} not reachable, skipped")
        save_poses(target, poses)
        await arm.disable()  # the server returns the arm to its rest pose itself
    print(f"Saved {len(poses)} poses to {target.poses_file.name}")


if __name__ == "__main__":
    asyncio.run(main())
