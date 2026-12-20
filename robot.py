"""Which robot the scripts talk to.

The real arm on RUA Cloud is the default. Pass sim=True for the local MuJoCo
simulator. Each has its own pose file, so simulator poses can never be replayed
on the real arm.
"""

import asyncio
import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

from hebbian_rua import HttpError, RuaClient
from hebbian_rua.client.contract.server_api import Job, JobCompiled, JobJointsGoal, JobMove, JobStep
from hebbian_rua.client.environment import load_environment

HERE = Path(__file__).parent
REAL_API = "https://api.hebbianrobotics.com"
REAL_ROBOT = "ceaa4372-316c-445a-82fb-27a8731c75cf"  # host10-robot11
SIM_API = "http://127.0.0.1:8892"


@dataclass(frozen=True)
class Target:
    label: str
    api_url: str
    robot: str | None
    token: str | None
    poses_file: Path

    def client(self) -> RuaClient:
        return RuaClient(self.api_url, robot=self.robot, bearer_token=self.token)


def choose(sim: bool) -> Target:
    load_environment()  # OPENAI_API_KEY and optional overrides from .env
    if sim:
        return Target("SIMULATOR", SIM_API, None, None, HERE / "poses.sim.json")
    robot = os.environ.get("RUA_ROBOT", REAL_ROBOT)
    token = os.environ.get("RUA_API_TOKEN") or cli_token()
    return Target(f"REAL ARM {robot[:8]}", REAL_API, robot, token, HERE / "poses.json")


def cli_token() -> str:
    """A fresh token from the signed-in rua CLI. It is never printed."""
    answer = subprocess.run(
        ["rua", "auth", "token", "--api-url", REAL_API],
        capture_output=True, text=True, check=False,
    )
    try:
        return json.loads(answer.stdout)["access_token"]
    except (json.JSONDecodeError, KeyError):
        raise SystemExit("Not signed in to RUA Cloud. Run: rua auth login") from None


def load_poses(target: Target) -> dict[str, dict]:
    return json.loads(target.poses_file.read_text()) if target.poses_file.exists() else {}


def save_poses(target: Target, poses: dict[str, dict]) -> None:
    target.poses_file.write_text(json.dumps(poses, indent=2) + "\n")


async def live_state(server: RuaClient, arm_name: str, seconds: float = 8.0):
    """The arm's state once its feedback is live.

    The link to the arm drops out for a second now and then, and the server
    reports the arm as faulted with stale joints until it returns. Wait that out
    rather than saving or acting on a stale reading.
    """
    waited = 0.0
    while True:
        state = await server.arm(arm_name).state()
        if state.measured_joints and state.tool is not None and state.fault is None:
            return state
        if waited >= seconds:
            raise SystemExit(f"No live feedback from the arm: {state.fault or state.mode}")
        await asyncio.sleep(0.5)
        waited += 0.5


async def replay_problem(server: RuaClient, arm_name: str, joints: list[float]) -> str | None:
    """Why this pose could not be replayed, or None if it can.

    The server compiles a one-step job without taking control or moving anything.
    A hand-taught pose pushed against a joint's end stop reads slightly past the
    joint limit, and the server refuses such a target.
    """
    job = Job(steps=[JobStep(arms={arm_name: JobMove(goal=JobJointsGoal(joints=joints))})])
    try:
        answer = await server.compile_job(job)
    except HttpError as error:
        return str(error)
    if isinstance(answer, JobCompiled):
        return None
    details = [item.detail for item in getattr(answer, "diagnostics", [])]
    return "; ".join(details) or str(answer)
