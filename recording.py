"""Demo footage: a timed log of what the run did and thought, plus the camera videos.

RUA Cloud records every session with full-rate video from every camera. After a run
this module downloads that recording, exports one MP4 per camera, and writes the
run's steps and the model's reasoning as captions timed to those videos.

    uv run recording.py runs/131520        fetch videos and rebuild captions for a past run

Files written into the run folder:
    events.json        every step and verdict with its clock time and video time
    captions.srt       the same as subtitles, timed to the camera videos
    <camera>.mp4       one video per camera
    recording.mcap     RUA's original recording (video plus arm telemetry)
"""

import asyncio
import json
import sys
import time
import urllib.request
from importlib.metadata import version
from pathlib import Path

from robot import REAL_API, Target, choose

CAPTION_SECONDS = (0.3, 8.0)  # shortest and longest time one caption stays up


class Timeline:
    """What happened when. Each entry can carry a caption for the video."""

    def __init__(self) -> None:
        self.events: list[dict] = []

    def mark(self, step: str, caption: str, *, slot: int | None = None, after: float = 0.0, **data) -> None:
        self.events.append({"time_unix": time.time() + after, "slot": slot, "step": step, "caption": caption, **data})

    def spread(self, count: int, until: float) -> None:
        """Space the last `count` captions evenly between the first one's time and `until`,
        so a burst of reasoning stays on screen for as long as the arm takes to act on it."""
        burst = self.events[-count:]
        begin = burst[0]["time_unix"]
        for index, event in enumerate(burst):
            event["time_unix"] = begin + (until - begin) * index / count

    def verdict(self, slot: int, verdict: dict) -> None:
        """Three captions in a row. Call spread(3, ...) once the packet has been placed."""
        signs = {"yes": "agrees", "no": "DISAGREES", "unknown": "not checkable"}
        compared = "   ".join(f"{item['feature']}: {signs[item['agrees']]}" for item in verdict["comparison"])
        self.mark("verdict_read", f"Label: {verdict['label']}\nProduct: {verdict['observed_contents']}",
                  slot=slot, verdict=verdict)
        self.mark("verdict_compare", compared or verdict["reasoning"], slot=slot)
        self.mark("verdict_decision",
                  f"{verdict['verdict'].replace('_', ' ').upper()} (confidence {verdict['confidence']:.2f})"
                  f" -> placing in the {verdict['tray'].upper()} tray\n{verdict['tray_reason']}",
                  slot=slot)

    def save(self, run_dir: Path, video_start_unix: float | None = None) -> None:
        events = sorted(self.events, key=lambda event: event["time_unix"])
        start = video_start_unix if video_start_unix is not None else (events[0]["time_unix"] if events else 0.0)
        for event in events:
            event["video_seconds"] = round(event["time_unix"] - start, 2)
        (run_dir / "events.json").write_text(json.dumps(events, indent=2) + "\n")
        (run_dir / "captions.srt").write_text(subtitles(events))


def clock(seconds: float) -> str:
    seconds = max(seconds, 0.0)
    whole = int(seconds)
    return f"{whole // 3600:02}:{whole % 3600 // 60:02}:{whole % 60:02},{int((seconds - whole) * 1000):03}"


def subtitles(events: list[dict]) -> str:
    """SubRip text. Each caption stays until the next one starts, within sensible limits."""
    blocks = []
    for index, event in enumerate(events):
        begin = event["video_seconds"]
        following = events[index + 1]["video_seconds"] if index + 1 < len(events) else begin + CAPTION_SECONDS[1]
        end = max(min(following, begin + CAPTION_SECONDS[1]), begin + 0.3)  # never overlaps the next one
        blocks.append(f"{index + 1}\n{clock(begin)} --> {clock(end)}\n{event['caption']}\n")
    return "\n".join(blocks)


def request_for(target: Target, path: str) -> urllib.request.Request:
    # The API turns away requests without a client version, and Python's default user agent.
    return urllib.request.Request(
        REAL_API + path,
        headers={
            "Authorization": f"Bearer {target.token}",
            "X-Rua-Client-Version": version("hebbian-rua"),
            "User-Agent": "medicine-check/0.1",
        },
    )


def api(target: Target, path: str) -> dict:
    with urllib.request.urlopen(request_for(target, path), timeout=30) as response:
        return json.load(response)


def download(target: Target, path: str, destination: Path) -> None:
    with urllib.request.urlopen(request_for(target, path), timeout=120) as response:
        destination.write_bytes(response.read())


async def fetch_videos(target: Target, run_dir: Path, started_unix: float, ended_unix: float) -> float | None:
    """Download the session recording that covers this run and export every camera.
    Returns the clock time at which the videos start, or None if there is no recording."""
    if target.token is None or target.robot is None:
        print("  no camera videos: the simulator does not record sessions")
        return None
    chosen = None
    for attempt in range(30):  # the recording is listed a little after the session ends
        listing = await asyncio.to_thread(api, target, f"/v1/robots/{target.robot}/session-recordings")
        for item in listing["recordings"]:
            begins, ends = int(item["started_unix_nano"]) / 1e9, int(item["ended_unix_nano"]) / 1e9
            if begins <= started_unix + 5 and ends >= ended_unix - 5:
                chosen = item
                break
        if chosen:
            break
        await asyncio.sleep(3)
    if chosen is None:
        print("  no recording covering this run was listed within 90 s; run `uv run recording.py RUN_DIR` later")
        return None
    link = await asyncio.to_thread(
        api, target, f"/v1/robots/{target.robot}/session-recordings/{chosen['session_id']}/download-link"
    )
    mcap_path = run_dir / "recording.mcap"
    await asyncio.to_thread(download, target, link["path"], mcap_path)
    print(f"  recording downloaded: {mcap_path.stat().st_size / 1e6:.1f} MB")

    from hebbian_mcap.video import export_mcap_camera
    from mcap.reader import make_reader

    with mcap_path.open("rb") as stream:
        topics = sorted(
            channel.topic for channel in make_reader(stream).get_summary().channels.values()
            if channel.topic.startswith("/cameras/") and channel.topic.endswith("/video")
        )
    starts = []
    for topic in topics:
        camera = topic.split("/")[2]
        video = run_dir / f"{camera}.mp4"
        video.unlink(missing_ok=True)
        try:
            result = await asyncio.to_thread(export_mcap_camera, mcap_path, video, camera_topic=topic)
        except Exception as problem:
            print(f"  {camera}: could not export video ({problem})")
            continue
        starts.append(result.start_timestamp_ns / 1e9)
        print(f"  {video.name}: {result.duration_millis / 1000:.0f} s")
    return min(starts) if starts else None


async def rebuild(run_dir: Path) -> None:
    """Fetch the videos for a run that already has events.json and re-time its captions."""
    events = json.loads((run_dir / "events.json").read_text())
    timeline = Timeline()
    timeline.events = events
    target = choose(sim=False)
    start = await fetch_videos(target, run_dir, events[0]["time_unix"], events[-1]["time_unix"])
    timeline.save(run_dir, start)
    print(f"  captions.srt and events.json written in {run_dir}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    asyncio.run(rebuild(Path(sys.argv[1])))
