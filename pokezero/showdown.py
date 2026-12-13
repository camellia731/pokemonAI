"""Run the M-C singles AI on a loopback Pokemon Showdown server."""

from __future__ import annotations

import argparse
from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import socket
import subprocess
import time

import ninjask
from ninjask.choices import joint_choices, team_preview_choices
import websocket

from .champions.engine import Analysis, FORMAT
from .teams import serialize_packed_team


ROOT = Path(__file__).resolve().parents[1]
SHOWDOWN = ROOT / "Ninjask" / "third_party" / "pokemon-showdown"
DATA = ROOT / "pokezero" / "champions" / "local"
HOST = "127.0.0.1"
CLIENT = SHOWDOWN.with_name("pokemon-showdown-client") / "play.pokemonshowdown.com"
SERVER_ENTRY = Path(__file__).with_name("showdown_server.cjs")


def user_id(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())


def observed_choice(command, request):
    """Map the server's 1-based commands to the model's observed choices."""
    kind, arg, *flags = command.split()
    if kind == "team":
        return kind, [int(index) - 1 for index in arg], False
    position = int(arg) - 1
    if kind == "move":
        active = request["active"][0]
        if position >= len(active["moves"]) or active["moves"][position]["id"] == "struggle":
            return "struggle", [], False
    return kind, [position], "mega" in flags


@dataclass
class Battle:
    logs: list[str] = field(default_factory=list)
    tracker: ninjask.Tracker | None = None
    request_id: int | None = None
    remaining: deque[str] = field(default_factory=deque)

    def receive(self, lines, analysis):
        reply = False
        errors = []
        for line in lines:
            if line.startswith("|request|"):
                raw = line.removeprefix("|request|")
                request = json.loads(raw)
                if not request or request.get("wait"):
                    self.request_id = None
                    self.remaining.clear()
                    continue
                if self.request_id == request["rqid"]:
                    continue
                self.request_id = request["rqid"]
                side = request["side"]["id"]
                if self.tracker is None:
                    self.tracker = ninjask.Tracker(analysis.dex, side)
                    self.tracker.feed(self.logs)
                    self.logs.clear()
                self.tracker.feed_request(raw)
                preview = bool(request.get("teamPreview"))
                forced = bool(request.get("forceSwitch"))
                if preview:
                    commands = team_preview_choices(request, game_type="singles")
                else:
                    commands = joint_choices(request, game_type="singles")
                if len(commands) > 1 and not (forced and request["side"]["pokemon"][0].get("reviving")):
                    choices = [observed_choice(command, request) for command in commands]
                    rank = analysis.rank_choices(self.tracker, choices, preview=preview, forced=forced)
                    commands = [commands[index] for index in rank]
                self.remaining = deque(commands)
                reply = True
            elif line.startswith("|error|"):
                errors.append(line.removeprefix("|error|"))
                # Unavailable choices trigger a fresh request containing the updated options.
                if line.startswith("|error|[Invalid choice]") and not any(
                    message in line for message in ("too late", "nothing to choose", "Can't undo")
                ):
                    reply = True
            elif self.tracker is None:
                self.logs.append(line)
            else:
                self.tracker.feed([line])
        command = self.remaining.popleft() if reply and self.remaining else None
        return command, errors


def play(connection, analysis, team, name, port):
    battles = {}
    announced = False

    def send(command, room=""):
        connection.send(f"{room}|{command}")

    while True:
        payload = connection.recv()
        if not payload:
            raise RuntimeError("Showdown closed the connection")
        head, _, body = payload.partition("\n")
        if head.startswith(">"):
            room = head[1:]
            if not room.startswith("battle-" + FORMAT + "-"):
                continue
            lines = body.splitlines()
            if any(line.rstrip("|") == "|deinit" for line in lines):
                battles.pop(room, None)
                continue
            result = next((line for line in lines if line.startswith("|win|") or line.rstrip("|") == "|tie"), None)
            if result:
                battles.pop(room, None)
                print(f"{room}: {result.strip('|')}", flush=True)
                send(f"/leave {room}")
                continue
            battle = battles.setdefault(room, Battle())
            command, errors = battle.receive(lines, analysis)
            for error in errors:
                print(f"{room}: {error}", flush=True)
            if command is not None:
                print(f"{room}: {command}", flush=True)
                send(f"/choose {command}|{battle.request_id}", room)
            continue

        for line in payload.splitlines():
            parts = line.split("|", 4)
            if len(parts) < 3:
                continue
            kind = parts[1]
            if kind == "challstr":
                send(f"/trn {name},0,")
            elif kind == "updateuser" and user_id(parts[2]) == user_id(name) and parts[3] == "1" and not announced:
                announced = True
                print(f"Ready: challenge {name} in {FORMAT} at http://{HOST}:{port}", flush=True)
            elif kind == "pm" and len(parts) == 5:
                source, target, message = parts[2:]
                if user_id(target) == user_id(name) and message.partition("|")[0] == f"/challenge {FORMAT}":
                    send(f"/utm {team}")
                    send(f"/accept {user_id(source)}")
            elif kind == "nametaken":
                raise RuntimeError(line)
            elif kind == "popup":
                print(line, flush=True)


def connect(port, server):
    deadline = time.monotonic() + 20
    url = f"ws://{HOST}:{port}/showdown/websocket"
    while server is None or server.poll() is None:
        try:
            connection = websocket.create_connection(url, timeout=1, http_no_proxy=[HOST])
            connection.settimeout(None)
            return connection
        except (OSError, websocket.WebSocketException) as error:
            if server is None:
                raise RuntimeError(f"Could not connect to local Showdown on port {port}") from error
            if time.monotonic() >= deadline:
                break
            time.sleep(0.2)
    raise RuntimeError(f"Showdown did not start on port {port}. See the server output above.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--name", default="PokeZero Local")
    parser.add_argument("--team", type=Path, default=DATA / "team.txt", help="Showdown team file for the AI")
    parser.add_argument("--checkpoint", type=Path, help="Poke-Zero checkpoint for the AI")
    parser.add_argument("--connect", action="store_true", help="Join a running local Showdown server")
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("--port must be between 1024 and 65535")
    if not re.fullmatch(r"[A-Za-z0-9 ]{1,18}", args.name) or not re.search(r"[A-Za-z]", args.name):
        parser.error("--name must be 1-18 letters, digits, or spaces and contain a letter")
    if not args.connect:
        if not (SHOWDOWN / "dist" / "server" / "index.js").is_file():
            parser.error(f"Build Pokemon Showdown under {SHOWDOWN} with `node build` first")
        if not (CLIENT / "js" / "client-core.js").is_file():
            parser.error(f"Build the Showdown client under {CLIENT.parent} with `node build` first")
        with socket.socket() as probe:
            probe.settimeout(0.3)
            if probe.connect_ex((HOST, args.port)) == 0:
                parser.error(f"Port {args.port} is already in use. Use --connect to join the running server")
    analysis = Analysis(DATA, checkpoint=args.checkpoint)
    if analysis.model is None:
        parser.error(analysis.error or "Could not load the model")
    team = serialize_packed_team(analysis.parse_team(args.team.read_text(encoding="utf-8-sig")))
    print(f"Loaded checkpoint: {analysis.checkpoint}", flush=True)
    process = nullcontext() if args.connect else subprocess.Popen(
        ["node", str(SERVER_ENTRY), str(args.port)], cwd=SHOWDOWN
    )
    with process as server:
        try:
            connection = connect(args.port, server)
            try:
                play(connection, analysis, team, args.name, args.port)
            finally:
                connection.close()
        except KeyboardInterrupt:
            pass
        finally:
            if server is not None and server.poll() is None:
                server.terminate()


if __name__ == "__main__":
    main()
