"""CPU-only replay of the plan_probe.md end-of-turn test. Run from repository root."""
import itertools
from collections import defaultdict
from functools import lru_cache

import ninjask

# Same 3 selected sets and slot order as the prior diagnostic. Both sides select 123.
SLOWBRO = "slowbro||slowbronite|regenerator|scald,icebeam,bodypress,slackoff|Bold|31,,32,,2,1||||50|"
TOXA = "toxapex||leftovers|regenerator|liquidation,haze,toxic,recover|Careful|32,,6,,28,||||50|"
HYDREIGON = "hydreigon||choicescarf|levitate|dracometeor,darkpulse,flamethrower,uturn|Modest|2,,,32,,32||||50|"
MIMIKYU = "mimikyu||lifeorb|disguise|shadowsneak,playrough,swordsdance,shadowclaw|Adamant|30,32,4,,,||||50|"
GARCHOMP = "garchomp||garchompitez|sandveil|dracometeor,powergem,dragonpulse,flamethrower|Timid|4,,,30,,32||||50|"
ARCH = "archaludon||sitrusberry|stamina|flashcannon,thunderbolt,dracometeor,dragonpulse|Modest|32,,,,20,14||||50|"
PELI = "pelipper||rockyhelmet|drizzle|roost,icebeam,waterpulse,uproar|Timid|2,,,32,,32||||50|"
GARCHOMP2 = "garchomp||garchompitez|sandveil|flamethrower,dracometeor,dragonpulse,powergem|Timid|4,,,30,,32||||50|"
GARDE = "gardevoir||gardevoirite|synchronize|vacuumwave,psychicnoise,hypervoice,thunderbolt|Modest|2,,,32,,32||||50|"
BASC = "basculegion||choicescarf|adaptability|lastrespects,aquajet,wavecrash,flipturn|Jolly|2,32,,,,32||||50|"
FOE = "]".join((MIMIKYU, ARCH, PELI, GARCHOMP2, GARDE, BASC))
ORIGINAL = "]".join((SLOWBRO, TOXA, HYDREIGON, MIMIKYU, GARCHOMP, ARCH))
HELMET = ORIGINAL.replace("leftovers", "rockyhelmet")
TRAIN = range(4201, 4233)
TEST = range(14001, 15025)
CMDS = ["switch 2", "move 1", "move 2", "move 3", "move 4"]
MOVES = {"Shadow Sneak": "1", "Play Rough": "2", "Swords Dance": "3", "Shadow Claw": "4"}
ORDERS = ["".join(p) for p in itertools.product("1234", repeat=4)]
DEX = ninjask.Dex.load("artifacts/gen9championsbssregmd.json")


@lru_cache(None)
def start(team, seed):
    x = ninjask.Battle(DEX, team, FOE, seed)
    x.set_logging(True)
    x.choose("p1", "team 123")
    x.choose("p2", "team 123")
    return x


def action(policy, history):
    # At an unseen branch, follow the first recorded continuation of the longest
    # matching public prefix. After turn 5 repeat the same command.
    if isinstance(policy, str):
        return policy[len(history)]
    prefix = history
    while prefix not in policy:
        prefix = prefix[:-1]
    return next(v for k, v in policy.items() if len(k) == len(history) and k.startswith(prefix))


def run(team, policy, order, seed):
    x = start(team, seed).copy()
    seen = ""
    for turn in range(16):
        me = CMDS[int(action(policy, seen))]
        foe = CMDS[int(order[min(turn, 3)])]
        if me not in x.legal_choices("p1") or foe not in x.legal_choices("p2"):
            return 0, turn
        n = x.log_len()
        x.choose("p1", me)
        x.choose("p2", foe)
        log = x.log("p1", n)
        lost = any(s.startswith("|faint|p1") for s in log)
        won = any(s.startswith("|faint|p2") for s in log)
        if won or lost:
            return int(won) - int(lost), turn + 1
        if turn < 4 and not isinstance(policy, str):
            seen += next(
                (MOVES.get(s.split("|")[3], "?") for s in log if s.startswith("|move|p2a:")),
                "?",
            )
        elif turn < 4:
            seen += "?"
    return 0, 16


def stats(team, policy, order, seeds):
    rows = [run(team, policy, order, seed) for seed in seeds]
    return sum(v == 1 for v, _ in rows), sum(v == -1 for v, _ in rows), sum(t for _, t in rows)


@lru_cache(None)
def cell(team, plan, order):
    return stats(team, plan, order, TRAIN)


def rank(table):
    scores = [w - l for _, (w, l, _) in table.values()]
    return min(scores), sum(scores), sum(v[0] for _, v in table.values()), -sum(v[2] for _, v in table.values())


def solve(team, orders, prefix="0"):
    # Open-loop payoffs are cached. A shared prefix requires the same decision
    # until the previous opposing moves can be distinguished.
    if len(prefix) == 5:
        return {o: (prefix, cell(team, prefix, o)) for o in orders}
    groups = defaultdict(list)
    for order in orders:
        groups[order[len(prefix)-1]].append(order)
    result = {}
    for group in groups.values():
        result.update(max((solve(team, group, prefix + i) for i in "01234"), key=rank))
    return result


def compile_policy(table):
    policy = {}
    for order, (plan, _) in table.items():
        for i, c in enumerate(plan):
            assert policy.setdefault(order[:i], c) == c
    return policy


def find_reply(team, policy):
    def key(o):
        w, l, t = stats(team, policy, o, TRAIN)
        return l - w, l, -t
    return max(ORDERS, key=key)


def main():
    for team in (ORIGINAL, HELMET, FOE):
        assert not DEX.team_problems(team)
        for idx in (0, 2):
            assert len({m.split("|")[idx] for m in team.split("]")}) == 6
    orders = ["3444"]
    history = []
    for step in range(4):
        table = solve(ORIGINAL, orders) if step else {"3444": ("02300", cell(ORIGINAL, "02300", "3444"))}
        policy = compile_policy(table)
        history.append((ORIGINAL, policy, table))
        reply = find_reply(ORIGINAL, policy)
        print("step", step, "reply", reply, "plans", {o: p for o, (p, _) in table.items()})
        if step < 3 and reply not in orders:
            orders.append(reply)
    fresh = [reply]
    table = solve(HELMET, orders)
    history.append((HELMET, compile_policy(table), table))
    print("helmet plans", {o: p for o, (p, _) in table.items()})
    fresh.append(find_reply(HELMET, history[-1][1]))
    print("held-out seeds; results = successes, failures, other")
    for i, (team, policy, table) in enumerate(history):
        print(i, end=" ")
        for order in orders:
            w, l, _ = stats(team, policy, order, TEST)
            print(order, (w, l, len(TEST)-w-l), end=" ")
        print()
    for order in orders:
        print("extra Haze on turn 4", order, stats(ORIGINAL, "02320", order, TEST)[:2])
    print("new responses excluded from fitting, successes/failures/other")
    for order in dict.fromkeys(fresh):
        for team, policy, _ in history[-2:]:
            w, l, _ = stats(team, policy, order, TEST)
            print(order, "helmet" if team == HELMET else "original", w, l, len(TEST)-w-l)


if __name__ == "__main__":
    main()
