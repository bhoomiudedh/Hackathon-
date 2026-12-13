"""PS3 Self-Healing Mesh: Recovery Decision Engine + Dijkstra with dynamic link costs. No AI.
RDE options : ROUTE -> SPARE -> MOBILE RELAY -> BUFFER
Test cases  : node crash, gradual degradation, link interference, network partition (PDF section 6)
COMBINED    : all four failures on one network
Run in Colab: %run rde.py
"""
import heapq, random

TICK_S, MISSES, RANGE, TRIES = 2, 3, 15, 3
POS = {"BASE": (0, 10), "N1": (12, 16), "N2": (24, 16), "N3": (12, 4), "N4": (24, 4),
       "N5": (36, 10), "N6": (48, 10), "N7": (60, 10), "N8": (72, 10), "N9": (72, 0)}
SPARE_POS = (48, 18)


def key(a, b):
    return tuple(sorted((a, b)))


class Mesh:
    def __init__(self, seed=1):
        self.r = random.Random(seed)
        self.tick = 0
        self.pos = dict(POS)
        self.powered = {n: True for n in POS}     # truth: used by the radio, not by decisions
        self.battery = {n: 100 for n in POS}
        self.noise = {}                           # extra loss on a link
        self.loss = {}                            # MEASURED loss on each link
        self.spare_free = self.drone_free = True
        self.drone_due = None
        self.dead, self.miss = set(), {n: 0 for n in POS}
        self.routes, self.cost, self.backup = {}, {}, {}
        self.better, self.high_loss, self.warned = {}, {}, set()
        self.buffer, self.latency, self.used = [], [], []
        self.sent = self.delivered = self.control = self.changes = 0
        self.detected_at, self.recovery_times = None, []
        self.measure()
        self.update_routes()

    def log(self, msg):
        print(f"[{self.tick * TICK_S:3d}s] {msg}")

    # ---------------- radio ----------------
    def dist(self, a, b):
        (x1, y1), (x2, y2) = self.pos[a], self.pos[b]
        return ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** 0.5

    def links(self):
        names = list(self.pos)
        return [(a, b) for i, a in enumerate(names) for b in names[i + 1:] if self.dist(a, b) <= RANGE]

    def neighbours(self, n):
        return [v for v in self.pos if v != n and v not in self.dead and self.dist(n, v) <= RANGE]

    def true_loss(self, a, b):
        if not (self.powered[a] and self.powered[b]):
            return 1.0
        return min(1.0, 0.03 + self.noise.get(key(a, b), 0))

    def measure(self):
        for a, b in self.links():
            p = self.true_loss(a, b)
            seen = sum(self.r.random() < p for _ in range(20)) / 20
            self.loss[key(a, b)] = 0.5 * self.loss.get(key(a, b), 0.03) + 0.5 * seen
            self.control += 1

    # ---------------- DYNAMIC LINK COST + DIJKSTRA ----------------
    def link_cost(self, a, b):
        """Higher = worse. Recalculated from the latest readings every heartbeat."""
        loss = self.loss.get(key(a, b), 0.03)
        if loss >= 0.9:
            return None                                       # link is unusable
        etx = 1 / (1 - loss)                                  # expected transmissions (loss + retries)
        latency = 10 * etx                                    # ms
        rssi = -50 - 0.6 * self.dist(a, b) - 30 * self.noise.get(key(a, b), 0)
        weak_signal = max(0, -55 - rssi) / 20
        low_battery = 0 if b == "BASE" else (100 - self.battery[b]) / 100
        return etx + latency / 50 + weak_signal + low_battery

    def dijkstra(self, source, goal="BASE", blocked=()):
        best = {source: 0}
        queue = [(0, source, [source])]
        while queue:
            total, node, path = heapq.heappop(queue)          # cheapest unfinished node
            if node == goal:
                return path, total
            if total > best[node]:
                continue
            for nxt in self.neighbours(node):
                c = self.link_cost(node, nxt)
                if c is None or nxt in blocked or nxt in self.dead:
                    continue
                if total + c < best.get(nxt, float("inf")):   # relax the link
                    best[nxt] = total + c
                    heapq.heappush(queue, (total + c, nxt, path + [nxt]))
        return None, float("inf")

    def path_cost(self, path):
        if not path or any(n in self.dead or n not in self.pos for n in path):
            return float("inf")
        costs = [self.link_cost(a, b) for a, b in zip(path, path[1:])]
        return float("inf") if None in costs else sum(costs)

    def update_routes(self):
        for n in list(self.pos):
            if n == "BASE" or n in self.dead:
                self.routes.pop(n, None)
                continue
            new, new_cost = self.dijkstra(n)
            old = self.routes.get(n)
            old_cost = self.path_cost(old)
            if old_cost == float("inf"):
                switch = new != old                           # broken route: change at once
            else:                                             # working route: avoid flapping
                self.better[n] = self.better.get(n, 0) + 1 if new_cost < 0.8 * old_cost else 0
                switch = self.better[n] >= 3
            if switch:
                self.changes += old is not None
                self.routes[n], self.better[n] = new, 0
            else:
                self.routes[n] = old
            p = self.routes[n]
            self.cost[n] = self.path_cost(p)
            self.backup[n] = None
            if p and len(p) > 2:                              # node-disjoint backup
                self.backup[n] = self.dijkstra(n, blocked=set(p[1:-1]))[0]

    def show(self, n):
        p, b = self.routes.get(n), self.backup.get(n)
        text = f"{'>'.join(p)} (cost {self.cost[n]:.1f})" if p else "NONE"
        self.log(f"Dijkstra {n}: route {text} | backup {'>'.join(b) if b else 'NONE'}")

    def cut_off(self):
        return [n for n, p in self.routes.items() if not p and not self.miss[n]]

    # ---------------- monitoring ----------------
    def hop(self, a, b):
        return any(self.r.random() > self.true_loss(a, b) for _ in range(TRIES))

    def rules(self):
        for n, level in self.battery.items():
            if level < 20 and n not in self.warned and n not in self.dead:
                self.warned.add(n)
                self.log(f"RULE WARNING: {n} battery {level:.0f}% -> keep backup ready")
        for (a, b), loss in self.loss.items():
            alive = a in self.pos and b in self.pos and self.powered[a] and self.powered[b]
            self.high_loss[(a, b)] = self.high_loss.get((a, b), 0) + 1 if alive and loss > 0.3 else 0
            if self.high_loss[(a, b)] == 2 and (a, b) not in self.warned:
                self.warned.add((a, b))
                self.log(f"RULE WARNING: link {a}-{b} loss {loss:.0%} (both nodes alive)")

    def heartbeats(self):
        newly_dead = []
        for n in list(self.pos):
            if n == "BASE":
                continue
            near = self.neighbours(n)
            if not near:                                      # nobody can hear it: unreachable, not proven dead
                self.miss[n] = 0
                continue
            self.control += 1
            if any(self.hop(n, v) for v in near):
                if n in self.dead:
                    self.dead.discard(n)
                    self.log(f"{n} heard again -> rejoined")
                self.miss[n] = 0
            elif n not in self.dead:
                self.miss[n] += 1
                if self.miss[n] >= MISSES and not any(self.hop(v, n) for v in near):
                    self.dead.add(n)
                    self.miss[n] = 0
                    newly_dead.append(n)
                    self.log(f"NODE FAILURE confirmed: {n} (3 missed + probe failed)")
        return newly_dead

    # ---------------- RECOVERY DECISION ENGINE ----------------
    def add(self, name, where):
        self.pos[name], self.powered[name], self.battery[name], self.miss[name] = where, True, 100, 0

    def remove(self, name):
        for table in (self.pos, self.powered, self.battery, self.miss, self.routes):
            table.pop(name, None)

    def helps(self, name, where, lost):
        """Trial placement: how many cut-off nodes would get a Dijkstra path?"""
        self.add(name, where)
        n = sum(1 for x in lost if self.dijkstra(x)[0])
        self.remove(name)
        return n

    def drone_spot(self, lost):
        joined = ["BASE"] + [n for n, p in self.routes.items() if p]
        spots = []
        for a in lost:
            for b in joined:
                mid = tuple((i + j) / 2 for i, j in zip(self.pos[a], self.pos[b]))
                gain = self.helps("DRONE", mid, lost)
                if gain:
                    spots.append((-gain, self.dist(a, b), mid))
        return min(spots)[2] if spots else None

    def decide(self):
        """Look at every solution, then take the least disruptive one that works."""
        lost = self.cut_off()
        spare = self.helps("SPARE", SPARE_POS, lost) if lost and self.spare_free else 0
        spot = self.drone_spot(lost) if lost and self.drone_free else None
        options = [
            ("ROUTE", not lost, "every node has a path" if not lost else f"no path for {', '.join(lost)}"),
            ("SPARE", spare > 0, f"would reconnect {spare} node(s)" if spare else
             ("not needed" if not lost else "already used" if not self.spare_free else "cannot reach")),
            ("MOBILE RELAY", spot is not None, "can bridge the gap" if spot else
             ("not needed" if not lost else "already used" if not self.drone_free else "cannot reach")),
            ("BUFFER", True, "store data and retry")]
        chosen = next(name for name, ok, _ in options if ok)
        for name, ok, why in options:
            print(f"        {'>>' if name == chosen else '  '} {name:12s} {'possible' if ok else 'no':8s} {why}")
        self.used.append(chosen)
        self.control += 1
        if chosen == "SPARE":
            self.add("SPARE", SPARE_POS)
            self.spare_free = False
        elif chosen == "MOBILE RELAY":
            self.drone_free = False
            self.drone_due, self.drone_target = self.tick + 2, spot
        self.measure()
        self.update_routes()

    def recover(self, newly_dead):
        if self.drone_due is not None and self.tick >= self.drone_due:
            self.add("DRONE", self.drone_target)
            self.drone_due = None
            self.measure()
            self.log("Mobile relay has arrived")
        self.update_routes()
        if newly_dead:
            self.detected_at = self.tick
            self.log(f"RDE: {', '.join(newly_dead)} failed. Options:")
            self.decide()
            if self.cut_off() and self.used[-1] == "SPARE":
                self.decide()                                  # spare fixed only part of it
        if self.detected_at is not None and self.drone_due is None and not self.cut_off():
            if all(p and all(self.hop(a, b) for a, b in zip(p, p[1:])) for p in self.routes.values()):
                took = (self.tick - self.detected_at) * TICK_S
                self.recovery_times.append(took)
                self.detected_at = None
                self.log(f"VERIFIED by probe packets (recovery time {took} s)")

    # ---------------- traffic ----------------
    def traffic(self):
        for n in POS:
            if n != "BASE" and self.powered[n]:
                self.sent += 1
                self.buffer.append((n, self.tick))
        waiting, self.buffer = self.buffer, []
        for src, born in waiting:
            if not self.powered[src]:
                continue                                       # lost with the dead node
            p = self.routes.get(src)
            if p and all(self.hop(a, b) for a, b in zip(p, p[1:])):
                self.delivered += 1
                self.latency.append(10 * (len(p) - 1) + (self.tick - born) * TICK_S * 1000)
            else:
                self.buffer.append((src, born))

    def run(self, ticks):
        for _ in range(ticks):
            self.tick += 1
            self.measure()
            self.rules()
            self.recover(self.heartbeats())
            self.traffic()

    def crash(self, n):
        self.powered[n] = False
        self.log(f">>> FAULT: {n} lost power")


def finish(m, name, checks):
    alive = [n for n in m.routes if m.powered[n]]
    print(f"PDR {100 * m.delivered / m.sent:.1f}% | connected {sum(bool(m.routes[n]) for n in alive)}/{len(alive)}"
          f" | avg latency {sum(m.latency) / len(m.latency):.0f} ms | route changes {m.changes}"
          f" | control messages {m.control} | still buffered {len(m.buffer)}")
    print(f"Recovery times (s): {m.recovery_times} | RDE choices: {m.used}")
    for text, ok in checks.items():
        print(("  PASS " if ok else "  FAIL ") + text)
    print(f"{name}: {'PASS' if all(checks.values()) else 'FAIL'}")
    return all(checks.values())


def start(title, seed):
    print("\n" + "=" * 64 + f"\n{title}\n" + "=" * 64)
    m = Mesh(seed)
    m.run(3)
    m.show("N5")
    return m


def tc1_crash(seed=1):
    m = start("TEST CASE 1: Random node crash", seed)
    in_use = sorted({x for r in m.routes.values() for x in r[1:-1] if x in ("N1", "N2", "N3", "N4")})
    victim = m.r.choice(in_use)                     # a random relay that is carrying traffic
    m.crash(victim)
    m.run(10)
    m.show("N5")
    return finish(m, "TC1", {"failure confirmed": victim in m.dead,
                             "new routes avoid it": all(victim not in p for p in m.routes.values()),
                             "recovered and verified": bool(m.recovery_times) and not m.cut_off()})


def tc2_degradation(seed=1):
    m = start("TEST CASE 2: Gradual degradation", seed)
    victim = m.routes["N5"][1]
    print(f"      {victim} slowly gets worse")
    for k in range(1, 11):
        m.battery[victim] = 100 - 9 * k
        for v in m.neighbours(victim):
            m.noise[key(victim, v)] = 0.06 * k
        m.run(1)
    moved = victim not in m.routes["N5"]
    m.show("N5")
    m.crash(victim)
    m.run(8)
    return finish(m, "TC2", {"rule warned before death": victim in m.warned,
                             "dynamic cost moved N5 away before death": moved,
                             "no node left cut off": not m.cut_off()})


def tc3_interference(seed=1):
    m = start("TEST CASE 3: Link interference", seed)
    a, b = m.routes["N5"][:2]
    print(f"      interference on link {a}-{b}: first flickering, then fully jammed")
    before = m.changes
    for k in range(10):
        m.noise[key(a, b)] = 0.35 if k % 2 == 0 else 0.0
        m.run(1)
    flaps = m.changes - before
    m.noise[key(a, b)] = 1.0
    m.run(6)
    m.show("N5")
    return finish(m, "TC3", {"no flapping while flickering (max 1 change per node)": flaps <= len(m.routes),
                             "jammed link avoided": m.routes["N5"][1] != b,
                             "no node wrongly declared dead": not m.dead,
                             "no node left cut off": not m.cut_off()})


def tc4_partition(seed=1):
    m = start("TEST CASE 4: Network partition (failures keep increasing)", seed)
    for n in ["N6", "N7", "N8"]:
        m.crash(n)
        m.run(8)
    return finish(m, "TC4", {"spare used first": "SPARE" in m.used,
                             "then mobile relay": "MOBILE RELAY" in m.used,
                             "then buffering": "BUFFER" in m.used,
                             "unreachable N9 reported, not called dead": m.cut_off() == ["N9"],
                             "its data is kept": any(s == "N9" for s, _ in m.buffer)})


def combined(seed=1):
    m = start("COMBINED TEST: all 4 failures on the SAME network, one after another", seed)

    def repair(n):
        m.powered[n], m.battery[n] = True, 100
        for v in POS:
            m.noise.pop(key(n, v), None)
        m.warned.clear()
        m.log(f">>> {n} repaired")
        m.run(6)

    print("\n--- Stage 1: node crash ---")
    a = m.routes["N5"][1]
    m.crash(a)
    m.run(8)
    stage1 = a in m.dead and not m.cut_off()
    repair(a)
    rejoined = a not in m.dead

    print("\n--- Stage 2: link interference ---")
    x, y = m.routes["N5"][:2]
    print(f"      link {x}-{y} is jammed")
    m.noise[key(x, y)] = 1.0
    m.run(6)
    stage2 = m.routes["N5"][1] != y and not m.dead and not m.cut_off()
    m.noise.pop(key(x, y))
    m.run(6)

    print("\n--- Stage 3: gradual degradation ---")
    b = m.routes["N5"][1]
    print(f"      {b} slowly gets worse")
    for k in range(1, 11):
        m.battery[b] = 100 - 9 * k
        for v in m.neighbours(b):
            m.noise[key(b, v)] = 0.06 * k
        m.run(1)
    stage3 = b not in m.routes["N5"]
    m.crash(b)
    m.run(8)
    repair(b)

    print("\n--- Stage 4: network partition ---")
    for n in ["N6", "N7", "N8"]:
        m.crash(n)
        m.run(8)
    return finish(m, "COMBINED TEST", {
        "stage 1: crash recovered by rerouting": stage1,
        "repaired node rejoined": rejoined,
        "stage 2: jammed link avoided, no node called dead": stage2,
        "stage 3: traffic moved before the node died": stage3,
        "stage 4: spare, then mobile relay, then buffer":
            [c for c in m.used if c != "ROUTE"] == ["SPARE", "MOBILE RELAY", "BUFFER"]})


if __name__ == "__main__":
    results = [t() for t in (tc1_crash, tc2_degradation, tc3_interference, tc4_partition)]
    together = combined()
    print(f"\nSUMMARY: {sum(results)} of 4 test cases passed | combined test: {'PASS' if together else 'FAIL'}")
