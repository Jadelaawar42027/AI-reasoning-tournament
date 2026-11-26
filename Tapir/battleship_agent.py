"""Battleship agent. Team: <Tapir>

Start here: docs/students/README.md
Full rules: games/battleship/README.md
Examples of what you receive: docs/students/sample_observations/battleship_placement.json and battleship_turn.json

Ships can move one cell per turn until they take their first hit, so an old miss
proves nothing about where a ship is now. Cells are [row, col], with row 0 at the top.
North is row - 1 and east is col + 1.

Keep the function names and signatures below. Add any helpers you need.
"""
import random


state = {}

def cells_for_placement(row, col, orientation, length):
    cells = set()

    for i in range(length):
        if orientation == "H":
            cells.add((row, col + i))
        else:
            cells.add((row + i, col))

    return cells


def act(observation):
    """Called once for placement, then once per turn. Module-level variables survive.

    Placement phase, observation["phase"] == "placement":
        observation["board_size"], observation["fleet"] = [{"ship", "length"}, ...]
        Return {"placements": [{"ship": "carrier", "row": 0, "col": 0, "orientation": "H"}, ...]}
        with one entry per ship, or {"placements": None} to let the judge place at random.

    Turn phase, observation["phase"] == "turn":
        observation["my_ships"]         [{"ship", "length", "orientation", "cells",
                                          "damaged_cells", "immobile", "sunk"}, ...]
        observation["legal_moves"]      [{"ship", "direction"}, ...]
        observation["my_shots"]         [{"turn", "target", "result"}, ...]
        observation["my_sonar"]         [{"turn", "center", "reading"}, ...]
        observation["sonar_remaining"]  uses left
        observation["enemy_ships_sunk"] lengths of enemy ships you have sunk
        observation["damage_received"]  hits your own fleet has taken
        observation["turn"], ["max_rounds"], ["time_remaining_s"]

        Return {"shot": [row, col]} or {"sonar": [row, col]}.
        To move a ship as well, add "move": <one entry of legal_moves>.
    """
    if observation["phase"] == "placement":
        state.clear()
        return choose_placement(observation)

    # The clock is for the whole game, not for each turn.
    if observation.get("time_remaining_s", 5) < 0.5:
        return safe_attack(observation)

    update_beliefs(observation, state)
    action = choose_attack(observation, state)

    move = choose_movement(observation)
    if move is not None:
        action["move"] = move

    return action



# ---------------------------------------------------------------------------------
# Required algorithms. check_requirements() tests these.
# ---------------------------------------------------------------------------------


def consistent_placements(length, board_size, blocked, required):
    """Every position of one ship consistent with the evidence.

    blocked   cells the ship cannot occupy, as [[row, col], ...]
    required  cells the ship must cover, as [[row, col], ...]

    Returns [[row, col, "H" or "V"], ...], where [row, col] is the ship's top-left cell,
    in any order and without duplicates. Length is always at least 2.
    """
    blocked = set(tuple(cell) for cell in blocked)
    required = set(tuple(cell) for cell in required)

    valid_placements = []

    for orientation in ["H", "V"]:
        for row in range(board_size):
            for col in range(board_size):

                cells = cells_for_placement(
                    row, col, orientation, length
                )

                inside_board = all(
                    0 <= r < board_size and 0 <= c < board_size
                    for r, c in cells
                )

                if not inside_board:
                    continue

                if cells & blocked:
                    continue

                if not required.issubset(cells):
                    continue

                valid_placements.append([row, col, orientation])

    return valid_placements


def placements_compatible(first, first_length, second, second_length):
    first_cells = cells_for_placement(
        first[0], first[1], first[2], first_length
    )

    second_cells = cells_for_placement(
        second[0], second[1], second[2], second_length
    )

    return first_cells.isdisjoint(second_cells)


def forward_check_ships(ship_id, placement, domains, lengths):
    new_domains = {
        ship: [list(p) for p in candidates]
        for ship, candidates in domains.items()
    }

    chosen = list(placement)

    if ship_id not in new_domains or chosen not in new_domains[ship_id]:
        return False, new_domains

    new_domains[ship_id] = [chosen]

    for other_ship in new_domains:
        if other_ship == ship_id:
            continue

        valid = []

        for candidate in new_domains[other_ship]:
            if placements_compatible(
                chosen,
                lengths[ship_id],
                candidate,
                lengths[other_ship]
            ):
                valid.append(candidate)

        new_domains[other_ship] = valid

        if not valid:
            return False, new_domains

    return True, new_domains
    


def sonar_posterior(prior, reading, region_cells, correct_probability):
    """Bayes' rule: P(true count | sonar reading).

    prior  {"0": 0.5, "1": 0.3, ...}, a probability for each true count (keys are strings,
           and never above region_cells)
    reading  the number the sonar returned
    region_cells  how many cells the sonar covered, which is the largest possible reading

    Sensor model: the reading equals the true count with correct_probability, and is
    one lower or one higher with the remaining probability split equally. A reading
    outside 0..region_cells is impossible, so the other outcomes are renormalised.

    Returns {"0": p0, "1": p1, ...}, the posterior over the same keys.

    """
    
    weights = {}

    for key, probability in prior.items():
        count = int(key)

        outcomes = [
            (count - 1, (1 - correct_probability) / 2),
            (count, correct_probability),
            (count + 1, (1 - correct_probability) / 2)
        ]

        valid = [
            (value, chance)
            for value, chance in outcomes
            if 0 <= value <= region_cells
        ]

        total = sum(chance for value, chance in valid)

        likelihood = sum(
            chance for value, chance in valid
            if value == reading
        ) / total

        weights[key] = probability * likelihood

    evidence = sum(weights.values())

    if evidence == 0:
        raise ValueError("Impossible sonar observation")

    return {
        key: value / evidence
        for key, value in weights.items()
    }


def confirmed_sunk_cells(observation):
    size = observation["board_size"]
    shots = sorted(
        observation.get("my_shots", []),
        key=lambda s: s["turn"]
    )

    hits = set()
    confirmed = set()

    for shot in shots:
        cell = tuple(shot["target"])

        if shot["result"] == "HIT":
            hits.add(cell)

        elif shot["result"] == "SUNK":
            length = shot.get("sunk_length")

            if not length:
                confirmed.add(cell)
                continue

            possibilities = consistent_placements(
                length, size, [], [list(cell)]
            )

            candidates = []

            for row, col, orientation in possibilities:
                cells = cells_for_placement(
                    row, col, orientation, length
                )

                if cells.issubset(hits | {cell}):
                    if cells.isdisjoint(confirmed):
                        candidates.append(cells)

            if candidates:
                certain = set.intersection(*candidates)
                confirmed.update(certain)
            else:
                confirmed.add(cell)

    return confirmed


def target_scores(observation, damaged):
    size = observation["board_size"]
    shots = observation.get("my_shots", [])

    
    sunk_cells = confirmed_sunk_cells(observation)

    hits = [
        (tuple(s["target"]), s.get("turn", 0))
        for s in shots
        if s["result"] == "HIT"
        and tuple(s["target"]) not in sunk_cells
    ]
    scores = {}

    def add_target(cell, hit_turn, points):
        r, c = cell

        if not (0 <= r < size and 0 <= c < size):
            return

        if cell in damaged:
            return

        for shot in shots:
            if (tuple(shot["target"]) == cell
                    and shot.get("turn", 0) > hit_turn):
                return

        scores[cell] = scores.get(cell, 0) + points


    for (row, col), turn in hits:
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            add_target((row + dr, col + dc), turn, 1)


    for i, (first, t1) in enumerate(hits):
        for second, t2 in hits[i + 1:]:
            r1, c1 = first
            r2, c2 = second
            first_hit_turn = min(t1, t2)

            if r1 == r2 and abs(c1 - c2) == 1:
                add_target((r1, min(c1, c2) - 1), first_hit_turn, 3)
                add_target((r1, max(c1, c2) + 1), first_hit_turn, 3)

            elif c1 == c2 and abs(r1 - r2) == 1:
                add_target((min(r1, r2) - 1, c1), first_hit_turn, 3)
                add_target((max(r1, r2) + 1, c1), first_hit_turn, 3)

    return scores



def choose_attack(observation, state):
    size = observation["board_size"]
    shots = observation.get("my_shots", [])

    tried = {tuple(shot["target"]) for shot in shots}

    damaged = {
        tuple(shot["target"])
        for shot in shots
        if shot["result"] in ("HIT", "SUNK")
        or shot.get("already_damaged", False)
    }

    damaged.update(
        tuple(cell) for cell in state.get("damaged_cells", [])
    )


    targets = target_scores(observation, damaged)

    if targets:
        best_score = max(targets.values())

        best_cells = [
            cell for cell, score in targets.items()
            if score == best_score
        ]

        scores = state.get("scores")
        if scores:
            best_score = max(scores[r][c] for r, c in best_cells)
            best_cells = [
                (r, c) for r, c in best_cells
                if scores[r][c] == best_score
            ]

        return {"shot": list(random.choice(best_cells))}


    remaining = list(
        state.get("remaining_lengths", [5, 4, 3, 3, 2])
    )

    if "remaining_lengths" not in state:
        for length in observation.get("enemy_ships_sunk", []):
            if length in remaining:
                remaining.remove(length)

    scores = state.get("scores")

    if scores is None:
        scores = [[0] * size for _ in range(size)]

        for length in remaining:
            placements = consistent_placements(
                length, size, list(damaged), []
            )

            for row, col, orientation in placements:
                cells = cells_for_placement(
                    row, col, orientation, length
                )

                for r, c in cells:
                    scores[r][c] += 1

    available = [
        (r, c)
        for r in range(size)
        for c in range(size)
        if (r, c) not in damaged
    ]
    if not available:
        return {"shot": [0, 0]}

    sonar = choose_sonar(observation, state, damaged)
    if sonar is not None:
        return {"sonar": list(sonar)}

    # A past miss can contain a moving ship now. Beliefs decide when to retry it.
    candidates = available
    if "scores" not in state:
        untried = [cell for cell in available if cell not in tried]
        candidates = untried if untried else available

    best_score = max(scores[r][c] for r, c in candidates)

    best_cells = [
        (r, c) for r, c in candidates
        if scores[r][c] == best_score
    ]

    row, col = random.choice(best_cells)

    return {"shot": [row, col]}


def predict_ship_belief(belief, length, orientation, move_probability):
    """One prediction step of a belief filter for one unseen ship.

    belief[row][col] = P(the ship's top-left cell is [row, col]), on a square board.

    Transition model used here: with move_probability the ship moves one cell, chosen
    uniformly among the directions where it stays on the board. Otherwise it stays
    put. A ship with no legal direction always stays put.

    Returns the new belief, with the same shape.
    """
    size = len(belief)
    new_belief = [[0.0 for _ in range(size)] for _ in range(size)]

    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    for row in range(size):
        for col in range(size):
            probability = belief[row][col]

            if probability == 0:
                continue

            legal_moves = []

            for dr, dc in directions:
                new_row = row + dr
                new_col = col + dc

                if orientation == "H":
                    valid = (
                        0 <= new_row < size
                        and 0 <= new_col
                        and new_col + length <= size
                    )
                else:
                    valid = (
                        0 <= new_col < size
                        and 0 <= new_row
                        and new_row + length <= size
                    )

                if valid:
                    legal_moves.append((new_row, new_col))

            if not legal_moves:
                new_belief[row][col] += probability
                continue

            new_belief[row][col] += probability * (1 - move_probability)

            share = probability * move_probability / len(legal_moves)

            for new_row, new_col in legal_moves:
                new_belief[new_row][new_col] += share

    return new_belief



def choose_placement(observation):
    size = observation["board_size"]
    lengths = {
        ship["ship"]: ship["length"]
        for ship in observation["fleet"]
    }
    domains = {
        ship: consistent_placements(length, size, [], [])
        for ship, length in lengths.items()
    }

    def place_ships(domains, placements):
        if len(placements) == len(lengths):
            return placements

        ship_id = min(
            (ship for ship in domains if ship not in placements),
            key=lambda ship: len(domains[ship])
        )
        candidates = list(domains[ship_id])
        random.shuffle(candidates)

        for placement in candidates:
            valid, new_domains = forward_check_ships(
                ship_id, placement, domains, lengths
            )
            if valid:
                result = place_ships(
                    new_domains, {**placements, ship_id: placement}
                )
                if result is not None:
                    return result

        return None

    placements = place_ships(domains, {})
    if placements is None:
        return {"placements": None}

    return {"placements": [
        {"ship": ship, "row": row, "col": col, "orientation": orientation}
        for ship, (row, col, orientation) in placements.items()
    ]}


def safe_attack(observation):
    damaged = {
        tuple(shot["target"])
        for shot in observation.get("my_shots", [])
        if shot["result"] in ("HIT", "SUNK")
        or shot.get("already_damaged", False)
    }
    size = observation["board_size"]
    available = [
        (r, c) for r in range(size) for c in range(size)
        if (r, c) not in damaged
    ]
    return {"shot": list(random.choice(available)) if available else [0, 0]}


def choose_movement(observation):
    # Moving an untouched ship can break the opponent's search pattern.
    # The observation already excludes damaged ships and illegal moves.
    legal_moves = observation.get("legal_moves", [])
    if legal_moves and random.random() < 0.5:
        return random.choice(legal_moves)
    return None


def normalise_belief(ship, blocked):
    belief = ship["belief"]
    cells = ship["cells"]

    for placement in belief:
        if cells[placement] & blocked:
            belief[placement] = 0.0

    total = sum(belief.values())
    if total <= 0:
        # Independent ship estimates can contradict each other. Recover using
        # only certain sunk cells; old misses must not become permanent blocks.
        for placement in belief:
            belief[placement] = float(not cells[placement] & blocked)
        total = sum(belief.values())

    if total > 0:
        for placement in belief:
            belief[placement] /= total


def predict_beliefs(state, size):
    for ship in state["ships"]:
        belief = ship["belief"]
        cells = ship["cells"]
        new_belief = dict.fromkeys(belief, 0.0)

        for orientation in ["H", "V"]:
            scores = [[0.0] * size for _ in range(size)]
            for (row, col, direction), probability in belief.items():
                if direction != orientation:
                    continue
                placement = (row, col, direction)
                if cells[placement] & state["damaged_cells"]:
                    # A hypothesis covering a known hit represents a fixed ship.
                    new_belief[placement] += probability
                else:
                    scores[row][col] = probability

            scores = predict_ship_belief(
                scores, ship["length"], orientation,
                state["move_probability"]
            )
            for row, col, direction in belief:
                placement = (row, col, direction)
                if (direction == orientation
                        and not cells[placement] & state["damaged_cells"]):
                    new_belief[placement] += scores[row][col]

        ship["belief"] = new_belief
        normalise_belief(ship, state["sunk_cells"])


def update_shot(shot, state):
    cell = tuple(shot["target"])
    ships = state["ships"]

    if shot["result"] == "MISS":
        if shot.get("already_damaged", False):
            state["damaged_cells"].add(cell)
            return
        for ship in ships:
            for placement in ship["belief"]:
                if cell in ship["cells"][placement]:
                    ship["belief"][placement] = 0.0
            normalise_belief(ship, state["sunk_cells"])
        return

    probabilities = [
        sum(probability for placement, probability in ship["belief"].items()
            if cell in ship["cells"][placement])
        for ship in ships
    ]
    for i, ship in enumerate(ships):
        # A hit belongs to one ship, not necessarily this one. Marginalise the
        # chance that another ship explains it instead of forcing all to cover it.
        other_probability = 1.0
        for j, probability in enumerate(probabilities):
            if i != j:
                other_probability *= 1 - probability
        other_probability = 1 - other_probability

        for placement in ship["belief"]:
            if cell not in ship["cells"][placement]:
                ship["belief"][placement] *= other_probability
        normalise_belief(ship, state["sunk_cells"])

    state["damaged_cells"].add(cell)

    if shot["result"] == "SUNK":
        length = shot.get("sunk_length")
        candidates = [ship for ship in ships if ship["length"] == length]
        if candidates:
            ship = max(candidates, key=lambda ship: sum(
                probability for placement, probability in ship["belief"].items()
                if cell in ship["cells"][placement]
            ))
            ships.remove(ship)


def sonar_counts(ship, region):
    counts = {}
    for placement, probability in ship["belief"].items():
        count = len(ship["cells"][placement] & region)
        counts[count] = counts.get(count, 0.0) + probability
    return counts


def combine_counts(first, second, region_cells):
    counts = {}
    for n, probability in first.items():
        for m, chance in second.items():
            if n + m <= region_cells:
                counts[n + m] = counts.get(n + m, 0.0) + probability * chance
    return counts


def update_sonar(sonar, observation, state):
    size = observation["board_size"]
    row, col = sonar["center"]
    region = {
        (r, c)
        for r in range(max(0, row - 1), min(size, row + 2))
        for c in range(max(0, col - 1), min(size, col + 2))
    }
    region_cells = len(region)
    correct_probability = observation.get("sonar_correct_probability", 0.8)
    counts = [sonar_counts(ship, region) for ship in state["ships"]]
    known = len(state["sunk_cells"] & region)
    prior = {known: 1.0}
    for count in counts:
        prior = combine_counts(prior, count, region_cells)

    prior = {str(n): probability for n, probability in prior.items()}
    try:
        posterior = sonar_posterior(
            prior, sonar["reading"], region_cells, correct_probability
        )
    except ValueError:
        # Approximate independent beliefs can assign zero mass to real evidence.
        # Ignore that scan rather than crashing or inventing a certain count.
        return

    for i, ship in enumerate(state["ships"]):
        other_counts = {known: 1.0}
        for j, count in enumerate(counts):
            if i != j:
                other_counts = combine_counts(other_counts, count, region_cells)

        for placement in ship["belief"]:
            count = len(ship["cells"][placement] & region)
            likelihood = 0.0
            for n, probability in other_counts.items():
                key = str(n + count)
                if prior.get(key, 0) > 0:
                    likelihood += probability * posterior[key] / prior[key]
            ship["belief"][placement] *= likelihood
        normalise_belief(ship, state["sunk_cells"])

    state["sonar_posterior"] = posterior


def update_beliefs(observation, state):
    size = observation["board_size"]
    if "ships" not in state:
        state["ships"] = []
        state["damaged_cells"] = set()
        state["sunk_cells"] = set()
        state["processed_turn"] = 0
        # Only one enemy ship can move per turn. This is a deliberately modest
        # per-ship estimate, not a claim about the opponent's actual policy.
        state["move_probability"] = 0.04
        for length in [5, 4, 3, 3, 2]:
            placements = consistent_placements(length, size, [], [])
            state["ships"].append({
                "length": length,
                "belief": {tuple(p): 1 / len(placements) for p in placements},
                "cells": {tuple(p): cells_for_placement(*p, length)
                          for p in placements}
            })

    events = [(shot["turn"], "shot", shot)
              for shot in observation.get("my_shots", [])]
    events += [(sonar["turn"], "sonar", sonar)
               for sonar in observation.get("my_sonar", [])]

    for turn, kind, event in sorted(events):
        if turn <= state["processed_turn"]:
            continue
        while state["processed_turn"] < turn - 1:
            state["processed_turn"] += 1
            # Opponent actions have the opposite parity to our evidence.
            if (turn - state["processed_turn"]) % 2 == 1:
                predict_beliefs(state, size)
        if kind == "shot":
            update_shot(event, state)
            if event["result"] == "SUNK":
                state["sunk_cells"] = confirmed_sunk_cells({
                    "board_size": size,
                    "my_shots": [shot for shot in observation.get("my_shots", [])
                                 if shot["turn"] <= turn]
                })
        else:
            update_sonar(event, observation, state)
        state["processed_turn"] = turn

    # Predict the opponent action after our last shot, before choosing the next.
    while state["processed_turn"] < observation.get("turn", 0):
        state["processed_turn"] += 1
        predict_beliefs(state, size)

    state["sunk_cells"] = confirmed_sunk_cells(observation)
    scores = [[0.0] * size for _ in range(size)]
    for ship in state["ships"]:
        normalise_belief(ship, state["sunk_cells"])
        for placement, probability in ship["belief"].items():
            for row, col in ship["cells"][placement]:
                scores[row][col] += probability

    state["scores"] = scores
    state["remaining_lengths"] = [ship["length"] for ship in state["ships"]]


def choose_sonar(observation, state, damaged):
    if observation.get("sonar_remaining", 0) <= 0 or "scores" not in state:
        return None
    if observation.get("time_remaining_s", 5) < 1.0:
        return None

    # A scan sacrifices a shot. Avoid it while there is a strong shot or too
    # little time left to exploit information, and space the two scans apart.
    shots = observation.get("my_shots", [])
    if len(shots) < 8 or observation.get("turn", 0) > 180:
        return None
    if any(observation.get("turn", 0) - sonar["turn"] < 24
           for sonar in observation.get("my_sonar", [])):
        return None

    size = observation["board_size"]
    scores = state["scores"]
    best_score = max(scores[r][c] for r in range(size) for c in range(size)
                     if (r, c) not in damaged)
    if best_score > 0.28:
        return None

    candidates = []
    for row in range(1, size - 1):
        for col in range(1, size - 1):
            # Sum of Bernoulli variances is a cheap uncertainty estimate.
            score = sum(
                min(1.0, scores[r][c]) * (1 - min(1.0, scores[r][c]))
                for r in range(row - 1, row + 2)
                for c in range(col - 1, col + 2)
                if (r, c) not in damaged
            )
            candidates.append((score, row, col))

    if not candidates:
        return None
    best_score, row, col = max(candidates)
    if best_score < 0.65:
        return None
    return row, col
