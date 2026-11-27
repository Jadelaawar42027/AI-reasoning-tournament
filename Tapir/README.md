# Tapir

## Members

Andres Befeler, Jose Miguel Reyes, Nicolas Gonzalez, Hernan Chacon, Jad El Aawar, Adria Fijo

## Algorithms implemented

| Challenge | Algorithms | Where in the file |
|---|---|---|
| Road Trip | Uniform-cost search; A* with straight-line (Haversine) heuristic and blocked cities; nearest neighbour; 2-opt hill climbing with random restarts; cheapest insertion | roadtrip_agent.py: ucs, astar, distance_table, nearest_neighbour, local_search, stitch, insertion_route, solve |
| Chess | Minimax and alpha-beta (required versions); iterative-deepening negamax alpha-beta with principal variation search and aspiration windows; quiescence search with static exchange evaluation (SEE); transposition table; null-move, futility and reverse-futility pruning; late-move reductions; check extension; MVV-LVA, killer and history move ordering; tapered piece-square evaluation with weights learned by Texel tuning | chess_agent.py: evaluate, minimax, alphabeta, _static_eval, _pawn_king_terms, Searcher.search, Searcher.qsearch, Searcher.see, Searcher.order, Searcher.choose, act |
| Battleship | Constraint satisfaction for ship placement (MRV + forward checking + backtracking); belief filter over each enemy ship's position (prediction with the transition model, update from hits, misses and sunk ships); Bayes' rule for noisy sonar; hunt/target shooting; random movement of undamaged ships | battleship_agent.py: consistent_placements, forward_check_ships, choose_placement, predict_ship_belief, predict_beliefs, update_shot, sonar_posterior, update_sonar, update_beliefs, target_scores, choose_attack, choose_sonar, choose_movement, act |
| Catan | Rule-based baseline (heuristic); action_value (expected production from dice probabilities); planning with preconditions and effects; tabular Q-learning over a state abstraction | catan_agent.py: heuristic_policy, action_value, advanced_policy, state_features, q_key, q_value, q_update, q_policy; training in train_q.py, evaluation in eval_q.py |

## Training

**Road Trip.** No training and no learned values: the map is fully known and deterministic, so everything is computed during each match (the map and A* distance table in about 0.04 s, then 2-opt with random restarts). The only hand-set value is the 90% time margin, checked by testing versions against each other.

**Battleship.** No training and no learned values. The agent's beliefs are rebuilt during each game from its own shots and sonar readings. The constants (the 4% chance that a given enemy ship moved on a turn, the sonar thresholds and the 50% chance of moving one of our ships) are hand-set.

**Catan.** To train the Q-table we used a file called train_q.py that played 5000 matches against our other versions of agents. Every time the agent needed to choose between action, it looked at the state_features, and how many points it did. At the beginning of choosing randomly 20% of the time, and it decreased until a 2% random, to explore option, and not always exploit. At the end of each match it is called q_update for all the decisions. The reward was the points that got until the next decision, and +1 if win or -1 is loose. After 2 minutes of training with 5000 matches, the Q-table had 1185 notes learned, and we changed the Q = {} for the one with the learned values, so that there is no necessity of using train_q.py.

**Chess.** The 791 evaluation weights (piece-square tables, bishop pair, passed pawns, rooks on open files and king pawn shield) were learned offline by Texel tuning, starting from the published PeSTO tables. We generated 74,208 positions from 2,600 Stockfish self-play games, each starting with 4–10 random moves and with a 5% chance of a random move at every ply, for variety. Stockfish scored each position at depth 10. We kept the 43,375 quiet positions: no mate score, and our quiescence search changes our static score by at most 60 centipawns. We then minimised the mean of (σ(our eval) − σ(Stockfish eval))², with σ(x) = 1/(1+10^(−x/400)), using Adam (3,000 steps, batches of 8,192) and an L2 pull towards the starting values. λ = 1e-8 was chosen on a 10% held-out set: λ = 0 overfitted, and λ ≥ 1e-7 barely moved the weights. The held-out error fell from 0.01655 to 0.01424 (−14%). The fitted weights are written into chess_agent.py. Stockfish was used only to label training data, never during a game.

## Tests

**Road Trip:** check_requirements 4/4 pass. Training instance: 13,599 km vs demo's 17,673 km. 20 random draws vs demo: 19–1 for the first full version (average 13,493 km). Head-to-head between versions on 30–60 draws (see "Baseline against improved version").

**Chess:** check_requirements 3/3 pass. Final agent against the previous version: 57–23 over 80 games in the judge. Against demo_a: 20–0. Against demo_b: 30–0 (v4). Against the baseline (depth-2, material only): 40–0. The clock never fell below 0.40 s of the 5 s, with no incidents. A stress test with nearly empty clocks gave 0 errors over 2,703 moves.

**Battleship:** check_requirements 3/3 pass. 40 games against each demo agent (seeds 1–40): 39–1 against demo_a and 40–0 against demo_b, every game won by destroying the whole fleet, no incidents. Against the student template: 60–0 (seeds 1–60). The clock never fell below 4.8 s of the 5 s.

**Catan:** 1000 games per comparison on seeds never used in training (see "Baseline against improved version"): advanced vs baseline 71.7%, q_policy vs baseline 66.6%, q_policy vs advanced 45.5%. Practice game in Colab against demo_a: won 8–2, no incidents.

## Dependencies and known limitations

**Road Trip:** roadtrip_agent.py imports only the standard library (heapq, random, time, math). See "Limits" in the Road Trip section.

**Chess:** chess_agent.py imports only python-chess (board, move generation and rules) and the standard library (math, random, time). Stockfish was used only offline, for training labels and testing. See "Limits" in the Chess section.

**Battleship:** battleship_agent.py imports only random from the standard library. See "Limits" in the Battleship section.

**Catan:** catan_agent.py imports only random from the standard library. train_q.py and eval_q.py also use the tournament's games.catan.engine, offline only. See "Limits" in the Catan section.

# Technical explanation

## Catan

### Problem formulation

**Environment:** 1v1 Catan to 7 victory points on the Catanatron engine. Dice, the robber and the rival's hidden cards make it stochastic and partially observable. There is no trading between players.

**What the agent observes:** the board (tiles, dice numbers, ports), the robber's position, my hand and buildings, the rival's public facts (buildings, roads, visible VP, number of cards) and the list of legal actions.

**Actions:** one legal action id per decision: build, buy or play a development card, trade with the bank, move the robber, roll, end turn.

**Objective:** reach 7 VP before the opponent. If the 100-round limit is reached first, the winner is decided by VP, then cities, then settlements, then cards in hand.

**State abstraction (state_features):** Our state_features function returns public information from the match in the following order: [phase, my VP, rival's visible VP, can afford a city, can afford a settlement, hand size: small ≤3 / medium 4–7 / large 8+]. The rival's hidden victory point cards are not used, only its visible VP. The hand-size buckets matter because with 8+ cards a 7 on the dice discards half the hand.

**What the agent deduces with certainty from public events:** Every building, road and the robber's position are public, so the agent knows exactly which tiles pay each player and how much. production() gives the rival's pips per resource (cities double, the robber's tile zero); the agent uses it to pick the Monopoly resource, and robber_value() uses the rival's buildings to choose the tile to block. From the dice rolls in the log, the rival's income and what it spends on builds are also certain; only steals and discards are not. We do not reconstruct the rival's hand from the log (see Limits).

### Algorithms

| Part | What it does | Function |
|---|---|---|
| Baseline | Fixed priority list of action types (city > settlement > development card > … > end turn). Spots are ranked by total dice pips; the robber goes on a random tile where we can steal; other choices are random | heuristic_policy, pip_value |
| Spot value | pips × resource weight (robber's tile skipped) + VARIETY_BONUS per resource we don't produce yet + PORT_BONUS for a port | node_value |
| Robber value | tile pips × (rival's buildings − my buildings on it) + 2 if we steal | robber_value |
| Road value | the node_value of the free settlement spot the road reaches (half if it is one step further), respecting the distance rule | road_value, is_free_spot |
| Planning: trades | simulate the trade's effect (hand_after_trade); keep it only if it makes a city or settlement affordable, or the hand is large | action_value |
| Planning: development cards | don't buy one if it spends cards needed for a city or settlement we are at most 2 cards away from, unless the hand is large | dev_card_hurts_build |
| Development card play | Year of Plenty takes cards missing for a build; Monopoly takes the resource the rival produces most; a knight goes first when the robber blocks one of our tiles | useful_cards, production, robber_on_my_tile |
| Estimated action value, Q(s, a) | priority score + the values above | action_value |
| Advanced policy (played by act) | the legal action with the highest action_value | advanced_policy |
| Q-learning update | Q ← Q + α (r + γ · max Q′ − Q) | q_update |
| Learned policy | the action type with the highest learned Q in the current abstract state; inside that type, the best action by action_value. Outside normal turns (placement, robber), or when only one type is legal, it uses advanced_policy | q_policy, q_key, q_value, Q |

**Why these methods:** the baseline and the estimated values are explainable rules grounded in the game's numbers:

- Dice pips: how often a tile pays out (of 36 outcomes).
- Building costs: wheat is in 3 of the 4 recipes; wood and brick build every road and settlement; ore matters for cities; sheep matters least.
- Bank trade rates: without producing a resource you trade 4:1.

The advanced policy is planning with preconditions and effects: before acting, it checks what the action leads to. Q-learning tests whether the choice of action type can be learned from game outcomes instead of fixed by hand.

### Baseline against improved version

| Version | Change | Wins vs baseline |
|---|---|---|
| v1 | play the highest action_value; robber not valued | 80–120 (40%) |
| v2 | + robber_value | 127–73 (63.5%) |
| v3 | + trade rule using state_features | 139–61 (69.5%) |
| v4 | + road targeting | 143–57 (71.5%) |
| v5 | + protect the build we are saving for | 146–54 (73%) |
| v6 | + Year of Plenty, Monopoly and knight rules | 150–50 (75%) |
| final | v6 with VARIETY_BONUS = 4 (see sensitivity) | 717–283 of 1000 (71.7% ± 2.8%) |

v1 lost to the baseline. Once decisions are made by value, every action type needs a sensible value: with the robber at a flat value, the agent placed it on useless tiles, sometimes its own. Each later step added a rule and none made results worse.

Against the course's example agent (demo_a):

| Agent | vs demo_a |
|---|---|
| Baseline | 96–104 (48%) |
| Advanced (VARIETY_BONUS = 2) | 151–49 (75.5%) |
| Advanced (final, VARIETY_BONUS = 4) | 159–41 (79.5%) on seeds 1–100; 155–45 (77.5%) on seeds 101–200 |

Learned policy against the hand-estimated one (eval_q.py). 1000 games each: 500 seeds (100,001 to 100,500, never used in training), each played on both seats, no exploration. The ± is the 95% confidence interval.

| Matchup | Wins | Losses | Draws | Win rate |
|---|---|---|---|---|
| advanced vs heuristic | 717 | 283 | 0 | 71.7% ± 2.8% |
| q_policy vs heuristic | 666 | 334 | 0 | 66.6% ± 2.9% |
| q_policy vs advanced | 455 | 545 | 0 | 45.5% ± 3.1% |

The learned policy clearly beats the baseline, starting from an empty table, but not our hand-estimated values: against advanced_policy its interval (42.4% to 48.6%) is entirely below 50%. Following the handbook ("compete with whichever is better"), act plays advanced_policy.

**What the table learned.** The table can contradict our rules. In the sample turn (catan_play_turn.json, state ('play_turn', 2, 3, 0, 0, 'medium')), our rule ends the turn, because buying a development card would take us from one card to two cards short of a settlement. After training, the table values the card highest (Q = 1.59, against 1.21 for ending the turn and 0.97 for a bank trade). Over 1000 games, the rule did better. Likely reasons the table loses:

- The abstraction is coarse: 6 features do not show how many cards each build still needs, or where free spots are, so very different situations share one value.
- The table only chooses the action type, while most of the skill is which spot, edge or trade, which both policies take from action_value.
- In q_policy the learned value always outranks the estimate, even when it comes from a few visits.
- The reward is sparse: most decisions gain no points at once, so learning which ones lead to a win needs many games.

**Sensitivity analysis of the hand-set constants.** In order to determine the numbers of the weights we were giving values in our decision model we changed one constant at a time in a coordinate-wise local search way, playing demo_a 200 times on the same seeds.

| Constant | Values tested → wins out of 200 | Decision |
|---|---|---|
| VARIETY_BONUS | 0 → 116, 2 → 151, 4 → 159; new seeds: 2 → 135, 4 → 155, 6 → 155 | raised from 2 to 4 |
| PORT_BONUS | 0 → 156, 1 → 159, 3 → 161 | kept value 1 |
| ROAD_TARGET_WEIGHT | 0 → 153, 0.3 → 159, 0.6 → 159 | kept 0.3 |
| WOOD weight | 0.8 → 155, 1.0 → 162, 1.1 → 159, 1.3 → 148 | kept 1.1 |
| BRICK weight | 0.8 → 157, 1.0 → 158, 1.1 → 159, 1.3 → 156 | kept 1.1 |
| WHEAT weight | 0.8 → 153, 1.0 → 151, 1.1 → 159, 1.3 → 153 | kept 1.1 |
| ORE weight | 0.8 → 157, 1.0 → 159, 1.3 → 156 | kept 1.0 |
| SHEEP weight | 0.8 → 159, 1.0 → 151, 1.3 → 149 | kept 0.8 |

(Rows after VARIETY_BONUS were measured with VARIETY_BONUS = 4.)

Only the variety bonus change had a noticeable impact, so it is the only constant we changed (from 2 to 4). The other constants moved results by at most +/- 10 wins out of 200. One clear signal is that lowering the sheep's and wood's weight lowered the win rate.

### Time and memory

In Colab's practice game against demo_a (with seed 820689588, won 8-2) the agent had 4.97 seconds left of its 5 seconds at the end. So the whole game had 0.03 seconds of decision time. The agent never waits on its clock, so it does nothing special when time runs short. The Q table (1,185 values) loads instantly. The file imports only random.

### Limits

- The agent can plan only one step ahead, or using the expectancy that it could get using the mean of the dice. This is called depth expectation 1, which could be improved with expecetedminmax or monte carlo simulations that can plan ahead.
- The agent does not model the rival's hand from the public log, although its income and spending could be reconstructed from it.
- When a 7 forces a discard, the engine chooses the cards, so the agent has no say in what it loses.
- The constants like Variety Bonus, etc were tuned trying it against demo_a only. Against other teams they may not be the best.
- The Q-table learning abstraction is small using only 6 features, so limits what it could learn from its match. With more time we would use Q as a correction to the estimate, instead of letting it decide, and add cards missing for each build to the state.

## Road Trip

### Problem formulation

This problem starts from a graph where the states are the nodes, the actions are the edges and the costs are the edge weights. We are required to find the route that goes from a starting point (Madrid) through all the required cities and back to the starting point, and the agent that finds the route with less cost wins. However, it is prohibited to go through the same city more than once, so we need to know not only the current state but also the previous ones, so as not to repeat them. Trying all the possible routes would require too many combinations (impossible in 5 seconds), so the problem is divided into two smaller problems.

First, the path problem, which asks for the shortest path from A to B avoiding the cities already used where its state is just the current city, and it is solved with A*. Second, the ordering problem, which asks in what order the required cities should be visited where its states are complete tours, and it is solved with local search.the stitch function joins them as it follows the order and links each pair of cities with A*.

The graph has 105 cities and 262 roads, which go both ways, and the cost is the km. In the code, it is represented as an adjacency list built by the build_neighbours function. The environment is fully observable, single-agent, deterministic, sequential, semidynamic (the map does not change, but time matters), discrete and known (the agent knows what each action does). The agent observes the problem (the start city, the required cities, the map and the time limit) and outputs routes, optimising the total km of a valid route.

### Algorithms used

**UCS:** ucs uses a priority queue ordered by the cost in km so far, always expanding the cheapest city first. Since costs are positive, when the goal comes out of the queue, all the cheaper paths have already been checked, so the path is optimal.

**A\*:** the same as UCS, but it adds a prediction of the straight-line (Haversine) distance to the goal. This heuristic never overestimates, because no road can be shorter than that line, so A* gives the same result but expands fewer nodes. That is why our agent only uses A*. A* can also receive a set of blocked cities, and it skips them except the goal.

First, distance_table runs A* between every pair of required cities, and nearest_neighbour builds a first order by always going to the closest unvisited city. Then local_search improves is as its neighbourhood is every tour obtained by reversing one segment, its acceptance rule is to accept a change only if the tour gets shorter, and it stops when no reversal helps (a local optimum). Finally, solve uses random restarts, running local search from many random orders and keeping the best.

To build a valid route, stitch follows the order and links each pair of cities with A*, blocking the cities already used so if a link is impossible, it returns None. If the first route cannot be stitched, insertion_route inserts the cities one at a time at the cheapest gap, also blocking used cities, which guarantees a valid route and prevents us from losing.

| Part | Function | When it runs |
|---|---|---|
| Graph (adjacency list) | build_neighbours | once, at the start of solve |
| Path search | astar (heuristic h, straight_line_km) | inside distance_table, stitch, insertion_route |
| Distance table (25 × 25) | distance_table | once, at the start of solve |
| First order | nearest_neighbour | first attempt only |
| 2-opt hill climbing | local_search (score: tour_length) | every attempt |
| Valid route | stitch | every attempt |
| Real length | route_km | every attempt with a valid route |
| Safety net | insertion_route | only if the first route cannot be stitched |
| Random restarts | solve | until 90% of the time limit |
| UCS | ucs | never in play; required by the judge and used as A*'s baseline |

### Baseline against improved versions

To test my agent, I used the training instance (always the same 25 cities) to compare each step, 20 random draws against the demo agent from the tournament files, and games between versions of my own agent on the same cities.

My first version built a route using nearest neighbour only, with a result of 16,276 km on the training instance. Then, adding 2-opt with reversing segments, the result decreased to 13,718 km. After that I added random restarts (around 1,000 per game), reaching 13,599 km on the training instance and winning 19–1 against the demo over 20 draws, with an average of 13,493 km. Then i studied the seed which my agent lost because the method could not stitch a valid route there, so it relied on the template's fallback. I replaced that fallback with cheapest insertion, and the route went from 23,675 to 17,664 km. Then I added a speed-up, building the map once instead of in every A* call, which made each stitch about 9× faster. Finally, I tried polishing the real route and tested it over 60 draws, but it did not help, so I rejected it.

2-opt achieved the biggest improvement. The restarts tried many more starting orders and improved the result a bit. The safety net made the agent competitive in the one draw it lost, and the speed-up made the code faster.

The polishing step took the best order found by the restarts and tried moving one city to a different position, then rebuilt the real route with stitch and kept the change only if the real km got shorter. The idea was to optimise the real route directly, instead of the distance table. But over 60 draws it was worse on average because it took time away from the restarts. So I rejected it and kept the speed-up as my last change.

| Version | Test | Result |
|---|---|---|
| Nearest neighbour only (baseline) | Training instance | 16,276 km |
| + 2-opt hill climbing | Training instance | 13,718 km (−15.7%) |
| + Random restarts (1,000 per game) | Training instance / 20 draws vs demo | 13,599 km, won 19–1, average 13,493 km |
| + Cheapest-insertion safety net | Seed 8 (the one i lost) | 23,675 → 17,664 km |
| + Map built once (speed-up) | Timing of one stitch | 3.02 → 0.33 ms (~9× faster) |
| Or-opt polishing on real routes | 60 draws, head-to-head | rejected: −0.33% on average, one draw −10.14% |
| Final agent | Training instance vs demo (Colab) / 20 draws vs demo | 13,599 vs 17,673 km; won 20–0, average 13,240 km |

Against the demo agent (20 random draws, seeds 1–20).

| Agent | Wins | Average km | Seed 8 |
|---|---|---|---|
| Demo agent | — | about 16,800 | 18,078 |
| First full version (2-opt + restarts) | 19–1 | 13,493 | 20,798 (lost) |
| Final agent | 20–0 | 13,240 | 16,235 (won) |

### Time and memory

The solve function reads the time limit , so it does not assume 5 s, and it sets a deadline at 90% of the time as a safety margin. Setting up the map and the distance table takes very little time , and the first valid route is submitted in about 0.1 s. The rest of the time goes to random restarts, submitting a route only if it is shorter than the best so far.

Every loop checks the deadline before starting a new attempt, and since one attempt is very quick, the agent never goes meaningfully past the deadline. Every better route is submitted immediately, so if the agent were stopped early, the best route found so far would still count.

Extra speed does not improve the routes as a 9× faster version and a 60-second test gave the same routes. The speed-up mainly allows more restarts in the same time and gives extra margin on slower machines.

| Measure | Value |
|---|---|
| Distance table (600 A* calls) | about 0.04 s |
| First valid route submitted | about 0.1 s |
| Random restarts per game | about 1,300 |
| One stitch (before / after speed-up) | 3.02 ms / 0.33 ms |
| Full game in Colab (training instance) | 4.71 s of 5 s |
| 5 s vs 60 s on 6 draws | same route on 5 of 6 (one draw 1.6% shorter with 60 s) |

The memory used is very small as the map, a 25×25 distance table and the current route are far below the 2 GB limit.

| Stored in memory | Size |
|---|---|
| Map (adjacency list) | 105 cities, 262 roads |
| Distance table | 25 × 24 = 600 values |
| Current and best route | about 50 cities each |

### Limits

The order is chosen using the distance table, which assumes any path is allowed, even through cities already used, so many orders cannot actually be applied.

| Measured on | Result |
|---|---|
| 300 random draws | first route could not be stitched in 34% |
| 60 random draws | first route could not be stitched in 18 (30%); no stitched route in 41 attempts in 3 (5%) |
| Seed 8 | only 2 of 200 random orders could be stitched |

When stitching keeps failing, insertion_route saves the agent from having no route, but its route is longer than a good one.

2-opt stops at the first local optimum (when no reversal makes the tour shorter) and The restarts are completely random, so they do not learn from earlier tours, and many of them end with the same result.

Finally, I do not know how far my routes are from the true optimum.

With more time, I would plan with the no repeated city rule in mind, for example repairing the order when a route is impossible instead of throwing it away. I would also try better ways to escape local optima, such as restarting from a slightly changed version of the best tour, and I would measure the gap to the true optimum with an exact solver.

## Chess

### Problem formulation

Chess is a two-player, zero-sum, deterministic game with perfect information. The state is the board, which the agent rebuilds by replaying `history`, so it can detect repetitions. The actions are the legal moves in UCI format. The game ends in checkmate, stalemate, a draw by the 50-move rule or by insufficient material, or at the 400-ply cap. Each agent has 5 seconds for the whole game, so the problem is to find the best move it can within a strict time budget. Searching the whole game tree is impossible, so the agent searches a limited depth and scores the positions at the end of its search with a heuristic evaluation.

### Algorithms

| Part | What it does | Function |
|---|---|---|
| Required minimax and alpha-beta | Plain fixed-depth versions for the checks. White maximises and Black minimises. Both use the same leaf evaluation and game-over test, so alpha-beta returns exactly minimax's value. Captures are tried first, so it prunes more. | minimax, alphabeta, evaluate |
| Iterative deepening | Searches depth 1, 2, 3, … until time runs out, then plays the best move from the last depth it finished | Searcher.choose |
| Negamax alpha-beta (PVS) | The same minimax written for both sides at once: max(a, b) = −min(−a, −b). The first move gets a full window and the rest get null windows, with a re-search if one beats alpha. | Searcher.search |
| Aspiration windows | From depth 4, searches a narrow window (±35 cp) around the previous score, and widens it only if the score falls outside | Searcher.choose |
| Quiescence search | At depth 0, keeps searching captures (and all replies when in check) until the position is quiet. This avoids the horizon effect. | Searcher.qsearch |
| Static exchange evaluation | Plays out the exchange on one square, including pieces behind pieces. Losing captures are skipped in quiescence and tried last in the main search. | Searcher.see |
| Transposition table | Stores the score, bound type, depth and best move for each position, and keeps them between moves of the same game | Searcher.search |
| Move ordering | Table move, then winning captures (MVV-LVA), promotions, killer moves, history heuristic, and losing captures last | Searcher.order |
| Pruning and reductions | Null move, reverse futility, futility pruning, check extension, mate-distance pruning, and late-move reductions taken from a log(depth)·log(move number) table | Searcher.search |
| Evaluation | Piece-square tables that blend middlegame and endgame values by game phase, plus bishop pair, passed pawns, rooks on open and half-open files, king pawn shield, and a mop-up term that drives a lone king to the edge. Pawn and king terms are cached (a pawn hash table). | _static_eval, _pawn_king_terms |

**Why alpha-beta keeps the minimax value:** a branch is cut only when its value is already outside [alpha, beta]. The opponent would never allow that line, so it cannot change the value at the root.

### Baseline against improved versions

Each version played the previous one in the judge, under the real 5-second clocks and with colours swapped.

| Version | Change | Result against the previous version |
|---|---|---|
| v1 (baseline) | Fixed depth-2 alpha-beta, material only | — |
| v2 | Iterative deepening, quiescence, transposition table, PeSTO evaluation, time management | 20–0 |
| v3 | Faster evaluation, null-move and futility pruning, stronger late-move reductions | 27–13 (40 games) |
| v4 | Passed pawns, rook files, king shield | 22.5–17.5 (40 games) |
| v5 | All 791 weights Texel-tuned on Stockfish-labelled positions | 75–65 (140 games) |
| Final (v6) | SEE, lazy legality checks, pawn hash, aspiration windows, LMR table, dynamic time | 57–23 (80 games) |
| Rejected | Spending more of the clock in the middlegame | 13–27 |
| Rejected | Spending less of the clock in the middlegame | 16–24 |
| Rejected | Opening book | 42.5–37.5, within noise. It is left in the file but switched off (USE_BOOK = False). |

Against Stockfish 16 (testing only), 10 games per level, with our agent on its 5 s clock and Stockfish on 50 ms per move:

| Stockfish level | v4 | v5 (tuned) | Final |
|---|---|---|---|
| Skill 0 | 7 | 7.5 | 9 |
| Elo 1350 | 4 | 5.5 | 9 |
| Elo 1600 | 2 | 4 | 4.5 |
| Elo 1900 | 2 | 3 | 2 |
| Elo 2200 | 3.5 | 2 | 1 |
| Skill 6 | 0 | 0 | 0 |
| **Total (8 levels)** | **31.5/80** | **36/80** | **38.5/80** |

The totals also include two easier levels (Skill 0 at depth 1 and Skill 3) that are not shown. On an equal 5 s clock, the final agent scored 5/10 against Elo 1600 and 4.5/10 against Skill 3, and lost every game to full-strength Stockfish.

Tuning made the evaluation agree 14% better with Stockfish, but it gained less in play (53.6% against v4). Making the search faster gained more (71% against v5). The main limit is search depth, not evaluation.

### Time and memory

Budget per move = (time remaining − 0.5 s reserve) / estimated moves left. After each finished depth, the agent allows 1.6× the normal time if the best move just changed, 1.8× if the score dropped by more than 40 cp, and only 0.6× if the same move held for 3 depths. A running search is aborted at 2.5× the budget, and never later than a quarter of the remaining clock. It then plays the best move found so far and restores the board to the root position. Below about 0.05 s it still answers in about 1 ms. Any exception falls back to a legal move. The transposition table is capped at 400,000 entries and the pawn hash at 200,000, far below the 2 GB limit.

**Bug found and fixed:** a timeout could leave moves of an unfinished search on the internal board. After that, every search failed and the agent fell back to the first legal move. A stress test with nearly empty clocks reproduced it 69 times in 25 games. After the fix it gave 0 errors over 2,703 moves.

### Limits

- Python with python-chess searches about 40,000 positions per second, so the depth is usually 5–7 plus quiescence. Stockfish searches about 100 times more, and still wins on an equal clock.
- There is no endgame tablebase, and the opening book is off.
- The tuning used only positions from Stockfish games, not from games against student-style bots.

## Battleship

### Problem formulation

Battleship is a two-player game on a grid, where each side has a fleet of 5 ships (lengths 5, 4, 3, 3 and 2). The environment is partially observable: we never see the enemy fleet, only the result of our own shots (miss, hit or sunk) and of up to two noisy sonar scans. It is also stochastic, because an enemy ship can move one cell per turn until it takes its first hit. A miss therefore only proves the cell was empty at that moment, while a hit is permanent: a damaged ship can never move again. The first player to destroy the whole enemy fleet wins.

The agent has three decisions: where to place its own fleet at the start, what to do each turn (shoot a cell or use sonar), and whether to move one of its own undamaged ships.

### Algorithms

| Part | What it does | Function |
|---|---|---|
| Consistent placements | Every position (top-left cell and orientation) of one ship that stays on the board, avoids blocked cells and covers the required cells | consistent_placements, cells_for_placement |
| Fleet placement (CSP) | Each ship is a variable and its domain is all its placements. Backtracking picks the ship with the fewest remaining placements first (MRV), tries its placements in random order, and after each choice removes the placements of the other ships that would overlap it (forward checking) | choose_placement, forward_check_ships, placements_compatible |
| Belief filter, prediction | Each enemy ship that is still afloat has a probability for every possible placement. On each enemy turn, an undamaged placement moves one cell with probability 0.04, spread evenly over the legal directions. Placements that cover a known hit stay where they are | predict_beliefs, predict_ship_belief |
| Belief filter, update from shots | A miss sets to zero every placement that covers that cell. A hit keeps the placements that cover it, and scales the others by the probability that another ship explains the hit. A sunk removes the ship of that length that most likely covered the cell | update_shot, normalise_belief |
| Sunk cells | Works out which hit cells certainly belong to a sunk ship, from its length and the hits around it, so they are no longer targeted | confirmed_sunk_cells |
| Sonar (Bayes' rule) | The prior over the true count in the 3×3 region comes from combining every ship's belief. The posterior given the reading is P(count) × P(reading \| count), using the sensor model (correct with p, off by one otherwise, renormalised at the edges). Each ship's belief is then updated with the likelihood of its placements | sonar_posterior, update_sonar, sonar_counts, combine_counts |
| Hunt mode | With no unfinished hit, shoot the undamaged cell where the ships' beliefs add up highest, i.e. the cell most likely to hold a ship | choose_attack |
| Target mode | Around each hit not yet sunk: +1 for each neighbour, and +3 for the cells that extend a line of two adjacent hits. Ties are broken by the belief score | target_scores, choose_attack |
| When to use sonar | Only after 8 shots, before turn 180, at least 24 turns after the last scan, when no cell is a strong shot (best ≤ 0.28), and on the 3×3 region with the most uncertainty (sum of p·(1−p) ≥ 0.65) | choose_sonar |
| Own movement | With 50% chance each turn, move one of our undamaged ships in a random legal direction, so the rival's old misses stop being reliable | choose_movement |
| Time safety | Below 0.5 s left, shoot a random cell that has not been hit; below 1.0 s, never use sonar | safe_attack, act |

**Why a belief filter:** because ships can move, a simple "never shoot a cell twice" rule is wrong: a cell that was empty earlier may hold a ship now. The filter is the standard predict-then-update loop. The transition model spreads probability as ships may have moved, and each observation removes the placements it rules out. An old miss slowly loses its effect instead of blocking the cell for the rest of the game.

### Baseline against improved version

60 games per comparison, seeds 1–60, under the judge's real clock.

| Matchup | Result |
|---|---|
| Final agent vs the student template | 60–0 |
| Final agent vs the same agent without the belief filter (hunting by counting the placements that avoid known damage, and never re-shooting an old miss) | 38–21, 1 draw |
| Final agent vs the same agent without moving its own ships | 46–14 |

Against the course's example agents (40 games each, seeds 1–40):

| Opponent | Wins | Losses | Average game length |
|---|---|---|---|
| demo_a | 39 | 1 | 104 turns |
| demo_b | 40 | 0 | 84 turns |

Every game ended with one fleet destroyed. The belief filter is the main improvement: without it, the agent wins only 21 of 60 games against the full version. Moving our own ships also helps clearly (46–14), because the rival's misses on our ships then stop being reliable.

### Time and memory

The clock is 5 seconds for the whole game. Each turn processes only the shots and scans that are new since the last turn, so the work per turn stays small. In 80 games against the demo agents, the agent always finished with at least 4.8 s of its 5 s left. As a safety net it switches to a random unhit cell below 0.5 s, and it stops using sonar below 1.0 s. The beliefs hold one probability per placement for each of at most 5 ships, a few hundred values each, far below the 2 GB limit.

### Limits

- Each ship's belief is kept separately, so the overlap between ships is only approximated. When the beliefs contradict the evidence, normalise_belief resets that ship from the certain sunk cells only, and a sonar reading the beliefs cannot explain is ignored.
- The chance that an enemy ship moved (0.04 per turn) is fixed and does not adapt to how the rival actually plays.
- The sonar thresholds and the 50% movement rate are hand-set and were not tuned against other teams.
- Target mode scores neighbours and lines of hits, but does not use the full list of consistent placements for the ship being hit.
- Placement only prevents overlaps, so our ships can touch, which can help the rival's target mode.

## Use of generative AI

The tool we used for the development of the Catan agent was Claude. We used Claude as our tutor to explain how the Q-learning works and also to understand the predetermined structure of the game, review our code when it was not running or making sense, help write the training and evaluation scripts, and to help draft the structure of this README. We wrote and ran the code in Google Colab ourselves. Claude also suggested code for parts of the agent (for example node_value, state_features and the rules in action_value), which we reviewed, tested in Colab, and can explain.

For the Road Trip agent we also used Claude as a tutor. It explained the algorithms, and we wrote the code of the required algorithms and of the agent ourselves from code skeletons with gaps it gave us, while it reviewed our code and helped us fix it when it failed. Claude wrote the local test scripts we used to check our functions and compare versions. It also helped us research better ways to improve the solution, such as the cheapest-insertion safety net, building the map once to make the search faster, and Or-opt polishing of the real route, which we tested and rejected because it did not improve the results and finally it helped to draft the structure of this README.These solutions and improvements came along with code suggestions which were reviewed and tested.
