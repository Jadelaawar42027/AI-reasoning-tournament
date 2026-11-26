# Tapir

## Members

Andres Befeler, Jose Miguel Reyes, Nicolas Gonzalez, Hernan Chacon, Jad El Aawar, Adria Fijo

## Algorithms implemented

| Challenge  | Algorithms                                                                                                                                                                        | Where in the file                                                                                                                                                                          |
| ---------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Road Trip  | Uniform-cost search; A* with straight-line (Haversine) heuristic and blocked cities; nearest neighbour; 2-opt hill climbing with random restarts; cheapest insertion                                                                                                                                                                           | `roadtrip_agent.py`: `ucs`, `astar`, `distance_table`, `nearest_neighbour`, `local_search`, `stitch`, `insertion_route`, `solve`                                                                                                                                                                   |
| Chess      | [FILL]                                                                                                                                                                            | `chess_agent.py`                                                                                                                                                                           |
| Battleship | [FILL]                                                                                                                                                                            | `battleship_agent.py`                                                                                                                                                                      |
| Catan      | Rule-based baseline (heuristic); action_value (expected production from dice probabilities); planning with preconditions and effects; tabular Q-learning over a state abstraction | `catan_agent.py`: `heuristic_policy`, `action_value`, `advanced_policy`, `state_features`, `q_key`, `q_value`, `q_update`, `q_policy`; training in `train_q.py`, evaluation in `eval_q.py` |

## Training


Road Trip. No training and no learned values: the map is fully known and deterministic, so everything is computed during each match (the map and A* distance table in about 0.04 s, then 2-opt with random restarts). The only hand-set value is the 90% time margin, checked by testing versions against each other.

To train the Q-table we used a file called train_q.py that played 5000 matches against our other versions of agents. Every time the agent needed to choose between action, it looked at the state_features, and how many points it did. At the beginning of choosing randomly 20% of the time, and it decreased until a 2% random, to explore option, and not always exploit. At the end of each match it is called q_update for all the decisions. The reward was the points that got until the next decision, and +1 if win or -1 is loose. After 2 minutes of training with 5000 matches, the Q-table had 1185 notes learned, and we changed the Q = {} for the one with the learned values, so that there is no necessity of using train_q.py.

## Tests

- Road Trip: check_requirements 4/4 pass. Training instance: 13,599 km vs demo's 17,673 km. 20 random draws vs demo: 19–1 for the first full version (average 13,493 km). Head-to-head between versions on 30–60 draws (see "Baseline against improved version").

- Catan: 1000 games per comparison on seeds never used in training (see "Baseline against improved version"): advanced vs baseline 71.7%, q_policy vs baseline 66.6%, q_policy vs advanced 45.5%. Practice game in Colab against demo_a: won 8–2, no incidents.

## Dependencies and known limitations

- Road Trip: `roadtrip_agent.py` imports only the standard library (`heapq`, `random`, `time`, `math`). See "Limits" in the Road Trip section.

- Catan: `catan_agent.py` imports only `random` from the standard library. `train_q.py` and `eval_q.py` also use the tournament's `games.catan.engine`, offline only. See "Limits" in the Catan section.

## Technical explanation

### Catan

#### Problem formulation

- **Environment:** 1v1 Catan to 7 victory points on the Catanatron engine. Dice, the robber and the rival's hidden cards make it stochastic and partially observable. There is no trading between players.
- **What the agent observes:** the board (tiles, dice numbers, ports), the robber's position, my hand and buildings, the rival's public facts (buildings, roads, visible VP, number of cards) and the list of legal actions.
- **Actions:** one legal action id per decision: build, buy or play a development card, trade with the bank, move the robber, roll, end turn.
- **Objective:** reach 7 VP before the opponent. If the 100-round limit is reached first, the winner is decided by VP, then cities, then settlements, then cards in hand.

- **State abstraction (`state_features`):** Our state_features function returns public information from the match in the following order: [phase, my VP, rival's visible VP, can afford a city, can afford a settlement, hand size: small ≤3 / medium 4–7 / large 8+]. The rival’s hidden victory point cards are not used, only its visible VP. The hand-size buckets matter because with 8+ cards a 7 on the dice discards half the hand.
- **What the agent deduces with certainty from public events:** Every building, road and the robber's position are public, so the agent knows exactly which tiles pay each player and how much. `production()` gives the rival's pips per resource (cities double, the robber's tile zero); the agent uses it to pick the Monopoly resource, and `robber_value()` uses the rival's buildings to choose the tile to block. From the dice rolls in the log, the rival's income and what it spends on builds are also certain; only steals and discards are not. We do not reconstruct the rival's hand from the log (see Limits).

#### Algorithms

| Part                                  | What it does                                                                                                                                                                                                                       | Function                                          |
| ------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------- |
| **Baseline**                          | Fixed priority list of action types (city > settlement > development card > … > end turn). Spots are ranked by total dice pips; the robber goes on a random tile where we can steal; other choices are random                      | `heuristic_policy`, `pip_value`                   |
| Spot value                            | pips × resource weight (robber's tile skipped) + `VARIETY_BONUS` per resource we don't produce yet + `PORT_BONUS` for a port                                                                                                       | `node_value`                                      |
| Robber value                          | tile pips × (rival's buildings − my buildings on it) + 2 if we steal                                                                                                                                                               | `robber_value`                                    |
| Road value                            | the `node_value` of the free settlement spot the road reaches (half if it is one step further), respecting the distance rule                                                                                                       | `road_value`, `is_free_spot`                      |
| Planning: trades                      | simulate the trade's effect (`hand_after_trade`); keep it only if it makes a city or settlement affordable, or the hand is large                                                                                                   | `action_value`                                    |
| Planning: development cards           | don't buy one if it spends cards needed for a city or settlement we are at most 2 cards away from, unless the hand is large                                                                                                        | `dev_card_hurts_build`                            |
| Development card play                 | Year of Plenty takes cards missing for a build; Monopoly takes the resource the rival produces most; a knight goes first when the robber blocks one of our tiles                                                                   | `useful_cards`, `production`, `robber_on_my_tile` |
| **Estimated action value, Q(s, a)**   | priority score + the values above                                                                                                                                                                                                  | `action_value`                                    |
| **Advanced policy** (played by `act`) | the legal action with the highest `action_value`                                                                                                                                                                                   | `advanced_policy`                                 |
| Q-learning update                     | Q ← Q + α (r + γ · max Q′ − Q)                                                                                                                                                                                                     | `q_update`                                        |
| **Learned policy**                    | the action type with the highest learned Q in the current abstract state; inside that type, the best action by `action_value`. Outside normal turns (placement, robber), or when only one type is legal, it uses `advanced_policy` | `q_policy`, `q_key`, `q_value`, `Q`               |

**Why these methods:** the baseline and the estimated values are explainable rules grounded in the game's numbers:

- **Dice pips:** how often a tile pays out (of 36 outcomes).
- **Building costs:** wheat is in 3 of the 4 recipes; wood and brick build every road and settlement; ore matters for cities; sheep matters least.
- **Bank trade rates:** without producing a resource you trade 4:1.

The advanced policy is planning with preconditions and effects: before acting, it checks what the action leads to. Q-learning tests whether the choice of _action type_ can be learned from game outcomes instead of fixed by hand.

#### Baseline against improved version

| Version | Change                                             | Wins vs baseline               |
| ------- | -------------------------------------------------- | ------------------------------ |
| v1      | play the highest `action_value`; robber not valued | 80–120 (40%)                   |
| v2      | + `robber_value`                                   | 127–73 (63.5%)                 |
| v3      | + trade rule using `state_features`                | 139–61 (69.5%)                 |
| v4      | + road targeting                                   | 143–57 (71.5%)                 |
| v5      | + protect the build we are saving for              | 146–54 (73%)                   |
| v6      | + Year of Plenty, Monopoly and knight rules        | 150–50 (75%)                   |
| final   | v6 with `VARIETY_BONUS` = 4 (see sensitivity)      | 717–283 of 1000 (71.7% ± 2.8%) |

v1 lost to the baseline. Once decisions are made by value, every action type needs a sensible value: with the robber at a flat value, the agent placed it on useless tiles, sometimes its own. Each later step added a rule and none made results worse.

**Against the course's example agent (demo_a):**

| Agent                               | vs demo_a                                                      |
| ----------------------------------- | -------------------------------------------------------------- |
| Baseline                            | 96–104 (48%)                                                   |
| Advanced (VARIETY_BONUS = 2)        | 151–49 (75.5%)                                                 |
| Advanced (final, VARIETY_BONUS = 4) | 159–41 (79.5%) on seeds 1–100; 155–45 (77.5%) on seeds 101–200 |

**Learned policy against the hand-estimated one (`eval_q.py`).** 1000 games each: 500 seeds (100,001 to 100,500, never used in training), each played on both seats, no exploration. The ± is the 95% confidence interval.

| Matchup               | Wins | Losses | Draws | Win rate     |
| --------------------- | ---- | ------ | ----- | ------------ |
| advanced vs heuristic | 717  | 283    | 0     | 71.7% ± 2.8% |
| q_policy vs heuristic | 666  | 334    | 0     | 66.6% ± 2.9% |
| q_policy vs advanced  | 455  | 545    | 0     | 45.5% ± 3.1% |

The learned policy clearly beats the baseline, starting from an empty table, but not our hand-estimated values: against `advanced_policy` its interval (42.4% to 48.6%) is entirely below 50%. Following the handbook ("compete with whichever is better"), `act` plays `advanced_policy`.

**What the table learned.** The table can contradict our rules. In the sample turn (`catan_play_turn.json`, state `('play_turn', 2, 3, 0, 0, 'medium')`), our rule ends the turn, because buying a development card would take us from one card to two cards short of a settlement. After training, the table values the card highest (Q = 1.59, against 1.21 for ending the turn and 0.97 for a bank trade). Over 1000 games, the rule did better. Likely reasons the table loses:

1. The abstraction is coarse: 6 features do not show how many cards each build still needs, or where free spots are, so very different situations share one value.
2. The table only chooses the action type, while most of the skill is which spot, edge or trade, which both policies take from `action_value`.
3. In `q_policy` the learned value always outranks the estimate, even when it comes from a few visits.
4. The reward is sparse: most decisions gain no points at once, so learning which ones lead to a win needs many games.

**Sensitivity analysis of the hand-set constants.** In order to determine the numbers of the weights we were giving values in our decision model we changed one constant at a time in a coordinate-wise local search way, playing demo_a 200 times on the same seeds.

| Constant           | Values tested → wins out of 200                                 | Decision           |
| ------------------ | --------------------------------------------------------------- | ------------------ |
| VARIETY_BONUS      | 0 → 116, 2 → 151, 4 → 159; new seeds: 2 → 135, 4 → 155, 6 → 155 | raised from 2 to 4 |
| PORT_BONUS         | 0 → 156, 1 → 159, 3 → 161                                       | kept value 1       |
| ROAD_TARGET_WEIGHT | 0 → 153, 0.3 → 159, 0.6 → 159                                   | kept 0.3           |
| WOOD weight        | 0.8 → 155, 1.0 → 162, 1.1 → 159, 1.3 → 148                      | kept 1.1           |
| BRICK weight       | 0.8 → 157, 1.0 → 158, 1.1 → 159, 1.3 → 156                      | kept 1.1           |
| WHEAT weight       | 0.8 → 153, 1.0 → 151, 1.1 → 159, 1.3 → 153                      | kept 1.1           |
| ORE weight         | 0.8 → 157, 1.0 → 159, 1.3 → 156                                 | kept 1.0           |
| SHEEP weight       | 0.8 → 159, 1.0 → 151, 1.3 → 149                                 | kept 0.8           |

(Rows after VARIETY_BONUS were measured with VARIETY_BONUS = 4.)

Only the variety bonus change had a noticeable impact, so it is the only constant we changed (from 2 to 4). The other constants moved results by at most +/- 10 wins out of 200. One clear signal is that lowering the sheep’s and wood’s weight lowered the win rate.

#### Time and memory

In Colab's practice game against demo_a (with seed 820689588, won 8-2) the agent had 4.97 seconds left of its 5 seconds at the end. So the whole game had 0.03 seconds of decision time. The agent never waits on its clock, so it does nothing special when time runs short. The Q table (1,185 values) loads instantly. The file imports only `random`.

#### Limits

- The agent can plan only one step ahead, or using the expectancy that it could get using the mean of the dice. This is called depth expectation 1, which could be improved with expecetedminmax or monte carlo simulations that can plan ahead.
- The agent does not model the rival's hand from the public log, although its income and spending could be reconstructed from it.
- When a 7 forces a discard, the engine chooses the cards, so the agent has no say in what it loses.
- The constants like Variety Bonus, etc were tuned trying it against demo_a only. Against other teams they may not be the best.
- The Q-table learning abstraction is small using only 6 features, so limits what it could learn from its match. With more time we would use Q as a correction to the estimate, instead of letting it decide, and add cards missing for each build to the state.

### Road Trip 
#### Problem formulation
This problem starts from a graph where the states are the nodes, the actions are the edges and the costs are the edge weights. We are required to find the route that goes from a starting point (Madrid) through all the required cities and back to the starting point, and the agent that finds the route with less cost wins. However, it is prohibited to go through the same city more than once, so we need to know not only the current state but also the previous ones, so as not to repeat them.
Trying all the possible routes would require too many combinations (impossible in 5 seconds), so the problem is divided into two smaller problems.

 First, the path problem, which asks for the shortest path from A to B avoiding the cities already used where its state is just the current city, and it is solved with A*. Second, the ordering problem, which asks in what order the required cities should be visited where its states are complete tours, and it is solved with local search.the stitch function joins them as it follows the order and links each pair of cities with A*.

The graph has 105 cities and 262 roads, which go both ways, and the cost is the km. In the code, it is represented as an adjacency list built by the build_neighbours function.
The environment is fully observable, single-agent, deterministic, sequential, semidynamic (the map does not change, but time matters), discrete and known (the agent knows what each action does).
The agent observes the problem (the start city, the required cities, the map and the time limit) and outputs routes, optimising the total km of a valid route.

#### Algorithms used
UCS: ucs uses a priority queue ordered by the cost in km so far, always expanding the cheapest city first. Since costs are positive, when the goal comes out of the queue, all the cheaper paths have already been checked, so the path is optimal.

A*: the same as UCS, but it adds a prediction of the straight-line (Haversine) distance to the goal. This heuristic never overestimates, because no road can be shorter than that line, so A* gives the same result but expands fewer nodes. That is why our agent only uses A*. A* can also receive a set of blocked cities, and it skips them except the goal.

First, distance_table runs A* between every pair of required cities, and nearest_neighbour builds a first order by always going to the closest unvisited city. Then local_search improves is as its neighbourhood is every tour obtained by reversing one segment, its acceptance rule is to accept a change only if the tour gets shorter, and it stops when no reversal helps (a local optimum). Finally, solve uses random restarts, running local search from many random orders and keeping the best.

To build a valid route, stitch follows the order and links each pair of cities with A*, blocking the cities already used so if a link is impossible, it returns None. If the first route cannot be stitched, insertion_route inserts the cities one at a time at the cheapest gap, also blocking used cities, which guarantees a valid route and prevents us from losing.


| Part | Function | When it runs |
|---|---|---|
| Graph (adjacency list) | `build_neighbours` | once, at the start of `solve` |
| Path search | `astar` (heuristic `h`, `straight_line_km`) | inside `distance_table`, `stitch`, `insertion_route` |
| Distance table (25 × 25) | `distance_table` | once, at the start of `solve` |
| First order | `nearest_neighbour` | first attempt only |
| 2-opt hill climbing | `local_search` (score: `tour_length`) | every attempt |
| Valid route | `stitch` | every attempt |
| Real length | `route_km` | every attempt with a valid route |
| Safety net | `insertion_route` | only if the first route cannot be stitched |
| Random restarts | `solve` | until 90% of the time limit |
| UCS | `ucs` | never in play; required by the judge and used as A*'s baseline |

#### Baseline against improved versions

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
| **Final agent** | Training instance vs demo (Colab) / 20 draws vs demo | 13,599 vs 17,673 km; won 20–0, average 13,240 km |


**Against the demo agent (20 random draws, seeds 1–20).**

| Agent | Wins | Average km | Seed 8 |
|---|---|---|---|
| Demo agent | — | about 16,800 | 18,078 |
| First full version (2-opt + restarts) | 19–1 | 13,493 | 20,798 (lost) |
| Final agent | 20–0 | 13,240 | 16,235 (won) |


#### Time and memory
The solve function reads the time limit , so it does not assume 5 s, and it sets a deadline at 90% of the time as a safety margin. Setting up the map and the distance table takes very little time , and the first valid route is submitted in about 0.1 s. The rest of the time goes to random restarts, submitting a route only if it is shorter than the best so far.

Every loop checks the deadline before starting a new attempt, and since one attempt is very quick, the agent never goes meaningfully past the deadline. Every better route is submitted immediately, so if the agent were stopped early, the best route found so far would still count. 

Extra speed does not improve the routes as a 9× faster version and a 60-second test gave the same routes. The speed-up mainly allows more restarts in the same time and gives extra margin on slower machines.

<!-- added -->
| Measure | Value |
|---|---|
| Distance table (600 A* calls) | about 0.04 s |
| First valid route submitted | about 0.1 s |
| Random restarts per game | about 1,300 |
| One stitch (before / after speed-up) | 3.02 ms / 0.33 ms |
| Full game in Colab (training instance) | 4.71 s of 5 s |
| 5 s vs 60 s on 6 draws | same route on 5 of 6 (one draw 1.6% shorter with 60 s) |

The memory used is very small as the map, a 25×25 distance table and the current route are far below the 2 GB limit.

<!-- added -->
| Stored in memory | Size |
|---|---|
| Map (adjacency list) | 105 cities, 262 roads |
| Distance table | 25 × 24 = 600 values |
| Current and best route | about 50 cities each |


#### Limits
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

## Use of generative AI

The tool we used for the development of the Catan agent was Claude. We used Claude as our tutor to explain how the Q-learning works and also to understand the predetermined structure of the game, review our code when it was not running or making sense, help write the training and evaluation scripts, and to help draft the structure of this README. We wrote and ran the code in Google Colab ourselves. Claude also suggested code for parts of the agent (for example node_value, state_features and the rules in action_value), which we reviewed, tested in Colab, and can explain.

For the Road Trip agent we also used Claude as a tutor. It explained the algorithms, and we wrote the code of the required algorithms and of the agent ourselves from code skeletons with gaps it gave us, while it reviewed our code and helped us fix it when it failed. Claude wrote the local test scripts we used to check our functions and compare versions. It also helped us research better ways to improve the solution, such as the cheapest-insertion safety net, building the map once to make the search faster, and Or-opt polishing of the real route, which we tested and rejected because it did not improve the results and finally it helped to draft the structure of this README.These solutions and improvements came along with code suggestions which were reviewed and tested. 