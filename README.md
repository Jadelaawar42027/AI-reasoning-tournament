# Tapir

## Members

Andres Befeler, Jose Miguel Reyes, Nicolas Gonzalez, Hernan Chacon, Jad El Aawar, Adria Fijo

## Algorithms implemented

| Challenge  | Algorithms                                                                                                                                                                        | Where in the file                                                                                                                                                                          |
| ---------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Road Trip  | [FILL]                                                                                                                                                                            | `roadtrip_agent.py`                                                                                                                                                                        |
| Chess      | [FILL]                                                                                                                                                                            | `chess_agent.py`                                                                                                                                                                           |
| Battleship | [FILL]                                                                                                                                                                            | `battleship_agent.py`                                                                                                                                                                      |
| Catan      | Rule-based baseline (heuristic); action_value (expected production from dice probabilities); planning with preconditions and effects; tabular Q-learning over a state abstraction | `catan_agent.py`: `heuristic_policy`, `action_value`, `advanced_policy`, `state_features`, `q_key`, `q_value`, `q_update`, `q_policy`; training in `train_q.py`, evaluation in `eval_q.py` |

## Training

To train the Q-table we used a file called train_q.py that played 5000 matches against our other versions of agents. Every time the agent needed to choose between action, it looked at the state_features, and how many points it did. At the beginning of choosing randomly 20% of the time, and it decreased until a 2% random, to explore option, and not always exploit. At the end of each match it is called q_update for all the decisions. The reward was the points that got until the next decision, and +1 if win or -1 is loose. After 2 minutes of training with 5000 matches, the Q-table had 1185 notes learned, and we changed the Q = {} for the one with the learned values, so that there is no necessity of using train_q.py.

## Tests

- Catan: 1000 games per comparison on seeds never used in training (see "Baseline against improved version"): advanced vs baseline 71.7%, q_policy vs baseline 66.6%, q_policy vs advanced 45.5%. Practice game in Colab against demo_a: won 8–2, no incidents.

## Dependencies and known limitations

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

## Use of generative AI

The tool we used for the development of the Catan agent was Claude. We used Claude as our tutor to explain how the Q-learning works and also to understand the predetermined structure of the game, review our code when it was not running or making sense, help write the training and evaluation scripts, and to help draft the structure of this README. We wrote and ran the code in Google Colab ourselves. Claude also suggested code for parts of the agent (for example node_value, state_features and the rules in action_value), which we reviewed, tested in Colab, and can explain.
