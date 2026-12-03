# my_team.py
# ---------------
# Licensing Information: Please do not distribute or publish solutions to this
# project. You are free to use and extend these projects for educational
# purposes. The Pacman AI projects were developed at UC Berkeley, primarily by
# John DeNero (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# For more info, see http://inst.eecs.berkeley.edu/~cs188/sp09/pacman.html

"""
Our team for the UPF Pacman Capture-the-Flag contest.

How an agent picks a move (and which lecture each idea comes from):

  1. Track hidden enemies       Belief over enemy positions, updated with the noisy sonar
                                distances and the Markov movement model (L7: Markov property).
  2. Decide the role            ATTACKER or DEFENDER, re-decided every turn (TeamKnowledge.decide_roles).
  3a. Enemy close and visible   Depth-limited alpha-beta search with iterative deepening
                                (L5: minimax / alpha-beta, L3: iterative deepening).
  3b. Otherwise                 One-step lookahead: pick argmax_a Q(s, a).

  Q(s, a) = w . phi(s, a) is a linear combination of features (L9: linear function
  approximation). Some features use A* to find a path home that avoids ghosts (L4).

The main strategic ideas:
  * Safe attack:   a state is only dangerous if no way home (or to a capsule) reaches every
                   cell before every ghost (safe_path_length). A ghost behind us is harmless,
                   so the attacker eats with a ghost on its heels and crosses past border guards.
  * Territory defence: defenders minimise what invaders can still reach first - our food,
                   our capsules and their way home (denial_value) - instead of chasing them.
  * Roles:         both attack in the opening and when behind at the end; the attacker comes
                   back to help against strong invasions; two attackers split the food.

  The weights w are NOT hard-coded in the decision logic. They are read from weights.json
  next to this file, so they can be improved later without touching this code:
    * learn=true    -> approximate Q-learning updates w online and saves them (L8/L9)

Options (passed with capture.py --redOpts / --blueOpts, e.g. "learn=true,weights_file=w.json"):
  weights_file   path of the JSON file with the weights (default: weights.json next to this file)
  learn          true/false, run approximate Q-learning and save the weights after each game
"""

import json
import os
import random
import time

import contest.util as util
from contest.capture_agents import CaptureAgent
from contest.game import Actions, Directions
from contest.util import manhattan_distance, nearest_point

#############
# Constants #
#############

TEAM_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_WEIGHTS_FILE = os.path.join(TEAM_DIR, 'weights.json')

ATTACKER = 'attacker'
DEFENDER = 'defender'

# --- Timing (the contest allows 1 s per move, 15 s for register_initial_state) ---
MOVE_TIME_BUDGET = 0.5      # seconds we allow ourselves per move (limit 1 s), leaves margin for slow machines
SLOW_MOVE_TIME = 0.8        # a move that took this long means the machine is overloaded ...
SLOW_BUDGET_FACTOR = 0.6    # ... then the budget shrinks by this factor (3 moves over 1 s lose the game)
MIN_TIME_BUDGET = 0.15
MAX_SEARCH_DEPTH = 4        # max alpha-beta rounds (one round = our move + enemy move)

# --- Game knowledge (copied from capture.py) ---
SIGHT_RANGE = 5             # enemies within this Manhattan distance are visible
SCARED_TIME = 40

# --- Strategy knobs ---
DANGER_RADIUS = 4           # maze distance at which an enemy counts as "close" (triggers search)
                            # (4 rather than 5: searching too early made the attacker over-cautious)
LEAD_TO_DEFEND = 100        # if we lead by this many points, both agents defend (100 = practically never:
                            # attacking on keeps the opponent busy and protects a lead better)
ENDGAME_MOVES = 60          # own moves left at which the endgame rules kick in
RETURN_MARGIN = 6           # attacker heads home when own moves left <= distance home + margin

# --- Attack (see SmartAgent.attacker_features) ---
SPLIT_FOOD = 1              # 1: with two attackers, each one heads for the food closer to itself than to its mate
OPENING_MOVES = 40          # both agents attack during the first this many own moves (no invader yet; 0: off)

# --- Defence (see TeamKnowledge.decide_roles / intercept_point) ---
ATTACKER_HELPS = 1          # 1: the attacker comes back to defend (attacker_should_help)
CAPSULE_GUARD = 1           # 1: defenders guard capsules an invader goes for
INTERCEPT = 1               # 1: defenders cut invaders off instead of chasing them
ROLE_MIN_MOVES = 10         # once the attacker came back to help, it defends at least this many own moves
HELP_CARRY = 5              # the attacker helps when an invader carries this much of our food
HELP_DIST = 6               # ... or when it is at home and this close to an invader
CAPSULE_ALERT_DIST = 10     # guard our capsule when an invader is this close to it ...
CAPSULE_MARGIN = 4          # ... and we are not at least this many steps closer to it
INTERCEPT_CAPSULE = 1       # 1: an invader without food is assumed to go for our capsule
DENIAL = 1                  # 1: defenders minimise what invaders can still reach (denial_value)
DENIAL_SOFT = 3.0           # a lead of this many steps counts fully
DENIAL_CAPSULE = 8.0        # a capsule is worth this many food pellets
DENIAL_EXIT = 1.5           # a free way home is worth this much per carried pellet

# --- Crossing the middle line (see SmartAgent.update_entry) ---
ENTRY_SAFE_CAP = 8          # a ghost this far from an entry counts as "far enough"
ENTRY_SAFETY_WEIGHT = 3     # how much a safe entry is worth compared to a short walk
ENTRY_DANGER_DIST = 2       # drop the current entry once a ghost is this close to it
ENTRY_PATIENCE = 6          # own moves without progress to the entry before trying another one
ENTRY_BLOCK_MOVES = 40      # an entry we gave up on is not chosen again for this many own moves

# --- Approximate Q-learning (only used with learn=true) ---
LEARNING_RATE = 0.00005     # alpha (small: the hand-made weights are a good start, adjust them slowly)
DISCOUNT = 0.9              # gamma
EPSILON = 0.05              # epsilon-greedy exploration
# The rewards use the same scale as the hand-made weights (1 returned pellet ~ 'score' weight 100),
# otherwise Q-learning would first rescale all weights instead of improving them.
REWARDS = {
    'food_returned': 100.0, # per pellet brought home
    'food_eaten': 20.0,     # per pellet picked up
    'died': -500.0,         # our Pacman was eaten
    'invader_eaten': 200.0, # we ate an enemy Pacman
    'step': -1.0,           # small living cost so the agent does not dawdle
}

# Fallback weights, used for every weight that is missing in weights.json.
# Distances are divided by (width + height) of the layout, so most features are in [0, ~1.5].
DEFAULT_WEIGHTS = {
    ATTACKER: {
        'bias': 0.0,
        'score': 100.0,             # food returned (score gained) since the decision point
        'eats_food': 20.0,          # food picked up
        'dist_food': -30.0,         # distance to the closest enemy food
        'dist_entry': -30.0,        # on our side: distance to the chosen crossing point
        'carrying_home': -3.0,      # carried food x distance home: the more we carry, the more we want home
        'must_return': -200.0,      # distance home when time is running out and we carry food
        'eats_capsule': 30.0,
        'escape_dist': -10.0,       # A* length of a safe path home (only when a ghost is close)
        'trapped': -300.0,          # no safe path home or to a capsule exists
        'died': -1000.0,
        'stop': -50.0,
        'reverse': -2.0,
    },
    DEFENDER: {
        'bias': 0.0,
        'on_defense': 100.0,        # we are a ghost on our own side
        'num_invaders': -1000.0,    # enemy Pacmen on our side
        'invader_dist': -50.0,      # distance to the (estimated) closest invader
        'denial': -30.0,            # food / capsules / ways home the invaders still reach first
        'patrol_dist': -20.0,       # distance to the patrol point when there is no invader
        'scared_danger': -500.0,    # we are scared and an invader is right next to us
        'stop': -100.0,
        'reverse': -2.0,
    },
}


#################
# Team creation #
#################

def create_team(first_index, second_index, is_red,
                first='SmartAgent', second='SmartAgent', num_training=0,
                weights_file=None, learn='false', **constants):
    """
    Returns the two agents of our team. Both are SmartAgents; their roles are decided
    dynamically each turn. The first agent starts as attacker, the second as defender.
    The extra keyword arguments come from --redOpts / --blueOpts (always strings).
    Any other option overrides a constant of this file, e.g. "help_dist=4,capsule_guard=0"
    (handy to compare variants in local test games; the contest passes no options).
    """
    for name, value in constants.items():
        if name.upper() not in globals():
            raise ValueError('Unknown option: ' + name)
        globals()[name.upper()] = type(globals()[name.upper()])(float(value))
    team = TeamKnowledge(
        indices=[first_index, second_index],
        weights_file=weights_file or DEFAULT_WEIGHTS_FILE,
        learning=str(learn).lower() in ('1', 'true', 'yes'),
    )
    agent_classes = globals()
    return [agent_classes[first](first_index, team), agent_classes[second](second_index, team)]


##################
# Team knowledge #
##################

class TeamKnowledge:
    """
    Everything the two agents of our team share: the weights, the beliefs about
    where the enemies are, the precomputed map data and the current roles.
    One object is created in create_team and handed to both agents.
    """

    def __init__(self, indices, weights_file, learning):
        self.indices = indices              # [default attacker, default defender]
        self.weights_file = weights_file
        self.learning = learning
        self.weights = load_weights(weights_file)
        self.roles = {indices[0]: ATTACKER, indices[1]: DEFENDER}
        self.help_until = float('inf')      # the attacker keeps helping while timeleft > this
        self.initialized = False
        self.time_budget = MOVE_TIME_BUDGET   # shrinks if the machine turns out to be slow

    def initialize(self, agent, game_state):
        """Precomputes map data once per game (called by the first agent that registers)."""
        layout = game_state.data.layout
        walls = game_state.get_walls()
        self.width, self.height = layout.width, layout.height
        self.dist_scale = float(self.width + self.height)
        self.distancer = agent.distancer
        self.red = agent.red
        self.enemies = agent.get_opponents(game_state)

        # Free cells and their neighbours (the movement model of the belief update)
        self.legal_positions = [p for p in walls.as_list(False)]
        self.neighbors = {p: Actions.get_legal_neighbors(p, walls) for p in self.legal_positions}
        self.our_cells = [p for p in self.legal_positions if self.is_our_side(p)]

        # Our home boundary: the column on our side next to the middle line
        border_x = self.width // 2 - 1 if self.red else self.width // 2
        self.boundary = [(border_x, y) for y in range(self.height) if not walls[border_x][y]]

        # Entries: enemy-side cells right across the middle line that we can step into
        step = 1 if self.red else -1
        self.entries = [(x + step, y) for x, y in self.boundary if not walls[x + step][y]]

        # Exact distance home for every cell. This is the "relaxed problem" (no ghosts)
        # used as an admissible A* heuristic for the safe escape path (L4).
        self.home_dist = {p: min(self.distancer.get_distance(p, b) for b in self.boundary)
                          for p in self.legal_positions}

        self.help_until = float('inf')

        # Beliefs: every enemy starts at its known start position
        self.beliefs = {}
        for enemy in self.enemies:
            self.reset_belief(enemy, game_state)
        self.last_defended_food = agent.get_food_you_are_defending(game_state).as_list()
        self.initialized = True

    def is_our_side(self, pos):
        """True if the cell pos lies on our half of the board."""
        return (pos[0] < self.width // 2) == self.red

    # ----------------------------------------------------------------------
    # Belief tracking of hidden enemies
    # ----------------------------------------------------------------------

    def reset_belief(self, enemy, game_state):
        """The enemy is certainly at its start position (game start or it was eaten)."""
        belief = util.Counter()
        belief[game_state.get_initial_agent_position(enemy)] = 1.0
        self.beliefs[enemy] = belief

    def elapse_time(self, enemy):
        """
        The enemy made one move: spread its probability uniformly over the cells it
        could have moved to (including staying). This is the transition model.
        """
        new_belief = util.Counter()
        for pos, prob in self.beliefs[enemy].items():
            options = self.neighbors[pos] + [pos]
            for next_pos in options:
                new_belief[next_pos] += prob / len(options)
        self.beliefs[enemy] = new_belief

    def observe(self, agent, game_state):
        """
        Bayes update of all enemy beliefs with what `agent` currently observes:
          - visible enemies are exactly where we see them
          - hidden enemies are NOT within sight range of any of our agents
          - an enemy is a Pacman exactly when it is on our side
          - the noisy sonar distance P(noisy | true distance)
          - a food pellet that disappeared from our side was eaten by an enemy standing there
        """
        my_pos = game_state.get_agent_position(agent.index)
        team_positions = [game_state.get_agent_position(i) for i in agent.get_team(game_state)]
        noisy_distances = game_state.get_agent_distances()

        for enemy in self.enemies:
            enemy_state = game_state.get_agent_state(enemy)
            seen_pos = enemy_state.get_position()
            if seen_pos is not None:
                belief = util.Counter()
                belief[nearest_point(seen_pos)] = 1.0
                self.beliefs[enemy] = belief
                continue

            new_belief = util.Counter()
            for pos, prob in self.beliefs[enemy].items():
                if any(manhattan_distance(pos, p) <= SIGHT_RANGE for p in team_positions):
                    continue  # we would see it there
                if enemy_state.is_pacman != self.is_our_side(pos):
                    continue  # Pacman <=> on our side
                true_dist = manhattan_distance(pos, my_pos)
                new_belief[pos] = prob * game_state.get_distance_prob(true_dist, noisy_distances[enemy])

            if new_belief.total_count() == 0:
                # Nothing is consistent any more: most likely the enemy was eaten and respawned
                self.reset_belief(enemy, game_state)
            else:
                new_belief.normalize()
                self.beliefs[enemy] = new_belief

        # Missing food on our side tells us exactly where an invader is
        defended_food = agent.get_food_you_are_defending(game_state).as_list()
        eaten = set(self.last_defended_food) - set(defended_food)
        for cell in eaten:
            invaders = [e for e in self.enemies if game_state.get_agent_state(e).is_pacman] or self.enemies
            eater = max(invaders, key=lambda e: self.beliefs[e][cell])
            belief = util.Counter()
            belief[cell] = 1.0
            self.beliefs[eater] = belief
        self.last_defended_food = defended_food

    def guess_position(self, enemy, game_state):
        """Exact position if the enemy is visible, otherwise the most likely cell of the belief."""
        pos = game_state.get_agent_position(enemy)
        if pos is not None:
            return nearest_point(pos)
        return self.beliefs[enemy].arg_max()

    # ----------------------------------------------------------------------
    # Roles
    # ----------------------------------------------------------------------

    def decide_roles(self, agent, game_state):
        """
        Role assignment, re-evaluated every turn. The default defender always stays a
        defender; the question is only what the default attacker does:
          1. Clearly ahead (or ahead in the endgame)  -> both defend the lead.
          2. The defence needs help (see attacker_should_help), or it needed help during
             the last ROLE_MIN_MOVES moves and invaders are still around -> both defend.
             The waiting time stops the attacker from flickering between the two roles.
          3. Behind in the endgame                    -> both attack.
          4. Opening (first OPENING_MOVES own moves)  -> both attack: our food is still all
             there and the enemy needs time to reach it anyway. The first invader ends this.
          5. Otherwise                                -> first attacks, second defends.
        """
        attacker, defender = self.indices
        score = agent.get_score(game_state)
        now = game_state.data.timeleft
        own_moves_left = now // 4
        invaders = [e for e in self.enemies if game_state.get_agent_state(e).is_pacman]
        opening = OPENING_MOVES and not invaders and agent.moves <= OPENING_MOVES

        if score >= LEAD_TO_DEFEND or (score > 0 and own_moves_left < ENDGAME_MOVES):
            self.roles = {attacker: DEFENDER, defender: DEFENDER}
        elif invaders and ATTACKER_HELPS and self.attacker_should_help(game_state, invaders):
            self.help_until = now - 4 * ROLE_MIN_MOVES      # timeleft counts down
            self.roles = {attacker: DEFENDER, defender: DEFENDER}
        elif invaders and now > self.help_until:
            self.roles = {attacker: DEFENDER, defender: DEFENDER}
        elif (score < 0 and own_moves_left < ENDGAME_MOVES) or opening:
            self.roles = {attacker: ATTACKER, defender: ATTACKER}
        else:
            self.roles = {attacker: ATTACKER, defender: DEFENDER}

    def attacker_should_help(self, game_state, invaders):
        """
        True if the attacker should come back and defend too. Never while it carries food
        on the enemy side (that food would be lost). Otherwise when
          - two enemies invade at the same time,
          - an invader carries a lot of our food, or
          - the attacker is at home anyway and close to an invader.
        Not while we are scared: then neither of us can eat an invader, so attacking is
        the better use of the attacker.
        """
        attacker, defender = self.indices
        att_state = game_state.get_agent_state(attacker)
        if att_state.is_pacman and att_state.num_carrying > 0:
            return False
        if game_state.get_agent_state(defender).scared_timer > 0:
            return False
        if len(invaders) >= 2:
            return True
        if any(game_state.get_agent_state(e).num_carrying >= HELP_CARRY for e in invaders):
            return True
        att_pos = game_state.get_agent_position(attacker)
        closest = min(self.distancer.get_distance(att_pos, self.guess_position(e, game_state)) for e in invaders)
        return not att_state.is_pacman and closest <= HELP_DIST

    def defender_target(self, agent, game_state):
        """
        Where should this defender go?
          - Invaders: first, guard a capsule an invader is going for (capsule_to_guard).
            Otherwise the defenders are ranked (by index) and defender k looks after the
            k-th closest invader. With one invader and two defenders, the first one cuts
            the invader off (intercept_point) and the second one chases it: a pincer.
          - No invaders: the boundary cell closest to where the nearest enemy probably is.
        Returns (target_cell, is_invader).
        """
        invaders = [e for e in self.enemies if game_state.get_agent_state(e).is_pacman]
        defenders = sorted(i for i in self.indices if self.roles[i] == DEFENDER)
        rank = defenders.index(agent.index) if agent.index in defenders else 0
        my_pos = game_state.get_agent_position(agent.index)

        if invaders:
            invaders.sort(key=lambda e: self.distancer.get_distance(my_pos, self.guess_position(e, game_state)))
            enemy = invaders[rank % len(invaders)]
            invader_pos = self.guess_position(enemy, game_state)
            capsule = self.capsule_to_guard(agent, game_state, invaders, defenders) if CAPSULE_GUARD else None
            if capsule is not None:
                return capsule, True
            if (rank > 0 and len(invaders) == 1) or not INTERCEPT:
                return invader_pos, True                     # chase directly
            food = agent.get_food_you_are_defending(game_state).as_list()
            capsules = agent.get_capsules_you_are_defending(game_state)
            carrying = game_state.get_agent_state(enemy).num_carrying
            return self.intercept_point(my_pos, invader_pos, carrying, food, capsules), True

        # Patrol: guard the boundary cell the closest enemy would most likely cross
        guesses = sorted((self.guess_position(e, game_state) for e in self.enemies),
                         key=lambda g: self.home_dist.get(g, 0))
        guess = guesses[rank % len(guesses)]
        target = min(self.boundary, key=lambda b: self.distancer.get_distance(b, guess))
        return target, False

    def capsule_to_guard(self, agent, game_state, invaders, defenders):
        """
        The capsule `agent` should stand on, or None. If an invader eats one of our capsules,
        we cannot eat it for 40 moves, so guarding them comes first. A capsule needs a guard
        when an invader is close to it and we are not clearly closer. Of all defenders, the
        one closest to the capsule guards it (we go there even if we might be too late).
        """
        dist = self.distancer.get_distance
        my_pos = game_state.get_agent_position(agent.index)
        invader_positions = [self.guess_position(e, game_state) for e in invaders]
        capsules = agent.get_capsules_you_are_defending(game_state)
        for capsule in sorted(capsules, key=lambda c: min(dist(p, c) for p in invader_positions)):
            invader_dist = min(dist(p, capsule) for p in invader_positions)
            guard = min(defenders, key=lambda i: dist(game_state.get_agent_position(i), capsule))
            if (invader_dist <= CAPSULE_ALERT_DIST and guard == agent.index
                    and dist(my_pos, capsule) >= invader_dist - CAPSULE_MARGIN):
                return capsule
        return None

    def intercept_point(self, my_pos, invader_pos, carrying, food, capsules=()):
        """
        Where a defender should go to stop the invader at invader_pos
        (guarding our capsules is handled before, in capsule_to_guard):
          1. Already close -> go for the invader itself.
          2. Cut-off: guess where the invader wants to go. With food in its pockets it wants
             to go home (closest exit). Otherwise it most likely wants our closest capsule
             (it is the most valuable target for an invader: it makes us harmless),
             and when there is none, our closest food. Go to the cell on its
             shortest way there that we reach strictly before it, as close to the invader as
             possible. Standing in its way is better than running after it: a Pacman that
             stays next to its exit can never be caught, but it can be kept from eating.
          3. We cannot get in front of it -> go straight for the invader.
        """
        dist = self.distancer.get_distance
        if dist(my_pos, invader_pos) <= 2:
            return invader_pos

        if carrying > 0 or not food:
            # The way home ends on one of the enemy-side cells next to the middle line
            goal = min(self.entries, key=lambda e: dist(invader_pos, e))
        elif capsules and INTERCEPT_CAPSULE:
            goal = min(capsules, key=lambda c: dist(invader_pos, c))
        else:
            goal = min(food, key=lambda f: dist(invader_pos, f))
        way = dist(invader_pos, goal)
        best, best_dist = None, None
        for cell in self.our_cells:
            from_invader = dist(invader_pos, cell)
            on_the_way = from_invader + dist(cell, goal) == way
            if on_the_way and dist(my_pos, cell) < from_invader:
                if best is None or from_invader < best_dist:
                    best, best_dist = cell, from_invader
        return best if best is not None else invader_pos


def load_weights(path):
    """Reads the weights from JSON and fills in every missing weight from DEFAULT_WEIGHTS."""
    weights = {role: dict(values) for role, values in DEFAULT_WEIGHTS.items()}
    if os.path.exists(path):
        with open(path) as f:
            stored = json.load(f)
        for role in weights:
            weights[role].update(stored.get(role, {}))
    return weights


def save_weights(path, weights):
    with open(path, 'w') as f:
        json.dump(weights, f, indent=2, sort_keys=True)


class SearchTimeout(Exception):
    """Raised inside alpha-beta when the time budget for this move is used up."""


##########
# Agents #
##########

class SmartAgent(CaptureAgent):
    """
    Feature-based agent that can play both roles. See the module docstring for the overview.
    """

    def __init__(self, index, team, time_for_computing=.1):
        super().__init__(index, time_for_computing)
        self.team = team
        self.start = None
        self.deadline = None
        self.last_step = None     # (observation, action, role, features) for Q-learning
        self.moves = 0            # own moves made in this game
        self.entry = None         # enemy-side cell where the attacker wants to cross
        self.waiting_turns = 0    # own moves without getting closer to the entry
        self.best_entry_dist = 0  # closest we have been to the current entry
        self.blocked_entries = {} # entry -> move number until which we do not use it

    def register_initial_state(self, game_state):
        CaptureAgent.register_initial_state(self, game_state)
        self.start = game_state.get_agent_position(self.index)
        self.moves, self.entry, self.waiting_turns, self.blocked_entries = 0, None, 0, {}
        if not self.team.initialized:
            self.team.initialize(self, game_state)

    @property
    def role(self):
        return self.team.roles[self.index]

    # ----------------------------------------------------------------------
    # Main decision
    # ----------------------------------------------------------------------

    def choose_action(self, game_state):
        start_time = time.time()
        self.deadline = start_time + self.team.time_budget
        action = self.decide_action(game_state)
        if time.time() - start_time > SLOW_MOVE_TIME:
            self.team.time_budget = max(MIN_TIME_BUDGET, self.team.time_budget * SLOW_BUDGET_FACTOR)
        return action

    def decide_action(self, game_state):

        # 1. Update the beliefs. Since our last observation exactly one enemy has moved:
        #    the agent that plays right before us.
        self.team.elapse_time((self.index - 1) % game_state.get_num_agents())
        self.team.observe(self, game_state)

        # 2. Roles, and where the attacker crosses the middle line
        self.moves += 1
        self.team.decide_roles(self, game_state)
        self.update_entry(game_state)

        # 3. Learning step for the previous move (only with learn=true)
        if self.team.learning and self.last_step is not None:
            self.update_weights(game_state)

        # 4. Pick the action
        actions = game_state.get_legal_actions(self.index)
        if self.team.learning and random.random() < EPSILON:
            action = random.choice(actions)           # epsilon-greedy exploration
        else:
            enemy = self.closest_threat(game_state)
            action = None
            if enemy is not None:
                action = self.alpha_beta_action(game_state, enemy)
            if action is None:
                action = self.best_one_step_action(game_state, actions)

        if self.team.learning:
            features = self.get_features(game_state, self.get_successor(game_state, action), action)
            self.last_step = (game_state, action, self.role, features)
        return action

    def best_one_step_action(self, game_state, actions):
        """Greedy one-step lookahead: argmax_a Q(s, a), ties broken randomly."""
        values = [self.q_value(game_state, a) for a in actions]
        best = max(values)
        return random.choice([a for a, v in zip(actions, values) if v == best])

    def q_value(self, game_state, action, role=None):
        """Q(s, a) = w . phi(s, a)"""
        successor = self.get_successor(game_state, action)
        return self.evaluate(game_state, successor, action, role)

    def evaluate(self, game_state, later_state, first_action, role=None):
        """
        Value of reaching `later_state` from `game_state` by starting with `first_action`.
        Used both for one-step lookahead and for the leaves of the alpha-beta search.
        """
        role = role or self.role
        features = self.get_features(game_state, later_state, first_action, role)
        weights = self.team.weights[role]
        return sum(weights.get(name, 0.0) * value for name, value in features.items())

    def get_successor(self, game_state, action):
        """The state after our action (moves twice if we only reached half a grid cell)."""
        successor = game_state.generate_successor(self.index, action)
        pos = successor.get_agent_state(self.index).get_position()
        if pos != nearest_point(pos):
            return successor.generate_successor(self.index, action)
        return successor

    # ----------------------------------------------------------------------
    # Features phi(s, a)
    # ----------------------------------------------------------------------

    def get_features(self, game_state, later_state, first_action, role=None):
        """
        Features describing the change from `game_state` (now) to `later_state`
        (after our action, or a leaf of the alpha-beta tree).
        """
        role = role or self.role
        if role == ATTACKER:
            features = self.attacker_features(game_state, later_state)
        else:
            features = self.defender_features(game_state, later_state)

        features['bias'] = 1.0
        if first_action == Directions.STOP:
            features['stop'] = 1.0
        current_direction = game_state.get_agent_state(self.index).configuration.direction
        if first_action == Directions.REVERSE[current_direction]:
            features['reverse'] = 1.0
        return features

    def attacker_features(self, game_state, later_state):
        features = util.Counter()
        scale = self.team.dist_scale
        my_state = later_state.get_agent_state(self.index)
        my_pos = nearest_point(my_state.get_position())
        old_pos = game_state.get_agent_position(self.index)

        # Progress: food returned (score) and food picked up
        features['score'] = self.get_score(later_state) - self.get_score(game_state)
        food_before = self.get_food(game_state).as_list()
        food_after = self.get_food(later_state).as_list()
        features['eats_food'] = len(food_before) - len(food_after)
        ghosts = self.dangerous_ghosts(later_state)
        if food_after:
            targets = food_after
            if SPLIT_FOOD:
                mate = self.attacking_mate(later_state)
                if mate is not None:
                    mine = [f for f in targets
                            if self.get_maze_distance(my_pos, f) <= self.get_maze_distance(mate, f)]
                    targets = mine or targets
            features['dist_food'] = min(self.get_maze_distance(my_pos, f) for f in targets) / scale

        # Walk to the chosen crossing point (away from the border guards). self.entry is only
        # set while we are on our side. The feature also counts after crossing elsewhere,
        # otherwise stepping over right in front of a guard would look like progress.
        if self.entry is not None:
            features['dist_entry'] = self.get_maze_distance(my_pos, self.entry) / scale

        # Bring food home: stronger the more we carry, and urgent at the end of the game
        dist_home = self.team.home_dist[my_pos]
        carrying = my_state.num_carrying
        features['carrying_home'] = carrying * dist_home / scale
        own_moves_left = later_state.data.timeleft // 4
        if carrying > 0 and own_moves_left <= dist_home + RETURN_MARGIN:
            features['must_return'] = dist_home / scale

        # Capsules
        capsules_before = self.get_capsules(game_state)
        capsules_after = self.get_capsules(later_state)
        features['eats_capsule'] = len(capsules_before) - len(capsules_after)

        # Danger from enemy ghosts. A ghost next to us is only bad if it can cut off our way
        # home or to a capsule ('trapped'); being eaten is seen by the search itself ('died').
        # (A fixed penalty for every close ghost made the attacker flee from ghosts that could
        # never catch it, so it never crossed past border guards.)
        ghost_dists = [self.get_maze_distance(my_pos, g) for g in ghosts]
        if my_state.is_pacman:
            threatened = any(d <= DANGER_RADIUS for d in ghost_dists)
            if threatened:
                escape = self.safe_path_length(my_pos, ghosts, capsules_after)
                if escape is None:
                    features['trapped'] = 1.0
                else:
                    features['escape_dist'] = escape / scale

        # Being eaten teleports us back to the start
        if my_pos == self.start and self.get_maze_distance(old_pos, self.start) > 1:
            features['died'] = 1.0
        return features

    def defender_features(self, game_state, later_state):
        features = util.Counter()
        scale = self.team.dist_scale
        my_state = later_state.get_agent_state(self.index)
        my_pos = nearest_point(my_state.get_position())

        features['on_defense'] = 0.0 if my_state.is_pacman else 1.0
        invaders = [e for e in self.get_opponents(later_state) if later_state.get_agent_state(e).is_pacman]
        features['num_invaders'] = len(invaders)

        # Target: cut-off point / capsule / invader (see TeamKnowledge.intercept_point) or the
        # patrol point. It is computed for the CURRENT state, so that all actions are compared
        # with the same target. Only a visible invader right next to us is attacked directly.
        target, is_invader = self.team.defender_target(self, game_state)
        dist = self.get_maze_distance(my_pos, target)
        visible_invaders = [nearest_point(later_state.get_agent_position(e)) for e in invaders
                            if later_state.get_agent_position(e) is not None]
        invader_dist = min([self.get_maze_distance(my_pos, p) for p in visible_invaders] or [None])
        if invader_dist is not None and invader_dist <= 2:
            dist = invader_dist

        if is_invader or visible_invaders:
            if my_state.scared_timer > 0 and invader_dist is not None:
                # A scared ghost would be eaten: keep a distance of 2 and shadow the invader
                features['invader_dist'] = abs(invader_dist - 2) / scale
                if invader_dist <= 1:
                    features['scared_danger'] = 1.0
            else:
                features['invader_dist'] = dist / scale
                if DENIAL:
                    features['denial'] = self.denial_value(later_state, my_pos, invaders)
        else:
            features['patrol_dist'] = dist / scale
        return features

    def denial_value(self, state, my_pos, invaders):
        """
        Territory defence: how much the invaders can still get, if we are at my_pos.

        Running straight at a careful Pacman only pushes it ahead of us; it keeps its
        distance and eats elsewhere. What a defender CAN do is own cells: a cell that a
        defender reaches before the invader is protected (the defender can go and stand
        there). So we count what the invaders reach strictly first:
          - each food pellet of ours                    (worth 1)
          - each capsule of ours                        (worth DENIAL_CAPSULE)
          - a way home through our border, if it carries food (worth DENIAL_EXIT x food)
        "First" is soft: a lead of 1 step counts a little, DENIAL_SOFT or more steps fully.
        Our teammate counts as a defender too, so two defenders close in from two sides.
        Lower is better for us.
        """
        dist = self.get_maze_distance
        defenders = [my_pos]
        for mate in self.get_team(state):
            mate_state = state.get_agent_state(mate)
            if (mate != self.index and self.team.roles.get(mate) == DEFENDER
                    and not mate_state.is_pacman and mate_state.scared_timer == 0):
                defenders.append(nearest_point(mate_state.get_position()))
        invader_info = [(self.team.guess_position(e, state), state.get_agent_state(e).num_carrying)
                        for e in invaders]

        def lead(cell):
            """How much earlier the closest invader gets to `cell` than our closest defender (0..1)."""
            ours = min(dist(d, cell) for d in defenders)
            best = 0.0
            for pos, _ in invader_info:
                ahead = ours - dist(pos, cell) + 1        # being first by only one step is not safe
                if ahead > 0:
                    best = max(best, min(ahead, DENIAL_SOFT) / DENIAL_SOFT)
            return best

        value = sum(lead(f) for f in self.get_food_you_are_defending(state).as_list())
        value += DENIAL_CAPSULE * sum(lead(c) for c in self.get_capsules_you_are_defending(state))
        for pos, carrying in invader_info:
            if carrying > 0:
                # It needs just one border cell it reaches first to bring its food home
                ours = {b: min(dist(d, b) for d in defenders) for b in self.team.boundary}
                best_exit = max(min(max(ours[b] - dist(pos, b) + 1, 0), DENIAL_SOFT) / DENIAL_SOFT
                                for b in self.team.boundary)
                value += DENIAL_EXIT * carrying * best_exit
        return value

    # ----------------------------------------------------------------------
    # Helpers about enemies
    # ----------------------------------------------------------------------

    def dangerous_ghosts(self, game_state):
        """Positions of visible enemy ghosts that are not scared (for long enough) to be eaten."""
        result = []
        for enemy in self.get_opponents(game_state):
            state = game_state.get_agent_state(enemy)
            pos = state.get_position()
            if pos is not None and not state.is_pacman and state.scared_timer <= 2:
                result.append(nearest_point(pos))
        return result

    def update_entry(self, game_state):
        """
        Chooses where the attacker crosses the middle line (only while it is on our side).

        Without this, an attacker facing ghosts that guard the border just waits in front of
        them forever (every step across looks dangerous). A good entry is
          - far from the enemy ghosts (seen or estimated by the beliefs),
          - close to us, and close to enemy food.
        We keep the chosen entry (no zig-zagging) until a ghost gets close to it. If we wait
        right in front of it for too long, we give up on it for a while and try another one.
        """
        my_state = game_state.get_agent_state(self.index)
        my_pos = game_state.get_agent_position(self.index)
        if my_state.is_pacman or self.role != ATTACKER:
            self.entry = None
            return

        ghosts = [self.team.guess_position(e, game_state) for e in self.get_opponents(game_state)
                  if not game_state.get_agent_state(e).is_pacman
                  and game_state.get_agent_state(e).scared_timer <= 2]

        def ghost_dist(cell):
            if not ghosts:
                return ENTRY_SAFE_CAP
            return min(ENTRY_SAFE_CAP, min(self.get_maze_distance(cell, g) for g in ghosts))

        # No progress towards the entry for too long (we wait in front of it, or the way there
        # is guarded)? Block it for a while.
        if self.entry is not None:
            dist = self.get_maze_distance(my_pos, self.entry)
            if dist < self.best_entry_dist:
                self.best_entry_dist, self.waiting_turns = dist, 0
            else:
                self.waiting_turns += 1
            if self.waiting_turns > ENTRY_PATIENCE:
                self.blocked_entries[self.entry] = self.moves + ENTRY_BLOCK_MOVES
                self.entry, self.waiting_turns = None, 0

        # Keep the current entry while it is still safe
        if self.entry is not None and ghost_dist(self.entry) > ENTRY_DANGER_DIST:
            return

        candidates = [e for e in self.team.entries if self.blocked_entries.get(e, 0) <= self.moves]
        if not candidates:                      # everything blocked: start over
            self.blocked_entries = {}
            candidates = self.team.entries
        food = self.get_food(game_state).as_list()

        def entry_score(cell):
            food_dist = min(self.get_maze_distance(cell, f) for f in food) if food else 0
            return (ENTRY_SAFETY_WEIGHT * ghost_dist(cell)
                    - self.get_maze_distance(my_pos, cell) - food_dist)

        self.entry = max(candidates, key=entry_score)
        self.best_entry_dist = self.get_maze_distance(my_pos, self.entry)
        self.waiting_turns = 0

    def attacking_mate(self, state):
        """Position of our teammate if it is attacking too (both attack), else None."""
        for mate in self.get_team(state):
            if mate != self.index and self.team.roles.get(mate) == ATTACKER:
                return nearest_point(state.get_agent_state(mate).get_position())
        return None

    def closest_threat(self, game_state):
        """
        The visible enemy we should search against with alpha-beta, or None:
          - as Pacman (or attacker about to cross): the closest dangerous ghost within DANGER_RADIUS
          - as a non-scared ghost: the closest visible invader within DANGER_RADIUS
        """
        my_state = game_state.get_agent_state(self.index)
        my_pos = game_state.get_agent_position(self.index)
        candidates = []
        for enemy in self.get_opponents(game_state):
            state = game_state.get_agent_state(enemy)
            pos = state.get_position()
            if pos is None:
                continue
            dist = self.get_maze_distance(my_pos, nearest_point(pos))
            if dist > DANGER_RADIUS:
                continue
            # (the attacker searches already before crossing: it sees if stepping over gets it eaten)
            could_be_eaten = my_state.is_pacman or self.role == ATTACKER
            ghost_hunts_me = could_be_eaten and not state.is_pacman and state.scared_timer <= 2
            i_hunt_invader = (not my_state.is_pacman) and state.is_pacman and my_state.scared_timer == 0
            if ghost_hunts_me or i_hunt_invader:
                candidates.append((dist, enemy))
        return min(candidates)[1] if candidates else None

    # ----------------------------------------------------------------------
    # A* search: safe path home (L4)
    # ----------------------------------------------------------------------

    def safe_path_length(self, start, ghosts, capsules):
        """
        A* from `start` to the closest safe cell (our side or a capsule). Returns the path
        length or None if there is no safe path.

        The path may only use cells we reach strictly before every ghost. A ghost that
        follows us is harmless as long as we keep our lead, so this allows eating with a
        ghost on our heels and only forbids ways the ghost can cut off.

        Heuristic h(n) = distance home ignoring ghosts (a relaxed problem, so it never
        overestimates -> admissible), or the distance to a capsule if that is smaller.
        """
        goals = set(self.team.boundary) | set(capsules)

        def blocked(cell, steps):
            """A ghost can be on `cell` by the time we get there."""
            return any(self.get_maze_distance(g, cell) <= steps for g in ghosts)

        def heuristic(pos):
            h = self.team.home_dist[pos]
            for c in capsules:
                h = min(h, self.get_maze_distance(pos, c))
            return h

        frontier = util.PriorityQueue()
        frontier.push((start, 0), heuristic(start))
        best_cost = {start: 0}
        while not frontier.is_empty():
            pos, cost = frontier.pop()
            if pos in goals:
                return cost
            if cost > best_cost.get(pos, float('inf')):
                continue  # outdated queue entry
            for nxt in self.team.neighbors[pos]:
                new_cost = cost + 1
                if blocked(nxt, new_cost):
                    continue
                if new_cost < best_cost.get(nxt, float('inf')):
                    best_cost[nxt] = new_cost
                    frontier.push((nxt, new_cost), new_cost + heuristic(nxt))
        return None

    # ----------------------------------------------------------------------
    # Alpha-beta search with iterative deepening (L5, L3)
    # ----------------------------------------------------------------------

    def alpha_beta_action(self, game_state, enemy):
        """
        Two-player search: we maximise our evaluation, `enemy` minimises it. The other two
        agents stand still (their positions are often unknown anyway). We search depth
        1, 2, 3, ... and keep the result of the deepest search that finished in time.
        """
        best_action = None
        for depth in range(1, MAX_SEARCH_DEPTH + 1):
            try:
                _, action = self.max_value(game_state, game_state, None, depth,
                                           float('-inf'), float('inf'), enemy)
                best_action = action
            except SearchTimeout:
                break
        return best_action

    def check_time(self):
        if time.time() > self.deadline:
            raise SearchTimeout()

    def max_value(self, root, state, first_action, depth, alpha, beta, enemy):
        """Our move. Returns (value, best action)."""
        self.check_time()
        if depth == 0 or state.is_over():
            return self.evaluate(root, state, first_action), None
        best_value, best_action = float('-inf'), None
        for action in state.get_legal_actions(self.index):
            successor = state.generate_successor(self.index, action)
            value = self.min_value(root, successor, first_action or action, depth, alpha, beta, enemy)
            if value > best_value:
                best_value, best_action = value, action
            if best_value > beta:
                return best_value, best_action      # prune: the enemy will avoid this branch
            alpha = max(alpha, best_value)
        return best_value, best_action

    def min_value(self, root, state, first_action, depth, alpha, beta, enemy):
        """The enemy's move. Returns the value only."""
        self.check_time()
        if state.is_over() or state.get_agent_position(enemy) is None:
            return self.max_value(root, state, first_action, depth - 1, alpha, beta, enemy)[0]
        value = float('inf')
        for action in state.get_legal_actions(enemy):
            successor = state.generate_successor(enemy, action)
            value = min(value, self.max_value(root, successor, first_action, depth - 1, alpha, beta, enemy)[0])
            if value < alpha:
                return value                         # prune: we will avoid this branch
            beta = min(beta, value)
        return value

    # ----------------------------------------------------------------------
    # Approximate Q-learning (L8, L9) - only active with learn=true
    # ----------------------------------------------------------------------

    def reward(self, old_state, new_state):
        """Shaped reward for what happened to this agent between two of its turns."""
        old_me = old_state.get_agent_state(self.index)
        new_me = new_state.get_agent_state(self.index)
        r = REWARDS['step']
        r += REWARDS['food_returned'] * (new_me.num_returned - old_me.num_returned)
        r += REWARDS['food_eaten'] * max(0, new_me.num_carrying - old_me.num_carrying)
        old_pos, new_pos = old_state.get_agent_position(self.index), new_state.get_agent_position(self.index)
        if new_pos == self.start and self.get_maze_distance(old_pos, self.start) > 1:
            r += REWARDS['died']
        # An invader that was right next to us is back at its start -> we ate it
        for enemy in self.get_opponents(new_state):
            before = old_state.get_agent_position(enemy)
            after = new_state.get_agent_position(enemy)
            if (before is not None and old_state.get_agent_state(enemy).is_pacman
                    and self.get_maze_distance(old_pos, nearest_point(before)) <= 1
                    and after == new_state.get_initial_agent_position(enemy)):
                r += REWARDS['invader_eaten']
        return r

    def update_weights(self, game_state, terminal=False):
        """
        TD update of the linear Q-function (L9):
            w_i <- w_i + alpha * (r + gamma * max_a' Q(s', a') - Q(s, a)) * phi_i(s, a)
        """
        old_state, action, role, features = self.last_step
        weights = self.team.weights[role]
        r = self.reward(old_state, game_state)
        target = r
        if not terminal:
            next_actions = game_state.get_legal_actions(self.index)
            target += DISCOUNT * max(self.q_value(game_state, a, role) for a in next_actions)
        prediction = sum(weights.get(name, 0.0) * value for name, value in features.items())
        difference = target - prediction
        for name, value in features.items():
            weights[name] = weights.get(name, 0.0) + LEARNING_RATE * difference * value

    def final(self, game_state):
        """End of the game: last learning update and save the weights."""
        if self.team.learning and self.last_step is not None:
            self.update_weights(game_state, terminal=True)
            save_weights(self.team.weights_file, self.team.weights)
        self.last_step = None
        self.team.initialized = False   # recompute map data / beliefs for the next game
        CaptureAgent.final(self, game_state)
