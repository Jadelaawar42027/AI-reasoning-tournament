"""European Road Trip agent. Team: Tapir

Start here: docs/students/README.md
Full rules: games/european_road_trip/README.md
Example of what you receive: docs/students/sample_observations/road_trip.json

Your goal: the shortest route by road that starts in Madrid, visits every required
city, and returns to Madrid, without passing through any city twice. Submit a complete
route as soon as you have one, then keep improving it. Your best valid route submitted
in time is the one that counts.

Keep the function names and signatures below. Add any helpers you need.
"""
import random
import time
import heapq
from math import asin, cos, radians, sin, sqrt


def solve(problem, submit):
    """Called once. Runs until it returns or the judge stops it at the time limit.

    problem["start"]         "madrid"
    problem["required"]      the 25 different cities to visit, including the start
    problem["time_limit_s"]  seconds available
    problem["cities"]        {city_id: {"name", "country", "lat", "lon"}}
    problem["roads"]         [{"from", "to", "km", "bidirectional"}]

    submit(route)            route is every city you pass through, in order, including
                             intermediate cities and the return to the start. No city may
                             appear twice, except the start at both ends. Example:
                             ["madrid", "zaragoza", "barcelona", ..., "valencia", "madrid"]
                             Call it every time you find a better route.
    """
    deadline = time.monotonic() + problem["time_limit_s"] * 0.9
    graph = {"cities": problem["cities"], "roads": problem["roads"]}
    neighbours = build_neighbours(graph)
    start = problem["start"]
    required = problem["required"]
    table = distance_table(graph, required, neighbours)
    best_km = None


    order = local_search(nearest_neighbour(start, required, table), table, 1)
    route = stitch(graph, order, neighbours)
    if route is not None:
        submit(route)
        best_km = route_km(neighbours, route)

   
    while best_km is None and time.monotonic() < deadline:
        route = insertion_route(graph, neighbours, start, required)
        if route is not None:
            submit(route)
            best_km = route_km(neighbours, route)

  
    others = [c for c in required if c != start]
    while time.monotonic() < deadline:
        random.shuffle(others)
        order = local_search([start] + others, table, 1)
        route = stitch(graph, order, neighbours)
        if route is not None:
            real_km = route_km(neighbours, route)
            if best_km is None or real_km < best_km:
                submit(route)
                best_km = real_km

def build_neighbours(graph):
    """The map as {city: {neighbour: km}}, with every road in both directions."""
    neighbours={}
    for city in graph["cities"]:
        neighbours[city]= {}
    for road in graph["roads"]:
        a= road["from"] 
        b=road["to"]
        km = road["km"]
        neighbours[a][b] = km
        neighbours[b][a] = km
   
    return neighbours


def straight_line_km(a, b):        
    """Straight-line (Haversine) distance in km between two cities."""
    dlat = radians(b["lat"] - a["lat"])
    dlon = radians(b["lon"] - a["lon"])
    h = sin(dlat / 2) ** 2 + cos(radians(a["lat"])) * cos(radians(b["lat"])) * sin(dlon / 2) ** 2
    return 2 * 6371 * asin(sqrt(h))

def h(graph, city, goal):
    """A* heuristic: straight-line km from this city to the goal."""
    return straight_line_km(graph["cities"][city], graph["cities"][goal])

def distance_table(graph, required, neighbours=None):
    """Road km between every pair of required cities, found with A*."""
    dist={}
    for a in required:
        dist[a]={}
        for b in required:
            if a != b:
                dist[a][b] = astar(graph, a, b, neighbours=neighbours)["km"]
    return dist

def tour_length(tour,dist):
    """Total km of a closed tour, using the distance table."""
    total=0
    for i in range(len(tour)-1):
        total= total + dist[tour[i]][tour[i + 1]]
    total = total + dist[tour[-1]][tour[0]]
    return total



def nearest_neighbour(start, cities, dist): 
    """First order: always go to the closest city not visited yet."""
    tour = [start]
    unvisited = set(cities)
    unvisited.remove(start)
    while unvisited:
        current = tour[-1]
        best = None
        for city in unvisited:
            if best is None or dist[current][city] < dist[current][best]:
                best = city
        tour.append(best)        
        unvisited.remove(best)     
    return tour

def stitch(graph, order, neighbours=None):
    """Turn an order into a real route with A*, never repeating a city, or None."""
   
    route = [order[0]]
    used = {order[0]}

    for target in order[1:]:
        if target in used:
            continue
        res = astar(graph, route[-1], target, used, neighbours=neighbours)
        if res is None:
            return None
        route.extend(res["path"][1:]) 
        used.update(res["path"][1:])  
    res = astar(graph, route[-1], order[0], used, neighbours=neighbours)
    if res is None:
        return None
    return route + res["path"][1:]

def route_km(neighbours, route):
    """Real km of a route, road by road."""
    return  sum(neighbours[a][b] for a, b in zip(route, route[1:]))

def insertion_route(graph, neighbours, start, required):
    """Safety net: add cities one by one where they cost the fewest km."""
 
    route = [start, start]
    others = [c for c in required if c != start]
    random.shuffle(others)                  
    for city in others:
        if city in route:
            continue                     
        used = set(route)
        best_extra = None
        best_route = None
        for i in range(len(route) - 1):     
            a = route[i]
            b = route[i + 1]
            there = astar(graph, a, city, used, neighbours=neighbours)
            if there is None:
                continue
            back = astar(graph, city, b, used | set(there["path"]), neighbours=neighbours)
            if back is None:
                continue 
            extra=there["km"] + back["km"] - neighbours[a].get(b, 0)
            if best_extra is None or extra < best_extra:
                best_extra=extra
                best_route = route[:i] + there["path"] + back["path"][1:] + route[i+2:]

        if best_route is None:
            return None                       
        route = best_route
    return route




# ---------------------------------------------------------------------------------
# Required algorithms. check_requirements() tests these. They must be real and must
# work, even if your final route is produced some other way.
# ---------------------------------------------------------------------------------


def ucs(graph, start, goal):
    """Uniform-cost search (or Dijkstra) on graph = {"cities": ..., "roads": ...}.

    start and goal are always different cities. A node is expanded when you remove it from
    the frontier to explore its neighbours.

    Returns {"path": [start, ..., goal], "km": total_km, "expanded": nodes_expanded}.
    """
    neighbours = build_neighbours(graph)
    frontier = [(0, start)]
    reached = {start: 0}
    parent = {start: None}
    expanded = 0

    while frontier:
        g, city = heapq.heappop(frontier) 
        if g > reached[city]:
            continue         
        if city == goal:
            path = [goal]
            while parent[path[-1]] :
                path.append(parent[path[-1]])
            path.reverse()
            return {"path": path, "km": g, "expanded": expanded}   
        expanded += 1               
        for nxt, km in neighbours[city].items():
            new_g = g + km 
            if nxt not in reached or new_g < reached[nxt]: 
                reached[nxt] = new_g
                parent[nxt] = city 
                heapq.heappush(frontier, (new_g, nxt))
    return None


def astar(graph, start, goal, blocked=None,neighbours=None):
    """A* using the straight-line (Haversine) distance to the goal as the heuristic.

    Returns the same dictionary as ucs(). It must find the same km, expanding no more nodes in total.
    """
    if blocked is None:
        blocked = set()
    if neighbours is None:
        neighbours=build_neighbours(graph)
    frontier = [(h(graph, start, goal), 0, start)]
    reached = {start: 0}
    parent = {start: None}
    expanded = 0
    while frontier:
        f, g, city = heapq.heappop(frontier)
        if g > reached[city]:
            continue         
        if city == goal:
            path = [goal]
            while parent[path[-1]] :
                path.append(parent[path[-1]])
            path.reverse()
            return {"path": path, "km": g, "expanded": expanded}   
        expanded += 1               
        for nxt, km in neighbours[city].items():
            if nxt in blocked and nxt != goal:
                continue
            new_g = g + km 
            if nxt not in reached or new_g < reached[nxt]: 
                reached[nxt] = new_g
                parent[nxt] = city 
                heapq.heappush(frontier, (new_g + h(graph, nxt, goal), new_g, nxt))
    return None


def local_search(tour, distance, time_limit_s):
    """Improve a visiting order with hill climbing, simulated annealing, a genetic
    algorithm or similar.

    tour      different city ids in visiting order, for example ["madrid", "paris", "rome"].
              The first city is not repeated at the end: the tour closes back to it by itself.
    distance  {a: {b: km}} between every pair of cities in the tour.

    Returns a reordering of tour, in the same shape, with the same first city and a
    shorter closed length.
    """

    best = list(tour)                                
    best_len = tour_length(best, distance)
    improved = True

    while improved:
        improved = False
        for i in range(1, len(best) - 1):               
            for j in range(i + 1, len(best)):
                new = []
                for k in range(0, i):           
                    new.append(best[k])
                for k in range(j, i - 1, -1):   
                    new.append(best[k])
                for k in range(j + 1, len(best)):
                    new.append(best[k])
                new_len = tour_length(new, distance)
                if new_len < best_len:
                      best = new
                      best_len = new_len  
                      improved=True
    return best


