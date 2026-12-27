import heapq
import math
import numpy as np
from sklearn.cluster import KMeans

# ----------------------------------
# Weather Coordinates (Temp °C, Humidity %)
# ----------------------------------
weather_states = {
    'Sunny': (30, 40),
    'Hot': (35, 30),
    'Warm': (28, 50),
    'Rainy': (18, 90),
    'Stormy': (15, 95),
    'Cold': (10, 80)
}

# ----------------------------------
# Graph Representation (Transition Cost)
# ----------------------------------
graph = {
    'Sunny': {'Warm': 2, 'Hot': 3},
    'Warm': {'Sunny': 2, 'Rainy': 5},
    'Hot': {'Sunny': 3, 'Cold': 8},
    'Rainy': {'Warm': 5, 'Stormy': 2},
    'Stormy': {'Rainy': 2, 'Cold': 3},
    'Cold': {'Hot': 8, 'Stormy': 3}
}

# ----------------------------------
# K-Means Clustering
# ----------------------------------
def perform_clustering():
    data = np.array(list(weather_states.values()))
    kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
    labels = kmeans.fit_predict(data)
    clusters = {}
    for node, label in zip(weather_states.keys(), labels):
        clusters.setdefault(label, []).append(node)
    return clusters

# ----------------------------------
# Heuristic Function (Euclidean Distance)
# ----------------------------------
def heuristic(node, goal):
    x1, y1 = weather_states[node]
    x2, y2 = weather_states[goal]
    return math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)

# ----------------------------------
# A* Search Algorithm
# ----------------------------------
def a_star(start, goal):
    open_list = [(0, start)]
    g_cost = {node: float('inf') for node in graph}
    g_cost[start] = 0
    parent = {start: None}
    visited = set()

    while open_list:
        _, current = heapq.heappop(open_list)
        if current in visited:
            continue
        visited.add(current)

        if current == goal:
            path = []
            while current:
                path.append(current)
                current = parent[current]
            return path[::-1], g_cost[goal]

        for neighbor, cost in graph[current].items():
            new_cost = g_cost[current] + cost
            if new_cost < g_cost[neighbor]:
                g_cost[neighbor] = new_cost
                f_cost = new_cost + heuristic(neighbor, goal)
                heapq.heappush(open_list, (f_cost, neighbor))
                parent[neighbor] = current

    return None, None

# ----------------------------------
# Interactive CLI / Chatbot Interface
# ----------------------------------
def chatbot():
    print("=" * 60)
    print(" WEATHER CONDITION ADVISORY SYSTEM ")
    print(" Using K-Means Clustering + A* Search")
    print("=" * 60)
    
    clusters = perform_clustering()
    print("\n===== Weather Zones (K-Means Clustering) =====")
    for cid, nodes in clusters.items():
        print(f"Zone {cid + 1}: {', '.join(nodes)}")

    while True:
        print("\nAvailable Weather States:", ", ".join(weather_states.keys()))
        start = input("Enter Current Weather: ").strip().capitalize()
        goal = input("Enter Target Desired Activity Climate: ").strip().capitalize()

        if start not in graph or goal not in graph:
            print("Invalid Weather Option! Please try again.")
            continue

        if start == goal:
            print("Current and Target conditions are the same.")
            continue

        path, cost = a_star(start, goal)
        if path:
            print("\nOptimal Weather Transition Route:")
            print(" -> ".join(path))
            print("Total Index Cost:", cost)
        else:
            print("No transition path found.")

        if input("\nFind another path? (y/n): ").lower() != 'y':
            print("\nThank you for using the Weather Advisory System!")
            break

if __name__ == "__main__":
    chatbot()
