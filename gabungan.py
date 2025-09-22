import heapq

# ========================
# Graph (peta kota & jarak)
# ========================
graph = {
    "Cilegon": [("Tangerang", 81)],
    "Tangerang": [("Cilegon", 81), ("Jakarta", 29)],
    "Jakarta": [("Tangerang", 29), ("Bekasi", 21), ("Depok", 41)],
    "Depok": [("Jakarta", 41), ("Bogor", 47)],
    "Bogor": [("Depok", 47), ("Sukabumi", 57)],
    "Sukabumi": [("Bogor", 57), ("Bandung", 92)],
    "Bekasi": [("Jakarta", 21), ("Subang", 95), ("Cirebon", 165)],
    "Subang": [("Bekasi", 95), ("Bandung", 103)],
    "Bandung": [("Subang", 103), ("Sukabumi", 92), ("Tasikmalaya", 106)],
    "Tasikmalaya": [("Bandung", 106), ("Cilacap", 113)],
    "Cilacap": [("Tasikmalaya", 113), ("Purwokerto", 98)],
    "Purwokerto": [("Cilacap", 98), ("Kebumen", 70), ("Tegal", 107)],
    "Kebumen": [("Purwokerto", 70), ("Magelang", 85), ("Yogyakarta", 83)],
    "Magelang": [("Kebumen", 85), ("Ambarawa", 46), ("Yogyakarta", 75)],
    "Yogyakarta": [("Magelang", 75), ("Kebumen", 83), ("Surakarta", 107)],
    "Ambarawa": [("Magelang", 46), ("Semarang", 37)],
    "Semarang": [("Ambarawa", 37), ("Pekalongan", 90), ("Kudus", 60)],
    "Kudus": [("Semarang", 60), ("Rembang", 62)],
    "Rembang": [("Kudus", 62), ("Tuban", 93)],
    "Tuban": [("Rembang", 93), ("Bojonegoro", 95)],
    "Bojonegoro": [("Tuban", 95), ("Ngawi", 72), ("Surabaya", 111)],
    "Ngawi": [("Bojonegoro", 72), ("Surakarta", 83), ("Nganjuk", 73)],
    "Surakarta": [("Yogyakarta", 107), ("Ngawi", 83)],
    "Nganjuk": [("Ngawi", 73), ("Trenggalek", 88), ("Sidoarjo", 118)],
    "Trenggalek": [("Nganjuk", 88), ("Pacitan", 106), ("Kepanjen", 114)],
    "Pacitan": [("Trenggalek", 106), ("Yogyakarta", 107)],
    "Sidoarjo": [("Nganjuk", 118), ("Surabaya", 35), ("Probolinggo", 108)],
    "Surabaya": [("Bojonegoro", 111), ("Sidoarjo", 35)],
    "Kepanjen": [("Trenggalek", 114), ("Lumajang", 116)],
    "Probolinggo": [("Sidoarjo", 108), ("Lumajang", 75), ("Situbondo", 100)],
    "Lumajang": [("Kepanjen", 116), ("Probolinggo", 75), ("Jember", 65)],
    "Situbondo": [("Probolinggo", 100), ("Banyuwangi", 88)],
    "Jember": [("Lumajang", 65), ("Banyuwangi", 100)],
    "Banyuwangi": [("Situbondo", 88), ("Jember", 100)]
}

# ========================
# Heuristik h(n) ke Banyuwangi
# ========================
heuristik = {
    "Cilegon": 950, "Tangerang": 882, "Jakarta": 861, "Bekasi": 840,
    "Depok": 858, "Bogor": 852, "Sukabumi": 832, "Bandung": 780,
    "Subang": 750, "Cirebon": 662, "Tasikmalaya": 684, "Tegal": 595,
    "Purwokerto": 571, "Cilacap": 592, "Pekalongan": 537, "Kebumen": 521,
    "Magelang": 463, "Semarang": 455, "Ambarawa": 445, "Yogyakarta": 440,
    "Kudus": 416, "Surakarta": 396, "Rembang": 373, "Ngawi": 334,
    "Pacitan": 357, "Bojonegoro": 298, "Tuban": 295, "Trenggalek": 289,
    "Nganjuk": 276, "Surabaya": 210, "Sidoarjo": 196, "Kepanjen": 197,
    "Probolinggo": 132, "Lumajang": 122, "Situbondo": 70, "Jember": 71,
    "Banyuwangi": 0
}

# ========================
# UCS
# ========================
def UCS(graph, start, goal):
    queue = [(0, start, [start])]
    visited = set()

    while queue:
        cost, node, path = heapq.heappop(queue)

        if node == goal:
            return path, cost

        if node not in visited:
            visited.add(node)
            for neighbor, jarak in graph.get(node, []):
                heapq.heappush(queue, (cost + jarak, neighbor, path + [neighbor]))

    return None, float("inf")

# ========================
# IDS
# ========================
def dls(graph, node, goal, depth, path):
    if node == goal:
        return path
    if depth == 0:
        return None
    for neighbor, _ in graph.get(node, []):
        if neighbor not in path:
            new_path = dls(graph, neighbor, goal, depth - 1, path + [neighbor])
            if new_path:
                return new_path
    return None

def IDS(graph, start, goal, max_depth=50):
    for depth in range(max_depth):
        path = dls(graph, start, goal, depth, [start])
        if path:
            return path
    return None

# ========================
# GBFS
# ========================
def GBFS(graph, heuristik, start, goal):
    queue = [(heuristik[start], start, [start], 0)]
    visited = set()

    while queue:
        (h, node, path, cost) = heapq.heappop(queue)

        if node == goal:
            return path, cost

        if node not in visited:
            visited.add(node)
            for neighbor, jarak in graph.get(node, []):
                heapq.heappush(queue, (heuristik[neighbor], neighbor, path + [neighbor], cost + jarak))

    return None, float("inf")

# ========================
# A*
# ========================
def Astar(graph, heuristik, start, goal):
    queue = [(heuristik[start], 0, start, [start])]
    g_scores = {start: 0}

    while queue:
        f, g, node, path = heapq.heappop(queue)

        if node == goal:
            return path, g

        for neighbor, jarak in graph.get(node, []):
            new_g = g + jarak
            if neighbor not in g_scores or new_g < g_scores[neighbor]:
                g_scores[neighbor] = new_g
                f2 = new_g + heuristik.get(neighbor, float("inf"))
                heapq.heappush(queue, (f2, new_g, neighbor, path + [neighbor]))

    return None, float("inf")

# ========================
# Main Program
# ========================
if __name__ == "__main__":
    start, goal = "Cilegon", "Banyuwangi"

    print("=== Uniform Cost Search (UCS) ===")
    path, cost = UCS(graph, start, goal)
    print("Jalur:", " -> ".join(path))
    print("Total jarak:", cost, "km\n")

    print("=== Iterative Deepening Search (IDS) ===")
    path = IDS(graph, start, goal)
    if path:
        print("Jalur:", " -> ".join(path))
    else:
        print("Tidak ditemukan")
    print()

    print("=== Greedy Best First Search (GBFS) ===")
    path, cost = GBFS(graph, heuristik, start, goal)
    print("Jalur:", " -> ".join(path))
    print("Total jarak (tidak selalu optimal):", cost, "km\n")

    print("=== A* Search ===")
    path, cost = Astar(graph, heuristik, start, goal)
    print("Jalur:", " -> ".join(path))
    print("Total jarak (optimal):", cost, "km\n")
