import matplotlib
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import seaborn as sns
from itertools import combinations
from sklearn.metrics.pairwise import cosine_similarity
import math

df = pd.read_csv("Price_Change_Vectors_Filled.csv")
df.columns = df.columns.str.strip()

print("=" * 55)
print(f"  Rows    : {len(df)}")
print(f"  Years   : {sorted(df['Year'].unique())}")
print(f"  Cities  : {sorted(df['City'].unique())}")
print(f"  Items   : {sorted(df['Item'].unique())}")
print("=" * 55)

pivot = df.pivot_table(
    index=["Year", "City", "Item"],   
    columns="MonthNum",               
    values="Delta_Price",            
    aggfunc="mean"                   
).reset_index()

month_cols = [c for c in pivot.columns if isinstance(c, int)]
pivot[month_cols] = pivot[month_cols].fillna(0)

vectors = {}

for _, row in pivot.iterrows():
    year = int(row["Year"])
    city = row["City"]
    item = row["Item"]

    vector = row[month_cols].values.astype(float)

    if len(vector) < 2:
        continue

    if year not in vectors:
        vectors[year] = {}
    if city not in vectors[year]:
        vectors[year][city] = {}

    vectors[year][city][item] = vector

print("\nVectors built:")
for year in vectors:
    total = sum(len(v) for v in vectors[year].values())
    print(f"  Year {year}: {total} item-city vectors")


TAU   = 0.4
K     = 2
YEARS = [2023, 2024, 2025]  


CITIES = [
    "Faisalabad", "Islamabad", "Karachi",
    "Peshawar", "Quetta", "Rawalpindi"
]

CATEGORIES = {
    "Cereals"    : ["Wheat Flour Bag", "Rice IRRI-6/9"],
    "Cooking"    : ["Cooking Oil (Dalda/Habib)", "Sugar (Refined)"],
    "Utilities"  : ["Electricity Charges (\u226450 Units)", "Petrol Super"],
    "Vegetables" : ["Tomato"],
    "Other"      : ["Match Box", "Salt Powdered (National/Shan 800g)",
                    "Tea Prepared (Ordinary)"],
}

CATEGORY_COLORS = {
    "Cereals"    : "#E74C3C",
    "Cooking"    : "#2ECC71",
    "Utilities"  : "#9B59B6",
    "Vegetables" : "#1ABC9C",
    "Other"      : "#95A5A6",
}



def compute_similarity_for_city(vectors, year, city):
    """
    Computes cosine similarity between all item pairs
    in one city for one year.
    Returns DataFrame with columns: item_i, item_j, similarity
    """
    city_vectors = vectors[year][city]
    items = list(city_vectors.keys())

    if len(items) < 2:
        return pd.DataFrame(columns=["item_i", "item_j", "similarity"])

    matrix = np.array([city_vectors[item] for item in items])

    sim_matrix = cosine_similarity(matrix)

    rows = []
    for i, j in combinations(range(len(items)), 2):
        rows.append({
            "item_i"     : items[i],
            "item_j"     : items[j],
            "similarity" : round(float(sim_matrix[i][j]), 4)
        })

    return pd.DataFrame(rows)



def aggregate_across_cities(vectors, year):
    """
    For every item pair, counts cities where similarity >= TAU.
    Returns summary DataFrame: [item_i, item_j, N_y, avg_similarity]
    """
    print(f"\n  [Step 4] Aggregating for year {year}...")

    all_city_sims = []

    for city in CITIES:
        if city not in vectors.get(year, {}):
            continue
        if not vectors[year][city]:
            continue

        city_sim_df = compute_similarity_for_city(vectors, year, city)
        if city_sim_df.empty:
            continue

        city_sim_df["city"] = city     
        all_city_sims.append(city_sim_df)

    if not all_city_sims:
        print(f"  No data found for year {year}")
        return pd.DataFrame(columns=["item_i", "item_j", "N_y", "avg_similarity"])

    combined_df = pd.concat(all_city_sims, ignore_index=True)

   
    combined_df["above_tau"] = combined_df["similarity"] >= TAU

    summary_df = combined_df.groupby(["item_i", "item_j"]).agg(
        N_y            = ("above_tau",  "sum"),  
        avg_similarity = ("similarity", "mean")   
    ).reset_index()

    summary_df["N_y"]            = summary_df["N_y"].astype(int)
    summary_df["avg_similarity"] = summary_df["avg_similarity"].round(4)

    qualifying = summary_df[summary_df["N_y"] >= K]
    print(f"     Cities processed        : {len(all_city_sims)}")
    print(f"     Total unique pairs      : {len(summary_df)}")
    print(f"     Pairs with N_y >= K={K} : {len(qualifying)}")
    print(f"     Max N_y value           : {summary_df['N_y'].max()}")

    return summary_df  

def build_graph(vectors, year, tau=TAU, k=K):
    """
    Builds NetworkX graph G_y for one year.
    Nodes = items, Edges = pairs where N_y >= K
    """
    
    summary_df = aggregate_across_cities(vectors, year)

    G = nx.Graph()

    all_items = set()
    for city in CITIES:
        if city in vectors.get(year, {}):
            all_items.update(vectors[year][city].keys())
    G.add_nodes_from(all_items)

    item_to_category = {}
    for cat, item_list in CATEGORIES.items():
        for item in item_list:
            item_to_category[item] = cat
    nx.set_node_attributes(G, item_to_category, "category")

   
    edge_df = summary_df[summary_df["N_y"] >= k]
    for _, row in edge_df.iterrows():
        G.add_edge(
            row["item_i"],
            row["item_j"],
            weight     = int(row["N_y"]),             
            weight_sim = float(row["avg_similarity"]) 
        )

    n         = G.number_of_nodes()
    max_edges = n * (n - 1) / 2
    density   = G.number_of_edges() / max_edges if max_edges > 0 else 0

    print(f"\n  ✅ Graph G_{year}:")
    print(f"     Nodes   : {G.number_of_nodes()}")
    print(f"     Edges   : {G.number_of_edges()}")
    print(f"     Density : {round(density, 4)}")
    print(f"     Connected components: {nx.number_connected_components(G)}")

    return G



def build_all_graphs(vectors, tau=TAU, k=K):
    print("\n" + "=" * 55)
    print("  STEP 5: BUILDING YEARLY GRAPHS")
    print("=" * 55)

    graphs = {}
    for year in YEARS:
        print(f"\n--- Year {year} (TAU={tau}, K={k}) ---")
        graphs[year] = build_graph(vectors, year, tau=tau, k=k)

    return graphs



def visualize_graph(G, year):
    """
    Draws the item similarity graph.
    Node size  = degree (number of connections)
    Node color = PBS category
    Edge width = N_y weight (city count)
    """
    plt.figure(figsize=(12, 10))
    pos = nx.spring_layout(G, seed=42, k=1.2)

    node_colors = []
    for node in G.nodes():
        cat   = G.nodes[node].get("category", "Other")
        color = CATEGORY_COLORS.get(cat, "#95A5A6")
        node_colors.append(color)

    degrees    = dict(G.degree())
    node_sizes = [400 + 300 * degrees[n] for n in G.nodes()]

    if G.number_of_edges() > 0:
        weights     = [G[u][v]["weight"] for u, v in G.edges()]
        max_w       = max(weights) if weights else 1
        edge_widths = [0.8 + 3.0 * w / max_w for w in weights]
    else:
        edge_widths = []

    nx.draw_networkx_nodes(G, pos, node_color=node_colors,
                           node_size=node_sizes, alpha=0.9)
    nx.draw_networkx_edges(G, pos, width=edge_widths,
                           edge_color="gray", alpha=0.5)
    nx.draw_networkx_labels(G, pos, font_size=7, font_color="white")

    from matplotlib.patches import Patch
    handles = [Patch(color=c, label=cat) for cat, c in CATEGORY_COLORS.items()]
    plt.legend(handles=handles, loc="upper left", fontsize=8)

    plt.title(
        f"Item Similarity Graph G_{year}\n"
        f"TAU={TAU}, K={K} | "
        f"Nodes={G.number_of_nodes()}, "
        f"Edges={G.number_of_edges()}",
        fontsize=13
    )
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(f"graph_{year}.png", dpi=150, bbox_inches="tight")
    plt.show()
    print(f"  Saved: graph_{year}.png")


def visualize_all_three(graphs):
    """Draw all 3 yearly graphs side by side."""
    fig, axes = plt.subplots(1, 3, figsize=(22, 8))

    for ax, year in zip(axes, YEARS):
        G   = graphs[year]
        pos = nx.spring_layout(G, seed=42, k=1.2)

        node_colors = [
            CATEGORY_COLORS.get(G.nodes[n].get("category", "Other"), "#95A5A6")
            for n in G.nodes()
        ]
        degrees    = dict(G.degree())
        node_sizes = [300 + 250 * degrees[n] for n in G.nodes()]

        if G.number_of_edges() > 0:
            weights     = [G[u][v]["weight"] for u, v in G.edges()]
            max_w       = max(weights)
            edge_widths = [0.5 + 2.5 * w / max_w for w in weights]
        else:
            edge_widths = []

        nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_colors,
                               node_size=node_sizes, alpha=0.9)
        nx.draw_networkx_edges(G, pos, ax=ax, width=edge_widths,
                               edge_color="gray", alpha=0.5)
        nx.draw_networkx_labels(G, pos, ax=ax, font_size=6, font_color="white")

        ax.set_title(
            f"G_{year} | Nodes={G.number_of_nodes()} Edges={G.number_of_edges()}\n"
            f"Density={round(nx.density(G), 3)}",
            fontsize=10
        )
        ax.axis("off")

    from matplotlib.patches import Patch
    handles = [Patch(color=c, label=cat) for cat, c in CATEGORY_COLORS.items()]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=9)
    plt.suptitle(f"PBS Item Price Co-Movement Networks (TAU={TAU}, K={K})", fontsize=14)
    plt.tight_layout(rect=[0, 0.06, 1, 1])
    plt.savefig("all_graphs.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("  Saved: all_graphs.png")


def visualize_heatmap(vectors, year, city):
    """Heatmap of cosine similarity for one city."""
    city_vectors = vectors[year][city]
    items  = list(city_vectors.keys())
    matrix = np.array([city_vectors[i] for i in items])
    sim_m  = cosine_similarity(matrix)
    sim_df = pd.DataFrame(sim_m, index=items, columns=items)

    plt.figure(figsize=(10, 8))
    sns.heatmap(sim_df, cmap="RdYlGn", center=0, vmin=-1, vmax=1,
                annot=True, fmt=".2f", linewidths=0.5,
                cbar_kws={"label": "Cosine Similarity"})
    plt.title(f"Item Similarity Heatmap — {city} {year}", fontsize=12)
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(fontsize=8)
    plt.tight_layout()
    plt.savefig(f"heatmap_{city}_{year}.png", dpi=150, bbox_inches="tight")
    plt.show()
    print(f"  Saved: heatmap_{city}_{year}.png")


#main 
if __name__ == "__main__":

    graphs = build_all_graphs(vectors)

    print("\n[Visualization] Drawing graphs...")
    for year in YEARS:
        visualize_graph(graphs[year], year)

    visualize_all_three(graphs)

    visualize_heatmap(vectors, 2023, "Karachi")

    print("\n" + "=" * 55)
    print(f"SAMPLE EDGES FROM G_{YEARS[0]}:")
    print("=" * 55)
    for u, v, data in list(graphs[YEARS[0]].edges(data=True))[:5]:
        print(f"  {u}  ↔  {v}")
        print(f"      Cities agreed (N_y)  : {data['weight']}")
        print(f"      Avg cosine sim       : {data['weight_sim']}")