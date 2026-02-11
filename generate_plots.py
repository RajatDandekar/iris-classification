"""
Generate all plot images for the Iris Classification website.
Produces 5 PNGs in the images/ directory.
"""

import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris
from sklearn.cluster import KMeans
from sklearn.metrics import confusion_matrix

# Load data
iris = load_iris()
features = iris.data
actual_labels = iris.target
species_names = iris.target_names
petal_length = features[:, 2]
petal_width = features[:, 3]

# Shared plot settings
COLORS_ACTUAL = ['#e74c3c', '#2ecc71', '#3498db']  # red, green, blue
DPI = 150
plt.rcParams.update({
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'font.family': 'sans-serif',
    'font.size': 12,
})


# --- Plot 1: Species Scatter (actual labels) ---
fig, ax = plt.subplots(figsize=(8, 5))
for i, name in enumerate(species_names):
    mask = actual_labels == i
    ax.scatter(petal_length[mask], petal_width[mask],
               c=COLORS_ACTUAL[i], label=name.capitalize(),
               s=50, alpha=0.8, edgecolors='white', linewidth=0.5)
ax.set_xlabel('Petal Length (cm)')
ax.set_ylabel('Petal Width (cm)')
ax.set_title('Iris Flowers by Species')
ax.legend()
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig('images/species_scatter.png', dpi=DPI)
plt.close(fig)
print('✓ species_scatter.png')


# --- Plot 2: K-Means Iterations ---
np.random.seed(42)
initial_centers = features[np.random.choice(150, 3, replace=False)][:, 2:4]

fig, axes = plt.subplots(2, 2, figsize=(10, 8))
axes = axes.flatten()
titles = [
    'Iteration 1: Pick 3 random captains',
    'Iteration 2: Reassign & move captains',
    'Iteration 3: Getting closer...',
    'Iteration 4: Almost stable!'
]
COLORS_CLUSTER = ['#e74c3c', '#2ecc71', '#3498db']

centers = initial_centers.copy()
for step in range(4):
    ax = axes[step]
    # Assign each point to nearest center
    dists = np.array([np.sqrt(((features[:, 2:4] - c) ** 2).sum(axis=1)) for c in centers])
    labels = dists.argmin(axis=0)
    for i in range(3):
        mask = labels == i
        ax.scatter(petal_length[mask], petal_width[mask],
                   c=COLORS_CLUSTER[i], s=30, alpha=0.6, edgecolors='white', linewidth=0.3)
    ax.scatter(centers[:, 0], centers[:, 1],
               c=COLORS_CLUSTER, marker='X', s=200, edgecolors='black', linewidth=1.5, zorder=5)
    ax.set_title(titles[step], fontsize=11)
    ax.set_xlabel('Petal Length (cm)')
    ax.set_ylabel('Petal Width (cm)')
    ax.grid(True, alpha=0.3)
    # Update centers
    new_centers = np.array([features[labels == i][:, 2:4].mean(axis=0) for i in range(3)])
    centers = new_centers

fig.suptitle('K-Means Clustering: Step by Step', fontsize=14, fontweight='bold', y=1.01)
fig.tight_layout()
fig.savefig('images/kmeans_iterations.png', dpi=DPI, bbox_inches='tight')
plt.close(fig)
print('✓ kmeans_iterations.png')


# --- Plot 3: Actual vs Predicted side-by-side ---
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
predicted = kmeans.fit_predict(features[:, 2:4])

# Map cluster labels to species (find best match)
from scipy.stats import mode
label_map = {}
for k in range(3):
    mask = predicted == k
    most_common = mode(actual_labels[mask], keepdims=False).mode
    label_map[k] = most_common
mapped_predicted = np.array([label_map[p] for p in predicted])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Actual
for i, name in enumerate(species_names):
    mask = actual_labels == i
    ax1.scatter(petal_length[mask], petal_width[mask],
                c=COLORS_ACTUAL[i], label=name.capitalize(),
                s=50, alpha=0.8, edgecolors='white', linewidth=0.5)
ax1.set_title('Actual Species', fontsize=13, fontweight='bold')
ax1.set_xlabel('Petal Length (cm)')
ax1.set_ylabel('Petal Width (cm)')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Predicted
for i, name in enumerate(species_names):
    mask = mapped_predicted == i
    ax2.scatter(petal_length[mask], petal_width[mask],
                c=COLORS_ACTUAL[i], label=name.capitalize(),
                s=50, alpha=0.8, edgecolors='white', linewidth=0.5)
ax2.set_title('K-Means Predicted Clusters', fontsize=13, fontweight='bold')
ax2.set_xlabel('Petal Length (cm)')
ax2.set_ylabel('Petal Width (cm)')
ax2.legend()
ax2.grid(True, alpha=0.3)

fig.tight_layout()
fig.savefig('images/actual_vs_predicted.png', dpi=DPI)
plt.close(fig)
print('✓ actual_vs_predicted.png')


# --- Plot 4: Confusion Matrix ---
cm = confusion_matrix(actual_labels, mapped_predicted)
accuracy = np.trace(cm) / cm.sum() * 100

fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(cm, cmap='Purples', interpolation='nearest')
ax.set_xticks([0, 1, 2])
ax.set_yticks([0, 1, 2])
ax.set_xticklabels(['Setosa', 'Versicolor', 'Virginica'])
ax.set_yticklabels(['Setosa', 'Versicolor', 'Virginica'])
ax.set_xlabel('Predicted', fontsize=12)
ax.set_ylabel('Actual', fontsize=12)
ax.set_title(f'Confusion Matrix (Accuracy: {accuracy:.0f}%)', fontsize=13, fontweight='bold')

# Add numbers in cells
for i in range(3):
    for j in range(3):
        color = 'white' if cm[i, j] > 30 else 'black'
        ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                fontsize=18, fontweight='bold', color=color)

fig.colorbar(im, ax=ax, shrink=0.8)
fig.tight_layout()
fig.savefig('images/confusion_matrix.png', dpi=DPI)
plt.close(fig)
print(f'✓ confusion_matrix.png (accuracy: {accuracy:.0f}%)')


# --- Plot 5: Experiment with different K values ---
fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
k_values = [2, 3, 5]

for idx, k in enumerate(k_values):
    ax = axes[idx]
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels_k = km.fit_predict(features[:, 2:4])
    colors_k = plt.cm.Set1(np.linspace(0, 1, k))
    for i in range(k):
        mask = labels_k == i
        ax.scatter(petal_length[mask], petal_width[mask],
                   c=[colors_k[i]], s=40, alpha=0.7, edgecolors='white', linewidth=0.3)
    centers_k = km.cluster_centers_
    ax.scatter(centers_k[:, 0], centers_k[:, 1],
               c='black', marker='X', s=150, edgecolors='white', linewidth=1, zorder=5)
    ax.set_title(f'K = {k}', fontsize=13, fontweight='bold')
    ax.set_xlabel('Petal Length (cm)')
    ax.set_ylabel('Petal Width (cm)')
    ax.grid(True, alpha=0.3)

fig.suptitle('What Happens with Different Numbers of Clusters?', fontsize=14, fontweight='bold', y=1.02)
fig.tight_layout()
fig.savefig('images/experiment_k3.png', dpi=DPI, bbox_inches='tight')
plt.close(fig)
print('✓ experiment_k3.png')

print('\nAll plots generated successfully!')
