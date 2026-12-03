import os
import numpy as np
from sklearn.decomposition import PCA
import umap

EMBEDDING_FILE = "data/embeddings/embeddings_clip_vitb16.npz"
OUTPUT_DIR = "data/projections"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load B/16 embeddings
data = np.load(
    EMBEDDING_FILE,
    allow_pickle=True
)

embeddings = data["embeddings"].astype(np.float32)
image_ids = data["image_ids"]

print("Embeddings:", embeddings.shape)
print("Image IDs:", len(image_ids))


# ============================================================
# PCA
# ============================================================

print("\nRunning PCA...")

pca = PCA(
    n_components=2,
    random_state=42
)

pca_projection = pca.fit_transform(embeddings).astype(
    np.float32
)

pca_file = os.path.join(
    OUTPUT_DIR,
    "projection_clip_vitb16_pca.npz"
)

np.savez_compressed(
    pca_file,
    projections=pca_projection,
    image_ids=image_ids
)

print("PCA saved:", pca_file)
print("Shape:", pca_projection.shape)


# ============================================================
# UMAP
# ============================================================

print("\nRunning UMAP...")

reducer = umap.UMAP(
    n_components=2,
    n_neighbors=15,
    min_dist=0.1,
    metric="cosine",
    random_state=42
)

umap_projection = reducer.fit_transform(
    embeddings
).astype(np.float32)

umap_file = os.path.join(
    OUTPUT_DIR,
    "projection_clip_vitb16_umap.npz"
)

np.savez_compressed(
    umap_file,
    projections=umap_projection,
    image_ids=image_ids
)

print("UMAP saved:", umap_file)
print("Shape:", umap_projection.shape)

print("\n================================")
print("B/16 PCA + UMAP COMPLETE")
print("================================")