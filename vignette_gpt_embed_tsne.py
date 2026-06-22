import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from openai import OpenAI
import os 


# --------------------------
# 1. Load dataset
# --------------------------
input_dir = "/mnt/d/Naved/Data/psy_vignettes/"
with open(os.path.join(input_dir, "psy_vignettes_27.json"), "r") as f:
    data = json.load(f)

narratives = [d["narrative"] for d in data]
diagnoses = [d["answer"] for d in data]

# --------------------------
# 2. Abbreviation mapping table
# --------------------------
abbr = {
    "Generalized Anxiety Disorder": "GAD",
    "Obsessive Compulsive Disorder": "OCD",
    "Panic Disorder": "PD",
    "Schizophrenia": "SCZ",
    "Schizoaffective disorder, depressive type": "SAD",
    "Bipolar disorder with psychotic features": "BPM",
    "Major Depressive Disorder, with Psychotic Features": "MDD-P",
    "Major depressive disorder, without psychotic features": "MDD",
    "Major depressive disorder, single episode, severe, with mood congruent psychotic features, with current suicidal ideation": "MDD-S",
}

abbrev_labels = [abbr[d] for d in diagnoses]

# --------------------------
# 3. Get embeddings
# --------------------------

# Initialize OpenAI client (ensure your API key is set in the environment)
openai_api_key = os.environ['OPENAI_API_KEY']

client = OpenAI(api_key=openai_api_key)


embeddings = []
for text in narratives:
    resp = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )
    embeddings.append(resp.data[0].embedding)

embeddings = np.array(embeddings)

# --------------------------
# 4. t-SNE dimensionality reduction
# --------------------------
tsne = TSNE(n_components=2, perplexity=10, random_state=42)
points = tsne.fit_transform(embeddings)

# --------------------------
# 5. Plotting setup
# --------------------------
plt.figure(figsize=(12, 10))

# unique diagnosis groups for colors
unique_labels = sorted(list(set(abbrev_labels)))
colors = plt.cm.tab20(np.linspace(0, 1, len(unique_labels)))
color_map = dict(zip(unique_labels, colors))

# scatter points
for label in unique_labels:
    idx = [i for i, l in enumerate(abbrev_labels) if l == label]
    plt.scatter(points[idx, 0], points[idx, 1], 
                color=color_map[label], 
                label=label, 
                s=80, alpha=0.8)

# annotate each point with abbreviation
for i, label in enumerate(abbrev_labels):
    plt.annotate(label, (points[i, 0], points[i, 1]),
                 fontsize=9, alpha=0.9)

plt.title("t-SNE of Narrative Embeddings (text-embedding-3-small)", fontsize=16)
plt.xlabel("t-SNE 1")
plt.ylabel("t-SNE 2")
plt.legend(title="Diagnosis Abbreviation", fontsize=10)
plt.grid(alpha=0.2)

# --------------------------
# 7. Save the plot
# --------------------------
output_dir = "/mnt/d/Naved/Outputs/psy_vignette"
save_path = os.path.join(output_dir, "psy_vignette27_tsne_plot.png")
plt.savefig(save_path, dpi=300, bbox_inches="tight")
print(f"Plot saved to: {save_path}")

plt.show()
