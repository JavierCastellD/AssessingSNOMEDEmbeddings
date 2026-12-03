import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score

# The control scripts are in a subfolder of src, so src is added to the path to import python_libraries
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from python_libraries.probing.config import ENCODERS
from python_libraries.probing.tasks import get_embeddings, load_approach_models
from python_libraries.snomed import Snomed

# Quantitative analysis of the separation between semantic types in the embedding spaces, which complements the
# PCA visualizations. For each approach, the following measures are computed in the original embedding space
# (without PCA), over the concepts of the semantic types shown in the PCA figures:
# 1. Silhouette score, using cosine distance, on random samples of concepts, averaged over several repetitions.
# 2. Mean cosine distance between concepts of the same semantic type, averaged over the semantic types.
# 3. Mean cosine distance between concepts of different semantic types, averaged over the pairs of semantic types.
# 4. Separation ratio, i.e., the between-semantic type distance divided by the within-semantic type distance, where
#    a value of 1 indicates no separation.
#
# Cosine distance is used because it does not depend on the norm of the embeddings. The within and between
# distances are computed exactly over all the concepts, as for unit vectors the mean pairwise cosine similarity can
# be obtained from the sum of the vectors.
#
# Usage:
#   python src/control_scripts/embedding_space_separation.py --encoders <approaches> [--sample_size N] [--repetitions N] [--results_path <folder>]
# Example:
#   python src/control_scripts/embedding_space_separation.py --encoders random mimic_10 mimic_100 base_st fine_tuned_st gnn_sim

# Paths to SNOMED CT
CONCEPTS_PATH = "snomed_data/conceptInternational_20240101.txt"
RELATIONS_PATH = "snomed_data/relationshipInternational_20240101.txt"
DESCRIPTIONS_PATH = "snomed_data/descriptionInternational_20240101.txt"

# Semantic types shown in the PCA figures
SEMANTIC_TYPES = ['disorder', 'finding', 'observable entity', 'morphologic abnormality', 'procedure',
                  'body structure', 'qualifier value', 'person', 'substance']

SEED = 1234

def within_between_distances(X : np.ndarray, labels : np.ndarray) -> tuple[float, float]:
    '''Function to calculate the mean cosine distance between concepts of the same semantic type and between
    concepts of different semantic types.

    Parameters:
        X (ndarray):
            L2-normalized embeddings, one row per concept.
        labels (ndarray):
            Semantic type of each concept.

    Returns:
        A tuple with the mean within-semantic type distance, averaged over the semantic types, and the mean
        between-semantic type distance, averaged over the pairs of semantic types.
    '''
    semantic_types = [semantic_type for semantic_type in SEMANTIC_TYPES if (labels == semantic_type).sum() > 1]
    sums = {semantic_type : X[labels == semantic_type].sum(axis=0) for semantic_type in semantic_types}
    sizes = {semantic_type : int((labels == semantic_type).sum()) for semantic_type in semantic_types}

    # Mean pairwise cosine similarity within each semantic type, excluding the pairs of a concept with itself
    within = [1 - (sums[semantic_type] @ sums[semantic_type] - sizes[semantic_type]) / (sizes[semantic_type] * (sizes[semantic_type] - 1))
              for semantic_type in semantic_types]

    # Mean pairwise cosine similarity between each pair of semantic types
    between = [1 - (sums[type_a] @ sums[type_b]) / (sizes[type_a] * sizes[type_b])
               for i, type_a in enumerate(semantic_types) for type_b in semantic_types[i + 1:]]

    return float(np.mean(within)), float(np.mean(between))


# Read the arguments
parser = argparse.ArgumentParser(description='Separation between semantic types in the embedding spaces.')
parser.add_argument('--encoders', nargs='+', required=True, choices=ENCODERS.keys(), help='Embedding approaches to evaluate.')
parser.add_argument('--sample_size', type=int, default=20000, help='Number of concepts sampled to compute the silhouette score.')
parser.add_argument('--repetitions', type=int, default=5, help='Number of samples over which the silhouette score is averaged.')
parser.add_argument('--results_path', default='results/', help='Folder where the results are stored.')
args = parser.parse_args()

os.makedirs(args.results_path, exist_ok=True)

# Load SNOMED CT
snomed = Snomed(CONCEPTS_PATH, RELATIONS_PATH, DESCRIPTIONS_PATH)

# Same concepts as in the PCA figures
concept_ids = []
labels = []
for sct_id in snomed.get_sct_concepts(metadata=False):
    semantic_type = snomed.get_semantic_type(int(sct_id))
    if semantic_type in SEMANTIC_TYPES:
        concept_ids.append(sct_id)
        labels.append(semantic_type)
labels = np.array(labels)

print('Concepts:', len(concept_ids), flush=True)

results = []
for encoder in args.encoders:
    print('Encoder:', encoder, flush=True)
    encoder_config = ENCODERS[encoder]

    # Only the concept embeddings are needed, so the model of the relationships is not loaded
    approach_models = load_approach_models({'concepts' : encoder_config['concepts'], 'relations' : encoder_config['concepts']})
    X = np.array(get_embeddings(approach_models, concept_ids, snomed), dtype=np.float32)

    # The embeddings are L2-normalized, so that the dot product is the cosine similarity
    X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)

    within, between = within_between_distances(X, labels)

    silhouettes = [silhouette_score(X, labels, metric='cosine', sample_size=args.sample_size, random_state=SEED + repetition)
                   for repetition in range(args.repetitions)]

    results.append({'Approach' : encoder_config['log_name'], 'Silhouette' : round(float(np.mean(silhouettes)), 4),
                    'Silhouette std' : round(float(np.std(silhouettes)), 4), 'Within' : round(within, 4),
                    'Between' : round(between, 4), 'Separation ratio' : round(between / within, 4)})
    print('  ' + str(results[-1]), flush=True)

    del X

results = pd.DataFrame(results)

print()
print(results.to_string(index=False))

results.to_csv(args.results_path + 'embedding_space_separation_results.csv', sep=';', index=False)
