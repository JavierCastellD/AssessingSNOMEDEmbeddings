import argparse
import math
import os
import random
import sys

import pandas as pd

# The control scripts are in a subfolder of src, so src is added to the path to import python_libraries
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from python_libraries.snomed import IS_A_ID, Snomed

# Comparison of the similarity values used to fine-tune the sentence transformer and to train the GNN (1 for
# synonyms, 0.75 for parent-child pairs, 0.5 for concepts linked by other relationships, and 0 for unrelated
# concepts) with Lin similarity, an established ontology-based similarity measure.
#
# Lin similarity is computed over the is a hierarchy of SNOMED CT, using intrinsic information content, so no
# external corpus is needed:
#   IC(c)     = 1 - log(descendants(c) + 1) / log(N)
#   Lin(a, b) = 2 * IC(MICA(a, b)) / (IC(a) + IC(b))
# where MICA is the most informative common ancestor of both concepts (a concept counts as its own ancestor), and
# N is the number of SNOMED CT concepts.
#
# The pairs are generated as in the fine-tuning script, for a random sample of training concepts. Synonym pairs
# are two descriptions of the same concept, so their Lin similarity is 1 by definition. They are not computed, but
# one synonym pair per sampled concept is added when computing the correlation that includes them.
#
# Usage:
#   python src/control_scripts/lin_similarity.py [--n_subjects N] [--n_negative_samples N] [--seed S] [--results_path <folder>]

# Paths to SNOMED CT and to the training concepts
CONCEPTS_PATH = "snomed_data/conceptInternational_20240101.txt"
RELATIONS_PATH = "snomed_data/relationshipInternational_20240101.txt"
DESCRIPTIONS_PATH = "snomed_data/descriptionInternational_20240101.txt"
TRAIN_CONCEPTS_PATH = 'datasets/train_concepts.txt'

def get_ancestors(sct_id : int, snomed : Snomed, ancestors_cache : dict) -> frozenset:
    '''Function to obtain the ancestors of a concept over the is a hierarchy, including the concept itself. The
    ancestors of every concept visited are stored in a cache, so that each of them is only computed once.

    Parameters:
        sct_id (int):
            Identifier of a concept in SNOMED CT.
        snomed (Snomed):
            SNOMED CT.
        ancestors_cache (dict):
            Ancestors of the concepts already visited.

    Returns:
        A frozenset with the identifiers of the ancestors of the concept.
    '''
    if sct_id not in ancestors_cache:
        ancestors = {sct_id}
        for rel_id, parent_id in snomed.get_related_concepts(sct_id):
            if rel_id == IS_A_ID and parent_id != sct_id:
                ancestors |= get_ancestors(parent_id, snomed, ancestors_cache)
        ancestors_cache[sct_id] = frozenset(ancestors)
    return ancestors_cache[sct_id]


def lin_similarity(concept_a : int, concept_b : int, information_content : dict, snomed : Snomed, ancestors_cache : dict) -> float:
    '''Function to calculate the Lin similarity between two concepts.

    Parameters:
        concept_a (int):
            Identifier of the first concept.
        concept_b (int):
            Identifier of the second concept.
        information_content (dict):
            Intrinsic information content of each concept.
        snomed (Snomed):
            SNOMED CT.
        ancestors_cache (dict):
            Ancestors of the concepts already visited.

    Returns:
        The Lin similarity between both concepts, or None if any of them has no information content.
    '''
    if concept_a not in information_content or concept_b not in information_content:
        return None

    common_ancestors = get_ancestors(concept_a, snomed, ancestors_cache) & get_ancestors(concept_b, snomed, ancestors_cache)
    mica_information_content = max((information_content.get(ancestor, 0.0) for ancestor in common_ancestors), default=0.0)

    denominator = information_content[concept_a] + information_content[concept_b]
    return 2 * mica_information_content / denominator if denominator > 0 else 0.0


# Read the arguments
parser = argparse.ArgumentParser(description='Comparison of the similarity values used in this work with Lin similarity.')
parser.add_argument('--n_subjects', type=int, default=100000, help='Number of training concepts sampled to generate the pairs.')
parser.add_argument('--n_negative_samples', type=int, default=3, help='Number of unrelated concepts per sampled concept, as in the fine-tuning.')
parser.add_argument('--seed', type=int, default=1234, help='Seed of the random sampling.')
parser.add_argument('--results_path', default='results/', help='Folder where the results are stored.')
args = parser.parse_args()

os.makedirs(args.results_path, exist_ok=True)
random.seed(args.seed)

# The ancestors are obtained recursively, so the recursion limit is increased for deep hierarchies
sys.setrecursionlimit(10000)

# Load SNOMED CT and the training concepts
snomed = Snomed(CONCEPTS_PATH, RELATIONS_PATH, DESCRIPTIONS_PATH)

with open(TRAIN_CONCEPTS_PATH, 'r') as file:
    train_concepts = [int(line) for line in file.readlines()]

concepts = list(snomed.get_sct_concepts(metadata=False))

# Intrinsic information content of each concept, from its number of descendants
print('Computing ancestors...', flush=True)
ancestors_cache = {}
descendant_counts = {sct_id : 0 for sct_id in concepts}
for sct_id in concepts:
    for ancestor in get_ancestors(sct_id, snomed, ancestors_cache):
        if ancestor != sct_id and ancestor in descendant_counts:
            descendant_counts[ancestor] += 1

log_n = math.log(len(concepts))
information_content = {sct_id : 1 - math.log(descendant_counts[sct_id] + 1) / log_n for sct_id in concepts}

# Generate the pairs as in the fine-tuning script, for a sample of training concepts
print('Computing Lin similarity...', flush=True)
rows = []
sampled_subjects = random.sample(train_concepts, min(args.n_subjects, len(train_concepts)))
for subject_id in sampled_subjects:
    related_ids = []
    for rel_id, object_id in snomed.get_related_concepts(subject_id):
        rows.append({'Group' : 'Parent-child' if rel_id == IS_A_ID else 'Other relationships',
                     'Value' : 0.75 if rel_id == IS_A_ID else 0.5,
                     'Lin' : lin_similarity(subject_id, object_id, information_content, snomed, ancestors_cache)})
        related_ids.append(object_id)

    for i in range(args.n_negative_samples):
        negative_id = random.choice(train_concepts)
        while negative_id in related_ids:
            negative_id = random.choice(train_concepts)
        rows.append({'Group' : 'Unrelated', 'Value' : 0.0,
                     'Lin' : lin_similarity(subject_id, negative_id, information_content, snomed, ancestors_cache)})

pairs = pd.DataFrame(rows).dropna()

summary = (pairs.groupby(['Group', 'Value'])['Lin']
                .agg(['count', 'mean', 'median', 'std'])
                .round(4)
                .sort_index(level='Value', ascending=False))

# Synonyms have a Lin similarity of 1 by definition, and one pair per sampled concept is added for the correlation
synonyms = pd.DataFrame({'Value' : [1.0] * len(sampled_subjects), 'Lin' : [1.0] * len(sampled_subjects)})
pairs_with_synonyms = pd.concat([pairs[['Value', 'Lin']], synonyms])

spearman_without = pairs['Value'].corr(pairs['Lin'], method='spearman')
spearman_with = pairs_with_synonyms['Value'].corr(pairs_with_synonyms['Lin'], method='spearman')

print(summary.to_string())
print()
print('Spearman correlation (without synonyms): ' + str(round(spearman_without, 4)))
print('Spearman correlation (with synonyms): ' + str(round(spearman_with, 4)))

summary.to_csv(args.results_path + 'lin_similarity_results.csv', sep=';')
with open(args.results_path + 'lin_similarity_correlation.csv', 'w') as file:
    file.write('Spearman without synonyms;Spearman with synonyms\n')
    file.write(str(round(spearman_without, 4)) + ';' + str(round(spearman_with, 4)) + '\n')
