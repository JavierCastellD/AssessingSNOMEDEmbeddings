import argparse
import os
import sys

# The control scripts are in a subfolder of src, so src is added to the path to import python_libraries
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import numpy as np
import pandas as pd

from python_libraries.probing.config import ENCODERS
from python_libraries.probing.tasks import CLASSIFICATION_TASKS, RETRIEVAL_TASKS, get_embeddings, load_approach_models, load_dataset
from python_libraries.snomed import Snomed

# Analysis of how linearly the frequency of each concept as an object can be decoded from its embedding. A linear
# probe on concatenated embeddings scores each concept separately, so on the tasks that involve several concepts it
# can only exploit properties of each concept, such as how often it is the object of a relationship. This script
# measures, for each approach, how much of that frequency can be predicted from the embeddings with a linear model.
#
# Two frequencies are computed for every concept, using the positive samples of the training data (training and
# development partitions, as in the probing scripts):
# 1. Is child of: number of training samples in which the concept is the parent, i.e., its number of children.
# 2. Relation prediction: number of training samples in which the concept is the object of a non is-a relationship.
#
# The concepts are those of the semantic type dataset, using the same concept-level split as the probing experiments:
# the regression is fitted on the training concepts (training and development partitions) and evaluated on the test
# concepts. The embeddings are standardized with the statistics of the training concepts, and a ridge regression is
# fitted to predict log(1 + frequency). The R2 on the test concepts is reported. As the split is fixed and the ridge
# regression is deterministic, a single run is needed for each approach.
#
# Usage:
#   python src/control_scripts/object_frequency_regression.py --encoders <approaches> [--alpha A] [--results_path <folder>]
# Example:
#   python src/control_scripts/object_frequency_regression.py --encoders random fine_tuned_st gnn_sim llama

# Paths to SNOMED CT
CONCEPTS_PATH = "snomed_data/conceptInternational_20240101.txt"
RELATIONS_PATH = "snomed_data/relationshipInternational_20240101.txt"
DESCRIPTIONS_PATH = "snomed_data/descriptionInternational_20240101.txt"

# Label of the correct samples in the binary tasks
POSITIVE_LABEL = 'YES'

def get_frequencies() -> dict:
    '''Function to count how often each concept is the object of a positive training sample.

    Returns:
        A dictionary with the name of each frequency as key, and a Series with the count of each concept as value.
    '''
    is_child_of = CLASSIFICATION_TASKS['is_child_of']
    dataset_train, _ = load_dataset(is_child_of)
    parents = dataset_train.loc[dataset_train[is_child_of['target']] == POSITIVE_LABEL, 'object_id']

    dataset_train, _ = load_dataset(RETRIEVAL_TASKS['relation_prediction'])
    objects = dataset_train['object_id']

    return {'Is child of' : parents.value_counts(), 'Relation prediction' : objects.value_counts()}


def ridge_r2(X : np.ndarray, y : np.ndarray, train : np.ndarray, test : np.ndarray, alpha : float, chunk_size : int = 10000) -> float:
    '''Function to fit a ridge regression on the training rows and compute its R2 on the test rows. The embeddings
    are standardized with the statistics of the training rows, and every computation is done in chunks of rows,
    using float64, so that no copies of X are kept in memory.

    Parameters:
        X (ndarray):
            Embeddings, one row per concept.
        y (ndarray):
            Target value of each concept.
        train (ndarray):
            Indexes of the training rows.
        test (ndarray):
            Indexes of the test rows.
        alpha (float):
            Strength of the L2 regularization.
        chunk_size (int):
            Number of rows processed at the same time.

    Returns:
        The R2 on the test rows.
    '''
    # Mean and standard deviation of each dimension on the training rows
    total = np.zeros(X.shape[1], dtype=np.float64)
    total_squares = np.zeros(X.shape[1], dtype=np.float64)
    for start in range(0, len(train), chunk_size):
        chunk = X[train[start:start + chunk_size]].astype(np.float64)
        total += chunk.sum(axis=0)
        total_squares += (chunk ** 2).sum(axis=0)
    mean = total / len(train)
    std = np.sqrt(np.maximum(total_squares / len(train) - mean ** 2, 0))

    # Dimensions without variance are only centred
    std[std < 1e-8] = 1.0

    # The intercept is the mean of the training targets, as the standardized inputs have zero mean
    intercept = y[train].mean()

    # Normal equations of the ridge regression
    XtX = np.zeros((X.shape[1], X.shape[1]), dtype=np.float64)
    Xty = np.zeros(X.shape[1], dtype=np.float64)
    for start in range(0, len(train), chunk_size):
        rows = train[start:start + chunk_size]
        chunk = (X[rows].astype(np.float64) - mean) / std
        XtX += chunk.T @ chunk
        Xty += chunk.T @ (y[rows] - intercept)

    weights = np.linalg.solve(XtX + alpha * np.eye(X.shape[1]), Xty)

    predictions = np.concatenate([((X[test[start:start + chunk_size]].astype(np.float64) - mean) / std) @ weights
                                  for start in range(0, len(test), chunk_size)]) + intercept

    residual = ((y[test] - predictions) ** 2).sum()
    total = ((y[test] - y[test].mean()) ** 2).sum()
    return 1 - residual / total


# Read the arguments
parser = argparse.ArgumentParser(description='Linear decodability of the frequency of the concepts as objects.')
parser.add_argument('--encoders', nargs='+', required=True, choices=ENCODERS.keys(), help='Embedding approaches to evaluate.')
parser.add_argument('--alpha', type=float, default=1.0, help='Strength of the L2 regularization of the ridge regression.')
parser.add_argument('--results_path', default='results/', help='Folder where the results are stored.')
args = parser.parse_args()

os.makedirs(args.results_path, exist_ok=True)

# Load SNOMED CT
snomed = Snomed(CONCEPTS_PATH, RELATIONS_PATH, DESCRIPTIONS_PATH)

# Concepts of the training and test partitions, which are disjoint for semantic type
dataset_train, dataset_test = load_dataset(CLASSIFICATION_TASKS['semantic_type'])
train_ids = list(dataset_train['concept_id'].unique())
test_ids = list(dataset_test['concept_id'].unique())
concept_ids = train_ids + test_ids

train = np.arange(len(train_ids))
test = np.arange(len(train_ids), len(concept_ids))
print(len(train_ids), 'training concepts and', len(test_ids), 'test concepts', flush=True)

# Frequencies of the concepts as objects in the training data

frequencies = get_frequencies()
targets = {name : np.log1p(counts.reindex(concept_ids, fill_value=0).to_numpy(dtype=np.float64)) for name, counts in frequencies.items()}

for name, counts in frequencies.items():
    print(name + ':', str(int((counts.reindex(concept_ids, fill_value=0) > 0).sum())), 'of', len(concept_ids), 'concepts appear as objects', flush=True)

results = []
for encoder in args.encoders:
    print('Encoder:', encoder, flush=True)
    encoder_config = ENCODERS[encoder]
    # Only the concept embeddings are needed, so the model of the relationships is not loaded
    approach_models = load_approach_models({'concepts' : encoder_config['concepts'], 'relations' : encoder_config['concepts']})

    embeddings = np.array(get_embeddings(approach_models, concept_ids, snomed), dtype=np.float32)

    for name, y in targets.items():
        r2 = ridge_r2(embeddings, y, train, test, args.alpha)
        results.append({'Approach' : encoder_config['log_name'], 'Frequency' : name, 'R2' : round(float(r2), 4)})
        print('  ' + name + ': R2 =', results[-1]['R2'], flush=True)

    del embeddings

results = pd.DataFrame(results)

print()
print(results.to_string(index=False))

results.to_csv(args.results_path + 'object_frequency_regression_results.csv', sep=';', index=False)
