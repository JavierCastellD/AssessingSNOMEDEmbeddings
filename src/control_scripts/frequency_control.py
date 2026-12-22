import argparse
import os
import sys

# The control scripts are in a subfolder of src, so src is added to the path to import python_libraries
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from python_libraries.probing.tasks import CLASSIFICATION_TASKS, RETRIEVAL_TASKS, load_dataset

# Control experiment that uses no embeddings, only the frequency of the concepts in the training data. It
# assesses how much of the performance of the random embedding baseline can be obtained from this frequency,
# since a probe that receives a fixed random vector per concept can only use the identity of the concepts.
#
# The control is defined for the tasks that have an object:
# 1. Binary tasks (is child of, is there relation, is triple correct): the key of each sample is its object,
#    or the pair of relationship and object for is triple correct. A sample is classified as correct if its key
#    appears in more positive training samples than a threshold, selected as the one that maximises the accuracy
#    on the training data. Keys that do not appear in the training data are always classified as incorrect.
# 2. Relation prediction: the relationships are ranked by how often they occur with the object of the sample in
#    the training data. Ties are kept in the order in which the relationships first appear with that object in the
#    training data, and the relationships that never occur with the object are added after them, ranked by their
#    frequency in the whole training data (with ties in order of first appearance). For objects that do not appear
#    in the training data, the ranking is therefore based only on that overall frequency.
# 3. Object prediction: the objects are ranked by how often they occur with the relationship of the sample in the
#    training data. Objects that do not appear in the training data cannot be retrieved.
#
# For the binary tasks, the number of distinct objects of the positive training samples and the proportion of these
# samples covered by the most frequent objects are also reported, to assess how concentrated the objects are.
#
# The training data includes the training and development partitions, as in the probing scripts.
#
# Usage:
#   python src/control_scripts/frequency_control.py [--results_path <folder>]

# Label of the correct samples in the binary tasks
POSITIVE_LABEL = 'YES'

# Number of most frequent objects considered to measure how concentrated the objects of the positive samples are
N_TOP_OBJECTS = 200

# Columns that form the key of each sample in the binary tasks
BINARY_TASKS_KEYS = {
    'is_child_of' : ['object_id'],
    'is_there_relation' : ['object_id'],
    'is_triple_correct' : ['relation_id', 'object_id']
}

def percentage(value : float) -> float:
    '''Function to transform a proportion into a percentage with two decimals.'''
    return round(100 * value, 2)


def get_keys(dataset : pd.DataFrame, key_columns : list[str]) -> list:
    '''Function to obtain the key of each sample of a dataset.

    Parameters:
        dataset (DataFrame):
            Dataset of the task.
        key_columns (list):
            Columns that form the key.

    Returns:
        A list with the key of each sample, which is a value if there is only one column, or a tuple otherwise.
    '''
    if len(key_columns) == 1:
        return list(dataset[key_columns[0]])
    return list(zip(*[dataset[column] for column in key_columns]))


def binary_task(task_name : str) -> dict:
    '''Function to evaluate the frequency control on a binary classification task.

    Parameters:
        task_name (str):
            Name of the task, as in CLASSIFICATION_TASKS and BINARY_TASKS_KEYS.

    Returns:
        A dictionary with the threshold, the proportion of test samples whose key appears in the training data,
        and the accuracy for the test samples with seen and unseen keys, and overall. It also contains the number
        of distinct objects of the positive training samples, and the proportion of these samples whose object is
        one of the N_TOP_OBJECTS most frequent ones.
    '''
    task = CLASSIFICATION_TASKS[task_name]
    dataset_train, dataset_test = load_dataset(task)

    train_keys = get_keys(dataset_train, BINARY_TASKS_KEYS[task_name])
    test_keys = get_keys(dataset_test, BINARY_TASKS_KEYS[task_name])
    y_train = (dataset_train[task['target']] == POSITIVE_LABEL).to_numpy()
    y_test = (dataset_test[task['target']] == POSITIVE_LABEL).to_numpy()

    # Number of positive training samples of each key, and keys that appear in the training data
    positive_counts = Counter(key for key, label in zip(train_keys, y_train) if label)
    train_keys_set = set(train_keys)
    seen = np.array([key in train_keys_set for key in test_keys])

    # The threshold is the one that maximises the accuracy on the training data
    train_counts = np.array([positive_counts.get(key, 0) for key in train_keys])
    test_counts = np.array([positive_counts.get(key, 0) for key in test_keys])
    threshold = max(np.unique(np.concatenate([[0], train_counts])),
                    key=lambda t: ((train_counts > t) == y_train).mean())

    y_pred = test_counts > threshold
    correct = y_pred == y_test

    # Concentration of the objects of the positive training samples
    object_counts = dataset_train.loc[y_train, 'object_id'].value_counts()
    top_objects_share = object_counts.head(N_TOP_OBJECTS).sum() / object_counts.sum()

    return {'Task' : task_name, 'Threshold' : int(threshold), 'Seen keys' : percentage(seen.mean()),
            'Accuracy seen' : percentage(correct[seen].mean()), 'Accuracy unseen' : percentage(correct[~seen].mean()),
            'Accuracy' : percentage(correct.mean()), 'Distinct objects' : len(object_counts),
            'Positives top ' + str(N_TOP_OBJECTS) : percentage(top_objects_share)}


def hits(rankings : list[list], true_ids : list, k : int, mask : np.ndarray = None) -> float:
    '''Function to calculate the Hits@k of a list of rankings.

    Parameters:
        rankings (list):
            Ranked identifiers for each sample, from most to least likely.
        true_ids (list):
            Correct identifier of each sample.
        k (int):
            Number of positions considered.
        mask (ndarray):
            Boolean array that selects the samples considered. If None, all the samples are considered.

    Returns:
        The Hits@k as a percentage.
    '''
    correct = np.array([true_id in ranking[:k] for ranking, true_id in zip(rankings, true_ids)])
    if mask is not None:
        correct = correct[mask]
    return percentage(correct.mean())


def relation_prediction() -> dict:
    '''Function to evaluate the frequency control on the relation prediction task.

    Returns:
        A dictionary with the proportion of test samples whose object appears in the training data, the Hits@1
        for the test samples with seen and unseen objects, and the Hits@1 and Hits@5 overall.
    '''
    dataset_train, dataset_test = load_dataset(RETRIEVAL_TASKS['relation_prediction'])

    # Relationships ranked by their frequency in the whole training data
    global_ranking = [relation_id for relation_id, _ in Counter(dataset_train['relation_id']).most_common()]

    # Frequency of each relationship for each object
    relations_per_object = defaultdict(Counter)
    for object_id, relation_id in zip(dataset_train['object_id'], dataset_train['relation_id']):
        relations_per_object[object_id][relation_id] += 1

    rankings = []
    for object_id in dataset_test['object_id']:
        object_ranking = [relation_id for relation_id, _ in relations_per_object[object_id].most_common()] if object_id in relations_per_object else []
        rankings.append(object_ranking + [relation_id for relation_id in global_ranking if relation_id not in object_ranking])

    seen = dataset_test['object_id'].isin(relations_per_object.keys()).to_numpy()
    true_ids = list(dataset_test['relation_id'])

    return {'Task' : 'relation_prediction', 'Seen objects' : percentage(seen.mean()),
            'Hits@1 seen' : hits(rankings, true_ids, 1, seen), 'Hits@1 unseen' : hits(rankings, true_ids, 1, ~seen),
            'Hits@1' : hits(rankings, true_ids, 1), 'Hits@5' : hits(rankings, true_ids, 5)}


def object_prediction() -> dict:
    '''Function to evaluate the frequency control on the object prediction task.

    Returns:
        A dictionary with the proportion of test samples whose object appears in the training data, the Hits@1
        for the test samples with seen and unseen objects, and the Hits@1 and Hits@5 overall.
    '''
    dataset_train, dataset_test = load_dataset(RETRIEVAL_TASKS['object_prediction'])

    # Frequency of each object for each relationship
    objects_per_relation = defaultdict(Counter)
    for relation_id, object_id in zip(dataset_train['relation_id'], dataset_train['object_id']):
        objects_per_relation[relation_id][object_id] += 1

    # Only the 5 most frequent objects are needed to calculate the Hits@5
    top_objects = {relation_id : [object_id for object_id, _ in counts.most_common(5)] for relation_id, counts in objects_per_relation.items()}
    rankings = [top_objects.get(relation_id, []) for relation_id in dataset_test['relation_id']]

    seen = dataset_test['object_id'].isin(set(dataset_train['object_id'])).to_numpy()
    true_ids = list(dataset_test['object_id'])

    return {'Task' : 'object_prediction', 'Seen objects' : percentage(seen.mean()),
            'Hits@1 seen' : hits(rankings, true_ids, 1, seen), 'Hits@1 unseen' : hits(rankings, true_ids, 1, ~seen),
            'Hits@1' : hits(rankings, true_ids, 1), 'Hits@5' : hits(rankings, true_ids, 5)}


# Read the arguments
parser = argparse.ArgumentParser(description='Frequency control experiment, which uses no embeddings.')
parser.add_argument('--results_path', default='results/', help='Folder where the results are stored.')
args = parser.parse_args()

os.makedirs(args.results_path, exist_ok=True)

binary_results = pd.DataFrame([binary_task(task_name) for task_name in BINARY_TASKS_KEYS])
retrieval_results = pd.DataFrame([relation_prediction(), object_prediction()])

print(binary_results.to_string(index=False))
print()
print(retrieval_results.to_string(index=False))

binary_results.to_csv(args.results_path + 'frequency_control_binary_results.csv', sep=';', index=False)
retrieval_results.to_csv(args.results_path + 'frequency_control_retrieval_results.csv', sep=';', index=False)
