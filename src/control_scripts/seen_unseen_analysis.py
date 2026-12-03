import argparse
import glob
import os
import sys

# The control scripts are in a subfolder of src, so src is added to the path to import python_libraries
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import numpy as np
import pandas as pd

from python_libraries.probing.tasks import CLASSIFICATION_TASKS, RETRIEVAL_TASKS, load_dataset

# Analysis of the test predictions of the probes, separating the test samples whose object appears in the
# training data from those whose object does not. It assesses whether the performance of each approach depends
# on having seen the object during the training of the probe, as is the case for the frequency control.
#
# The key used to decide whether a test sample has been seen is the same as in the frequency control:
# 1. Binary tasks (is child of, is there relation, is triple correct): the object, or the pair of relationship
#    and object for is triple correct.
# 2. Retrieval tasks (relation prediction, object prediction): the object.
#
# The predictions are those saved by the probing scripts with --save_predictions, one file per approach, task
# and iteration. The results are averaged over the available iterations. The training data includes the training
# and development partitions, as in the probing scripts.
#
# Usage:
#   python src/control_scripts/seen_unseen_analysis.py [--predictions_path <folder>] [--results_path <folder>]

# Columns that form the key of each sample in each task
TASKS_KEYS = {
    'is_child_of' : ['object_id'],
    'is_there_relation' : ['object_id'],
    'is_triple_correct' : ['relation_id', 'object_id'],
    'relation_prediction' : ['object_id'],
    'object_prediction' : ['object_id']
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


def evaluate_task(task_name : str, predictions_path : str) -> list[dict]:
    '''Function to evaluate the predictions of every approach on a task, separately for the test samples
    whose key appears in the training data and for those whose key does not.

    Parameters:
        task_name (str):
            Name of the task, as in TASKS_KEYS.
        predictions_path (str):
            Folder where the predictions are stored.

    Returns:
        A list with one dictionary per approach, containing the proportion of test samples whose key appears
        in the training data, and the accuracy (or Hits@1, for the retrieval tasks) for the test samples with
        seen and unseen keys, and overall.
    '''
    retrieval = task_name in RETRIEVAL_TASKS
    task = RETRIEVAL_TASKS[task_name] if retrieval else CLASSIFICATION_TASKS[task_name]
    dataset_train, dataset_test = load_dataset(task)

    # Name of the task in the predictions files, and columns with the true and predicted values
    file_task_name = task['log_name'] if retrieval else task['target']
    true_column = task['target']
    prediction_column = 'prediction_1' if retrieval else 'prediction'

    # Test samples whose key appears in the training data
    train_keys = set(get_keys(dataset_train, TASKS_KEYS[task_name]))
    seen = np.array([key in train_keys for key in get_keys(dataset_test, TASKS_KEYS[task_name])])

    # The approaches are those with predictions for this task
    files = sorted(glob.glob(predictions_path + '*_Task_' + file_task_name + '_iteration_*.csv'))
    approaches = sorted({os.path.basename(file).split('_Task_')[0] for file in files})

    results = []
    for approach in approaches:
        iterations_results = []
        for file in sorted(glob.glob(predictions_path + approach + '_Task_' + file_task_name + '_iteration_*.csv')):
            predictions = pd.read_csv(file, sep=';')

            # The predictions must follow the order of the test dataset
            if len(predictions) != len(dataset_test) or (predictions['subject_id'].to_numpy() != dataset_test['subject_id'].to_numpy()).any():
                raise ValueError('The predictions in ' + file + ' do not match the test dataset.')

            correct = (predictions[prediction_column] == predictions[true_column]).to_numpy()
            iterations_results.append([correct[seen].mean(), correct[~seen].mean(), correct.mean()])

        accuracy_seen, accuracy_unseen, accuracy = np.mean(iterations_results, axis=0)
        results.append({'Approach' : approach, 'Task' : task_name, 'Iterations' : len(iterations_results),
                        'Seen keys' : percentage(seen.mean()), 'Accuracy seen' : percentage(accuracy_seen),
                        'Accuracy unseen' : percentage(accuracy_unseen), 'Accuracy' : percentage(accuracy)})

    return results


# Read the arguments
parser = argparse.ArgumentParser(description='Analysis of the test predictions for seen and unseen objects.')
parser.add_argument('--predictions_path', default='predictions/', help='Folder where the predictions are stored.')
parser.add_argument('--results_path', default='results/', help='Folder where the results are stored.')
args = parser.parse_args()

os.makedirs(args.results_path, exist_ok=True)

results = pd.DataFrame([result for task_name in TASKS_KEYS for result in evaluate_task(task_name, args.predictions_path)])

print(results.to_string(index=False))

results.to_csv(args.results_path + 'seen_unseen_results.csv', sep=';', index=False)
