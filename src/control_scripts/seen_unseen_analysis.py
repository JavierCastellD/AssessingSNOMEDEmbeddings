import argparse
import glob
import os
import re
import sys

# The control scripts are in a subfolder of src, so src is added to the path to import python_libraries
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import nltk
import numpy as np
import pandas as pd
from nltk.corpus import stopwords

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
# For the binary tasks, the recall of the positive class is also reported, as most of the test samples with unseen
# keys are negative, so a high accuracy can be obtained on them by always predicting the negative class.
#
# For object prediction, the Hits@1 on the unseen objects is also reported separately for those that share at least
# one word with their subject and for those that do not, to assess the contribution of lexical overlap. The words are
# those of the FSNs, in lowercase and excluding the English stopwords of NLTK.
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

# Label of the correct samples in the binary tasks
POSITIVE_LABEL = 'YES'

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


def get_prediction_files(file_task_name : str, predictions_path : str) -> dict:
    '''Function to obtain the files with the predictions of every approach on a task.

    Parameters:
        file_task_name (str):
            Name of the task in the predictions files.
        predictions_path (str):
            Folder where the predictions are stored.

    Returns:
        A dictionary with the name of each approach as key, and the list of its files, one per iteration, as value.
    '''
    files = {}
    for file in sorted(glob.glob(predictions_path + '*_Task_' + file_task_name + '_iteration_*.csv')):
        files.setdefault(os.path.basename(file).split('_Task_')[0], []).append(file)
    return files


def load_predictions(file : str, dataset_test : pd.DataFrame) -> pd.DataFrame:
    '''Function to load the predictions of an iteration, checking that they follow the order of the test dataset.

    Parameters:
        file (str):
            File with the predictions.
        dataset_test (DataFrame):
            Test dataset of the task.

    Returns:
        A DataFrame with the predictions.
    '''
    predictions = pd.read_csv(file, sep=';')
    if len(predictions) != len(dataset_test) or (predictions['subject_id'].to_numpy() != dataset_test['subject_id'].to_numpy()).any():
        raise ValueError('The predictions in ' + file + ' do not match the test dataset.')
    return predictions


def get_words(name : str, excluded_words : set) -> set:
    '''Function to obtain the distinct words of the name of a concept, in lowercase.

    Parameters:
        name (str):
            Name of the concept.
        excluded_words (set):
            Words that are not considered.

    Returns:
        A set with the words of the name.
    '''
    return set(re.findall('[a-z]+', str(name).lower())) - excluded_words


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
        seen and unseen keys, and overall. For the binary tasks, it also contains the recall of the positive class
        for the test samples with seen and unseen keys.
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

    # Positive test samples, only for the binary tasks
    positive = None if retrieval else (dataset_test[true_column] == POSITIVE_LABEL).to_numpy()

    results = []
    for approach, files in get_prediction_files(file_task_name, predictions_path).items():
        iterations_results = []
        for file in files:
            predictions = load_predictions(file, dataset_test)
            correct = (predictions[prediction_column] == predictions[true_column]).to_numpy()

            iteration_results = [correct[seen].mean(), correct[~seen].mean(), correct.mean()]
            if not retrieval:
                iteration_results += [correct[seen & positive].mean(), correct[~seen & positive].mean()]
            iterations_results.append(iteration_results)

        averages = np.mean(iterations_results, axis=0)
        result = {'Approach' : approach, 'Task' : task_name, 'Iterations' : len(iterations_results),
                  'Seen keys' : percentage(seen.mean()), 'Accuracy seen' : percentage(averages[0]),
                  'Accuracy unseen' : percentage(averages[1]), 'Accuracy' : percentage(averages[2])}
        if not retrieval:
            result['Recall seen'] = percentage(averages[3])
            result['Recall unseen'] = percentage(averages[4])
        results.append(result)

    return results


def evaluate_lexical_overlap(predictions_path : str) -> list[dict]:
    '''Function to evaluate the predictions of every approach on the object prediction task for the unseen objects,
    separately for those that share at least one word with their subject and for those that do not.

    Parameters:
        predictions_path (str):
            Folder where the predictions are stored.

    Returns:
        A list with one dictionary per approach, containing the proportion of unseen objects that share words with
        their subject, and the Hits@1 for the unseen objects that share words and for those that do not.
    '''
    task = RETRIEVAL_TASKS['object_prediction']
    dataset_train, dataset_test = load_dataset(task)

    unseen = ~dataset_test['object_id'].isin(set(dataset_train['object_id'])).to_numpy()

    # Test samples whose subject and object share at least one word
    excluded_words = set(stopwords.words('english'))
    overlap = np.array([len(get_words(subject, excluded_words) & get_words(object_name, excluded_words)) > 0
                        for subject, object_name in zip(dataset_test['subject_fsn'], dataset_test['object_fsn'])])

    results = []
    for approach, files in get_prediction_files(task['log_name'], predictions_path).items():
        iterations_results = []
        for file in files:
            predictions = load_predictions(file, dataset_test)
            correct = (predictions['prediction_1'] == predictions[task['target']]).to_numpy()
            iterations_results.append([correct[unseen & overlap].mean(), correct[unseen & ~overlap].mean()])

        hits_overlap, hits_no_overlap = np.mean(iterations_results, axis=0)
        results.append({'Approach' : approach, 'Iterations' : len(iterations_results), 'Unseen objects' : int(unseen.sum()),
                        'Share words' : percentage(overlap[unseen].mean()), 'Hits@1 share words' : percentage(hits_overlap),
                        'Hits@1 do not share words' : percentage(hits_no_overlap)})

    return results


# Read the arguments
parser = argparse.ArgumentParser(description='Analysis of the test predictions for seen and unseen objects.')
parser.add_argument('--predictions_path', default='predictions/', help='Folder where the predictions are stored.')
parser.add_argument('--results_path', default='results/', help='Folder where the results are stored.')
args = parser.parse_args()

os.makedirs(args.results_path, exist_ok=True)

# Download the stopwords, if they are not available yet
nltk.download('stopwords', quiet=True)

results = pd.DataFrame([result for task_name in TASKS_KEYS for result in evaluate_task(task_name, args.predictions_path)])
overlap_results = pd.DataFrame(evaluate_lexical_overlap(args.predictions_path))

print(results.to_string(index=False))
print()
print(overlap_results.to_string(index=False))

results.to_csv(args.results_path + 'seen_unseen_results.csv', sep=';', index=False)
overlap_results.to_csv(args.results_path + 'seen_unseen_lexical_overlap_results.csv', sep=';', index=False)
