import keras
import numpy as np
import tensorflow as tf

# Number of samples predicted at once, so that the whole input is not copied to the GPU
PREDICTION_CHUNK_SIZE = 65536

class BatchSequence(keras.utils.Sequence):
    """Class that provides the data to a keras model in batches. When a numpy array is given to fit or predict,
    keras copies the whole array to the GPU at once, which does not fit in memory for large embeddings. With this
    class, only one batch at a time is copied, while the data remains in the RAM.

    Attributes:
        X:
            Input data, as a numpy array.
        y:
            Target data, as a numpy array consistent with X.
        batch_size (int):
            Number of samples in each batch.
        shuffle (bool):
            Whether to shuffle the samples at the beginning of each epoch, as keras does with numpy arrays.
    """
    def __init__(self, X, y, batch_size : int, shuffle : bool = True):
        """
        Parameters:
            X:
                Input data, as a numpy array.
            y:
                Target data, as a numpy array consistent with X.
            batch_size (int):
                Number of samples in each batch.
            shuffle (bool):
                Whether to shuffle the samples at the beginning of each epoch.
        """
        super().__init__()
        self.X = X
        self.y = y
        self.batch_size = batch_size
        self.shuffle = shuffle

        # Order in which the samples are provided
        self.indices = np.arange(len(X))
        if self.shuffle:
            np.random.shuffle(self.indices)

    def __len__(self):
        return int(np.ceil(len(self.X) / self.batch_size))

    def __getitem__(self, index):
        batch_indices = self.indices[index * self.batch_size:(index + 1) * self.batch_size]
        return self.X[batch_indices], self.y[batch_indices]

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indices)

def predict_in_chunks(model : keras.Model, X) -> np.ndarray:
    """Method to obtain the predictions of a keras model in chunks, so that only one chunk at a time is
    copied to the GPU, instead of the whole input.

    Parameters:
        model (keras.Model):
            Model used for the prediction.
        X:
            Input data, as a numpy array.

    Returns:
        A numpy array with the predictions, in the same order as X.
    """
    predictions = [model.predict_on_batch(X[start:start + PREDICTION_CHUNK_SIZE])
                   for start in range(0, len(X), PREDICTION_CHUNK_SIZE)]
    return np.concatenate(predictions)


def normalize_L2(x : np.ndarray):
    """Method to normalize the rows of a matrix to unit L2 norm, in place, as faiss.normalize_L2 does.
    Rows with a norm of 0 are left unchanged.

    Parameters:
        x (np.ndarray):
            Matrix of float32 values, with one vector per row.
    """
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    np.divide(x, norms, out=x, where=norms > 0)

class TensorFlowIndex:
    """Class that represents an exact inner product index, with the same interface as the flat inner product
    index of faiss (add, search and ntotal), so that both can be used interchangeably. The search is performed
    with TensorFlow, so it runs on the GPU when one is available.

    Attributes:
        dimension (int):
            Size of the embeddings stored in the index.
        chunk_size (int):
            Number of queries compared at once with the embeddings of the index.
        log_every (int):
            Number of chunks between two progress messages during the search. If set to 0, no messages are shown.
        embeddings (tf.Tensor):
            Embeddings stored in the index, one per row.
    """
    def __init__(self, dimension : int, chunk_size : int = 1024, log_every : int = 100):
        """
        Parameters:
            dimension (int):
                Size of the embeddings stored in the index.
            chunk_size (int):
                Number of queries compared at once with the embeddings of the index.
            log_every (int):
                Number of chunks between two progress messages during the search. If set to 0, no messages are shown.
        """
        self.dimension = dimension
        self.chunk_size = chunk_size
        self.log_every = log_every
        self.embeddings = None

    @property
    def ntotal(self) -> int:
        """Number of embeddings stored in the index."""
        return 0 if self.embeddings is None else int(self.embeddings.shape[0])

    def add(self, x : np.ndarray):
        """Method to add embeddings to the index.

        Parameters:
            x (np.ndarray):
                Embeddings to add, one per row.
        """
        x = tf.constant(np.asarray(x, dtype=np.float32))
        self.embeddings = x if self.embeddings is None else tf.concat([self.embeddings, x], 0)

    def search(self, queries : np.ndarray, k : int) -> tuple[np.ndarray, np.ndarray]:
        """Method to find, for each query, the k embeddings of the index with the highest inner product.

        Parameters:
            queries (np.ndarray):
                Query embeddings, one per row.
            k (int):
                Number of results for each query.

        Returns:
            Two numpy arrays of shape (number of queries, k): the inner products and the positions in the
            index of the corresponding embeddings, ordered from highest to lowest inner product.
        """
        similarities = []
        positions = []
        for chunk_number, start in enumerate(range(0, len(queries), self.chunk_size)):
            # Show the progress of the search, as it can take a while for large indexes
            if self.log_every > 0 and chunk_number % self.log_every == 0:
                print('Similarity search:', start, '/', len(queries), 'queries', flush=True)

            chunk = tf.constant(np.asarray(queries[start:start + self.chunk_size], dtype=np.float32))
            scores = tf.matmul(chunk, self.embeddings, transpose_b=True)
            values, indices = tf.math.top_k(scores, k=min(k, self.ntotal))
            similarities.append(values.numpy())
            positions.append(indices.numpy())

        if self.log_every > 0:
            print('Similarity search:', len(queries), '/', len(queries), 'queries', flush=True)

        return np.concatenate(similarities), np.concatenate(positions).astype(np.int64)
