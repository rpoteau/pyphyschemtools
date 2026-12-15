############################################################
#          Machine Learning
############################################################
from .visualID_Eng import fg, bg, hl
from .core import centerTitle, centertxt
import numpy as np

def y2c(mc2i, y, num_classes=None):
    """
    One-hot-encodes a pandas Series of categories, given a category-to-integer mapping.

    Args:
        mc2i (dict): Mapping from each category to an integer index, for
            instance ``{"cat": 0, "dog": 1}``. It must contain every
            category present in `y`.
        y (pandas.Series): Categorical labels to encode. It is copied,
            so the input is left unchanged.
        num_classes (int, optional): Number of columns of the result.
            Default None, which uses the largest index of `mc2i` plus
            one, so that the width does not depend on which categories
            happen to be present in `y`.

    Returns:
        numpy.ndarray: One-hot matrix of shape ``(len(y), num_classes)``.
    """
    from keras.utils import to_categorical

    if num_classes is None:
        num_classes = max(mc2i.values()) + 1
    y_array = y.to_numpy().copy()    # numpy copy, the input Series is untouched
    for x in range(len(y_array)):
        y_array[x] = mc2i[y_array[x]]
    return to_categorical(y_array.astype(int), num_classes=num_classes)

def categorizeY_2ohe(Ctot, y1, y2):
    """
    One-hot-encodes two pandas columns of categorical data.

    The categories are read from the reference column `Ctot`, so that
    both outputs use the same mapping and the same number of columns.

    Parameters
    ----------
    Ctot : pandas.Series
        Reference column, used to find all the unique categories.
    y1 : pandas.Series
        Column to encode, typically the train or test subset of `Ctot`.
    y2 : pandas.Series
        Second column to encode, typically the other subset of `Ctot`.

    Returns
    -------
    y1ohe : numpy.ndarray
        One-hot matrix of `y1`, of shape ``(len(y1), n_categories)``.
    y2ohe : numpy.ndarray
        One-hot matrix of `y2`, of shape ``(len(y2), n_categories)``.
    """

    uv = Ctot.unique()
    print(f"Catégories uniques : {uv}") 
    mapc2i = {}
    for x in range(len(uv)):
        mapc2i[uv[x]] = x
    print(f"Correspondance entre chaque catégorie unique et un entier : {mapc2i}")
    y1ohe = y2c(mapc2i,y1)
    y2ohe = y2c(mapc2i,y2)
    print(f"Structure (shape) des tableaux renvoyés par categorize1C_2ohe. y1 : {y1ohe.shape}, y2 : {y2ohe.shape}")
    del mapc2i, uv
    return y1ohe, y2ohe

def plotModel(model, model_id, MODELS_PATH=".", fig_extension="png", resolution=300,
              show_shapes=True, show_layer_names=True, show_layer_activations=True,
              display_width=10.0):
    """
    Saves a plot of a keras model to a given folder, creating it if needed,
    and displays it in the notebook.

    Args:
        model (keras.Model): The model to plot.
        model_id (str): Name of the model file, without an extension.
        MODELS_PATH (str or Path): Folder the figure is written to. Default ".".
        fig_extension (str): Image format. Default "png".
        resolution (int): Dpi of the saved file. Default 300.
        show_shapes (bool): Show the tensor shapes. Default True.
        show_layer_names (bool): Show the layer names. Default True.
        show_layer_activations (bool): Show the activations. Default True.
        display_width (float): Width of the inline preview, in inches. Default 10.

    Returns:
        pathlib.Path: The path of the file that was written.
    """
    import matplotlib.pyplot as plt
    from tensorflow.keras.utils import plot_model
    from pathlib import Path

    folder = Path(MODELS_PATH)                      # accepts a str as well as a Path
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{model_id}.{fig_extension}"

    plot_model(model, to_file=path, dpi=resolution, show_shapes=show_shapes,
               show_layer_names=show_layer_names,
               show_layer_activations=show_layer_activations)

    img = plt.imread(path)
    # the saved file is typically 3000+ px wide; squeezing it into the default
    # 6.4x4.8 in figure makes the labels unreadable, so size the figure to the
    # aspect ratio of the image
    height, width = img.shape[:2]
    fig, ax = plt.subplots(figsize=(display_width, display_width * height / width))
    ax.imshow(img)
    ax.axis("off")
    fig.tight_layout(pad=0)
    plt.show()
    return path

def saveModel(model, model_id, MODELS_PATH=".", model_extension="keras"):
    """
    Saves a Keras model to a given folder, creating it if needed.

    Args:
        model (keras.Model): The model to save.
        model_id (str): Name of the model file, without an extension.
        MODELS_PATH (str or Path): Folder the model is written to. Default ".".
        model_extension (str): File format/extension, passed straight to
            `model.save` (e.g. "keras", "h5"). Default "keras".

    Returns:
        pathlib.Path: The path the model was saved to.
    """
    from pathlib import Path

    folder = Path(MODELS_PATH)
    folder.mkdir(parents=True, exist_ok=True)  # the original notebook version didn't do this
    path = folder / f"{model_id}.{model_extension}"
    model.save(path)
    return path

def plotEpochs(history, metrics):
    """
    Plots Keras training curves: loss (train vs. validation) and, for each
    name in `metrics`, that metric (train vs. validation).

    Builds a DataFrame from `history.history` and plots `loss`/`val_loss`,
    then for each entry in `metrics`, plots it against its `val_` counterpart.
    Each curve's y-axis is auto-scaled from the last two thirds of training
    (skipping the early epochs, often much higher, which would otherwise
    dominate the scale and flatten the interesting part of the curve).

    Args:
        history (keras.callbacks.History): Return value of `model.fit(...)`.
        metrics (list[str]): Names of the metrics to plot in addition to the
            loss (e.g. ["accuracy"]); for each, both "`name`" and
            "val_`name`" must be keys of `history.history`.

    Returns:
        None. Displays one matplotlib figure per curve (loss, then each
        metric) as a side effect.
    """
    import matplotlib.pyplot as plt
    import pandas as pd
    import numpy as np

    df = pd.DataFrame(data=history.history)
    nEpoch = df.shape[0]

    plt.rcParams["figure.figsize"] = (8, 4)

    figLOSS = df.plot(y=["loss", "val_loss"], linestyle='-', marker='o', fontsize=14)
    figLOSS.set_xlabel('epoch', fontdict={'fontsize': 16})
    figLOSS.set_ylabel('loss', fontdict={'fontsize': 16})
    yMin = round(np.min(df[["loss", "val_loss"]].iloc[nEpoch // 3:nEpoch, :].to_numpy()) - 0.05, 1)
    yMax = round(np.max(df[["loss", "val_loss"]].iloc[nEpoch // 3:nEpoch, :].to_numpy()) + 0.05, 1)
    figLOSS.set_ylim([yMin, yMax])
    figLOSS.legend(loc='upper right', shadow=True, fontsize='x-large')
    plt.show()

    for metric in metrics:
        val_metric = "val_" + metric
        figM = df.plot(y=[metric, val_metric], linestyle='-', marker='o', fontsize=14)
        figM.set_xlabel('epoch', fontdict={'fontsize': 16})
        figM.set_ylabel(metric, fontdict={'fontsize': 16})
        yMin = round(np.min(df[[metric, val_metric]].iloc[nEpoch // 3:nEpoch, :].to_numpy()) - 0.05, 1)
        yMax = round(np.max(df[[metric, val_metric]].iloc[nEpoch // 3:nEpoch, :].to_numpy()) + 0.05, 1)
        figM.set_ylim([yMin, yMax])
        figM.legend(loc='lower right', shadow=True, fontsize='x-large')
        plt.show()

def normalizeImage(img, threshold=0.3):
    """
    Binarizes a model's reconstructed image by simple per-pixel thresholding:
    every pixel is rescaled by the image's own max, then snapped to 0 or 1
    depending on `threshold`.

    Args:
        img (np.ndarray): Model output to binarize (modified and returned).
        threshold (float): Pixels at or above this (post-rescaling) value
            become 1, the rest become 0. Default 0.3.

    Returns:
        np.ndarray: The binarized image (same object as `img`, mutated in place).
    """
    imgmax = np.max(img)
    img = img / imgmax
    img[img < threshold] = 0
    img[img >= threshold] = 1.0
    return img


def normalizeImage2(img, threshold=0.2):
    """
    Binarizes a sequence-of-one-hot-vectors model output row by row: each
    row (sequence position) gets at most a single pixel switched on, at the
    position of its maximum value, unless that row's maximum stays below
    `threshold` (in which case the whole row is left at 0 — e.g. for a
    position beyond the real, unpadded sequence length).

    Suited to outputs like the SMILES tokenizer's one-hot "pixel" matrices
    (see `tokenization` in cheminformatics.py), where each row must encode
    at most one token.

    Args:
        img (np.ndarray): Model output of shape (1, seq_len, vocab_size)
            (modified and returned).
        threshold (float): A row's own max (after rescaling by the image's
            global max) must reach this value for any pixel in that row to
            be switched on. Default 0.2.

    Returns:
        np.ndarray: The row-wise binarized image (same object as `img`,
        mutated in place). Also prints the input shape for a quick sanity
        check.
    """
    imgmax = np.max(img)
    img = img / imgmax
    print("shape = ", img.shape)
    for irow in range(img.shape[1]):
        row = img[0, irow, :]
        row2 = np.zeros_like(row)
        if np.max(row) >= threshold:
            row2[np.where(row == np.max(row))] = 1
        img[0, irow, :] = row2
    return img
