import matplotlib
import matplotlib.pyplot as plt

def plot_predictions(train_data, 
                    train_labels,
                    test_data, 
                    test_labels,
                    predictions = None):
    """
    Plots training data, test data and compares predictions
    """

    plt.figure(figsize=(10,7))

    # plot training data in blue
    plt.scatter(train_data, train_labels, c="b", s=4, label="training data")

    # plot test data in green
    plt.scatter(test_data, test_labels, c="g", s=4, label="testing data")

    # are there predictions?
    if predictions is not None:

        # plot predictions if they exist
        plt.scatter(test_data, predictions, c="r", s=4, label="predictions")

    # show the legend
    plt.legend(prop={"size":14})
    plt.show()