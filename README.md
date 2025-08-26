
## Project Title
**Building a Custom ANN Class (MyANN) for Classification Tasks**

## Project Description
This project focuses on manually creating a flexible, reusable Artificial Neural Network (ANN) class called **MyANN**, designed to handle classification and regression tasks. The motivation behind this project is to deepen the understanding of how neural networks function internally — from input feature processing to final output prediction.

By avoiding high-level frameworks like Keras and instead using lower-level PyTorch components, this exercise simulates how a developer would build the underlying logic of a typical ANN model.


## Files Included

- **myann.py**
  - Defines the `MyANN` class.
  - Includes dynamic network building based on hidden layers.
  - Supports multiple activation functions, optimizers, and loss functions.
  - Implements early stopping and training monitoring.

- **demo.ipynb**
  - Demonstrates the use of the `MyANN` class on the Iris dataset.
  - Handles training, evaluation, visualization of learning curves, and model persistence.

- **iris.csv**
  - Dataset used for training and evaluation.
  - A classical dataset with 3 classes (Setosa, Versicolour, Virginica).


## Why Iris Dataset?
The **Iris dataset** was chosen for this project because it is small, clean, and multi-class, which perfectly matches the project's goal to demonstrate:
- Multi-class classification capability.
- Visualization of loss and accuracy trends.
- Full evaluation using classification reports (precision, recall, F1-score).

Additionally, it trains quickly and showcases early stopping mechanisms effectively.


## Key Features of MyANN Class

- **Dynamic Layer Construction:** Supports any number of hidden layers and neurons.
- **Dropout Support:** Allows inclusion of dropout layers by setting negative values in hidden_layer_sizes.
- **Flexible Activation Functions:** `relu`, `sigmoid`, `tanh`, `softmax`.
- **Loss Functions:** `categorical_crossentropy`, `binary_crossentropy`, `mse`.
- **Optimizers:** `adam`, `sgd`, `rmsprop`.
- **Early Stopping:** Monitors validation loss with customizable patience and monitoring modes.
- **Model Saving and Loading:** Save models in .h5 format for future reuse.
- **Visualization:** Plot training loss and validation loss trends; plot accuracy curves.
- **Evaluation Metrics:** Generate detailed classification reports for classification tasks.


## Training Highlights
- Batch size and number of epochs are customizable.
- Verbosity settings allow adjusting training output detail.
- Early stopping ensures prevention of overfitting.


## Personal Reflections
Working on this project made me appreciate how deep learning frameworks simplify the internal processes. Writing everything manually — including dynamic layer linking, early stopping mechanisms, loss tracking, and optimizer configuration — gave me a stronger intuition for what happens "behind the scenes" during model training.

If I were to extend this project further, I would aim to implement learning rate scheduling and model checkpointing to make MyANN even more production-ready.


> **"True understanding comes not from using powerful tools, but from recreating them piece by piece."**


## How to Run
1. Make sure `myann.py`, `iris.csv`, and `demo.ipynb` are in the same directory.
2. Open `demo.ipynb` in VS Code or Jupyter Notebook.
3. Run the cells sequentially to train the model and visualize the results.

