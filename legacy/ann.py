import torch
import torch.nn as nn
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
import time
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, accuracy_score
from sklearn.metrics import mean_squared_error, mean_absolute_error
import seaborn as sns



class MyANN(nn.Module):
    def __init__(self, data_set:str, 
                 target:str,
                 hidden_layer_sizes: tuple[int, ...] = (100,), 
                 activation='relu',
                 loss='mse', 
                 optimizer='adam', 
                 batch_size=32,
                 epochs=1, 
                 monitor='val_loss', 
                 patience=1,
                 mode='auto', 
                 verbose=1):
        super().__init__()

        self.data = pd.read_csv(data_set)
        self.target_col = target
        self.features = self.data.drop(columns=[self.target_col])
        self.labels = self.data[self.target_col]

        try:
            self.labels.astype(float)
            if self.labels.nunique() <= 10 and self.labels.dtype == 'int':
                self.task = 'classification'
            else:
                self.task = 'regression'
        except ValueError:
            self.task = 'classification'

        if self.task == 'classification':
            self.label_encoder = LabelEncoder()
            self.labels = self.label_encoder.fit_transform(self.labels)
            self.classes_ = list(self.label_encoder.classes_)
            self.n_outputs_ = len(self.classes_)
        else:
            self.classes_ = None
            self.n_outputs_ = 1

        self.scaler = MinMaxScaler()
        self.features = self.scaler.fit_transform(self.features)

        self.features_ = list(self.data.drop(columns=[self.target_col]).columns)
        self.loss_name = loss
        self.optimizer_name = optimizer
        self.batch_size = batch_size
        self.epochs = epochs
        self.monitor = monitor
        self.patience = patience
        self.mode = mode
        self.verbose = verbose

        layers = []
        input_dim = self.features.shape[1]
        for size in hidden_layer_sizes:
            if size > 0:
                layers.append(nn.Linear(input_dim, size))
                layers.append(self.get_activation(activation))
                input_dim = size
            else:
                layers.append(nn.Dropout(p=-size))

        layers.append(nn.Linear(input_dim, self.n_outputs_))
        # output activation
        if self.task == 'classification' and loss != 'categorical_crossentropy':
            if self.n_outputs_ == 2:
                self.out_activation_ = 'sigmoid'
            else:
                self.out_activation_ = 'softmax'
        else:
            self.out_activation_ = 'identity'

        self.model = nn.Sequential(*layers)

        self.loss_ = None
        self.best_loss = None
        self.history = {'loss': [], 'val_loss': []}
        self.feature_columns = list(self.data.drop(columns=[self.target_col]).columns)

    def forward(self, x):
        x = self.model(x)
        self.act = self.get_activation(self.out_activation_)
        return self.act(x)
    
    def get_activation(self, name):
        if name == 'relu':
            return nn.ReLU()
        elif name == 'sigmoid':
            return nn.Sigmoid()
        elif name == 'tanh':
            return nn.Tanh()
        elif name == 'softmax':
            return nn.Softmax(dim=1)
        elif name == 'identity':
            return nn.Identity()
        else:
            raise ValueError(f"Unsupported activation: {name}")
    
    def compile(self):
        if self.loss_name == 'mse':
            self.criterion = nn.MSELoss()
        elif self.loss_name == 'binary_crossentropy':
            self.criterion = nn.BCEWithLogitsLoss()
        elif self.loss_name == 'categorical_crossentropy':
            self.criterion = nn.CrossEntropyLoss()
        else:
            raise ValueError(f"Unsupported loss: {self.loss_name}")

        if self.optimizer_name == 'adam':
            self.optimizer = torch.optim.Adam(self.parameters())
        elif self.optimizer_name == 'sgd':
            self.optimizer = torch.optim.SGD(self.parameters(), lr=0.01)
        elif self.optimizer_name == 'rmsprop':
            self.optimizer = torch.optim.RMSprop(self.parameters())
        else:
            raise ValueError(f"Unsupported optimizer: {self.optimizer_name}")

    def fit(self):
        """
        Train the model, record training/validation loss and accuracy with optional early stopping.
        """
        from sklearn.metrics import accuracy_score
        import copy

        # Convert features and labels to Tensors
        X = torch.FloatTensor(self.features)
        y = torch.FloatTensor(self.labels) if self.task == 'regression' else torch.LongTensor(self.labels)

        # Train/test split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=101)

        start_time = time.time()
        best_val_loss = float('inf')
        patience_counter = 0
        best_model_state = None

        for epoch in range(self.epochs):
            self.optimizer.zero_grad()
            y_pred = self.forward(X_train)

            # Use consistent loss calculation
            if self.task == 'regression':
                y_pred = y_pred.view(-1)
                y_train = y_train.view(-1)
                loss = self.criterion(y_pred, y_train)
            else:
                loss = self.criterion(y_pred, y_train)

            loss.backward()
            self.optimizer.step()

            self.history['loss'].append(loss.item())

            # Classification accuracy (optional)
            if self.task == 'classification':
                preds = torch.argmax(y_pred, axis=1)
                acc = accuracy_score(y_train.numpy(), preds.numpy())
                if 'accuracy' not in self.history:
                    self.history['accuracy'] = []
                self.history['accuracy'].append(acc)

            # Validation phase
            with torch.no_grad():
                y_val_pred = self.forward(X_test)

                if self.task == 'regression':
                    y_val_pred = y_val_pred.view(-1)
                    y_test = y_test.view(-1)
                    val_loss = self.criterion(y_val_pred, y_test)
                else:
                    val_loss = self.criterion(y_val_pred, y_test)

                if 'val_loss' not in self.history:
                    self.history['val_loss'] = []
                self.history['val_loss'].append(val_loss.item())

                if self.task == 'classification':
                    val_preds = torch.argmax(y_val_pred, axis=1)
                    val_acc = accuracy_score(y_test.numpy(), val_preds.numpy())
                    if 'val_accuracy' not in self.history:
                        self.history['val_accuracy'] = []
                    self.history['val_accuracy'].append(val_acc)

            # Logging every 10 epochs
            if self.verbose == 1 and (epoch + 1) % 10 == 0:
                log = f"Epoch {epoch+1}/{self.epochs} - Loss: {loss.item():.6f} - Val_Loss: {val_loss.item():.6f}"
                if self.task == 'classification':
                    log += f" - Acc: {acc:.4f} - Val_Acc: {val_acc:.4f}"
                print(log)

            # Early stopping logic
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                best_model_state = copy.deepcopy(self.state_dict())
            else:
                patience_counter += 1
                if patience_counter >= self.patience:
                    print("Early stopping triggered.")
                    if best_model_state is not None:
                        self.load_state_dict(best_model_state)
                    break

        self.loss_ = self.history['loss'][-1]
        self.best_loss = min(self.history['loss'])

        print(f"Training duration: {time.time() - start_time:.2f} seconds")

    def model_loss(self):
        """
        Return a Pandas DataFrame with loss metrics.
        If regression (e.g. MSE loss), skip accuracy columns.
        """
        is_regression = self.loss_name in ['mse', 'mae', 'rmse'] 

        # Base loss columns
        data = {
            'loss': self.history.get('loss', []),
            'val_loss': self.history.get('val_loss', [])
        }

        # Only add accuracy columns if it's classification
        if not is_regression:
            data['accuracy'] = self.history.get('accuracy', [])
            data['val_accuracy'] = self.history.get('val_accuracy', [])

        history_df = pd.DataFrame(data)
        return history_df

    def plot_model_loss(self):
        """
        Plot the training and validation loss over epochs.
        """          
        history = self.model_loss()
        plt.figure(figsize=(10, 6))
        plt.plot(range(1, len(history['loss'])+1), history['loss'], label='Training Loss')

        if 'val_loss' in history.columns:
            plt.plot(range(1, len(history['val_loss'])+1), history['val_loss'], label='Validation Loss')

        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training and Validation Loss')
        plt.legend()
        plt.grid(True)
        plt.show()

    def model_predict(self, input_row):
        # Step 1: Convert input_row to DataFrame
        if isinstance(input_row, dict):
            df = pd.DataFrame([input_row])
        elif isinstance(input_row, list):
            df = pd.DataFrame([input_row], columns=self.feature_columns)
        elif isinstance(input_row, pd.Series):
            df = pd.DataFrame([input_row])
        elif isinstance(input_row, pd.DataFrame):
            df = input_row.copy()
        else:
            raise ValueError("Input must be dict, list, Series, or DataFrame")

        # Step 2: Use the same scaler as training
        df_scaled = self.scaler.transform(df)

        # Step 3: Convert to tensor
        x = torch.tensor(df_scaled, dtype=torch.float32)

        # Step 4: Predict
        self.eval()
        with torch.no_grad():
            y_pred = self.forward(x)

        # Step 5: Return prediction
        if self.task == 'regression':
            return y_pred.item()
        elif self.task == 'classification':
            return torch.argmax(y_pred, dim=1).item()
        else:
            raise ValueError("Unknown task type")

    # For Classification cases Only
    def plot_model_accuracy(self):
        """
        Plot training and validation accuracy over epochs.
        Only applicable to classification tasks.
        """
        if self.task != 'classification':
            print("plot_model_accuracy() is only available for classification tasks.")
            return

        if 'accuracy' not in self.history or 'val_accuracy' not in self.history:
            print("Accuracy data not found. Ensure accuracy was recorded during training.")
            return

        plt.plot(self.history['accuracy'], label='Train Accuracy')
        plt.plot(self.history['val_accuracy'], label='Validation Accuracy')
        plt.title("Model Accuracy over Epochs")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.legend()
        plt.grid(True)
        plt.show()

    def print_classification_report(self):
        """
        Print classification report (precision, recall, f1-score, accuracy).
        Only applicable to classification tasks.
        """
        if self.task != 'classification':
            print("print_classification_report() is only available for classification tasks.")
            return

        # Recreate full dataset as tensor
        X = torch.FloatTensor(self.scaler.transform(self.data.drop(columns=[self.target_col])))
        y_true = self.labels  # already encoded as integers

        self.eval()
        with torch.no_grad():
            y_pred_logits = self.forward(X)
            y_pred = torch.argmax(y_pred_logits, dim=1).numpy()

        print("Classification Report:")
        print(classification_report(y_true, y_pred, target_names=self.classes_ if self.classes_ else None))

    # For regression cases only
    def plot_predictions_scatter(self):
        """
        Plot scatter of true values vs predicted values for regression task.
        """
        if self.task != 'regression':
            print("plot_predictions_scatter() is only available for regression tasks.")
            return

        X = torch.FloatTensor(self.scaler.transform(self.data.drop(columns=[self.target_col])))
        y_true = self.labels

        self.eval()
        with torch.no_grad():
            y_pred = self.forward(X).view(-1).numpy()

        plt.scatter(y_true, y_pred, alpha=0.6)
        plt.xlabel("True Values")
        plt.ylabel("Predicted Values")
        plt.title("True vs Predicted Values")
        plt.grid(True)
        plt.show()

    def rmse(self):
        """
        Compute root mean squared error for regression task.
        """
        if self.task != 'regression':
            print("rmse() is only available for regression tasks.")
            return

        X = torch.FloatTensor(self.scaler.transform(self.data.drop(columns=[self.target_col])))
        y_true = self.labels

        self.eval()
        with torch.no_grad():
            y_pred = self.forward(X).view(-1).numpy()

        return np.sqrt(mean_squared_error(y_true, y_pred))

    def mae(self):
        """
        Compute mean absolute error for regression task.
        """
        if self.task != 'regression':
            print("mae() is only available for regression tasks.")
            return

        X = torch.FloatTensor(self.scaler.transform(self.data.drop(columns=[self.target_col])))
        y_true = self.labels

        self.eval()
        with torch.no_grad():
            y_pred = self.forward(X).view(-1).numpy()

        return mean_absolute_error(y_true, y_pred)

    def plot_residual_error(self):
        """
        Plot the distribution of residuals (true - predicted).
        """
        if self.task != 'regression':
            print("plot_residual_error() is only available for regression tasks.")
            return

        X = torch.FloatTensor(self.scaler.transform(self.data.drop(columns=[self.target_col])))
        y_true = self.labels

        self.eval()
        with torch.no_grad():
            y_pred = self.forward(X).view(-1).numpy()

        residuals = y_true - y_pred

        sns.histplot(residuals, kde=True)
        plt.title("Residual Error Distribution")
        plt.xlabel("Residual (True - Predicted)")
        plt.ylabel("Frequency")
        plt.grid(True)
        plt.show()


    @staticmethod
    def save_original_keras_model(
        filename="keras_model.h5",
        input_dim=2,
        task="regression",
        output_classes=1
    ):
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import Dense
        from tensorflow.keras.losses import MeanSquaredError, CategoricalCrossentropy
        from tensorflow.keras.metrics import MeanAbsoluteError, CategoricalAccuracy

        model = Sequential()
        model.add(Dense(64, activation='relu', input_shape=(input_dim,)))
        model.add(Dense(32, activation='relu'))

        if task == "regression":
            model.add(Dense(1, activation='linear'))
            loss_fn = MeanSquaredError()
            metrics = [MeanAbsoluteError()]
        elif task == "classification":
            model.add(Dense(output_classes, activation='softmax'))
            loss_fn = CategoricalCrossentropy()
            metrics = [CategoricalAccuracy()]
        else:
            raise ValueError("Task must be 'regression' or 'classification'")

        model.compile(optimizer='adam', loss=loss_fn, metrics=metrics)
        model.save(filename)
        print(f"Keras model for {task} saved to {filename}")

    @staticmethod
    def load_original_keras_model(filename="keras_model.h5"):
        """
        Load a Keras model from .h5 file.
        """
        from tensorflow.keras.models import load_model  # ✅ add this line
        model = load_model(filename)
        print(f"Keras model loaded from {filename}")
        return model





