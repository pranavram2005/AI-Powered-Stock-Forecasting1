from django.shortcuts import render
from django.core.files.storage import FileSystemStorage
from django.conf import settings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Input, Dropout, Dense, LayerNormalization, MultiHeadAttention, Flatten
import base64
import io
import urllib
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, GRU
from sklearn.svm import SVR
from statsmodels.tsa.seasonal import seasonal_decompose
from sklearn.ensemble import IsolationForest


class CustomFileSystemStorage(FileSystemStorage):
    def get_available_name(self, name, max_length=None):
        self.delete(name)
        return name

def analyze_trend(df, window=30):
    df['Trend'] = df['Close'].rolling(window=window).mean()
    trend = f"The trend over the past {window} days is shown by the rolling mean."
    return trend, df['Trend']


def build_lstm_model(input_shape):
    model = Sequential()
    for _ in range(4):  # Stacking 4 LSTM layers
        model.add(LSTM(units=50, return_sequences=True, input_shape=input_shape))
        model.add(Dropout(rate=0.2))
    # CNN layers
    model.add(Conv1D(filters=64, kernel_size=3, activation='relu'))
    model.add(MaxPooling1D(pool_size=2))
    model.add(Conv1D(filters=64, kernel_size=3, activation='relu'))
    model.add(MaxPooling1D(pool_size=2))
    model.add(Flatten())
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mean_squared_error')
    model.summary()
    return model

def build_gru_model(input_shape):
    model = Sequential()
    model.add(GRU(50, return_sequences=True, input_shape=input_shape))
    model.add(Dropout(0.2))
    for _ in range(2):  # Stacking 2 more GRU layers
        model.add(GRU(50, return_sequences=True))
        model.add(Dropout(0.2))
    model.add(GRU(50))  # Final GRU layer
    model.add(Dropout(0.2))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mean_squared_error')
    model.summary()
    return model

def build_gru_only_model(input_shape):                        #Only GRU
    model = Sequential()
    model.add(GRU(50, return_sequences=True, input_shape=input_shape))
    model.add(Dropout(0.2))
    model.add(GRU(50))  # Final GRU layer
    model.add(Dropout(0.2))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mean_squared_error')
    model.summary()
    return model

def build_transformer_model(input_shape):
    class TransformerEncoder(tf.keras.layers.Layer):
        def __init__(self, embed_dim, num_heads, ff_dim, rate=0.1):
            super(TransformerEncoder, self).__init__()
            self.att = MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)
            self.ffn = tf.keras.Sequential(
                [Dense(ff_dim, activation="relu"), Dense(embed_dim)]
            )
            self.layernorm1 = LayerNormalization(epsilon=1e-6)
            self.layernorm2 = LayerNormalization(epsilon=1e-6)
            self.dropout1 = Dropout(rate)
            self.dropout2 = Dropout(rate)

        def call(self, inputs, training):
            attn_output = self.att(inputs, inputs)
            attn_output = self.dropout1(attn_output, training=training)
            out1 = self.layernorm1(inputs + attn_output)
            ffn_output = self.ffn(out1)
            ffn_output = self.dropout2(ffn_output, training=training)
            return self.layernorm2(out1 + ffn_output)

    def build_lstm_transformer_model(input_shape, embed_dim, num_heads, ff_dim):
        inputs = Input(shape=input_shape)
        lstm_out = LSTM(units=embed_dim, return_sequences=True)(inputs)
        lstm_out = Dropout(rate=0.2)(lstm_out)
        transformer = TransformerEncoder(embed_dim, num_heads, ff_dim)
        transformer_out = transformer(lstm_out, training=True)
        flat = Flatten()(transformer_out)
        outputs = Dense(1)(flat)
        model = Model(inputs=inputs, outputs=outputs)
        model.compile(optimizer='adam', loss='mean_squared_error')
        model.summary()
        return model

    model = build_lstm_transformer_model(input_shape=input_shape, embed_dim=64, num_heads=2, ff_dim=64)
    return model

def build_cnn_model(input_shape):
    model = Sequential()

# CNN layers
    model.add(Conv1D(filters=64, kernel_size=2, activation='relu', input_shape=input_shape))
    model.add(MaxPooling1D(pool_size=2))
    model.add(Dropout(rate=0.2))

    # Stacked LSTM layers
    model.add(LSTM(units=50, return_sequences=True))
    model.add(Dropout(rate=0.2))

    model.add(LSTM(units=50, return_sequences=True))
    model.add(Dropout(rate=0.2))

    model.add(LSTM(units=50, return_sequences=True))
    model.add(Dropout(rate=0.2))

    model.add(LSTM(units=50, return_sequences=False))
    model.add(Dropout(rate=0.2))

    # Dense output layer
    model.add(Dense(1))

    # Compile the model
    model.compile(loss='mean_squared_error', optimizer='adam')

    # Model summary
    model.summary()
    return model

def build_cnn_only_model(input_shape):                  #Only CNN
    model = Sequential()

# CNN layers
    model.add(Conv1D(filters=64, kernel_size=2, activation='relu', input_shape=input_shape))
    model.add(MaxPooling1D(pool_size=2))
    model.add(Dropout(rate=0.2))

    # Dense output layer
    model.add(Dense(1))

    # Compile the model
    model.compile(loss='mean_squared_error', optimizer='adam')

    # Model summary
    model.summary()
    return model


def build_stacked_cnn_model(input_shape):
    model = Sequential()

    # Stacked LSTM layers
    model.add(LSTM(units=50, return_sequences=True, input_shape=input_shape))
    model.add(Dropout(rate=0.2))

    model.add(LSTM(units=50, return_sequences=True))
    model.add(Dropout(rate=0.2))

    model.add(LSTM(units=50, return_sequences=True))
    model.add(Dropout(rate=0.2))

    model.add(LSTM(units=50, return_sequences=True))
    model.add(Dropout(rate=0.2))

    # CNN layers
    model.add(Conv1D(filters=64, kernel_size=3, activation='relu'))
    model.add(MaxPooling1D(pool_size=2))

    model.add(Conv1D(filters=64, kernel_size=3, activation='relu'))
    model.add(MaxPooling1D(pool_size=2))

    model.add(Flatten())

    # Dense layer for output
    model.add(Dense(1))

    # Compile the model
    model.compile(optimizer='adam', loss='mean_squared_error')

    # Model summary
    model.summary()
    return model


def preprocess_data(file_path):
    df = pd.read_csv(file_path)
    df['Date'] = pd.to_datetime(df['Date'], format='%d-%m-%Y', errors='coerce')
    df.set_index('Date', inplace=True)
    features = ["Close"]
    dataset = df[features].values
    print(df)
    return dataset, df

def create_train_valid_sets(dataset):
    train = dataset[2000:3800][::-1]
    valid = dataset[1500:2000][::-1]
    print(train)
    print(valid)
    return train, valid

def prepare_training_data(scaled_data, train):
    x_train, y_train = [], []
    for i in range(90, len(train)):
        x_train.append(scaled_data[i - 90:i, 0])
        y_train.append(scaled_data[i, 0])
    x_train = np.array(x_train).reshape(-1, 90, 1)
    return x_train, np.array(y_train)

def predict(model, inputs, scaler):
    inputs = inputs.reshape(-1, 1)
    inputs = scaler.transform(inputs)
    X_test = []
    for i in range(90, inputs.shape[0]):
        X_test.append(inputs[i - 90:i, 0])
    X_test = np.array(X_test).reshape(-1, 90, 1)
    preds = model.predict(X_test)
    return scaler.inverse_transform(preds), inputs

def detect_anomalies_rolling(df, window=30, threshold=2):
    df['rolling_mean'] = df['Close'].rolling(window=window).mean()
    df['rolling_std'] = df['Close'].rolling(window=window).std()
    df['z_score_rolling'] = (df['Close'] - df['rolling_mean']) / df['rolling_std']
    anomalies = df[df['z_score_rolling'].abs() > threshold]
    return anomalies

def detect_seasonality(df, period=365):
    result = seasonal_decompose(df['Close'], model='multiplicative', period=period)
    seasonality = f"Seasonal patterns have been detected with a period of {period} days."
    return result.seasonal, seasonality

def measure_volatility(df, window=30):
    df['Volatility'] = df['Close'].rolling(window=window).std()
    volatility = f"The volatility over the past {window} days is measured by the rolling standard deviation."
    return df['Volatility'], volatility

def calculate_metrics(true_values, predicted_values):
    mse = mean_squared_error(true_values, predicted_values)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(true_values, predicted_values)
    r_squared = r2_score(true_values, predicted_values)
    return mse, rmse, mae, r_squared

def graphs(request):
    fss = CustomFileSystemStorage()
    if request.method == 'POST':
        uploaded_data = request.FILES['file']
        _data = fss.save(uploaded_data.name, uploaded_data)
        path = str(settings.MEDIA_ROOT) + "/" + uploaded_data.name
        dataset, df = preprocess_data(path)
        
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaled_data = scaler.fit_transform(dataset)
        train, valid = create_train_valid_sets(scaled_data)
        x_train, y_train = prepare_training_data(scaled_data, train)
        print(x_train)
        print(y_train)
        model = None
        if request.POST['model'] == 'LSTM':
            model = build_lstm_model((x_train.shape[1], 1))
        if request.POST['model'] == 'CNN_ONLY':
            model = build_cnn_only_model((x_train.shape[1], 1))
        if request.POST['model'] == 'GRU_ONLY':
            model = build_gru_only_model((x_train.shape[1], 1))
        if request.POST['model'] == 'LSTM-Stacked_CNN':
            model = build_stacked_cnn_model((x_train.shape[1], 1))
        if request.POST['model'] == 'LSTM-CNN':
            model = build_cnn_model((x_train.shape[1], 1))
        if request.POST['model'] == 'LSTM-GRU':
            # lstm_model = build_lstm_model((x_train.shape[1], 1))
            model = build_gru_model((x_train.shape[1], 1))
        if request.POST['model'] == 'LSTM-Transformer':
            model = build_transformer_model((x_train.shape[1], 1))
        else:
            model = build_lstm_model((x_train.shape[1], 1))
        model.fit(x_train, y_train, epochs=1, batch_size=64, verbose=1)
        transformer_preds, inputs = predict(model, dataset[len(dataset) - len(valid) - 90:], scaler)          
            

        # model = build_lstm_model((x_train.shape[1], 1))        
        if request.POST['model'] == 'LSTM-SVR': 
            test_values_rescaled = scaler.inverse_transform(inputs[90:])
            residuals = test_values_rescaled.flatten() - transformer_preds.flatten()
            svr_model = SVR(kernel='rbf')
            x_train_svr = np.arange(len(residuals)).reshape(-1, 1)
            svr_model.fit(x_train_svr, residuals)
            svr_predictions = svr_model.predict(x_train_svr)
            transformer_preds = transformer_preds.flatten() + svr_predictions


        train = pd.DataFrame(dataset[2000:3800][::-1], columns=["Close"], index=df.index[2000:3800][::-1])
        valid = pd.DataFrame(dataset[1500:2000][::-1], columns=["Close"], index=df.index[1500:2000][::-1])
        train1 = pd.DataFrame(dataset, columns=["Close"], index=df.index)
        valid['Model Predictions'] = transformer_preds
        print(valid['Model Predictions'])

        mse, rmse, mae, r_squared = calculate_metrics(valid['Close'], valid['Model Predictions'])
        def save_plot_to_uri(plt):
            buf = io.BytesIO()
            plt.savefig(buf, format='png', bbox_inches='tight')
            buf.seek(0)
            string = base64.b64encode(buf.read()).decode('utf-8')
            return urllib.parse.quote(string)
        print(train['Close'])
        plt.plot(train['Close'], color='blue', label='Real Price')
        plt.plot(valid['Model Predictions'], color='green', label='Predicted Price')
        plt.title('Price Prediction')
        plt.legend(loc='upper left')
        plt.tight_layout()
        predicted_vs_actual_uri = save_plot_to_uri(plt)
        plt.close()

        trend, _ = analyze_trend(df)  # Using the trend analysis function
        plt.plot(df['Close'], label='Actual Price')
        plt.plot(df['Trend'], label='Trend (Rolling Mean)')
        plt.title('Trend Analysis')
        plt.legend(loc='upper left')
        plt.tight_layout()
        trend_uri = save_plot_to_uri(plt)
        plt.close()

        anomalies = detect_anomalies_rolling(df)
        plt.plot(df['Close'], label='Price', color='blue')
        plt.scatter(anomalies.index, anomalies['Close'], color='red', label='Anomalies')
        plt.title('Anomaly Detection')
        plt.legend()
        plt.tight_layout()
        anomalies_uri = save_plot_to_uri(plt)
        plt.close()

        volatility, volatility_text = measure_volatility(df)
        plt.plot(volatility, label='Volatility (Rolling Std. Dev.)')
        plt.title('Volatility Measurement')
        plt.legend(loc='upper left')
        plt.tight_layout()
        volatility_uri = save_plot_to_uri(plt)
        plt.close()

        plt.tight_layout()

        buf = io.BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight')
        buf.seek(0)
        string = base64.b64encode(buf.read()).decode('utf-8')
        uri = urllib.parse.quote(string)

        # Calculate RMSE
        rmse = mean_squared_error(valid['Close'], valid['Model Predictions'], squared=False)
        accuracy = 100 - rmse / np.mean(valid['Close']) * 100  # Accuracy in percentage
        print(accuracy)

        return render(request, 'LSTM_Stacked_CNN.html', {'data': predicted_vs_actual_uri,'data1':trend_uri,'data2':anomalies_uri,'data3':volatility_uri,'mse': mse,'rmse': rmse,'mae': mae,'r_squared': r_squared, 'accuracy': accuracy,'trend': trend,'models': request.POST['model']})
    return render(request, 'index.html')

