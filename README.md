Tesla Stock Price Prediction
________________________________________
Overview
________________________________________
This project builds and compares multiple deep learning models to forecast Tesla’s adjusted closing price.
The work covers 1-day, 5-day, and 10-day ahead predictions using SimpleRNN, LSTM, and GRU architectures.
The pipeline includes exploratory analysis, feature engineering, time-based splitting, scaling, sequence generation, hyperparameter tuning, and final evaluation.

Dataset
________________________________________
•	Source: TSLA historical price CSV file.
•	Target variable: Adj Close.
•	Columns parsed, sorted chronologically, and indexed by date.
•	Missing and invalid dates removed.
•	Dataset inspected for missing values and duplicates.

Exploratory Analysis
________________________________________
•	Price series plotted.
•	7-day and 21-day moving averages visualised.
•	Correlation analysis performed after feature engineering.

Feature Engineering
________________________________________
Created features include:
•	Daily return
•	7-day moving average
•	21-day moving average
•	7-day rolling volatility
•	Volume percentage change
Rows with NaNs from rolling windows were dropped.

Train / Validation / Test Split
________________________________________
Time-based chronological split:
•	70% training
•	15% validation
•	15% test
Splits plotted to confirm distribution.

Scaling
________________________________________
Min-Max scaling (0–1) fitted on the training set only, then applied to validation and test sets.
All engineered features were scaled, not just the target.

Sequence Generation
________________________________________
A custom create_sequences function was used to convert scaled data into supervised learning format:
•	60-day lookback window
•	Forecast horizons: 1 day, 5 days, 10 days
Separate sequences created for each dataset split and horizon.

Models Trained
________________________________________
1-Day Ahead Models

•	SimpleRNN
o	64 units, dropout 0.2
o	Dense(32) → Dense(1)
o	EarlyStopping + ModelCheckpoint
o	Training and prediction plots generated
•	LSTM
o	64 units, dropout 0.2
o	Same Dense layers
o	Predicted vs actual values plotted in both scaled and USD form
•	GridSearchCV (SimpleRNN, LSTM, GRU)
o	Tuned units, dropout, learning rate
o	Used SciKeras KerasRegressor
o	PredefinedSplit used for train/val separation
o	Best models evaluated on the test set
o	Inverse-scaling used for USD-level metrics

5-Day Ahead Models
•	SimpleRNN and LSTM trained from scratch
•	Regularized LSTM variant trained using:
o	L2 regularization
o	Higher dropout
o	Recurrent dropout
•	Best 1-day hyperparameters reused to retrain RNN and LSTM for the 5-day horizon
•	All models evaluated and plotted

10-Day Ahead Models
•	SimpleRNN and LSTM (with moderate dropout and recurrent dropout) trained
•	Predictions inverse-scaled to USD
•	Best 1-day hyperparameters reused for both RNN and LSTM
•	GRU (best 1-day params) evaluated for 5-day and 10-day horizons

Evaluation
________________________________________
Metrics calculated for all horizons:
•	Mean Squared Error (scaled)
•	Mean Absolute Error (scaled)
•	MAE in USD
•	MSE in USD
Plots included:
•	Training vs validation loss
•	Actual vs predicted (scaled)
•	Actual vs predicted (USD)

Project Structure
________________________________________
•	Data loading and cleaning
•	Feature engineering
•	Time-based splitting
•	Scaling
•	Sequence creation
•	Model training (RNN, LSTM, GRU)
•	Hyperparameter tuning with GridSearchCV
•	Final evaluations and visualizations

How to Run
________________________________________
1.	Place TSLA.csv in the intended directory.
2.	Install required libraries:
o	pandas, numpy
o	scikit-learn
o	tensorflow / keras
o	matplotlib
o	scikeras
3.	Run the script or notebook in order.
4.	Saved models appear in models/ and checkpoints/.


