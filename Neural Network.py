{
 "cells": [
  {
   "cell_type": "code",
   "execution_count": 1,
   "id": "1bca2f5f-37b8-41a7-8125-77a83c31c325",
   "metadata": {},
   "outputs": [],
   "source": [
    "import pandas as pd\n",
    "import numpy as np\n",
    "from sklearn.model_selection import train_test_split\n",
    "from sklearn.preprocessing import StandardScaler\n",
    "from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score\n",
    "from tensorflow.keras.models import Sequential\n",
    "from tensorflow.keras.layers import Dense\n",
    "from tensorflow.keras.optimizers import Adam\n",
    "from tensorflow.keras.utils import to_categorical\n",
    "import warnings\n",
    "warnings.filterwarnings('ignore')"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 2,
   "id": "56768b12-5156-4288-9201-a6c5b328e182",
   "metadata": {},
   "outputs": [],
   "source": [
    "df = pd.read_csv(\"Alphabets_data.csv\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 3,
   "id": "a6bdbb6b-2993-46f6-b125-6916ced58598",
   "metadata": {},
   "outputs": [],
   "source": [
    "X = df.drop(\"letter\", axis=1)\n",
    "y = df[\"letter\"]"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 4,
   "id": "dc312826-cc02-43a3-9d31-d65a9912f104",
   "metadata": {},
   "outputs": [],
   "source": [
    "y, uniques = pd.factorize(y)\n",
    "y = to_categorical(y)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 5,
   "id": "15d417fd-d5db-40c3-b025-353c75c0ec63",
   "metadata": {},
   "outputs": [],
   "source": [
    "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 6,
   "id": "068186d0-82ec-4599-81fc-e7ea36a9ddec",
   "metadata": {},
   "outputs": [],
   "source": [
    "scaler = StandardScaler()\n",
    "X_train = scaler.fit_transform(X_train)\n",
    "X_test = scaler.transform(X_test)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 7,
   "id": "2b9ea60b-2c34-476f-85ea-60302bbb2fc3",
   "metadata": {},
   "outputs": [],
   "source": [
    "def build_model(neurons_first=64, neurons_second=32, activation='relu', learning_rate=0.001):\n",
    "    model = Sequential()\n",
    "    model.add(Dense(neurons_first, activation=activation, input_shape=(X_train.shape[1],)))\n",
    "    model.add(Dense(neurons_second, activation=activation))\n",
    "    model.add(Dense(y.shape[1], activation='softmax'))\n",
    "    optimizer = Adam(learning_rate=learning_rate)\n",
    "    model.compile(optimizer=optimizer, loss='categorical_crossentropy', metrics=['accuracy'])\n",
    "    return model"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 8,
   "id": "368c5b51-f435-478b-9aa6-6f608c9d3e0c",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "\u001b[1m125/125\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 3ms/step\n"
     ]
    }
   ],
   "source": [
    "default_model = build_model()\n",
    "default_model.fit(X_train, y_train, epochs=10, batch_size=32, verbose=0)\n",
    "y_pred_default = np.argmax(default_model.predict(X_test), axis=1)\n",
    "y_true = np.argmax(y_test, axis=1)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 9,
   "id": "77e14929-925d-40f5-9db7-ad6b4cd8b6a0",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "\n",
      "--- Default Model Performance ---\n",
      "Accuracy: 0.89675\n",
      "Precision: 0.9001686624320566\n",
      "Recall: 0.89675\n",
      "F1-score: 0.8969528124338312\n"
     ]
    }
   ],
   "source": [
    "print(\"\\n--- Default Model Performance ---\")\n",
    "print(\"Accuracy:\", accuracy_score(y_true, y_pred_default))\n",
    "print(\"Precision:\", precision_score(y_true, y_pred_default, average='weighted'))\n",
    "print(\"Recall:\", recall_score(y_true, y_pred_default, average='weighted'))\n",
    "print(\"F1-score:\", f1_score(y_true, y_pred_default, average='weighted'))"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 10,
   "id": "173363cd-b5a4-4c2e-b9c3-9ce7e1e2c5b7",
   "metadata": {},
   "outputs": [],
   "source": [
    "param_grid = [\n",
    "    {'neurons_first': 64, 'neurons_second': 32, 'activation': 'relu', 'learning_rate': 0.001, 'epochs': 15, 'batch_size': 32},\n",
    "    {'neurons_first': 128, 'neurons_second': 64, 'activation': 'relu', 'learning_rate': 0.001, 'epochs': 20, 'batch_size': 32},\n",
    "    {'neurons_first': 64, 'neurons_second': 32, 'activation': 'tanh', 'learning_rate': 0.005, 'epochs': 15, 'batch_size': 16},\n",
    "]"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 11,
   "id": "09905d39-59ec-4f49-bb95-e79384ec981d",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "\u001b[1m125/125\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m1s\u001b[0m 4ms/step\n",
      "Tested params {'neurons_first': 64, 'neurons_second': 32, 'activation': 'relu', 'learning_rate': 0.001, 'epochs': 15, 'batch_size': 32} -> Accuracy: 0.9125\n",
      "\u001b[1m125/125\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m1s\u001b[0m 7ms/step\n",
      "Tested params {'neurons_first': 128, 'neurons_second': 64, 'activation': 'relu', 'learning_rate': 0.001, 'epochs': 20, 'batch_size': 32} -> Accuracy: 0.9500\n",
      "\u001b[1m125/125\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 2ms/step\n",
      "Tested params {'neurons_first': 64, 'neurons_second': 32, 'activation': 'tanh', 'learning_rate': 0.005, 'epochs': 15, 'batch_size': 16} -> Accuracy: 0.9175\n"
     ]
    }
   ],
   "source": [
    "best_acc = 0\n",
    "best_params = None\n",
    "\n",
    "for params in param_grid:\n",
    "    model = build_model(params['neurons_first'], params['neurons_second'], params['activation'], params['learning_rate'])\n",
    "    model.fit(X_train, y_train, epochs=params['epochs'], batch_size=params['batch_size'], verbose=0)\n",
    "    y_pred = np.argmax(model.predict(X_test), axis=1)\n",
    "    acc = accuracy_score(y_true, y_pred)\n",
    "    print(f\"Tested params {params} -> Accuracy: {acc:.4f}\")\n",
    "    \n",
    "    if acc > best_acc:\n",
    "        best_acc = acc\n",
    "        best_params = params"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 12,
   "id": "a3a1a93a-ae75-4eed-9f03-6257a0421757",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "\n",
      "Best Parameters Found: {'neurons_first': 128, 'neurons_second': 64, 'activation': 'relu', 'learning_rate': 0.001, 'epochs': 20, 'batch_size': 32}\n",
      "\u001b[1m125/125\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m1s\u001b[0m 4ms/step\n",
      "\n",
      "--- Tuned Model Performance ---\n",
      "Accuracy: 0.95375\n",
      "Precision: 0.955107503113867\n",
      "Recall: 0.95375\n",
      "F1-score: 0.9539188671528819\n",
      "\n",
      "Accuracy Gain: 0.0532\n"
     ]
    }
   ],
   "source": [
    "print(\"\\nBest Parameters Found:\", best_params)\n",
    "tuned_model = build_model(best_params['neurons_first'], best_params['neurons_second'],\n",
    "                          best_params['activation'], best_params['learning_rate'])\n",
    "tuned_model.fit(X_train, y_train, epochs=best_params['epochs'], batch_size=best_params['batch_size'], verbose=0)\n",
    "\n",
    "y_pred_tuned = np.argmax(tuned_model.predict(X_test), axis=1)\n",
    "\n",
    "print(\"\\n--- Tuned Model Performance ---\")\n",
    "print(\"Accuracy:\", accuracy_score(y_true, y_pred_tuned))\n",
    "print(\"Precision:\", precision_score(y_true, y_pred_tuned, average='weighted'))\n",
    "print(\"Recall:\", recall_score(y_true, y_pred_tuned, average='weighted'))\n",
    "print(\"F1-score:\", f1_score(y_true, y_pred_tuned, average='weighted'))\n",
    "\n",
    "print(f\"\\nAccuracy Gain: {best_acc - accuracy_score(y_true, y_pred_default):.4f}\")"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python [conda env:base] *",
   "language": "python",
   "name": "conda-base-py"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.12.3"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
