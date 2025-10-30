# --- Deriv Predictor (Termux-safe full version) ---
import matplotlib
matplotlib.use('Agg')  # Headless backend for Termux
import matplotlib.pyplot as plt
from collections import deque
import json
import logging
import time
import requests
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score
try:
    import websocket
except ImportError:
    websocket = None

# Logging setup
logging.basicConfig(filename='trade_log.txt', level=logging.INFO, format='%(asctime)s - %(message)s')



# ===============================
#  Enhanced Analyzer Class
# ===============================
class EnhancedXZAnalyzer:
    def __init__(self):
        self.even = {0, 2, 4, 6, 8}
        self.odd = {1, 3, 5, 7, 9}
        self.tick_buffer = deque(maxlen=7)
        self.ml_model = None

    def add_tick(self, digit):
        self.tick_buffer.append(digit)

    def extract_features(self, digits):
        odds = sum(1 for d in digits if d in self.odd)
        net_trend = sum([digits[i + 1] - digits[i] for i in range(4)])
        pivots = sum(1 for i in range(4)
                     if abs(digits[i + 1] - digits[i]) == 1 and (digits[i] % 2 != digits[i + 1] % 2))
        anomalous = sum(1 for i in range(4)
                        if (digits[i] in self.even and (digits[i + 1] - digits[i]) < 0) or
                        (digits[i] in self.odd and (digits[i + 1] - digits[i]) > 0))
        avg = sum(digits) / 5
        max_d = max(digits)
        min_d = min(digits)
        balanced = 1 if 2 <= odds <= 3 else 0
        high_pressure = 1 if max_d > 6 else 0
        return [odds / 5, net_trend, pivots, anomalous, avg, max_d, min_d, balanced, high_pressure]

    def analyze_rule_based(self):
        if len(self.tick_buffer) < 5:
            return "Need at least 5 ticks", 0, "Neutral"

        digits = list(self.tick_buffer)[-5:]
        odds = sum(1 for d in digits if d in self.odd)
        balanced = 2 <= odds <= 3
        changes = [digits[i + 1] - digits[i] for i in range(4)]
        net_trend = sum(changes)
        rising = net_trend > 0
        anomalous = sum(1 for i in range(4)
                        if (digits[i] in self.even and changes[i] < 0) or
                        (digits[i] in self.odd and changes[i] > 0)) > 1
        pivots = sum(1 for i in range(4)
                     if abs(changes[i]) == 1 and (digits[i] % 2 != digits[i + 1] % 2))
        avg = sum(digits) / 5
        visual_zero = abs(avg - 5) < 2
        high_pressure = max(digits) > 6
        strong_even = max((d for d in digits if d in self.even), default=0) > 6
        strong_odd = max((d for d in digits if d in self.odd), default=0) > 6
        min_d, max_d = min(digits), max(digits)

        if max_d >= 8 and avg > 6:
            level = "upper"
        elif min_d <= 2 and avg < 4:
            level = "lower"
        else:
            level = "between"

        matches = 0
        if balanced: matches += 30
        if pivots > 0: matches += 20
        if high_pressure: matches += 20
        if visual_zero: matches += 10

        if not balanced:
            prediction = "No trade (imbalanced)"
        elif level == "between":
            if pivots > 0 and digits[-1] > digits[-2] and strong_even:
                prediction = "Rise (pivot continue, strong even)"
            elif pivots > 0 and digits[-1] < digits[-2] and strong_odd:
                prediction = "Fall (pivot reverse, strong odd)"
            elif rising and not anomalous and strong_even:
                prediction = "Rise (normal rising, blue dominant)"
            elif not rising and not anomalous and strong_odd:
                prediction = "Fall (normal falling, red dominant)"
            elif anomalous and visual_zero:
                prediction = "Neutral (anomalous near zero - skip)"
            else:
                prediction = "Neutral"
        else:
            if level == "upper" and (strong_odd or anomalous):
                prediction = "Fall (reverse from upper, odd pressure)"
                matches += 10
            elif level == "lower" and (strong_even or anomalous):
                prediction = "Rise (reverse from lower, even pressure)"
                matches += 10
            elif digits[-1] > digits[-2]:
                prediction = "Fall (breakout reverse)"
            else:
                prediction = "Rise (breakout continue)"

        confidence = min(matches, 100)
        return prediction, confidence, level

    def analyze(self):
        rule_pred, rule_conf, level = self.analyze_rule_based()
        digits = list(self.tick_buffer)[-5:]

        if self.ml_model:
            features = [self.extract_features(digits)]
            ml_prob = self.ml_model.predict_proba(features)[0][1]
            ml_pred = "Rise" if ml_prob > 0.5 else "Fall"
            ml_conf = int(ml_prob * 100) if ml_pred == "Rise" else int((1 - ml_prob) * 100)
        else:
            ml_pred, ml_conf = "No ML model trained", 0

        if "No trade" in rule_pred or "Neutral" in rule_pred:
            final_pred = ml_pred if ml_conf > 50 else "Skip"
            final_conf = ml_conf
        else:
            final_pred = rule_pred.split()[0]
            final_conf = (rule_conf + ml_conf) // 2 if ml_conf else rule_conf

        log_msg = f"Digits: {digits}, Level: {level}, Rule: {rule_pred} ({rule_conf}%), ML: {ml_pred} ({ml_conf}%), Final: {final_pred} ({final_conf}%)"
        logging.info(log_msg)
        return final_pred, final_conf

    def train_ml_model(self, features, labels):
        if len(features) < 10:
            print("Not enough data for ML training")
            return
        X_train, X_test, y_train, y_test = train_test_split(features, labels, test_size=0.3, random_state=42)
        self.ml_model = RandomForestClassifier(n_estimators=50, random_state=42)
        self.ml_model.fit(X_train, y_train)
        preds = self.ml_model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds)
        rec = recall_score(y_test, preds)
        print(f"ML Backtest: Accuracy {acc:.2f}, Precision {prec:.2f}, Recall {rec:.2f}")

        profit = 0
        stake = 10
        payout = 8.5
        for p, actual in zip(preds, y_test):
            if p == actual:
                profit += payout
            else:
                profit -= stake
        print(f"Simulated Profit over {len(y_test)} trades: ${profit:.2f}")

    def plot_worm(self, digits):
        colors = ['b' if d % 2 == 0 else 'r' for d in digits]
        plt.figure(figsize=(10, 5))
        for i in range(1, len(digits)):
            plt.plot([i - 1, i], [digits[i - 1], digits[i]], color=colors[i])
        plt.scatter(range(len(digits)), digits, c=colors, s=100)
        plt.ylim(-1, 10)
        plt.axhline(5, color='g', linestyle='--', label='Visual Zero')
        plt.axhline(8, color='b', linestyle='--', label='Upper Level')
        plt.axhline(2, color='r', linestyle='--', label='Lower Level')
        for i in range(4):
            if abs(digits[i + 1] - digits[i]) == 1 and (digits[i] % 2 != digits[i + 1] % 2):
                plt.annotate('Pivot', (i + 0.5, (digits[i] + digits[i + 1]) / 2), color='g')
        plt.title('Enhanced Worm Chart')
        plt.xlabel('Tick')
        plt.ylabel('Last Digit')
        plt.legend()
        plt.grid(True)
        plt.savefig('worm_chart.png')
        plt.close()
        print("📈 Worm chart saved as 'worm_chart.png'")


# ===============================
#  Deriv API and Simulation
# ===============================
def get_proposal(ws, contract_type, symbol='R_75', amount=10, duration=5):
    proposal = {
        "proposal": 1,
        "amount": amount,
        "basis": "stake",
        "contract_type": contract_type.upper(),
        "currency": "USD",
        "duration": duration,
        "duration_unit": "t",
        "symbol": symbol
    }
    ws.send(json.dumps(proposal))


def buy_contract(ws, proposal_id, amount=10):
    buy = {"buy": proposal_id, "price": amount}
    ws.send(json.dumps(buy))


def monitor_contract(ws, contract_id):
    monitor = {"proposal_open_contract": 1, "contract_id": contract_id, "subscribe": 1}
    ws.send(json.dumps(monitor))


def fetch_historical_data(app_id, symbol='R_75', count=1000):
    print("Fetching historical (simulated)")
    historical_digits = [int(time.time() % 10) for _ in range(count)]
    features, labels = [], []
    for i in range(len(historical_digits) - 10):
        input_digits = historical_digits[i:i + 5]
        outcome_net = sum(historical_digits[i + 6 + j] - historical_digits[i + 5 + j] for j in range(5)) > 0
        features.append(analyzer.extract_features(input_digits))
        labels.append(1 if outcome_net else 0)
    return features, labels


def backtest(analyzer, use_ml=True):
    examples = [
        ([5, 4, 6, 8], 1), ([5, 8, 6, 4], 0), ([8, 2, 7, 2, 3], 1), ([9, 1, 0, 3, 9], 0),
        ([4, 3, 8, 6, 1], 0), ([3, 2, 2, 3, 5], 1), ([9, 2, 7, 4, 5], 1), ([1, 9, 8, 9, 9], 1),
        ([5, 9, 3, 3, 6], 0), ([7, 5, 6, 0, 0], 1), ([1, 5, 6, 8, 0], 0), ([2, 3, 9, 8, 0], 1)
    ]
    features = [analyzer.extract_features(seq) for seq, _ in examples]
    labels = [label for _, label in examples]
    app_id = "YOUR_APP_ID"
    hist_features, hist_labels = fetch_historical_data(app_id)
    features.extend(hist_features)
    labels.extend(hist_labels)
    analyzer.train_ml_model(features, labels)

    correct_rule, correct_ensemble = 0, 0
    for seq, expected in examples:
        analyzer.tick_buffer.clear()
        for d in seq:
            analyzer.add_tick(d)
        pred, conf = analyzer.analyze()
        rule_pred, _, _ = analyzer.analyze_rule_based()
        is_rule_correct = (rule_pred.startswith("Rise") and expected == 1) or (rule_pred.startswith("Fall") and expected == 0)
        is_ensemble_correct = (pred == "Rise" and expected == 1) or (pred == "Fall" and expected == 0)
        if is_rule_correct: correct_rule += 1
        if is_ensemble_correct: correct_ensemble += 1
        print(f"Seq: {seq}, Expected: {'Rise' if expected else 'Fall'}, Rule: {rule_pred}, Ensemble: {pred} ({conf}%)")

    print(f"Rule Accuracy: {correct_rule / len(examples):.2f}, Ensemble Accuracy: {correct_ensemble / len(examples):.2f}")


# ===============================
#  Run backtest + example
# ===============================
analyzer = EnhancedXZAnalyzer()
backtest(analyzer)

analyzer.tick_buffer.clear()
for d in [5, 4, 6, 8]:
    analyzer.add_tick(d)
pred, conf = analyzer.analyze()
print(f"Final Prediction: {pred}, Confidence: {conf}%")
analyzer.plot_worm(list(analyzer.tick_buffer)[-5:])

# ===============================
#  Live trading (optional)
# ===============================
if websocket:
    app_id = "YOUR_APP_ID"
    token = "YOUR_API_TOKEN"
    stake = 10
    contract_type = None
    proposal_id = None
    contract_id = None
    proposal_received = False
    buy_received = False

    def on_message(ws, message):
        global contract_type, proposal_id, contract_id, proposal_received, buy_received
        data = json.loads(message)
        if 'error' in data:
            print("Error:", data['error']['message'])
            return
        if 'authorize' in data:
            print("Authorized successfully")
        if 'proposal' in data:
            proposal_received = True
            proposal_id = data['proposal']['id']
            payout = data['proposal']['payout']
            print(f"Proposal received ID {proposal_id}, Payout {payout}. Buying…")
            buy_contract(ws, proposal_id, stake)
        if 'buy' in data:
            buy_received = True
            contract_id = data['buy']['contract_id']
            balance = data['buy']['balance_after']
            print(f"Trade placed! Contract {contract_id}, Balance {balance}")
            monitor_contract(ws, contract_id)
        if 'proposal_open_contract' in data:
            contract_data = data['proposal_open_contract']
            if 'status' in contract_data and contract_data['status'] == 'sold':
                profit = contract_data['profit']
                outcome = "Won" if profit > 0 else "Lost"
                logging.info(f"Trade Outcome: {outcome}, Profit: {profit}")
                print(f"Trade Outcome: {outcome}! Profit: {profit}")
                contract_type = proposal_id = contract_id = None
                proposal_received = buy_received = False
        if 'tick' in data:
            digit = int(str(data['tick']['quote'])[-1])
            analyzer.add_tick(digit)
            if len(analyzer.tick_buffer) >= 5:
                pred, conf = analyzer.analyze()
                print(f"Live Prediction: {pred}, Confidence: {conf}%")
                analyzer.plot_worm(list(analyzer.tick_buffer)[-5:])
                if conf > 70 and pred in ["Rise", "Fall"]:
                    contract_type = "CALL" if pred == "Rise" else "PUT"
                    get_proposal(ws, contract_type)

    def on_open(ws):
        ws.send(json.dumps({"authorize": token}))
        time.sleep(1)
        ws.send(json.dumps({"ticks": "R_75", "subscribe": 1}))

    ws = websocket.WebSocketApp(f"wss://ws.binaryws.com/websockets/v3?app_id={app_id}",
                                on_open=on_open, on_message=on_message)
    ws.run_forever()
else:
    print("Install websocket-client for real-time mode.") 


