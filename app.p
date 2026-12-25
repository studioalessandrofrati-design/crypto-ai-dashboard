import streamlit as st
import ccxt
import pandas as pd
import ta
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Configurazione pagina web
st.set_page_config(page_title="Crypto AI Dashboard", page_icon="📈", layout="wide")

st.title("📈 Analisi Crypto IA & Gestione Rischio")
st.caption("Modello statistico sperimentale basato su Random Forest e ATR. Solo a scopo educativo.")

# Barra laterale per i controlli
with st.sidebar:
    st.header("Impostazioni")
    coppia = st.selectbox(
        "Seleziona Criptovaluta",
        ["BTC/USDT", "ETH/USDT", "SOL/USDT", "XRP/USDT", "ADA/USDT", "DOGE/USDT", "AVAX/USDT", "LINK/USDT"]
    )
    timeframe = st.selectbox("Intervallo Temporale", ["1h", "4h", "1d", "15m"])
    soglia = st.slider("Soglia minima di confidenza (%)", 50, 75, 55)
    
    if st.button("🔄 Aggiorna Dati Ora"):
        st.cache_data.clear()

# Funzione con memoria temporanea (evita di riscaricare i dati ad ogni clic)
@st.cache_data(ttl=300)
def carica_e_analizza(symbol, tf):
    exchange = ccxt.kraken()
    bars = exchange.fetch_ohlcv(symbol, timeframe=tf, limit=1000)
    df = pd.DataFrame(bars, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')

    # Indicatori tecnici
    df['rsi'] = ta.momentum.RSIIndicator(df['close'], window=14).rsi()
    df['sma_20'] = ta.trend.SMAIndicator(df['close'], window=20).sma_indicator()
    df['volatility'] = df['close'].pct_change().rolling(10).std()
    df['atr'] = ta.volatility.AverageTrueRange(df['high'], df['low'], df['close'], window=14).average_true_range()

    df['target'] = (df['close'].shift(-1) > df['close']).astype(int)
    df_clean = df.dropna().copy()

    features = ['rsi', 'sma_20', 'volatility', 'volume', 'atr']
    X = df_clean[features][:-1]
    y = df_clean['target'][:-1]

    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    acc = accuracy_score(y_test, model.predict(X_test))
    dati_attuali = df[features].iloc[-1:]
    prob = model.predict_proba(dati_attuali)[0]
    
    return df, acc, prob[0] * 100, prob[1] * 100

# Esecuzione analisi
with st.spinner(f"Analisi IA in corso su {coppia}..."):
    df, acc, prob_ribasso, prob_rialzo = carica_e_analizza(coppia, timeframe)

prezzo_attuale = df['close'].iloc[-1]
atr_attuale = df['atr'].iloc[-1]
decimali = 2 if prezzo_attuale >= 10 else 4

# Schede metriche principali
col1, col2, col3, col4 = st.columns(4)
col1.metric("Prezzo Attuale", f"{prezzo_attuale:.{decimali}f} $")
col2.metric("Volatilità (ATR 14)", f"{atr_attuale:.{decimali}f} $")
col3.metric("Probabilità Rialzo", f"{prob_rialzo:.1f}%")
col4.metric("Accuratezza Storica", f"{acc*100:.1f}%")

st.divider()

# Calcolo Segnale e Livelli ATR
stop_loss = None
take_profit = None

if prob_rialzo >= soglia:
    stop_loss = prezzo_attuale - (1.5 * atr_attuale)
    take_profit = prezzo_attuale + (3.0 * atr_attuale)
    st.success(f"🟢 **SEGNALE TEORICO: RIALZISTA (LONG)** — Probabilità: {prob_rialzo:.1f}%")
    c1, c2 = st.columns(2)
    c1.error(f"🛑 **Stop Loss (1.5x ATR):** {stop_loss:.{decimali}f} USDT")
    c2.success(f"🎯 **Take Profit (3.0x ATR):** {take_profit:.{decimali}f} USDT")

elif prob_ribasso >= soglia:
    stop_loss = prezzo_attuale + (1.5 * atr_attuale)
    take_profit = prezzo_attuale - (3.0 * atr_attuale)
    st.error(f"🔴 **SEGNALE TEORICO: RIBASSISTA (SHORT)** — Probabilità: {prob_ribasso:.1f}%")
    c1, c2 = st.columns(2)
    c1.error(f"🛑 **Stop Loss (1.5x ATR):** {stop_loss:.{decimali}f} USDT")
    c2.success(f"🎯 **Take Profit (3.0x ATR):** {take_profit:.{decimali}f} USDT")

else:
    st.warning(f"🟠 **SEGNALE TEORICO: NEUTRO (ATTESA)** — Nessuna direzione supera la soglia del {soglia}%.")

# Grafico interattivo
df_plot = df.tail(60)
fig = go.Figure(data=[go.Candlestick(
    x=df_plot['timestamp'],
    open=df_plot['open'],
    high=df_plot['high'],
    low=df_plot['low'],
    close=df_plot['close'],
    name='Prezzo'
)])

fig.add_hline(y=prezzo_attuale, line_dash="dot", line_color="white", annotation_text="Attuale")
if stop_loss and take_profit:
    fig.add_hline(y=stop_loss, line_dash="dash", line_color="#ff5252", annotation_text="Stop Loss")
    fig.add_hline(y=take_profit, line_dash="dash", line_color="#00c853", annotation_text="Take Profit")

fig.update_layout(
    title=f"Andamento {coppia} ({timeframe})",
    template="plotly_dark",
    xaxis_rangeslider_visible=False,
    height=480
)
st.plotly_chart(fig, use_container_width=True)
