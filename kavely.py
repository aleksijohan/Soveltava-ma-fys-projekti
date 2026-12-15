import streamlit as st
from streamlit_folium import st_folium
import pandas as pd
import folium
import numpy as np
import matplotlib.pyplot as plt
from math import radians, cos, sin, asin, sqrt
from scipy.signal import butter, filtfilt

st.title("Kävelydata-analyysi")


URL = "URL = "https://raw.githubusercontent.com/aleksijohan/Soveltava-ma-fys-projekti/main/kavely.py

# Alusta ja lopusta leikattavat sekunnit
ALKU = 30
LOPPU = 10


# Datan luku

df_gps = pd.read_csv(URL + "Location.csv")
df_acc = pd.read_csv(URL + "Linear Accelerometer.csv")

# Rajaus: tarkat GPS-pisteet ja sama aikaväli molemmille
df_gps = df_gps[df_gps["Horizontal Accuracy (m)"] < 6]
t_alku = ALKU
t_loppu = df_acc["Time (s)"].max() - LOPPU
df_gps = df_gps[df_gps["Time (s)"].between(t_alku, t_loppu)].reset_index(drop=True)
df_acc = df_acc[df_acc["Time (s)"].between(t_alku, t_loppu)].reset_index(drop=True)


# GPS: matka ja nopeus

def haversine(lon1, lat1, lon2, lat2):
    """Kahden pisteen välinen etäisyys metreinä."""
    lon1, lat1, lon2, lat2 = map(radians, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
    c = 2 * asin(sqrt(a))
    r = 6371000  # maapallon säde metreinä
    return c * r

df_gps["distance_calculated"] = np.zeros(len(df_gps))
for i in range(len(df_gps) - 1):
    lon_1 = df_gps["Longitude (°)"][i]
    lon_2 = df_gps["Longitude (°)"][i + 1]
    lat_1 = df_gps["Latitude (°)"][i]
    lat_2 = df_gps["Latitude (°)"][i + 1]
    df_gps.loc[i + 1, "distance_calculated"] = haversine(lon_1, lat_1, lon_2, lat_2)
df_gps["total_distance"] = df_gps["distance_calculated"].cumsum()

matka = df_gps["total_distance"].iloc[-1]  # m
aika = df_gps["Time (s)"].iloc[-1] - df_gps["Time (s)"].iloc[0]
keskinopeus = matka / aika  # m/s


# Kiihtyvyys
t = df_acc["Time (s)"].to_numpy()
dt = np.mean(np.diff(t))
fs = 1 / dt  # näytteenottotaajuus (Hz)

komponentit = {"x": "X (m/s^2)", "y": "Y (m/s^2)", "z": "Z (m/s^2)"}

def tehospektri(data):
    """Tehospektritiheys Fourier-muunnoksella."""
    N = len(data)
    fourier = np.fft.fft(data - np.mean(data), N)
    psd = 2 * np.abs(fourier) ** 2 / (N * fs)
    freq = np.fft.fftfreq(N, dt)
    L = np.arange(1, N // 2)
    return freq[L], psd[L]


tehot = {}
for nimi, sarake in komponentit.items():
    f, p = tehospektri(df_acc[sarake])
    tehot[nimi] = p[(f >= 0.5) & (f <= 3.5)].sum()
paras = max(tehot, key=tehot.get)

valinta = st.sidebar.selectbox("Kiihtyvyyden komponentti", ["x", "y", "z"],
                               index=["x", "y", "z"].index(paras))
data = df_acc[komponentit[valinta]]


# Askelmäärä 1: suodatus

nyq = fs / 2
b, a = butter(3, [0.5 / nyq, 3.5 / nyq], btype="bandpass")
suodatettu = filtfilt(b, a, data)


ylitykset = np.sum(np.diff(np.signbit(suodatettu).astype(int)) != 0)
askeleet_suodatus = ylitykset / 2


# Askelmäärä 2: Fourier-analyysi

freq, psd = tehospektri(data)
alue = (freq >= 0.5) & (freq <= 3.5)
f_max = freq[alue][np.argmax(psd[alue])]  
askeleet_fourier = f_max * (t[-1] - t[0])

askelpituus = matka / askeleet_suodatus  # m


# Tulokset

st.write("Askelmäärä laskettuna suodatuksen avulla:", round(askeleet_suodatus), "askelta")
st.write("Askelmäärä laskettuna Fourier-analyysin avulla:", round(askeleet_fourier), "askelta")
st.write("Keskinopeus:", round(keskinopeus, 2), "m/s")
st.write("Kokonaismatka:", round(matka / 1000, 2), "km")
st.write("Askelpituus:", round(askelpituus * 100), "cm")


# Kuvaajat

st.header(f"Suodatettu kiihtyvyysdata, {valinta}-komponentti")

alku = t[0] + 60
maski = (t >= alku) & (t <= alku + 20)
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(t[maski], suodatettu[maski], color="blue", linewidth=1)
ax.set_xlabel("Aika (s)")
ax.set_ylabel("Kiihtyvyys (m/s²)")
st.pyplot(fig)

st.header("Tehospektritiheys")
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(freq, psd, color="blue", linewidth=1)
ax.set_xlim(0, 8)
ax.set_xlabel("Taajuus (Hz)")
ax.set_ylabel("Teho")
st.pyplot(fig)
st.write("Hallitseva askeltaajuus:", round(f_max, 2), "Hz")

st.header("Kuljettu matka")
st.line_chart(df_gps, x="Time (s)", y="total_distance",
              x_label="Aika (s)", y_label="Etäisyys (m)")

st.header("Karttakuva")
lat1 = df_gps["Latitude (°)"].mean()
long1 = df_gps["Longitude (°)"].mean()
my_map = folium.Map(location=[lat1, long1], zoom_start=15)
folium.PolyLine(df_gps[["Latitude (°)", "Longitude (°)"]],
                color="blue", weight=3.5, opacity=1).add_to(my_map)
st_map = st_folium(my_map, width=900, height=550)
