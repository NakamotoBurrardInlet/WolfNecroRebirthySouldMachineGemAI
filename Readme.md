# DSP, Linear Systems & System ID Workbench Pro

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/) [![PyQt6](https://img.shields.io/badge/GUI-PyQt6-41CD52.svg)](https://www.riverbankcomputing.com/software/pyqt/) [![SciPy](https://img.shields.io/badge/Engine-SciPy%20%2F%20NumPy-013243.svg)](https://scipy.org/) [![Gemini API](https://img.shields.io/badge/AI-google--genai-8E75B2.svg)](https://ai.google.dev/)

**Language / Idioma / Langue / 言語 / 语言:** [English](#english) | [Español](#espa%C3%B1ol) | [Français](#fran%C3%A7ais) | [日本語](#%E6%97%A5%E6%9C%AC%E8%AA%9E) | [中文](#%E4%B8%AD%E6%96%87)

---

<a name="english"></a>

## 🇬🇧 English

### Overview & Purpose

The **DSP, Linear Systems & System ID Workbench Pro** is a real-time, interactive digital signal processing (DSP) and linear systems laboratory built with PyQt6, NumPy, SciPy, and Matplotlib. It is designed for engineers, researchers, and students to synthesize complex signals, design and analyze IIR/FIR digital filters, inspect system stability in the Z-plane, perform empirical system identification, and optionally query the **Gemini API** for quantitative engineering diagnostics.

### Core Mechanisms & Features

1. **Prominent "Enter Gemini API Key Here" Assistant Panel**

   * Located at the top of the right-hand sidebar with a masked input field, **Show/Hide** toggle, **Test API Key** probe, analysis focus presets, and a custom question box.
   * Displays live metadata including model ID, SDK call path, latency (ms), and response word count.
   * Automatically detects and supports both the current `google-genai` **Interactions API** (`client.interactions.create`) and legacy `client.models.generate_content`.
   * Defaults to `gemini-4-hydrogen` alongside `gemini-3.5-flash-lite`, `gemini-4-carbon`, and `gemini-3.8-flash`.
   * **Security:** API keys are stored strictly in memory—never written to CSV, JSON, or NPZ exports. If the field is left blank, it automatically reads `GEMINI_API_KEY` or `GOOGLE_API_KEY` from your environment.

2. **Dual IIR (SOS) + Linear-Phase FIR Filter Synthesis**

   * **IIR Families:** Butterworth, Chebyshev I, Chebyshev II, Elliptic (Cauer), and Bessel (Thomson) implemented using numerically stable Second-Order Sections (SOS) across `lowpass`, `highpass`, `bandpass`, and `bandstop` topologies.
   * **FIR Family:** Odd-tap windowed-sinc linear-phase FIR filters (`firwin`) featuring exact constant group delay:

     $$
     \tau_g = \frac{N_{\text{taps}} - 1}{2 f_s}
     $$
   * Uses `scipy.signal.freqz_sos` with a clean fallback to `sosfreqz` for older SciPy versions.
   * Supports causal filtering (`sosfilt` / `lfilter`) and zero-phase forward-backward filtering (`sosfiltfilt` / `filtfilt`).

3. **6-Tab Analytical Suite (Active-Tab Gated for Smooth FPS)**

   * **Spectrum & PSD:** Raw and filtered time-domain waveforms with Hilbert analytic envelope $\pm|z(t)|$, **EMA average**, **peak-hold** FFT, and Welch Power Spectral Density (dB/Hz).
   * **Spectrogram / STFT:** Toggle live between a rolling 9.6 s waterfall spectrogram and a single-frame `ShortTimeFFT` spectrogram, alongside analytic phase-space ($\operatorname{Re}[z(t)]$ vs $\operatorname{Im}[z(t)]$) and instantaneous frequency.
   * **Filter Theory:** Bode magnitude $|H(f)|$, unwrapped phase response, per-SOS summed group delay (or flat FIR delay), and Z-plane pole-zero constellation with stability margin checks.
   * **Impulse / Residual:** Impulse response $h[n]$ (exposing centered pre-ringing in zero-phase mode), step response $s[n]$ with overshoot %, normalized autocorrelation $R_{yy}[\tau]$, and reconstruction error residual $e(t) = x_{\text{clean}}(t) - y(t)$.
   * **Coherence / Sys ID:** Welch magnitude-squared coherence $\gamma^2_{xy}(f)$, empirical transfer function $|P_{xy}(f)/P_{xx}(f)|$ overlaid on theoretical $|H(f)|$, cross-spectral phase, and **real cepstrum** via $\operatorname{IFFT}(\log|X(f)|)$.
   * **PDF & Trends:** Filtered amplitude and residual histograms with Gaussian fits (skewness & excess kurtosis), spectral gain/attenuation delta ($\text{Filtered} - \text{Raw}$ dB), and a rolling trend chart for Input SNR, SINAD, and RMSE.

4. **22 Synchronized IEEE & Spectral Telemetry Metrics**

   * Managed through a single source-of-truth `METRIC_SPECS` registry covering RMS, Peak, Crest Factor, parabolic-interpolated dominant frequency, SNR, SINAD, ENOB, Noise Reduction, THD, RMSE, Spectral Centroid/Spread/Roll-Off, Wiener Flatness, Normalized Entropy, Skewness, Excess Kurtosis, Window ENBW, Processing Gain, Step Overshoot, Stability Margin, and Max $|p_k|$.

### How to Run

1. **Install Dependencies:**

   ```bash
   pip install --upgrade PyQt6 numpy scipy matplotlib google-genai
   ```
2. **Optional — Set Gemini API Key via Environment Variable:**

   ```bash
   export GEMINI_API_KEY="your_api_key_here"
   ```
3. **Launch the Application:**

   ```bash
   python3 mainone.py
   ```

   *(If you saved the file as `main.py`, run `python3 main.py` instead.)*

---

<a name="español"></a>

## 🇪🇸 Español

### Descripción y Propósito

**DSP, Linear Systems & System ID Workbench Pro** es un laboratorio interactivo en tiempo real de procesamiento digital de señales (DSP) y sistemas lineales creado con PyQt6, NumPy, SciPy y Matplotlib. Está diseñado para ingenieros, investigadores y estudiantes que desean sintetizar señales, diseñar filtros digitales IIR/FIR, analizar estabilidad en el plano Z, identificar sistemas empíricamente y consultar la **API de Gemini** para obtener diagnósticos técnicos cuantitativos.

### Mecanismos y Características Principales

1. **Panel Integrado "Enter Gemini API Key Here"**

   * Ubicado en la parte superior de la barra lateral derecha con entrada oculta, botón **Show/Hide**, prueba de conectividad **Test API Key**, preajustes de enfoque y caja de preguntas personalizadas.
   * Muestra metadatos en tiempo real: modelo, ruta del SDK, latencia (ms) y recuento de palabras.
   * Detecta y soporta automáticamente la **Interactions API** (`client.interactions.create`) y la API heredada `client.models.generate_content`.
   * **Seguridad:** La clave API solo permanece en memoria y nunca se exporta a CSV, JSON o NPZ.

2. **Síntesis Dual IIR (SOS) + FIR de Fase Lineal**

   * **Filtros IIR:** Butterworth, Chebyshev I/II, Elíptico (Cauer) y Bessel (Thomson) usando secciones de segundo orden (SOS).
   * **Filtros FIR:** Filtros sinc enventanados de fase lineal (`firwin`) con retardo de grupo constante:

     $$
     \tau_g = \frac{N_{\text{taps}} - 1}{2 f_s}
     $$
   * Soporta filtrado causal y de fase cero (`sosfiltfilt` / `filtfilt`).

3. **Suite Analítica de 6 Pestañas**

   * **Spectrum & PSD:** Forma de onda con envolvente de Hilbert $\pm|z(t)|$, FFT con **EMA** y **peak-hold**, y densidad espectral de potencia de Welch.
   * **Spectrogram / STFT:** Cascada deslizante de 9.6 s o `ShortTimeFFT` de un cuadro, espacio de fase analítico y frecuencia instantánea.
   * **Filter Theory:** Magnitud de Bode, fase desenvuelta, retardo de grupo y diagrama de polos y ceros en el plano Z.
   * **Impulse / Residual:** Respuesta al impulso $h[n]$, respuesta al escalón $s[n]$ con sobreimpulso %, autocorrelación $R_{yy}[\tau]$ y error residual.
   * **Coherence / Sys ID:** Coherencia $\gamma^2_{xy}(f)$, función de transferencia empírica $|P_{xy}/P_{xx}|$ comparada con $|H(f)|$, fase cruzada y **cepstrum real**.
   * **PDF & Trends:** Histogramas con ajuste gaussiano (asimetría/curtosis), delta de ganancia espectral y tendencias históricas de SNR, SINAD y RMSE.

### Cómo Ejecutar

```bash
pip install --upgrade PyQt6 numpy scipy matplotlib google-genai
python3 mainone.py
```

*(Si renombraste el archivo a `main.py`, ejecuta `python3 main.py`.)*

---

<a name="français"></a>

## 🇫🇷 Français

### Aperçu et Objectif

**DSP, Linear Systems & System ID Workbench Pro** est un banc d'essai interactif en temps réel dédié au traitement numérique du signal (DSP) et aux systèmes linéaires, développé avec PyQt6, NumPy, SciPy et Matplotlib. Il permet de synthétiser des signaux, concevoir des filtres numériques IIR/FIR, vérifier la stabilité dans le plan Z et interroger l'**API Gemini** pour obtenir des diagnostics d'ingénierie quantitatifs.

### Mécanismes et Fonctionnalités

1. **Panneau Dédié "Enter Gemini API Key Here"**

   * Placé en haut du panneau droit avec champ masqué, bouton **Show/Hide**, test de clé **Test API Key**, préréglages d'analyse et zone de question libre.
   * Prend en charge automatiquement `client.interactions.create` (**Interactions API**) et `client.models.generate_content`.
   * La clé API reste uniquement en mémoire (jamais écrite dans les exports CSV, JSON ou NPZ).

2. **Synthèse Double IIR (SOS) + FIR à Phase Linéaire**

   * Filtres **IIR** (Butterworth, Chebyshev I/II, Elliptique, Bessel) en sections du second ordre (SOS) et filtres **FIR** (`firwin`) à retard de groupe constant $\tau_g = (N_{\text{taps}} - 1) / (2 f_s)$.
   * Filtrage causal et à phase nulle (`sosfiltfilt` / `filtfilt`).

3. **Suite Analytique en 6 Onglets**

   * **Spectrum & PSD** (enveloppe de Hilbert, FFT EMA / peak-hold, DSP de Welch).
   * **Spectrogram / STFT** (cascade 9,6 s ou `ShortTimeFFT`, plan de phase et fréquence instantanée).
   * **Filter Theory** (diagrammes de Bode, retard de groupe, pôles et zéros en Z).
   * **Impulse / Residual** ($h[n]$, réponse indicielle $s[n]$, autocorrélation $R_{yy}[\tau]$, résidu d'erreur).
   * **Coherence / Sys ID** (cohérence $\gamma^2_{xy}(f)$, $|P_{xy}/P_{xx}|$ vs $|H(f)|$, cepstre réel).
   * **PDF & Trends** (histogrammes gaussiens, delta spectral et historique SNR / SINAD / RMSE).

### Lancement

```bash
pip install --upgrade PyQt6 numpy scipy matplotlib google-genai
python3 mainone.py
```

*(Ou `python3 main.py` si le script est nommé `main.py`.)*

---

<a name="日本語"></a>

## 🇯🇵 日本語

### 概要と目的

**DSP, Linear Systems & System ID Workbench Pro** は、PyQt6・NumPy・SciPy・Matplotlib で構築されたリアルタイムのデジタル信号処理 (DSP) および線形システム解析ワークベンチです。複雑な信号の合成、IIR/FIR フィルタ設計、Z 平面での安定性解析、システム同定、さらに **Gemini API** による定量的な技術診断を 1 つの GUI に統合しています。

### 主なメカニズムと機能

1. **「Enter Gemini API Key Here」アシスタントパネル**

   * 右サイドバー上部に配置され、マスク入力、**Show/Hide** 切り替え、**Test API Key** 接続テスト、診断プリセット、カスタム質問欄を備えています。
   * `google-genai` の **Interactions API** (`client.interactions.create`) と従来の `client.models.generate_content` を自動判別してサポートします。
   * **セキュリティ:** API キーはメモリ内のみに保持され、CSV / JSON / NPZ エクスポートには一切書き込まれません。

2. **IIR (SOS) + 線形位相 FIR フィルタ設計**

   * Butterworth / Chebyshev I・II / Elliptic / Bessel の各 IIR フィルタ (SOS 形式) と、一定群遅延 $\tau_g = (N_{\text{taps}} - 1) / (2 f_s)$ を持つ奇数タップ FIR フィルタ (`firwin`) を比較できます。
   * 因果フィルタおよびゼロ位相フィルタリング (`sosfiltfilt` / `filtfilt`) に対応しています。

3. **6 タブ解析スイート (アクティブタブのみ描画で高 FPS 維持)**

   * **Spectrum & PSD:** ヒルベルト包絡線 $\pm|z(t)|$、EMA 平均、ピークホールド FFT、Welch PSD。
   * **Spectrogram / STFT:** 9.6 秒ロール式ウォーターフォールと `ShortTimeFFT`、位相空間、瞬時周波数。
   * **Filter Theory:** ボード線図、位相、群遅延、Z 平面の極・零点配置。
   * **Impulse / Residual:** インパルス応答 $h[n]$、ステップ応答 $s[n]$、自己相関 $R_{yy}[\tau]$、残差誤差。
   * **Coherence / Sys ID:** コヒーレンス $\gamma^2_{xy}(f)$、経験的伝達関数 $|P_{xy}/P_{xx}|$ と理論値 $|H(f)|$ の比較、実ケプストラム。
   * **PDF & Trends:** ガウスフィット付きヒストグラム、スペクトル利得差分、SNR / SINAD / RMSE トレンド。

### 実行方法

```bash
pip install --upgrade PyQt6 numpy scipy matplotlib google-genai
python3 mainone.py
```

*(ファイル名が `main.py` の場合は `python3 main.py` を実行してください。)*

---

<a name="中文"></a>

## 🇨🇳 中文

### 简介与用途

**DSP, Linear Systems & System ID Workbench Pro** 是一个基于 PyQt6、NumPy、SciPy 和 Matplotlib 构建的实时数字信号处理（DSP）与线性系统分析工作台。它用于信号合成、IIR/FIR 滤波器设计、Z 平面稳定性验证、经验系统辨识，并集成 **Gemini API** 进行定量的工程诊断。

### 核心机制与功能

1. **独立的 "Enter Gemini API Key Here" 助手面板**

   * 位于右侧栏顶部，提供密码掩码输入、**Show/Hide** 显隐切换、**Test API Key** 连通性测试、分析聚焦预设与自定义提问框。
   * 自动检测并兼容 `google-genai` 的 **Interactions API**（`client.interactions.create`）与传统 `client.models.generate_content`。
   * **安全性：** API 密钥仅保存在内存中，绝不会写入 CSV、JSON 或 NPZ 导出文件。

2. **IIR (SOS) 与线性相位 FIR 双模式滤波器合成**

   * 支持巴特沃斯、切比雪夫 I/II、椭圆和贝塞尔 IIR 滤波器（二阶级联 SOS），以及具有精确恒定群延迟 $\tau_g = (N_{\text{taps}} - 1) / (2 f_s)$ 的奇数阶窗函数 FIR 滤波器（`firwin`）。
   * 支持因果滤波与零相位前向-后向滤波（`sosfiltfilt` / `filtfilt`）。

3. **6 标签页分析套件**

   * **Spectrum & PSD：** 希尔伯特包络 $\pm|z(t)|$、EMA 平均、峰值保持 FFT 与 Welch 功率谱密度。
   * **Spectrogram / STFT：** 9.6 秒滚动瀑布图与单帧 `ShortTimeFFT` 语谱图、解析相空间与瞬时频率。
   * **Filter Theory：** 波特幅频/相频响应、群延迟与 Z 平面零极点图。
   * **Impulse / Residual：** 脉冲响应 $h[n]$、阶跃响应 $s[n]$（含超调百分比）、归一化自相关 $R_{yy}[\tau]$ 与残差误差。
   * **Coherence / Sys ID：** 相干性 $\gamma^2_{xy}(f)$、经验传递函数 $|P_{xy}/P_{xx}|$ 与理论 $|H(f)|$ 对比、实倒谱。
   * **PDF & Trends：** 带高斯拟合的幅值/残差直方图、频谱增益差值以及 SNR / SINAD / RMSE 滚动趋势图。

### 运行方法

```bash
pip install --upgrade PyQt6 numpy scipy matplotlib google-genai
python3 mainone.py
```

*（如果文件命名为 `main.py`，请运行 `python3 main.py`。）*
