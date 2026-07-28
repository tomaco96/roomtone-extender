# Roomtone Extender

Extensor de silencios (roomtone) para post-produccion de cine y video. Toma un fragmento corto de silencio grabado en set y lo extiende a la duracion que necesites usando **sintesis granular** con jitter, sin loops audibles.

Incluye opcionalmente **autodeteccion de silencios** en una toma completa (Silero VAD), **limpieza con IA** (DeepFilterNet) y **filtro anti-hum** (50/60 Hz + armonicos).

## Que problema resuelve

Cuando no grabaste roomtone en set y tenes que fabricarlo pegando pedazos del silencio entre tomas, el copy-paste se nota porque el patron del ruido de fondo se repite. Este script:

1. Analiza tu clip de silencio y detecta transientes (voces residuales, clicks).
2. Genera un audio nuevo tomando **granos aleatorios de zonas limpias** y los superpone con ventana Hann, jitter de posicion, tamano y ganancia.
3. Fuerza el espectro promedio a igualar al del source limpio (matching FIR minimo-fase).
4. Normaliza el nivel al RMS del source (excluyendo transientes).

Resultado: audio indistinguible del silencio original, extendido a cualquier duracion, sin patrones periodicos.

## Features

- **Sintesis granular con jitter** en hop y tamano de grano
- **Rechazo automatico de transientes** al elegir granos
- **Matching espectral** post-proceso
- **Autodeteccion de silencios** en tomas largas con Silero VAD (top-15 candidatos rankeados por duracion/estabilidad/nivel)
- **Limpieza opcional con IA** (DeepFilterNet 3) con mezcla wet/dry
- **Filtro anti-hum** con auto-deteccion 50 vs 60 Hz + notch IIR de fase cero
- **GUI en tkinter** cross-platform (Windows/macOS/Linux)
- **Rendimiento**: 5 min de output en ~2 s en CPU (sin IA)

## Instalacion

### Windows

```bash
pip install numpy scipy soundfile
python roomtone_extender.py
```

Si no tenes Python, bajalo de [python.org](https://www.python.org/downloads/windows/) marcando **"Add Python to PATH"** durante el instalador. tkinter viene incluido.

### macOS / Linux

```bash
pip3 install numpy scipy soundfile
python3 roomtone_extender.py
```

### Dependencias opcionales

Estas activan los paneles de IA en la GUI. Sin ellas el resto funciona igual.

```bash
# Limpieza con IA (DeepFilterNet, ~2 GB con torch)
pip install deepfilternet torch torchaudio

# Autodeteccion de silencios (Silero VAD, reutiliza torch)
pip install silero-vad
```

## Uso

1. **Elegi el silencio de origen** (WAV/FLAC 24-bit recomendado). Idealmente 5-10 s de material continuo, sin dialogo ni foley.
   - Si no lo tenes preparado, usa el panel superior "Autodetectar silencios": cargas la escena entera y el detector te lista los 15 mejores silencios candidatos rankeados por calidad. Seleccionas uno y "Usar como fuente".
2. **Elegi cuanto dura la salida** (min + seg).
3. Opcional: activa **Limpieza con IA** (intensidad 0.20-0.40) si el silencio tiene voces residuales o clicks.
4. Opcional: activa **Filtro anti-hum** si escuchas zumbido electrico.
5. Click **Generar roomtone**. El WAV se guarda al lado del original con sufijo `_roomtone_extendido.wav`.

## Como funciona internamente

```
Escena entera (opcional)
   |
   v  Silero VAD detecta zonas de voz, invierte a silencios, rankea por score
Fragmento silencioso
   |
   v  DeepFilterNet (opcional, wet/dry mix)
   |
   v  Filtro anti-hum (opcional, notch fase cero 50/60 Hz + armonicos)
   |
   v  Deteccion de transientes por RMS local vs mediana
   |
   v  Sintesis granular: granos aleatorios + jitter hop/grano/gain/polaridad
   |
   v  Normalizacion al RMS del source limpio
   |
   v  Matching espectral (EQ FIR minimo-fase al espectro promedio del source)
   |
   v  Fades de 30 ms in/out
Roomtone extendido (WAV 24-bit)
```

## Parametros por defecto

| Parametro | Default | Rango util |
|---|---|---|
| Tamano de grano | 350 ms | 250-500 ms |
| Overlap | 0.5 | 0.4-0.6 |
| Jitter hop | 300 ms | 200-400 ms |
| Jitter tamano grano | 0.20 | 0.10-0.30 |
| Rechazo transientes | 6 dB | 3-10 dB |
| Intensidad limpieza IA | 0.30 | 0.20-0.40 |
| Q filtro anti-hum | 30 | 20-40 |
| Armonicos anti-hum | 6 | 4-8 |

Todos los valores por defecto fueron elegidos por benchmark objetivo sobre roomtone real. Boton **"Restaurar valores por defecto"** en la GUI.

## Metricas objetivas (con configuracion por defecto)

Medidas sobre 8 s de roomtone real extendido a 30 s:

- **Nivel:** 0 dB de diferencia contra el source limpio (normalizacion exacta)
- **Espectro:** 0.63 dB RMSE contra source limpio (matching FIR)
- **Periodicidad:** peak de autocorrelacion 0.085 (muy por debajo del source 0.518)
- **Estacionariedad:** std normalizado del RMS = 0.23 (source natural: 0.56)

## Creditos

- **[Silero VAD](https://github.com/snakers4/silero-vad)** (MIT) — deteccion de voz/silencio
- **[DeepFilterNet](https://github.com/Rikorose/DeepFilterNet)** (MIT/Apache-2.0) — denoising con IA
- **[SciPy](https://scipy.org)** — filtros IIR

## Licencia

MIT
