# TácticaAI: análisis táctico de partidos a partir de vídeo

Subes el vídeo de un partido y la app hace lo siguiente:

- detecta y sigue a los 22 jugadores y al balón;
- separa los dos equipos por el color de la camiseta;
- sitúa a cada jugador en el campo, en metros;
- a partir de esas posiciones calcula posesión, pases, pérdidas, recuperaciones, tiros, xG, regates, conducciones, ABP y faltas;
- clasifica cada momento del partido en una **fase**: salida de balón, construcción, último tercio, transiciones, ABP, y bloque alto, medio o bajo;
- con todo eso genera **clips** por fase y por evento, **mapas** de dónde se pierde y se recupera, mapas de calor y un informe de **debilidades y fortalezas** de cada equipo, con las jugadas que las demuestran.

Todo lo detectado automáticamente se puede corregir a mano, y las estadísticas se recalculan al momento.

---

## 1. Qué es fiable y qué no

| Dato | Fiabilidad | De qué depende |
|---|---|---|
| Posiciones, mapas de calor, altura y anchura del bloque | Alta | Calibración y que la cámara vea casi todo el campo |
| Separación de equipos | Alta | Equipaciones de colores distintos |
| Fases (salida, construcción, último tercio, bloques) | Media-alta | Posesión bien detectada |
| Posesión, pases, pérdidas, recuperaciones | Media | **Detectar bien el balón** (ver apartado 5) |
| Transiciones y ABP | Media | Detección del balón parado y de los cambios de posesión |
| Tiros | Media | Velocidad y dirección del balón |
| Goles | Baja (posible gol) | Se infieren de un tiro a puerta seguido de saque de centro. Confírmalos en «Eventos» |
| Faltas | Baja | Se infieren de los tiros libres. Una falta sin libre no se ve |
| Regates | Baja | Seguimiento fino jugador contra jugador |

La pestaña **Resumen → Fiabilidad del análisis** indica en cada partido qué porcentaje del tiempo se localizó el balón. Si baja del 50 %, las métricas que dependen del balón no son fiables y la app avisa.

## 2. Uso con Google Colab (gratis, sin instalar nada)

**Configuración (una sola vez):**
1. En Drive crea `TacticaAI/videos` y mete ahí los partidos. Sube `TacticaAI_Colab.ipynb` a `TacticaAI` y ábrelo con Colaboratory.
2. *Entorno de ejecución → Cambiar tipo de entorno → T4 GPU*.
3. Icono de la llave 🔑 (barra izquierda) → añade los secretos `GITHUB_TOKEN` (solo si el repositorio es privado) y `ROBOFLOW_API_KEY` (roboflow.com → Settings → API Keys). Activa «Acceso desde el cuaderno».
4. Ejecuta la celda 1 y después la de **Modelo del campo** (~1 h, solo esta vez).

**Cada uso:** celda 1 (descarga la última versión de la app desde GitHub) y celda 2 (arranca la app, da el enlace y muestra el progreso). Deja la celda 2 en marcha y la pestaña abierta mientras se analiza.

El vídeo se analiza en bloques de 5 minutos que se guardan en Drive: si Colab se desconecta, vuelve a ejecutar las celdas 1 y 2 y el análisis continúa donde se quedó. Si la web dice «No avanza desde hace X min», es eso.

Puedes probar la app sin vídeo con el botón **«Crear partido demo»**.

## 2b. Modelos, mapeo del campo y directo

**Modelos.** En Colab se descargan solos: detector de jugadores/porteros/árbitros, detector de balón y modelo de 32 puntos del campo, todos ya entrenados para fútbol (proyecto `roboflow/sports`, MIT). No hace falta cuenta de Roboflow.

**Mapeo del campo**, de menos a más preciso:
1. Calibración manual de un fotograma + seguimiento del movimiento de cámara.
2. **Automático (por defecto):** el modelo de 32 puntos reconoce el campo en cada fotograma; se ignoran las líneas que no son blancas (fútbol 7) y se fusiona con el movimiento de cámara para que no haya saltos ni deriva. Comprobaciones de robustez: puntos repartidos, RANSAC, error < 2 m, sin reflejos y horizonte fuera del césped.
3. **Modo precisión** (`PRECISION = True` en Colab): PnLCalib / «No Bells, Just Whistles» (Gutiérrez-Pérez y Agudo, CVPR 2024): 57 puntos + 23 líneas con HRNet, estado del arte abierto en SoccerNet. Se usan sus puntos con las medidas reales de tu campo. Código GPL-2.0, se descarga aparte (no forma parte de este repositorio); pesos CC BY 4.0.

**Directo.** Pega un enlace de YouTube en directo, RTMP o HLS (.m3u8) en «Partido en directo». La app analiza unos 5 fotogramas por segundo (salta fotogramas si va justa para no acumular retraso), recalcula estadísticas, fases y debilidades cada 30 s y graba la emisión para ver los clips. Necesita GPU durante todo el partido.

Ideas tomadas de [pitch-replay](https://github.com/Sujar-Henry/pitch-replay) (MIT): validación de homografías (horizonte, reflejo, puntos en posición general).

## 3. Instalación local o en servidor

```bash
pip install -r requirements.txt          # necesita Python 3.10+ y ffmpeg
uvicorn tactica.api:app --port 8000      # web + worker en el mismo proceso
# abre http://localhost:8000
```

En un servidor con GPU (para venderla a varios clubes):

```bash
docker compose up -d                     # la web y el worker de GPU van separados
```

Variables de entorno:

| Variable | Para qué sirve |
|---|---|
| `TACTICA_DATA` | Carpeta de datos |
| `TACTICA_WEIGHTS` | Pesos del detector |
| `TACTICA_BALL_WEIGHTS` | Detector solo de balón (opcional) |
| `TACTICA_IMPORT_DIR` | Carpeta de vídeos para importar |
| `TACTICA_EMBEDDED_WORKER=0` | Lanzar el worker por separado con `python -m tactica.worker` |

Si no hay GPU, la app lo detecta y se adapta: usa un modelo ligero y analiza 5 fotogramas por segundo.

## 4. Cómo funciona

```
vídeo ─► YOLO (jugadores/balón) ─► tracker ByteTrack ─► color de camiseta (KMeans Lab) ─► equipos
          │                                                    │
          └─► homografía (calibración + compensación de cámara) ─► posiciones en metros
                                                               │
     balón limpio + interpolado ─► posesión ─► eventos ─► cadenas de posesión ─► fases por fotograma
                                                               │
                         jugadas (clips) · estadísticas · zonas · mapas de calor · debilidades
```

| Módulo | Qué hace |
|---|---|
| `tactica/vision/` | Detección, tracker, equipos y pasada de vídeo |
| `tactica/pitch.py` | Geometría del campo, calibración y movimiento de cámara. Con cámara que gira, la imagen se encadena por homografías contra el fotograma calibrado |
| `tactica/analytics/` | Motor táctico. Todos los umbrales están en `tactica/config.py` (`TacticalConfig`): radio de control, ventanas de transición, alturas de bloque, zonas… |
| `tactica/api.py` | API REST con cuentas por club |
| `tactica/worker.py` | Cola de análisis |
| `tactica/web/` | Interfaz |
| `tactica/simulate.py` | Partidos sintéticos para tests y demo |

**Cómo se define cada fase.** Las distancias se miden desde la portería propia del equipo que ataca.

- **Fases ofensivas:**
  - **Salida de balón:** balón en el primer tercio (0–35 m).
  - **Construcción:** balón en la zona media (35–70 m).
  - **Último tercio:** balón a más de 70 m.
  - **Transición ofensiva:** los primeros 8 segundos tras una recuperación en juego.
  - **ABP ofensiva:** los primeros 10 segundos tras un córner o un libre, o tras un saque de banda en el último tercio.
- **Fases defensivas:**
  - **Bloque bajo, medio o alto:** se decide por la altura media del equipo sin el portero (bajo, menos de 32 m; medio, de 32 a 45 m; alto, más de 45 m).
  - **Transición defensiva:** los primeros 8 segundos tras una pérdida.
  - **ABP defensiva:** el balón parado del rival.

## 5. Cómo mejorar la precisión (por orden de impacto)

1. **Grabar bien.** Cámara alta (andamio, grada superior o torre), en el centro del campo, que vea el campo entero y en 1080p o más. Una cámara fija tipo Veo o Pixellot es lo ideal.
2. **Entrenar un detector de fútbol** con `scripts/train_detector.py`, a ser posible con 200–500 fotogramas de tus propios partidos etiquetados. Así distingue balón, portero, jugador y árbitro, y la detección del balón mejora mucho.
3. **Calibrar con 6–8 puntos** repartidos por todo el campo.
4. **Ajustar los umbrales** de `TacticalConfig` a tu categoría, por ejemplo en campos más pequeños.

## 6. Pruebas

```bash
pytest -q
```

- `tests/test_analytics.py`: comprueba que el motor encuentra jugadas de un partido sintético cuyo resultado se conoce de antemano.
- `tests/test_api.py`: recorre el flujo completo (registro, subida, calibración, análisis con YOLO real, edición, vídeo por rangos, clips y compilación) y comprueba el aislamiento entre clubes.

## 7. Qué falta para comercializarla

- **Protección de datos.** En categorías juveniles hay menores. Necesitas consentimiento de los clubes y tutores, un contrato de encargado del tratamiento, servidores en la UE y política de borrado.
- **Infraestructura.** Almacenamiento de vídeo en S3 o GCS en lugar de disco, PostgreSQL en lugar de SQLite y una cola con Redis cuando haya varios workers.
- **Negocio y cuentas.** Pagos y planes, varios usuarios por club con roles, recuperación de contraseña.
- **Precisión.** Modelo propio entrenado con vídeos de los clientes. Es la principal ventaja frente a la competencia.
