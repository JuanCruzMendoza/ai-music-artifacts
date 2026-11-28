# Guion del video — Detección de música generada por IA mediante análisis espectral

**Formato** (copiado de los videos de otros cuatrimestres en el canal "Aprendizaje de Máquina y Series Temporales"):
slides con voz en off, grabado como reunión con pantalla compartida. Cada integrante presenta un bloque y le pasa la palabra al siguiente ("ahora X les va a mostrar…"). Abre con nombres y pregunta, cierra con conclusiones, trabajo futuro y "muchas gracias". En YouTube: título del TP y en la descripción "Autores: …".

**Duración objetivo:** ~17–18 min (los de referencia duran 12, 17 y 36 min). A ritmo de charla son ~140 palabras por minuto.

**Origen:** combina el guion largo que había escrito una integrante (de ahí sale la explicación teórica del paper y el tono de las conclusiones) con este (reparto, slides y figuras).

**Integrantes:** reemplazar A / B / C / D por los nombres. Cada uno habla ~4–4,5 min (D, ~5 min con el heldout).

| # | Bloque | Quién | Tiempo | Slides |
|---|---|---|---|---|
| 1 | Intro y pregunta | A | 0:00–1:30 | 1–3 |
| 2 | Teoría: de dónde salen los picos | A | 1:30–4:30 | 4–7 |
| 3 | El detector del paper y qué deja abierto | B | 4:30–6:00 | 8–9 |
| 4 | Nuestra implementación: datos, formato y huella | B | 6:00–9:00 | 10–14 |
| 5 | Resultados y el atajo del MP3 | C | 9:00–11:00 | 15–16 |
| 6 | ¿El modelo usa los picos? | C | 11:00–13:00 | 17–19 |
| 7 | Robustez y augmentation | D | 13:00–15:30 | 20–23 |
| 8 | Heldout, conclusiones y trabajo futuro | D | 15:30–18:00 | 24–27 |

---

## 1. Intro y pregunta — A (0:00–1:30)

**Slide 1 — Título.** "Detección de música generada por IA mediante análisis espectral". Nombres, materia, cuatrimestre.

> Buenas, somos A, B, C y D, y este es nuestro trabajo final de Procesamiento Avanzado de Señales. La pregunta que nos hicimos es: ¿se puede saber si una canción la hizo una inteligencia artificial solo mirando su espectro?

**Slide 2 — Contexto.** Dos datos: al menos 1 de cada 5 canciones que llegan a las plataformas de streaming ya es generada por IA (Deezer, 2025, citado en el paper base) y el 89% de los autores de GEMA y SACEM pide que la música IA se identifique (Goldmedia, 2024, citado en *The AI Music Arms Race*).

> Hoy existen herramientas como Suno o Udio que generan una canción entera, con voz e instrumentos, a partir de un texto, y muchas veces no se distinguen de oído de una canción hecha por personas. Según Deezer, al menos una de cada cinco canciones que llegan a las plataformas de streaming ya es generada por IA, así que detectarlas es un problema real. Uno pensaría que para eso hace falta una red neuronal cada vez más grande. Pero un paper de Deezer de 2025, *A Fourier Explanation of AI-Music Artifacts*, propone otra idea: no buscar diferencias musicales, sino pequeñas irregularidades matemáticas que deja la propia arquitectura del generador. Una especie de huella digital en el espectro.

**Slide 3 — Qué vamos a contar.**
1. De dónde sale esa huella (la teoría del paper).
2. Cómo se usa para detectar música generada.
3. Nuestra implementación: replicar el resultado y buscarle los límites.

> Lo interesante es que todo se explica con herramientas clásicas de procesamiento de señales: Fourier, muestreo, convolución y filtros. Primero vamos a ver de dónde sale esa huella, después cómo la usa el paper para detectar música generada, y por último nuestra implementación, con la que replicamos el resultado y le buscamos los límites.

---

## 2. Teoría: de dónde salen los picos — A (1:30–4:30)

**Slide 4 — La convolución transpuesta.** Figura 1 del paper: convolución común vs. transpuesta. Abajo: "conv. transpuesta con stride *s* = insertar *s*−1 ceros entre muestras + convolución común".

> Los generadores de audio no producen la señal muestra por muestra. Trabajan con una representación interna de baja resolución, y al final un decoder la va agrandando hasta llegar a la frecuencia de muestreo del audio. Para eso usan convoluciones transpuestas. El paper muestra que una convolución transpuesta con stride *s* es equivalente a dos operaciones: primero insertar ceros entre las muestras, y después una convolución común.

**Slide 5 — Insertar ceros replica el espectro.** Figura 2 del paper: espectro original vs. después del upsampling. Fórmula: si *y[n] = x[n/s]* (con ceros en el medio), entonces *Y(ω) = X(sω)* → *s* copias del espectro en la banda.

> Y acá aparece una propiedad clásica del muestreo. Insertar ceros es multiplicar por un tren de impulsos, y la transformada de un tren de impulsos también es un tren de impulsos. Resultado: el espectro de la señal se replica periódicamente. Lo que antes estaba concentrado en una zona ahora aparece repetido a intervalos regulares.

**Slide 6 — Por qué eso da picos: la componente continua.** Esquema: señal interna con valor medio ≠ 0 (bias, ReLU) → energía en frecuencia cero → tras el upsampling, esa energía se copia en *k · fs/s*.

> Pero, ¿por qué eso da picos? Los autores observan que las señales dentro de la red tienen un valor medio distinto de cero, por los bias de las capas y por activaciones como ReLU, que solo dejan pasar valores positivos. Un valor medio en el tiempo es energía en frecuencia cero, la componente continua. Cuando el espectro se replica, esa energía en cero se copia en cada réplica. Y ahí aparecen picos finos en frecuencias que solo dependen del factor de upsampling, o sea, de cómo está construida la red, no de la canción.

**Slide 7 — Por qué sobreviven a las capas siguientes.** *F{x * h} = F{x} · F{h}*. Figura 3 del paper: espectros a lo largo del decoder de Encodec (strides 8, 5, 4, 2).

> Uno podría pensar que las convoluciones siguientes borran esos picos. Pero convolucionar en el tiempo es multiplicar en frecuencia, y como los kernels de la red son chicos, su respuesta en frecuencia es suave: puede cambiar la altura de un pico, pero no borrar algo tan angosto. Y si hay varias capas de upsampling seguidas, cada una vuelve a replicar los picos de la anterior. El paper lo muestra con Encodec, que tiene strides 8, 5, 4 y 2, y los picos se van multiplicando capa a capa. Por eso las posiciones de los picos dicen algo sobre la arquitectura del generador.
>
> Ahora B les va a contar cómo usa el paper esta idea para construir un detector.

---

## 3. El detector del paper y qué deja abierto — B (4:30–6:00)

**Slide 8 — La huella espectral (*artifact fingerprint*).** Figura 4 o 5 del paper: espectro promedio → envolvente inferior (mínimos locales) → resta → huella. Abajo: regresión logística, >99% de acierto; Suno picos nítidos, Udio difuso; Udio 32 no visto → ~40%.

> Para detectar los picos sin que la música moleste, el paper calcula el espectro promedio de toda la canción: así se diluyen las notas, la melodía y los instrumentos. Después estima una envolvente inferior con mínimos locales y la resta, de modo que solo quedan las variaciones positivas, es decir, los picos. A eso lo normaliza y lo llama la huella del artefacto. Con esa huella entrena una regresión logística, ni siquiera una red, y llega a más del 99% de acierto. Ven además que Suno tiene picos muy nítidos y Udio una huella más difusa, y que con una versión de Udio que no vio en el entrenamiento, el acierto se cae a alrededor del 40%.

**Slide 9 — Preguntas que deja abiertas → nuestras hipótesis.**
1. **Formato:** ¿detecta la IA o diferencias de compresión entre los datasets?
2. **Robustez:** el paper anticipa que cambiar tono o velocidad podría romperlo, pero no lo prueba.
3. **Interpretabilidad:** ¿el clasificador usa los picos que predice la teoría?
4. **Generalización:** ¿funciona con generadores que no vio?

> Ese resultado deja varias preguntas, que son las que motivaron nuestro trabajo. Una: si los audios de IA y los reales vienen en formatos distintos, ¿el clasificador detecta la IA o el formato? Dos: el paper anticipa que cambiar el tono o la velocidad podría romper el detector, porque corre los picos, pero no lo prueba. Tres: ¿el modelo usa realmente los picos que predice la teoría, u otra cosa? Y cuatro: ¿generaliza a generadores que no vio?

---

## 4. Nuestra implementación: datos, formato y huella — B (6:00–9:00)

**Slide 10 — Datos.** Tabla: Reales = FMA-small (7.194 clips) · IA = SONICS: Suno v3.5 (1.801) y Udio 130 (1.800). Separación dev / heldout (heldout con generadores no vistos: Suno v2, v3, Udio 32).

> Implementamos todo en Python, tomando como referencia el código oficial de Deezer. Para la música real usamos FMA, un dataset de música libre, y para la IA usamos SONICS, que tiene canciones de Suno y de Udio. Separamos un conjunto de desarrollo, donde tomamos todas las decisiones con validación cruzada de 5 folds, sin repetir canciones ni artistas entre entrenamiento y evaluación, y un conjunto heldout que dejamos guardado para el final.

**Slide 11 — Preprocesamiento: igualar el formato.** "SONICS viene en MP3 a 16 kHz, mono, ~38 kbps → re-comprimimos las reales igual y recortamos todo a 29 s."

> Un detalle clave: las canciones de SONICS vienen en un MP3 muy comprimido, a 16 kHz y mono, y las de FMA no. Si no hacemos nada, el clasificador podría aprender a reconocer el formato del archivo en vez de la IA. Por eso pasamos las reales exactamente por el mismo encoder y la misma configuración. Ya vamos a ver que esto importa, y mucho.

**Slide 12 — Nuestra huella.** Pipeline: STFT (Hann, 16.384 puntos, hop 8.192, ~1 Hz por bin; Hann lleva los bordes a 0 → menos fuga espectral) → promedio en dB del espectro de potencia |X[k]|² (un espectro por canción) → resta de la envolvente inferior (mínimo cada 10 bins, unidos con interpolación cuadrática → quedan solo los picos) → normalizar (tope 5 dB, dividir por el máximo) → banda 0,5–7,2 kHz. Abajo: regresión logística (+ SVM lineal y RBF), métrica balanced accuracy.

> La huella la calculamos igual que el paper: una Short-Time Fourier Transform, que corta el audio en ventanas cortas que se solapan y le calcula la FFT a cada una. El resultado es un espectrograma que dice cuánta energía hay en cada frecuencia a lo largo del tiempo. Utilizamos ventanas de 16.384 muestras, que a 16 kHz da una resolución de un hercio por bin. Antes de la FFT, cada pedazo se multiplica por una ventana de Hann, que lleva los bordes suavemente a cero: si cortáramos el audio de golpe, la energía de cada frecuencia se desparramaría hacia los bins vecinos, lo que se llama fuga espectral, y taparía los picos finos que buscamos. 
> De cada FFT nos quedamos con el espectro de potencia, el módulo al cuadrado, que dice cuánta energía hay en cada frecuencia. Lo pasamos a decibeles y lo promediamos en todas las ventanas, así queda un solo espectro por canción. 
> Después le restamos la envolvente inferior, que es como el piso del espectro: tomamos el mínimo cada diez bins, unos diez hercios, y unimos esos mínimos con una interpolación cuadrática. Al restarla se va la forma general del espectro, que depende de la música, y quedan solo los picos que sobresalen. Por último recortamos a cinco decibeles y normalizamos por el máximo.
> Una diferencia: el paper usa la banda de 1 a 8 kHz, y nosotros elegimos por validación cruzada la de 0,5 a 7,2 kHz; en un ratito se va a ver por qué. 
> Como clasificador usamos la regresión logística del paper y la comparamos con dos SVM. Y como hay el doble de reales que de IA, medimos balanced accuracy, el promedio del acierto en cada clase.

**Slide 13 — La huella promedio.** `figs/fig1_huellas.png`

> Esta es la huella promedio de cada clase. Arriba Suno: tiene decenas de picos finos, siempre en los mismos lugares y espaciados regularmente, como predice la teoría. Udio casi no tiene picos visibles, que coincide con el paper cuando dice que su huella es más difusa. Y las reales son planas. Ese pico en 7,25 kHz que aparece en las tres no es de la IA: es el borde del filtro del MP3.

**Slide 14 — Zoom y pesos.** `figs/fig1b_zoom.png` + `figs/fig2_pesos.png`

> Si hacemos zoom, cada pico de Suno ocupa uno o dos hercios: son líneas, no bultos. Y si miramos los pesos del clasificador, los positivos, los que empujan hacia "IA", caen justo en esas líneas.
>
> Ahora C les va a mostrar cuánto acierta el detector.

---

## 5. Resultados y el atajo del MP3 — C (9:00–11:00)

**Slide 15 — Resultados de clasificación.** `figs/fig4_accuracy.png` + tabla chica:

| | Reales | Suno | Udio | Bal. acc. |
|---|---|---|---|---|
| Como el paper (MP3 distinto) | 99,4 | 100 | 100 | 99,7 |
| Mismo MP3 (nuestro) | 96,6 | 100 | 93,4 | **96,7** |

> Haciéndolo como el paper reproducimos su Tabla 2: prácticamente 100% en todo. Pero cuando igualamos el MP3 en las dos clases, baja a 96,7. Suno sigue en 100, pero Udio cae a 93%. Probamos también SVM lineal y SVM con kernel RBF: la RBF llega a 97,6, un punto más, pero la conclusión no cambia.

**Slide 16 — El control del codec.** `figs/fig3_codec.png` + tabla:

| Qué tiene que separar | Banda del paper (1–8 kHz) | Nuestra banda (0,5–7,2 kHz) |
|---|---|---|
| FMA original vs. FMA re-comprimida (todo real) | **98,7%** | 53% (azar) |
| IA vs. reales, MP3 distinto | 99,7% | 96,9% |
| IA vs. reales, mismo MP3 | 96,7% | 96,7% |

> ¿De dónde salen esos tres puntos de diferencia? Hicimos un control: le pedimos al mismo clasificador que separe canciones de FMA originales de las mismas canciones re-comprimidas. Ahí no hay ninguna IA. Y aun así acierta el 98,7%. O sea, con la banda del paper, el detector también está midiendo el MP3. Si cortamos la banda antes del borde del codec, en 7,2 kHz, ese control cae a 53%, que es azar. Por eso elegimos esa banda.
>
> La conclusión es que los tres puntos que separan nuestro resultado del paper vienen del formato del archivo, no de la IA. Para eliminar el atajo alcanza con igualar el MP3 o con cortar la banda.

---

## 6. ¿El modelo usa los picos? — C (11:00–13:00)

**Slide 17 — Lasso.** `figs/fig7_lasso_picos.png`

> Después quisimos verificar que el modelo realmente use los picos que predice la teoría. Primero marcamos los picos sin mirar el modelo: son 127 bins para Suno, apenas el 4% de la banda. Después entrenamos un Lasso, que obliga al modelo a usar pocas frecuencias. Cuando le dejamos usar solo 14, elige exactamente picos de Suno, el 100%. Con eso detecta todo Suno, pero solo el 31% de Udio. Para detectar Udio necesita cientos de bins más, casi ninguno en un pico.

**Slide 18 — Ablación.** `figs/fig9_ablacion_curva.png`

> La segunda prueba fue una ablación: en las canciones de evaluación reemplazamos los bins de pico por los de una canción real, y como control reemplazamos la misma cantidad de bins al azar. En Suno, pisar los picos hace caer la detección de 100 a 75%, y pisar al azar casi no le hace nada. En Udio pasa exactamente lo contrario: pisar sus picos no le afecta, y pisar al azar lo hunde de 93 a 53%.

**Slide 19 — Conclusión parcial.** `figs/fig8_picos_reentrenar.png`

> Entonces: para Suno, el modelo sí usa los picos; con solo los picos detecta el 99,8%. Pero Udio no se detecta por picos, sino por información repartida en toda la banda. La misma representación detecta los dos generadores, pero por mecanismos distintos, y eso es algo que el paper no muestra.
>
> Ahora D les va a contar qué pasa cuando intentamos engañar al detector.

---

## 7. Robustez y augmentation — D (13:00–15:30)

**Slide 20 — Qué modificamos.** Dos columnas:
- No corren las frecuencias: MP3 128/64 kbps · pasabajos 6/4 kHz · ruido SNR 30/20 dB.
- Corren las frecuencias: velocidad ±2/±5% · tono ±1/±2 semitonos.

"Se modifica solo el audio de evaluación; el modelo se entrena sin modificar."

> Si la teoría es correcta, no todas las modificaciones deberían afectar igual. Comprimir, filtrar o agregar ruido no mueve los picos de lugar; cambiar la velocidad o el tono, sí. Tomamos las canciones de evaluación, les aplicamos estas modificaciones y las volvimos a clasificar con el modelo entrenado sobre audio sin tocar.

**Slide 21 — Resultados.** `figs/fig5_robustez.png`

> Comprimir en MP3 o pasar un pasabajos casi no afecta: la detección de IA queda en 97–98%. El ruido fuerte la baja a 79%. Pero cambiar la velocidad un 2%, o el tono un semitono, que de oído casi no se nota, hace que la detección caiga a entre 0 y 10%. Prácticamente todas las canciones de IA pasan como reales.

**Slide 22 — Por qué.** `figs/fig6_corrimiento.png`

> El motivo se ve en este gráfico: los picos siguen estando, pero corridos. Cambiar la velocidad escala todas las frecuencias, y el modelo los sigue buscando en el lugar viejo. Esto confirma experimentalmente lo que el paper anticipaba en su conclusión.

**Slide 23 — ¿Y si entrenamos con audio modificado?** Tabla:

| | Modelo original | Con augmentation |
|---|---|---|
| Sin cambios | 96,8 | 93,8 |
| Velocidad ±2/±5% | 56,5 | 82,4 |
| Tono ±1/±2 st | 51,1 | 79,2 |
| Velocidad +3% (no vista) | 52,8 | 59,7 |
| Tono +½ st (no visto) | 50,0 | **49,9** |

> La pregunta natural es: si sabemos que falla con estos cambios, ¿por qué no lo entrenamos con audios modificados? Lo hicimos, sumando una copia modificada de cada canción. Con las mismas modificaciones que vio al entrenar mejora, a cerca de 80%, aunque pierde tres puntos con el audio sin tocar. Pero con una que no vio, por ejemplo medio semitono, vuelve a 50%: no detecta ninguna canción de IA. El modelo no aprende "hay picos, estén donde estén"; memoriza algunas posiciones más.

---

## 8. Heldout, conclusiones y trabajo futuro — D (15:30–18:00)

**Slide 24 — Evaluación final: el heldout.** Tabla (regresión logística entrenada con todo dev, acierto %):

| Reales | Suno v3.5 | Udio 130 | Suno v2 *(no visto)* | Suno v3 *(no visto)* | Udio 32 *(no visto)* |
|---|---|---|---|---|---|
| 96,9 | 100 | 95,5 | 100 | 100 | **67,1** |

Abajo: "Generadores vistos: **97,3%** de balanced accuracy (dev: 96,7%) · Udio 32: 67% (paper: ~40%) · Tono y velocidad: vuelve al azar, igual que en dev."

> Todo lo que mostramos hasta acá sale del conjunto de desarrollo. Al final, con el pipeline ya congelado, evaluamos una única vez el heldout: canciones y artistas que el modelo nunca vio, y además tres versiones de los generadores que no estaban en el entrenamiento. En Suno v3.5 y Udio 130 da 97,3% de balanced accuracy, prácticamente lo mismo que en desarrollo, así que elegir la banda y el parámetro con validación cruzada no infló los números. Suno v2 y v3 se detectan al 100% sin haberlos visto: dejan la misma huella de picos. El punto débil es Udio 32, con 67%. Es mejor que el 40% del paper, pero lejos del 95% de Udio 130: como la huella de Udio es difusa, lo que el modelo aprende de una versión transfiere solo en parte a la otra. Y la robustez se repite igual: con un cambio de tono o de velocidad, el detector vuelve al azar.

**Slide 25 — Conclusiones.**
- La teoría se confirma: Suno deja picos finos y regulares, y el detector los usa.
- Con un modelo lineal se llega a 96,7% de balanced accuracy, y se sostiene en el heldout (97,3%).
- Parte del ~100% del paper es el formato MP3, no la IA.
- Udio se detecta por información difusa, no por picos, y por eso generaliza peor a otra versión (Udio 32: 67%).
- Un cambio de tono o de velocidad casi imperceptible rompe el detector, y el augmentation no lo arregla.

> Para cerrar: el paper explica con Fourier, muestreo y convolución por qué el upsampling de las redes deja picos en el espectro, y nosotros comprobamos que esa huella existe y alcanza para detectar casi el 97% de las canciones con una regresión logística, también en datos nuevos. Pero también encontramos sus límites: el formato de los archivos infla el resultado, no todos los generadores dejan la misma huella, y cualquiera que quiera esquivar el detector puede cambiar el tono un semitono. Detectar una huella de un generador no es lo mismo que detectar cualquier música hecha con IA.

**Slide 26 — Trabajo futuro.**
- Una feature invariante a corrimientos: medir si hay picos regulares sin importar dónde caen (por ejemplo, autocorrelación del espectro o un espectro en escala log-frecuencia).
- Entender qué información usa el modelo para detectar Udio, y por qué transfiere mal a Udio 32.
- Más generadores: ¿la huella identifica familias de arquitecturas?

> Como trabajo futuro, para hacerlo robusto haría falta otra feature, una que mida si hay picos regularmente espaciados sin importar en qué frecuencia caen. También queremos entender qué información usa el modelo para detectar Udio, ya que no son los picos, y por qué no se traslada bien a Udio 32. Y sería interesante probar más generadores, para ver si la huella permite reconocer familias de arquitecturas.
>
> Lo que más nos gustó de este trabajo es que herramientas clásicas como la transformada de Fourier siguen sirviendo para entender sistemas modernos de inteligencia artificial, y para encontrar en un audio información que no se puede escuchar.

**Slide 27 — Gracias + referencias.**
1. Afchar, Meseguer-Brocal, Akesbi, Hennequin. *A Fourier Explanation of AI-music Artifacts*. ISMIR 2025.
2. Código oficial: github.com/deezer/ismir25-ai-music-detector
3. Nuestra implementación: github.com/JuanCruzMendoza/ai-music-artifacts
4. Rahman et al. *SONICS*. ICLR 2025 · Defferrard et al. *FMA* · Cros Vila & Sturm, *The AI Music Arms Race*, TISMIR 2025.

> Muchas gracias por escucharnos.

---

## Checklist de grabación

- [ ] Reemplazar A / B / C / D por los nombres.
- [ ] Armar las slides: las figuras propias están en `docs/figs/`; las del paper (figuras 1–5) salen del PDF.
- [x] Correr el heldout y sumar sus resultados (slide 24).
- [ ] Grabar con pantalla compartida (Meet/Zoom/OBS); un bloque por persona se puede grabar por separado y unir después.
- [ ] Subir con título del TP y descripción "Autores: …".
