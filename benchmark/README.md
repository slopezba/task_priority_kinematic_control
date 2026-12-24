# Banco de pruebas del ciclo de control

Mide lo que tarda cada ciclo del Task Priority con el modelo real (CIRTESUB con dos brazos
Alpha, 14 grados de libertad), sin robot ni simulador. No mueve ningún motor.

- `--mode library`: cinemática, tareas y solver por separado, uno detrás de otro sin pausas.
- `--mode controller`: el `TaskPriorityController::update()` real, con sus mensajes.
- `--scenario pose`: seguimiento de poses. `--scenario facing`: tareas de facing con la
  postura nominal por debajo. `--scenario switching`: pasa de unas a otras durante la prueba,
  en `controller` con los servicios del propio controlador.
- `--arms 1`: solo el brazo izquierdo (vehículo y un brazo, 10 grados de libertad).
- `--closed-loop`: en `library`, los comandos mueven un robot simulado sin dinámica que sigue
  un camino con cada herramienta. Mide el error de seguimiento.
- `--check`: comprueba en cada ciclo que ninguna tarea altera la velocidad de las que tienen
  más prioridad.
- `--null-space gram_schmidt|qr|svd|basis`: cómo se calcula el espacio nulo.

## Comparar dos versiones en la Raspberry Pi 5

Hace falta un workspace compilado por versión, por ejemplo `~/ws_original` (rama `main`) y
`~/ws_accelerated` (rama `accelerated-code`), los dos con `sura_msgs` y
`sura_manipulation_actions`:

```bash
colcon build --packages-up-to task_priority_kinematic_control --cmake-args -DCMAKE_BUILD_TYPE=Release
```

Con el robot parado y nada más en marcha, desde esta carpeta en la rama `accelerated-code`:

```bash
export ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
python3 scripts/campaign.py --output ~/campaign_pi5 \
  --urdf data/cirtesub_dual_alpha.urdf \
  --config ../config/task_priority_controller_ros2_control.yaml \
  --build "original=bash scripts/run_in_workspace.sh ~/ws_original" \
  --build "accelerated=bash scripts/run_in_workspace.sh ~/ws_accelerated"
```

Tarda unos 5 minutos. Compila el banco cuando hace falta y deja:

- `summary.csv`: medianas de las repeticiones y cambio en % respecto a la primera versión.
- `runs.csv`: una fila por ejecución. `*_cycles.csv`: los datos crudos de cada ciclo.
- `equivalence.csv`: cuánto cambian los comandos respecto a la primera versión.
- `machine.json`: placa, kernel, governor y opciones usadas.

Más pruebas, con las mismas opciones `--output`, `--urdf`, `--config` y `--build`:

```bash
# De 100 a 1000 Hz, con uno y dos brazos, activando y desactivando tareas (unos 25 minutos)
python3 scripts/campaign.py ... --modes controller --rate 100 200 500 1000 --arms 1 2 \
  --scenarios pose facing switching --repetitions 5 --seconds 5

# Seguimiento en lazo cerrado y respeto de las prioridades
python3 scripts/campaign.py ... --modes tracking --rate 100 200 500 1000 --arms 1 2 \
  --scenarios pose --seconds 30 --repetitions 1

# Formas de calcular el espacio nulo, todas con la misma compilación
R="bash scripts/run_in_workspace.sh $HOME/ws_accelerated"
python3 scripts/campaign.py --output ~/null_space_pi5 --urdf ... --config ... --modes library \
  --build "gram_schmidt=$R --null-space gram_schmidt" --build "qr=$R --null-space qr" \
  --build "svd=$R --null-space svd" --build "basis=$R --null-space basis"
```

Para medir con prioridad de tiempo real en un núcleo concreto, como en `ros2_control_node`,
añadir `--extra "--cpu 3 --fifo 50"`. Requiere permiso de tiempo real (`ulimit -r`).

En `controller`, `update` es la duración de `update()`, `wakeup` el retraso con el que
despierta el ciclo y `response` la suma de los dos. Un plazo se pierde
(`missed_deadline_percent`) cuando `response` supera el periodo. El máximo es el mayor valor
observado, no una cota del peor caso.

## El algoritmo por separado

`null_space_study` mide solo `HierarchySolver`, sin robot ni ROS, y compara su resultado con las
mismas ecuaciones en precisión cuádruple (`src/reference_hierarchy.hpp`).

```bash
# Se compila con el banco anterior. Necesita Boost (libboost-dev).
source ~/ws_accelerated/install/setup.bash
# Tiempo con más articulaciones, prioridades y filas: deja ~/escala_scale.csv
~/ws_accelerated/build/task_priority_benchmark/null_space_study --mode scale --samples 800 --repetitions 5 --output ~/escala
```

Con la versión original se añade `--methods original`. Las tareas son aleatorias: la familia
`robot` tiene la forma de las del controlador (un vehículo de 6 grados de libertad con varios
brazos) y `published` los tamaños de Simetti y Casalino (2016). Los modos `replay`, `tolerance` y
`singular` comparan cómo cuenta cada método los grados de libertad; los dos primeros leen las
tareas que guarda `task_priority_benchmark --mode library --record`.
