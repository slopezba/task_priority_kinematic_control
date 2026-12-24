# Banco de pruebas del ciclo de control

Mide lo que tarda cada ciclo del Task Priority con el modelo real (CIRTESUB con dos brazos
Alpha, 14 grados de libertad), sin robot ni simulador. No mueve ningún motor.

- `--mode library`: cinemática, tareas y solver por separado, uno detrás de otro sin pausas.
- `--mode controller`: el `TaskPriorityController::update()` real, con sus mensajes.
- `--scenario pose`: seguimiento de poses. `--scenario facing`: tareas de facing con la
  postura nominal por debajo.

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

Tarda unos 5 minutos. Compila el banco solo la primera vez y deja:

- `summary.csv`: medianas de las repeticiones y cambio en % respecto a la primera versión.
- `runs.csv`: una fila por ejecución. `*_cycles.csv`: los datos crudos de cada ciclo.
- `equivalence.csv`: cuánto cambian los comandos respecto a la primera versión.
- `machine.json`: placa, kernel, governor y opciones usadas.

Para medir con prioridad de tiempo real en un núcleo concreto, como en `ros2_control_node`,
añadir `--extra "--cpu 3 --fifo 50"`. Requiere permiso de tiempo real (`ulimit -r`).

En `controller`, `update` es la duración de `update()`, `wakeup` el retraso con el que
despierta el ciclo y `response` la suma de los dos.
