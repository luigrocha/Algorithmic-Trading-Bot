# Código heredado (xAPI)

Este código se escribió contra la xAPI de XTB, que XTB desactivó el 14-03-2025.
`main.py` y `backtrader_runner.py` importan módulos que no están en el repositorio
(`config/`, `connection/`, `execution/`, `features/`, `models/`, `risk/`), así que no
ejecutan tal cual. Se conserva como referencia: `timestream_writer.py`,
`lambda_alert.py`, `backtrader_runner.py` y los ficheros de Docker/ECS se irán
portando al paquete `xtb_signals` en las fases siguientes.
