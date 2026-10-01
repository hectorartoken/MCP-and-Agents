from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class AgentTraceStep(BaseModel):
    """
    Representa una iteración del ciclo ReAct.

    Cada iteración contiene:
    - la acción seleccionada por el LLM
    - la observación obtenida después de ejecutar la acción
    """

    iteration: int
    action: dict[str, Any]
    observation: dict[str, Any] | None = None


class AgentState(BaseModel):
    """
    Estado acumulado del agente durante una petición.

    El estado permite que el agente recuerde lo que ya hizo
    y utilice esa información para decidir la siguiente acción.
    """

    user_input: str

    current_image_id: str = ""

    iteration: int = 0

    history: list[AgentTraceStep] = Field(
        default_factory=list
    )

    finished: bool = False

    stop_reason: str = ""

    def start_next_iteration(self) -> int:
        """
        Incrementa el número de iteración.
        """

        self.iteration += 1

        return self.iteration

    def add_step(
        self,
        action: dict[str, Any],
        observation: dict[str, Any] | None = None,
    ) -> None:
        """
        Guarda una acción y su observación en el historial.
        """

        step = AgentTraceStep(
            iteration=self.iteration,
            action=action,
            observation=observation,
        )

        self.history.append(step)

        if observation:
            output_image_id = observation.get(
                "output_image_id"
            )

            if output_image_id:
                self.current_image_id = (
                    output_image_id
                )

    def mark_finished(
        self,
        reason: str,
    ) -> None:
        """
        Marca la ejecución ReAct como terminada.
        """

        self.finished = True
        self.stop_reason = reason

    def get_history_for_prompt(
        self,
    ) -> list[dict[str, Any]]:
        """
        Devuelve el historial en formato serializable
        para enviarlo nuevamente al LLM.
        """

        return [
            step.model_dump()
            for step in self.history
        ]
    
    def get_completed_operations(
        self,
    ) -> list[str]:
        """
        Devuelve una lista resumida de operaciones
        completadas correctamente.

        Se utiliza para informar al LLM qué tareas
        ya fueron realizadas.
        """

        completed: list[str] = []

        for step in self.history:

            observation = step.observation

            if not observation:
                continue

            if observation.get("status") != "success":
                continue

            tool_name = step.action.get(
                "tool_name",
                "",
            )

            if tool_name == "rotar_imagen":

                degrees = step.action.get(
                    "rotation_degrees",
                    0,
                )

                completed.append(
                    f"rotar_imagen({degrees} grados)"
                )

            elif tool_name == "convertir_blanco_negro":

                completed.append(
                    "convertir_blanco_negro"
                )

            elif tool_name == "inspeccionar_imagen":

                completed.append(
                    "inspeccionar_imagen"
                )

            elif tool_name == "analizar_imagen":

                completed.append(
                    "analizar_imagen"
                )

        return completed

    def count_successful_transformations(
        self,
        tool_name: str,
        rotation_degrees: int = 0,
    ) -> int:
        """
        Cuenta cuántas veces una transformación fue
        ejecutada correctamente durante la petición actual.

        Actualmente se utiliza para:
        - rotar_imagen
        - convertir_blanco_negro
        """

        count = 0

        for step in self.history:

            observation = step.observation

            if not observation:
                continue

            if observation.get("status") != "success":
                continue

            previous_tool = step.action.get(
                "tool_name"
            )

            if previous_tool != tool_name:
                continue

            if tool_name == "rotar_imagen":

                previous_degrees = step.action.get(
                    "rotation_degrees",
                    0,
                )

                if previous_degrees == rotation_degrees:
                    count += 1

            elif (
                tool_name
                == "convertir_blanco_negro"
            ):
                count += 1

        return count