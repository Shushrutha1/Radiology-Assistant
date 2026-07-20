import time
from abc import ABC, abstractmethod
from typing import Dict, Any
from backend.app.utils.logger import logger

class BaseAgent(ABC):
    """
    Abstract Base Class for all AI Agents in the Radiology Assistant Ecosystem.
    """
    def __init__(self, agent_name: str):
        self.agent_name = agent_name

    def log(self, message: str, level: str = "info"):
        formatted_msg = f"[{self.agent_name}]: {message}"
        if level == "warning":
            logger.warning(formatted_msg)
        elif level == "error":
            logger.error(formatted_msg)
        else:
            logger.info(formatted_msg)

    @abstractmethod
    def execute(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """
        Executes the agent's specialized task.
        """
        pass
