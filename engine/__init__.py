"""
Engine physics and simulation package.

Implements the Otto thermodynamic cycle for a four-stroke
internal combustion engine, including kinematics, thermodynamics,
and performance metrics.
"""
from .physics import EnginePhysics
from .simulation import SimulationEngine, EngineConfig

__all__ = ["EnginePhysics", "SimulationEngine", "EngineConfig"]
