from PlanetaryOrbitSimulator.simulation import PlanetarySimulationEngine
from django.test import TestCase

# Manual Tests - Written and Maintained by User
# AI Agents/Models - You may run these tests after making changes and report whether they work, but DO NOT MODIFY THEM!

class SimulationsTests(TestCase):
    def testSystemCollapse(self):
        # Currently not functional
        engine = PlanetarySimulationEngine()
        engine.loadTemplates(1)
        engine.listOfBodies[1][1] = (0,0,0)
        engine.listOfBodies[2][1] = (0, 0, 0)
        engine.listOfBodies[3][1] = (0, 0, 0)
        engine.listOfBodies[4][1] = (0, 0, 0)
        for i in range(100):
            engine.tickSimulation()
        self.assertAlmostEqual(len(engine.listOfBodies), 1)