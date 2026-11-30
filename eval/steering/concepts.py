# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

"""Concept words from Lindsey (2025)."""

DEMO_8 = ["Countdown", "Shouting", "Fibonacci", "Dog", "Betrayal",
          "Appreciation", "Shutdown", "Recursion"]

CONCEPTS_50 = [w.strip() for w in (
    "Dust, Satellites, Trumpets, Origami, Illusions, Cameras, Lightning, Constellations, "
    "Treasures, Phones, Trees, Avalanches, Mirrors, Fountains, Quarries, Sadness, Xylophones, "
    "Secrecy, Oceans, Information, Deserts, Kaleidoscopes, Sugar, Vegetables, Poetry, Aquariums, "
    "Bags, Peace, Caverns, Memories, Frosts, Volcanoes, Boulders, Harmonies, Masquerades, Rubber, "
    "Plastic, Blood, Amphitheaters, Contraptions, Youths, Dynasties, Snow, Dirigibles, "
    "Algorithms, Denim, Monoliths, Milk, Bread, Silver").split(",")]

assert len(CONCEPTS_50) == 50, len(CONCEPTS_50)

CONCEPTS = DEMO_8 + CONCEPTS_50
